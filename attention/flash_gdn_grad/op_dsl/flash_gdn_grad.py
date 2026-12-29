# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FlashGDN 的 CANNBotDSL 训练反向实现。

公开 Host 入口负责校验、视图适配、workspace 分配和 Native 下发。
persistent 与 staged 共用计算原语；递推状态与梯度累加保持 FP32，Cube 反向操作数使用 BF16。
重算按前向的 BF16 操作数舍入及 FP32 累加重建缓存。metadata 模块负责策略选择和核分配，
相邻策略模块实现各自流水与阶段同步；初态和终态梯度可为 BF16/FP32，递推时统一为 FP32。
"""

from __future__ import annotations

import atexit
import math
import os
import threading
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from queue import Empty, SimpleQueue
from typing import Optional

import cannbotdsl
import torch

from cannbotdsl import (
    aot,
    from_tensor,
    make_layout,
    Buffer,
    Constexpr,
    MemLoc,
    PIPE,
    const_expr,
    range_constexpr,
    dtypes,
    get_platform_info,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.reg import (
    PackMode,
    UnpackMode,
    vload,
    vload_unpack,
    vload_broadcast,
    vreduce_sum,
    vstore_first,
    update_mask,
    vadd,
    vcast,
    vdups,
    vmem_bar,
    vstore,
    vstore_pack,
)
from cannbotdsl.ops.arch import (
    get_block_idx,
    get_block_num,
    get_subblock_dim,
    get_subblock_id,
)
from cannbotdsl.ops.cube import set_fp32_mode
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.sync import (
    onchip_rewind,
    cube_sync_all,
    cube_sync_block_arrive,
    cube_sync_block_wait,
    vec_sync_all,
    vec_sync_block_arrive,
    vec_sync_block_wait,
)
from cannbotdsl.tensor import tile_slice
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel

# 识别 DSL 下发程序并缓存 ABI，部分 SDK 或构建替身不提供。
try:
    from cannbotdsl.core.compiler.function import ProviderCallable
    from cannbotdsl.core.compiler.parameter_lowering import ParameterLoweringPlan
except ImportError:
    ProviderCallable = ParameterLoweringPlan = None

# 策略模块也会引用本文件的公共原语。只导入模块，使用时再读取其中的函数。
if __package__:
    from . import flash_gdn_grad_check as _check
    from . import flash_gdn_grad_metadata as _metadata
    from . import flash_gdn_grad_persistent as _persistent
    from . import flash_gdn_grad_recompute as _recompute
    from . import flash_gdn_grad_staged as _staged
else:
    # Native 构建也支持从 op_dsl 目录平铺导入。
    import flash_gdn_grad_check as _check
    import flash_gdn_grad_metadata as _metadata
    import flash_gdn_grad_persistent as _persistent
    import flash_gdn_grad_recompute as _recompute
    import flash_gdn_grad_staged as _staged


HEADER_WORDS = _metadata.HEADER_WORDS
METADATA_WORDS = _metadata.METADATA_WORDS
HEADER_MAGIC = _metadata.HEADER_MAGIC
HEADER_ABI_VERSION = _metadata.HEADER_ABI_VERSION
HEADER_STATUS = _metadata.HEADER_STATUS
HEADER_BATCH = _metadata.HEADER_BATCH
HEADER_VALUE_HEADS = _metadata.HEADER_VALUE_HEADS
HEADER_CHUNK_COUNT = _metadata.HEADER_CHUNK_COUNT
HEADER_FLAGS = _metadata.HEADER_FLAGS
MAGIC = _metadata.MAGIC
ABI_VERSION = _metadata.ABI_VERSION
STATUS_OK = _metadata.STATUS_OK
TASK_WORDS = _metadata.TASK_WORDS
TASK_SEQUENCE = _metadata.TASK_SEQUENCE
TASK_COMPACT_TOKEN_START = _metadata.TASK_COMPACT_TOKEN_START
TASK_CHUNKS = _metadata.TASK_CHUNKS
TASK_LENGTH = _metadata.TASK_LENGTH
TASK_VALUE_HEAD = _metadata.TASK_VALUE_HEAD
metadata_capacity = _metadata.metadata_capacity
wait_metadata_ready = _metadata.wait_metadata_ready

CHUNK_SIZE = _check.CHUNK_SIZE
SUPPORTED_HEAD_DIM = KEY_DIM = VALUE_DIM = _check.SUPPORTED_HEAD_DIM
# 一个状态矩阵按行分成 4 个完整的 [32, 128] 块。
STATE_TILE_ROWS = 32
STATE_TILES = VALUE_DIM // STATE_TILE_ROWS
LANES = D_HALF = 64
CAUSAL_BATCH_ROWS = 8
# gate epilogue 可独立采用完整 chunk，不受因果计算批量大小限制。
# 两个 FP32 平面占 32 KiB；BF16 原值和输出共用 16 KiB 槽位。
GATE_BATCH_ROWS = 64
FP32_ELEMENT_BYTES = 4
BF16_ELEMENT_BYTES = 2
CUBE_TILE_ROWS = 16
NZ_BLOCK_WIDTH = 16
GATE_SCALAR_TRANSFER_WIDTH = 8
# 因果 gate 跨度保留保守余量，避免触及 BF16 exp 约 88 的溢出边界。
MAX_AIC_CORES = _metadata.MAX_AIC_CORES
MAX_ACTIVE_AIC_CORES = _metadata.MAX_ACTIVE_AIC_CORES
TASK_FIRST_CHUNK = _metadata.TASK_FIRST_CHUNK
TASK_FLAT_CHUNK_START = _metadata.TASK_FLAT_CHUNK_START


# 内联核分配策略由 metadata 模块统一管理，两种模板共用。
_owner_loop_bounds = _metadata._owner_loop_bounds
_scheduled_owner = _metadata._scheduled_owner

# 共享 Cube/Vector 类型转换与递推梯度原语


@jit
def _token_rows_tile(
    source, row, rows: Constexpr[int], width: Constexpr[int], column=0
):
    """构造完整行窗口，同时保留 packed token 偏移和物理 stride。"""
    row_end = min(row + rows, source.shape[-2])
    if const_expr(source.rank == 4):
        window = source[None, None, row:row_end, None]
    else:
        window = source[row:row_end, None]
    return tile_slice(window, (rows, width), (0, column))


@jit
def _tnd_chunk_index(
    token_start: dtypes.int64,
    sequence: dtypes.int64,
    chunk: dtypes.int64,
):
    """定位当前 TND 前向预留存储中的 chunk。"""
    return token_start // CHUNK_SIZE + sequence + chunk


@jit
def _full_token_tile(source, row, width: Constexpr[int]):
    """从任意 packed 序列起点构造完整的 64-token GM 窗口。"""
    row_end = min(row + CHUNK_SIZE, source.shape[-2])
    window = source[None, None, row:row_end, None]
    return tile_slice(window, (CHUNK_SIZE, width), (0, 0))


_RETAINED_UB_BYTES = ContextVar("gdng_retained_state_ub_bytes", default=0)
_COMPACT_SYNC = ContextVar("gdng_compact_sync", default=False)


class _RetainedUBScope:
    """记录 persistent 的跨阶段 UB 前缀和同步资源配置，退出时恢复。"""

    def __init__(self, size, compact_sync=False):
        self.size = size
        self.compact_sync = compact_sync

    def __enter__(self):
        self.token = _RETAINED_UB_BYTES.set(self.size)
        self.sync_token = _COMPACT_SYNC.set(self.compact_sync)
        return self

    def __exit__(self, *_):
        _COMPACT_SYNC.reset(self.sync_token)
        _RETAINED_UB_BYTES.reset(self.token)


def _state_cache_rewind(reset_sync_id: bool = True):
    onchip_rewind(reset_sync_id=reset_sync_id)
    size = _RETAINED_UB_BYTES.get()
    if size:
        # rewind 只重置分配游标。重新占住前缀，防止后续临时槽覆盖仍然存活的 dH。
        Buffer(MemLoc.UB, dtypes.uint8, make_layout((size,)), data_format="nd")


def _begin_cube_vector_handoff(flag_id: int, grid: bool = False):
    """发布已完成的 GM 写入，让 AIV 可以在等待前预取。

    调用方使用标志 0..3；三种交接方向分别使用 0..3、4..7、8..11，避免跨流水复用冲突。
    """
    cube_sync_all()
    vec_sync_all()
    vec_sync_block_arrive(PIPE.MTE3, flag_id, mode=2)
    cube_sync_block_wait(PIPE.S, flag_id, mode=2)
    if grid:
        cube_sync_block_arrive(PIPE.FIXPIPE, flag_id + 4, mode=0)
        cube_sync_block_wait(PIPE.S, flag_id + 4, mode=0)
    cube_sync_block_arrive(PIPE.MTE3, flag_id + 8, mode=2)


def _finish_cube_vector_handoff(flag_id: int, reset_sync_id: bool = False):
    vec_sync_block_wait(PIPE.S, flag_id + 8, mode=2)
    _state_cache_rewind(reset_sync_id=reset_sync_id)


def _sync_cube_vector_handoff(
    flag_id: int, grid: bool = False, reset_sync_id: bool = False
):
    _begin_cube_vector_handoff(flag_id, grid)
    _finish_cube_vector_handoff(flag_id, reset_sync_id=reset_sync_id)


@jit
def _load_zero_padded(destination, source):
    """先初始化完整 ND tile，再仅加载 GM 中有效的矩形区域。

    显式 VF 填零避免 NDDMA 对动态 padding 宽度的限制；填零、DMA 和消费必须使用同一 RingBuffer 槽位。
    """
    rows, columns = destination.shape
    row_stride = destination.physical_layout.stride[0]
    with vf(mode="simd"):
        for row in range(rows):
            for column in range(0, columns, LANES):
                mask, _ = update_mask(min(LANES, columns - column), elem_bits=32)
                zero = vdups(0.0, dtypes.float32, mask=mask)
                if const_expr(destination.dtype == dtypes.bfloat16):
                    low = vcast(zero, dtypes.bfloat16, mask=mask)
                    vstore_pack(
                        destination,
                        row * row_stride + column,
                        low,
                        mask,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                else:
                    vstore(destination, row * row_stride + column, zero, mask)
    if source.shape[0] > 0 and source.shape[1] > 0:
        mem_copy(
            destination[: source.shape[0], : source.shape[1]],
            source,
            options=copy_options(engine="nddma"),
        )


@jit
def _state_tile(state, index):
    """按实际 stride 访问 [B,H,Dv,Dk] 或 [B,H,C,Dv,Dk] 中的一个行块。"""
    # index 依次遍历行块、head、batch，最外层才是保存模式的 chunk。
    matrix = index // STATE_TILES
    head = matrix % state.shape[1]
    batch = matrix // state.shape[1]
    if const_expr(state.rank == 5):
        chunk = batch // state.shape[0]
        batch = batch % state.shape[0]
        selected = state[batch, head, chunk, None, None]
    else:
        selected = state[batch, head, None, None]
    view = from_tensor(
        selected,
        layout=make_layout(
            (VALUE_DIM, KEY_DIM), stride=(state.physical_layout.stride[-2], 1)
        ),
    )
    return tile_slice(view, (STATE_TILE_ROWS, KEY_DIM), (index % STATE_TILES, 0))


@jit
def _cast_state_to_fp32(destination, source):
    """各 AIV 分摊完整状态行块，将 BF16 状态转为 FP32。"""
    shape = (STATE_TILE_ROWS, KEY_DIM)
    narrow = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout(shape))
    wide = Buffer(MemLoc.UB, dtypes.float32, make_layout(shape))
    tiles = source.shape[0] * source.shape[1] * STATE_TILES
    if const_expr(source.rank == 5):
        tiles = tiles * source.shape[2]
    worker = get_block_idx() * 2 + get_subblock_id()
    for index in range(worker, tiles, get_block_num() * 2):
        mem_copy(narrow, _state_tile(source, index))
        with vf(mode="simd"):
            mask, _ = update_mask(D_HALF, elem_bits=32)
            for offset in range(0, STATE_TILE_ROWS * KEY_DIM, D_HALF):
                value = vload_unpack(narrow, offset, unpack_mode=UnpackMode.B16_TO_B32)
                vstore(wide, offset, vcast(value, dtypes.float32, mask=mask), mask)
            vmem_bar("vst_vld")
        mem_copy(_state_tile(destination, index), wide)
    vec_sync_all()
    onchip_rewind()


@jit
def _prepare_terminal_gradient(destination, source):
    """缺省 dht 显式写零，BF16 转 FP32，已提供的 FP32 由 Host 直接复用。"""
    if source.shape[0] == 0:
        zeros = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((STATE_TILE_ROWS, KEY_DIM))
        )
        with vf(mode="simd"):
            mask, _ = update_mask(D_HALF, elem_bits=32)
            zero = vdups(0.0, dtypes.float32, mask=mask)
            for offset in range(0, STATE_TILE_ROWS * KEY_DIM, D_HALF):
                vstore(zeros, offset, zero, mask)
        tiles = destination.shape[0] * destination.shape[1] * STATE_TILES
        worker = get_block_idx() * 2 + get_subblock_id()
        for index in range(worker, tiles, get_block_num() * 2):
            mem_copy(_state_tile(destination, index), zeros)
        vec_sync_all()
        onchip_rewind()
    else:
        if const_expr(source.dtype == dtypes.bfloat16):
            _cast_state_to_fp32(destination, source)


@jit
def _cast_scalar_gate_output(destination, source):
    """将 FP32 gate 梯度打包为 BF16，不修改调用方输入存储。

    分别展平头在前的输出，即使单个 head 的长度为奇数，也保证 chunk 边界按 BF16 字对齐。
    """
    batch_elements = 512
    elements = source.shape[0] * source.shape[1] * source.shape[2]
    source_flat = from_tensor(source, layout=make_layout((elements,), stride=(1,)))
    destination_flat = from_tensor(
        destination, layout=make_layout((elements,), stride=(1,))
    )
    storage = Buffer(
        MemLoc.UB, dtypes.uint8, make_layout((batch_elements * FP32_ELEMENT_BYTES,))
    )
    packed = from_tensor(
        storage, dtype=dtypes.float32, layout=make_layout((batch_elements,))
    )
    narrow = from_tensor(
        storage, dtype=dtypes.bfloat16, layout=make_layout((batch_elements,))
    )
    worker = get_block_idx() * get_subblock_dim() + get_subblock_id()
    step = get_block_num() * get_subblock_dim()
    for tile in range(worker, (elements + batch_elements - 1) // batch_elements, step):
        first = tile * batch_elements
        live = min(batch_elements, elements - first)
        mem_copy(packed[:live,], source_flat[first : first + live,])
        with vf(mode="simd"):
            for offset in range(0, batch_elements, D_HALF):
                mask, _ = update_mask(max(0, min(D_HALF, live - offset)), elem_bits=32)
                value = vcast(vload(packed, offset), dtypes.bfloat16, mask=mask)
                vstore_pack(narrow, offset, value, mask, pack_mode=PackMode.B32_TO_B16)
        mem_copy(
            destination_flat[first : first + live,],
            narrow[:live,],
        )
    vec_sync_all()
    _state_cache_rewind()


@jit
def _load_scalar_gate(
    destination,
    source,
    source_row,
    valid_rows,
    rows: Constexpr[int],
    width: Constexpr[int],
    broadcast: Constexpr[bool] = True,
):
    """先加载标量；按需倒序广播，避免覆盖尚未使用的数据。"""
    packed = from_tensor(destination, layout=make_layout((1, CHUNK_SIZE)))
    with vf(mode="simd"):
        if const_expr(source.dtype == dtypes.float32):
            mask, _ = update_mask(CHUNK_SIZE, elem_bits=32)
            vstore(packed, 0, vdups(0.0, dtypes.float32, mask=mask), mask)
        else:
            mask, _ = update_mask(CHUNK_SIZE, elem_bits=16)
            vstore(packed, 0, vdups(0.0, dtypes.bfloat16, mask=mask), mask)
    if valid_rows > 0:
        scalar_source = from_tensor(
            source,
            layout=make_layout(
                (source.shape[-2], 1), stride=(source.physical_layout.stride[-2], 1)
            ),
        )
        window = scalar_source[source_row : source_row + valid_rows, None]
        scalar_rows = tile_slice(window, (rows, 1), (0, 0))[:valid_rows, None]
        mem_copy(
            packed[None, :valid_rows],
            scalar_rows.permute((1, 0)),
            options=copy_options(engine="nddma"),
        )
    if const_expr(broadcast):
        with vf(mode="simd"):
            if const_expr(destination.dtype == dtypes.float32):
                mask, _ = update_mask(LANES, elem_bits=32)
            else:
                mask, _ = update_mask(LANES, elem_bits=16)
            for index in range(rows):
                row = rows - 1 - index
                value = vload_broadcast(packed, row)
                for offset in range_constexpr(0, width, LANES):
                    vstore(
                        destination,
                        row * destination.physical_layout.stride[0] + offset,
                        value,
                        mask,
                    )


@jit
def _load_gate_cache(
    destination,
    source,
    source_row,
    rows: Constexpr[int],
    width: Constexpr[int],
    column=0,
):
    """在 UB 广播 GM 中的标量缓存，本地暂存仍保留逐通道读取。"""
    if const_expr(source.shape[-1] == 1):
        valid_rows = max(0, min(rows, source.shape[-2] - source_row))
        _load_scalar_gate(destination, source, source_row, valid_rows, rows, width)
    else:
        mem_copy(destination, _token_rows_tile(source, source_row, rows, width, column))


@jit
def _store_scalar_gate(
    destination, source, destination_row, valid_rows, rows: Constexpr[int]
):
    """归约当前 AIV 的 64 个通道梯度，为每个 token 累加一个 FP32 标量。"""
    # 归约后这些 epilogue 行已无消费者，可向前打包回自身存储，写入位置始终早于未读源行。
    # 复用还可避免新增 VEC 逻辑 Buffer 编号。
    packed_layout = make_layout((rows, GATE_SCALAR_TRANSFER_WIDTH))
    packed = from_tensor(source, layout=packed_layout, physical_layout=packed_layout)
    with vf(mode="simd"):
        mask, _ = update_mask(D_HALF, elem_bits=32)
        for row in range(rows):
            value = vreduce_sum(
                vload(source, row * source.physical_layout.stride[0]), mask=mask
            )
            vstore_first(packed, row * GATE_SCALAR_TRANSFER_WIDTH, value)
    if valid_rows > 0:
        scalar_destination = from_tensor(
            destination,
            layout=make_layout(
                (destination.shape[-2], 1),
                stride=(destination.physical_layout.stride[-2], 1),
            ),
        )
        window = scalar_destination[
            destination_row : destination_row + valid_rows, None
        ]
        mem_copy(
            tile_slice(window, (rows, 1), (0, 0))[:valid_rows, None],
            tile_slice(packed, (rows, 1), (0, 0))[:valid_rows, None],
            options=copy_options(atomic_add=True),
        )


# L0 操作数和结果使用深度为一的暂存，顺序矩阵乘共享存储及 Buffer 编号，避免每个辅助函数独立占用。
_CUBE_SCRATCH_SCOPE = ContextVar("kdag_cube_scratch", default=None)
_STAGE_ONE_SCRATCH_SCOPE = ContextVar("kdag_stage_one_scratch", default=None)


class _SharedCubeScope:
    def __enter__(self):
        # QTerm 使用 FP32 Cube 操作数，进入分支前统一配置计算模式。
        set_fp32_mode()
        maximum = SUPPORTED_HEAD_DIM
        resources = {
            MemLoc.L0A: RingBuffer(
                MemLoc.L0A,
                dtypes.bfloat16,
                make_layout((maximum, maximum)),
                depth=1,
                data_format="nz",
                physical_layout=make_layout((maximum // 16, maximum // 16, 16, 16)),
            ).next_write(),
            MemLoc.L0B: RingBuffer(
                MemLoc.L0B,
                dtypes.bfloat16,
                make_layout((maximum, maximum)),
                depth=1,
                data_format="nz",
                physical_layout=make_layout((maximum // 16, maximum // 16, 16, 16)),
            ).next_write(),
            # 重算时 W 和 U 同时存活，通过独立列面板隔离 NZ 存储，短矩阵也保持不重叠。
            MemLoc.L0C: RingBuffer(
                MemLoc.L0C,
                dtypes.float32,
                make_layout((maximum, 2 * maximum)),
                depth=1,
                data_format="nz",
                physical_layout=make_layout((2 * maximum // 16, maximum // 16, 16, 16)),
            ).next_write(),
        }
        self.token = _CUBE_SCRATCH_SCOPE.set(resources)

    def __exit__(self, *_):
        _CUBE_SCRATCH_SCOPE.reset(self.token)


class _FixedScratchSlot:
    def __init__(self, tensor):
        self.tensor = tensor

    def next_write(self):
        return self.tensor

    def next_read(self):
        return self.tensor


class _StageOneScratchScope:
    """阶段 2 结束后，为完整块和尾块分配共享临时存储。"""

    def __init__(
        self,
        resident_dr=None,
        resident_dw=None,
        resident_dqg=None,
        compact_output=False,
        carry_dw=False,
        *,
        staged_saved=False,
    ):
        self.carry_dw = carry_dw
        self.compact_output = compact_output
        self.has_resident_gradients = resident_dqg is not None
        self.resident_dqg = resident_dqg
        self.resident_dr = resident_dr
        self.resident_dw = resident_dw
        half = CHUNK_SIZE // 2
        # staged saved 将 dAqk 直接写入已释放的 dR 槽，省下一块 FP32 暂存。
        self.fp32_rows = 15 + (2 if staged_saved else 3) * half
        self.fp32_rows += half if resident_dr is None else 0
        self.fp32_rows += half if resident_dw is None else 0

    def __enter__(self):
        half = CHUNK_SIZE // 2
        if self.has_resident_gradients:
            # rewind 后按原顺序重建 0/16/32 KiB 的槽位别名，防止阶段 1 覆盖仍在使用的梯度。
            self.resident_dqg, self.resident_dr, self.resident_dw = tuple(
                Buffer(MemLoc.UB, dtypes.float32, make_layout((half, KEY_DIM)))
                for _ in range(3)
            )
        # 无驻留梯度时，将原有大池拆为独立依赖资源；容量不变，避免无关平面互相等待。
        split_fp32 = (
            self.resident_dr is None
            and self.resident_dw is None
            and not self.has_resident_gradients
        )
        fp32_fields = (
            [
                ("fp32_rows", dtypes.float32, (15, SUPPORTED_HEAD_DIM)),
                ("fp32_main", dtypes.float32, (5 * half, SUPPORTED_HEAD_DIM)),
            ]
            if split_fp32
            else [("fp32", dtypes.float32, (self.fp32_rows, SUPPORTED_HEAD_DIM))]
        )
        if self.carry_dw:
            # 将 fp32_main 放在阶段 2 收尾使用的位置。首个平面留给 dW，避免再次通过 GM 交换。
            fp32_fields.reverse()
        fields = fp32_fields + [
            ("bf16", dtypes.bfloat16, (8 + 2 * half, SUPPORTED_HEAD_DIM)),
            ("terminal", dtypes.float32, (1, SUPPORTED_HEAD_DIM)),
            ("batch_scalar", dtypes.float32, (1, half)),
            ("scalars", dtypes.float32, (1, 5 * CHUNK_SIZE + 16 + 592)),
            ("low_scalars", dtypes.bfloat16, (1, CHUNK_SIZE)),
            (
                "value_gradient",
                dtypes.float32,
                (max(3 * half, 12 * CAUSAL_BATCH_ROWS), VALUE_DIM),
            ),
            (
                "value_output",
                dtypes.bfloat16,
                (CHUNK_SIZE if self.compact_output else 2 * CHUNK_SIZE, VALUE_DIM),
            ),
        ]
        pool = {"_split_fp32": split_fp32}
        for name, dtype, shape in fields:
            pool[(name, dtype, shape)] = RingBuffer(
                MemLoc.UB, dtype, make_layout(shape), depth=1
            ).next_write()
        self.token = _STAGE_ONE_SCRATCH_SCOPE.set(pool)
        return self

    def __exit__(self, *_):
        _STAGE_ONE_SCRATCH_SCOPE.reset(self.token)


def _stage_one_split_fp32():
    pool = _STAGE_ONE_SCRATCH_SCOPE.get()
    return pool is None or pool.get("_split_fp32", False)


def _stage_one_scratch(name, dtype, shape):
    """互斥的 chunk 分支复用形状匹配的阶段 1 存储。"""
    key = (name, dtype, tuple(shape))
    pool = _STAGE_ONE_SCRATCH_SCOPE.get()
    if pool is not None and key in pool:
        return pool[key]
    tensor = RingBuffer(MemLoc.UB, dtype, make_layout(shape), depth=1).next_write()
    if pool is not None:
        pool[key] = tensor
    return tensor


def _cube_scratch_view(mem_loc, dtype, layout, physical_layout, data_format, slot):
    resources = _CUBE_SCRATCH_SCOPE.get()
    if resources is None:
        return None
    maximum = SUPPORTED_HEAD_DIM
    shape = layout.shape
    _check.validate_cube_scratch(
        shape,
        dtype == (dtypes.float32 if mem_loc == MemLoc.L0C else dtypes.bfloat16),
        mem_loc == MemLoc.L0C,
        slot,
    )
    tensor = resources[mem_loc]
    if mem_loc == MemLoc.L0C:
        tensor = tile_slice(tensor, (maximum, maximum), (0, slot))
    return from_tensor(
        tensor,
        layout=layout,
        physical_layout=physical_layout
        or make_layout(((shape[1] + 15) // 16, (shape[0] + 15) // 16, 16, 16)),
        data_format=data_format or "nz",
    )


def _cube_buffer(
    mem_loc, dtype, layout, *, physical_layout=None, data_format=None, _slot=0
):
    tensor = _cube_scratch_view(
        mem_loc, dtype, layout, physical_layout, data_format, _slot
    )
    if tensor is not None:
        return tensor
    return Buffer(
        mem_loc, dtype, layout, physical_layout=physical_layout, data_format=data_format
    )


def _cube_ring(
    mem_loc, dtype, layout, *, depth, physical_layout=None, data_format=None, _slot=0
):
    tensor = _cube_scratch_view(
        mem_loc, dtype, layout, physical_layout, data_format, _slot
    )
    if tensor is not None:
        _check.validate_scratch_depth(depth)
        return _FixedScratchSlot(tensor)
    return RingBuffer(
        mem_loc,
        dtype,
        layout,
        depth=depth,
        physical_layout=physical_layout,
        data_format=data_format,
    )


class _MatrixSlotView:
    """在顺序复用的片上存储上构造紧凑矩阵视图。"""

    def __init__(self, storage, shape):
        self.storage = storage
        self.layout = make_layout(shape)
        self.physical_layout = make_layout(
            ((shape[1] + 15) // 16, (shape[0] + 15) // 16, 16, 16)
        )

    def _view(self, tensor):
        return from_tensor(
            tensor,
            layout=self.layout,
            physical_layout=self.physical_layout,
            data_format="nz",
        )

    def next_write(self):
        return self._view(self.storage.next_write())

    def next_read(self):
        return self._view(self.storage.next_read())


# 共享 chunk 准备与依赖梯度计算


@jit
def _gradient_slot(metadata, gm_sequence_lengths, task, chunk, staged: Constexpr[bool]):
    """选择 persistent 的每核槽位，或 staged 的独立全局任务/chunk 槽位。"""
    slot = get_block_idx()
    if const_expr(staged):
        flat_chunk_start = _metadata._task_info(metadata, gm_sequence_lengths, task)[6]
        slot = flat_chunk_start + task + chunk
    return slot


# 共享梯度初始化与 gate 梯度归约


@jit
def _gate_parameter_row(dA, head):
    # 宽度 16 时每个 AIV 独占一行，按固定顺序归约。宽度 8 保留原 ABI。
    if const_expr(dA.shape[1] == 2 * GATE_SCALAR_TRANSFER_WIDTH):
        heads = dA.shape[0] // (1 + 2 * get_block_num())
        return head + (1 + 2 * get_block_idx() + get_subblock_id()) * heads
    return head


@jit
def _reduce_deterministic_parameter_bins(
    bias_partials, alog_partials, bias_out, alog_out, writers
):
    # Visit AIV bins in a fixed order, independently of core completion order.
    with vf(mode="simd"):
        scalar, _ = update_mask(GATE_SCALAR_TRANSFER_WIDTH, elem_bits=32)
        bias_sum = vdups(0.0, dtypes.float32, mask=scalar)
        alog_sum = vdups(0.0, dtypes.float32, mask=scalar)
        for writer in range(writers):
            bias_sum = vadd(
                bias_sum,
                vload(bias_partials, writer * GATE_SCALAR_TRANSFER_WIDTH),
                mask=scalar,
            )
            alog_sum = vadd(
                alog_sum,
                vload(alog_partials, writer * GATE_SCALAR_TRANSFER_WIDTH),
                mask=scalar,
            )
        vstore(bias_out, 0, bias_sum, scalar)
        vstore(alog_out, 0, alog_sum, scalar)


@jit
def _store_gate_parameter(destination, source, head):
    width = destination.shape[1]
    mem_copy(
        tile_slice(destination, (1, 1), (head // width, head % width)),
        tile_slice(source, (1, 1), (0, 0)),
    )


@jit
def _finish_deterministic_gate_gradients(dA, dBias, fused_gate, has_bias):
    if const_expr(dA.shape[1] == 2 * GATE_SCALAR_TRANSFER_WIDTH):
        _sync_cube_vector_handoff(0, grid=True)
        _state_cache_rewind(reset_sync_id=True)
        if fused_gate:
            bias_out = Buffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, GATE_SCALAR_TRANSFER_WIDTH)),
            )
            bias_partials = Buffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((2 * MAX_AIC_CORES, GATE_SCALAR_TRANSFER_WIDTH)),
            )
            alog_out = Buffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, GATE_SCALAR_TRANSFER_WIDTH)),
            )
            alog_partials = Buffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((2 * MAX_AIC_CORES, GATE_SCALAR_TRANSFER_WIDTH)),
            )
            heads = dtypes.int64(dA.shape[0] // (1 + 2 * get_block_num()))
            writers = dtypes.int64(2 * get_block_num())
            first = 2 * get_block_idx() + get_subblock_id()
            for head in range(first, heads, 2 * get_block_num()):
                # writer仍按原顺序归约，使用一次NDDMA收集跨head的行，替代逐writer小DMA。
                alog_source = from_tensor(
                    dA,
                    offset=(heads + head) * dA.shape[1] * FP32_ELEMENT_BYTES,
                    layout=make_layout(
                        (writers, GATE_SCALAR_TRANSFER_WIDTH),
                        stride=(heads * dA.shape[1], 1),
                    ),
                )
                bias_source = from_tensor(
                    dBias,
                    offset=(heads + head) * dBias.shape[1] * FP32_ELEMENT_BYTES,
                    layout=make_layout(
                        (writers, GATE_SCALAR_TRANSFER_WIDTH),
                        stride=(heads * dBias.shape[1], 1),
                    ),
                )
                mem_copy(
                    alog_partials[:writers, None],
                    alog_source,
                    options=copy_options(engine="nddma"),
                )
                mem_copy(
                    bias_partials[:writers, None],
                    bias_source,
                    options=copy_options(engine="nddma"),
                )
                _reduce_deterministic_parameter_bins(
                    bias_partials, alog_partials, bias_out, alog_out, writers
                )
                # 累加行仍按 32 字节对齐。每个 head 只写回一个标量，避免对外返回跨行切片。
                _store_gate_parameter(dA, alog_out, head)
                if has_bias:
                    _store_gate_parameter(dBias, bias_out, head)


@jit
def _initialize_backward_gradients(dA, dBias, fused_gate: dtypes.int64, d_gate):
    # 仅清零本次调用新分配的输出/归约槽；展平后批量写回，避免按head和writer发送小DMA。
    batch_elements = 1024
    zeros = Buffer(MemLoc.UB, dtypes.float32, make_layout((batch_elements,)))
    with vf(mode="simd"):
        mask, _ = update_mask(D_HALF, elem_bits=32)
        zero = vdups(0.0, dtypes.float32, mask=mask)
        for offset in range(0, batch_elements, D_HALF):
            vstore(zeros, offset, zero, mask)
    first = get_block_idx() * get_subblock_dim() + get_subblock_id()
    step = get_block_num() * get_subblock_dim()
    elements = d_gate.shape[0] * d_gate.shape[1] * d_gate.shape[2]
    flat = from_tensor(d_gate, layout=make_layout((elements,), stride=(1,)))
    for tile in range(first, (elements + batch_elements - 1) // batch_elements, step):
        start = tile * batch_elements
        live = min(batch_elements, elements - start)
        mem_copy(flat[start : start + live,], zeros[:live,])
    if fused_gate:
        for destination in (dA, dBias):
            elements = destination.shape[0] * destination.shape[1]
            flat = from_tensor(
                destination, layout=make_layout((elements,), stride=(1,))
            )
            for tile in range(
                first, (elements + batch_elements - 1) // batch_elements, step
            ):
                start = tile * batch_elements
                live = min(batch_elements, elements - start)
                mem_copy(flat[start : start + live,], zeros[:live,])
    _sync_cube_vector_handoff(0, grid=True)


def _persistent_args(staged, *args):
    """只有 persistent 模板需要任务归属调度表。"""
    return () if staged else args


def _recompute_implementation(staged=False):
    return _recompute.recompute_staged_tracks if staged else _recompute.recompute_tracks


@jit
def _recompute_tracks(
    q,
    k,
    v,
    g,
    beta,
    inverse,
    states,
    a_log,
    bias,
    metadata,
    sequence_lengths,
    w,
    u,
    v_new,
    gamma,
    aqk,
    scale: dtypes.float32,
    initial_state,
    padded: dtypes.int64,
    fused_gate: dtypes.int64,
    has_bias: dtypes.int64,
    softplus: dtypes.int64,
    bound: dtypes.float32,
    has_initial_state: dtypes.int64,
    gm_owner_schedule,
    staged: Constexpr[bool] = False,
):
    _recompute_implementation(staged)(
        q,
        k,
        v,
        g,
        beta,
        inverse,
        states,
        a_log,
        bias,
        metadata,
        sequence_lengths,
        w,
        u,
        v_new,
        gamma,
        aqk,
        scale,
        initial_state,
        padded,
        fused_gate,
        has_bias,
        softplus,
        bound,
        has_initial_state,
        *_persistent_args(staged, gm_owner_schedule),
    )


def _stage_two_aqk_view(matrix):
    # dAqk 只绑定一次。Stage 1 按四维矩阵读取，Stage 2 按连续行写入。
    rows = matrix.shape[0] * CHUNK_SIZE
    return from_tensor(matrix, layout=make_layout((rows, CHUNK_SIZE)))


def _scratch_plane(group, index):
    # DSL 的整数索引保留长度为 1 的轴，显式还原模板使用的行向量或矩阵。
    plane = group[index, None] if group.rank == 2 else group[index, None, None]
    return from_tensor(plane, layout=make_layout(group.shape[1:]))


# 每个分组只跨一次原生参数边界。按块推导容量，实际内存仍按整片连续排列。
# 保存模式下，两个 AIV 可按 token 行处理一对 V head，或直接完成唯一 V head 的归一化。
ROW_PAIR = 1
ROW_SINGLE = 2
# 每核 dH 的 7 份 BF16 快照复用 masked 中闲置的 5 个 FP32 面板和 2 个 BF16 状态。
# dR 复用原状态梯度区，最多容纳 8 份 BF16 快照。两者取较小容量。
PERSISTENT_WINDOW = 7
_LOCAL_WIDTH = 3 * SUPPORTED_HEAD_DIM + CHUNK_SIZE
# BF16 容器按 2 字节计宽度，FP32 占两列。状态的行数为 token 行数的两倍。
_MASK_WIDTH = CHUNK_SIZE + (4 + 5 * 2 + 2 * 2) * SUPPORTED_HEAD_DIM
# Stage 1 的 BF16 逆矩阵和 8 个向量，FP32 向量、标量、两个矩阵及尾梯度。
# GQA 梯度单独分配以保留缓存粒度。beta 梯度单独绑定以保持原始精度。
_SAVED_WIDTH = (
    CHUNK_SIZE
    + 8 * SUPPORTED_HEAD_DIM
    + 2
    * (8 * SUPPORTED_HEAD_DIM + 3 + 2 * CHUNK_SIZE + SUPPORTED_HEAD_DIM // CHUNK_SIZE)
)


def _local_gradient_views(storage):
    slots = storage.shape[0]
    rows = slots * CHUNK_SIZE
    vector = make_layout((1, 1, rows, SUPPORTED_HEAD_DIM))
    span = rows * SUPPORTED_HEAD_DIM * FP32_ELEMENT_BYTES
    return (
        from_tensor(storage, layout=vector),
        from_tensor(storage, layout=vector, offset=span),
        from_tensor(storage, layout=vector, offset=span * 2),
        from_tensor(
            storage,
            layout=make_layout((slots, 1, CHUNK_SIZE, CHUNK_SIZE)),
            offset=span * 3,
        ),
    )


def _persistent_window_views(state_gradients, masked, cores):
    """dR、dH 仅在保存模式下复用空闲面板，前缀保留给尾块补齐。"""
    slots = cores * PERSISTENT_WINDOW
    history_offset = masked.shape[0] * (CHUNK_SIZE + 4 * VALUE_DIM) * BF16_ELEMENT_BYTES
    return (
        from_tensor(
            state_gradients,
            dtypes.bfloat16,
            make_layout((1, 1, slots * CHUNK_SIZE, VALUE_DIM)),
        ),
        from_tensor(
            masked,
            dtypes.bfloat16,
            make_layout((slots * VALUE_DIM, KEY_DIM)),
            offset=history_offset,
        ),
    )


def _masked_scratch_views(storage):
    rows = storage.shape[0]
    after_aqk = rows * CHUNK_SIZE * BF16_ELEMENT_BYTES
    after_bf16 = after_aqk + 4 * rows * SUPPORTED_HEAD_DIM * BF16_ELEMENT_BYTES
    after_fp32 = after_bf16 + 5 * rows * SUPPORTED_HEAD_DIM * FP32_ELEMENT_BYTES
    return _stage_two_views(
        from_tensor(storage, layout=make_layout((rows, CHUNK_SIZE))),
        from_tensor(
            storage, layout=make_layout((4, rows, SUPPORTED_HEAD_DIM)), offset=after_aqk
        ),
        from_tensor(
            storage,
            dtypes.float32,
            make_layout((5, rows, SUPPORTED_HEAD_DIM)),
            offset=after_bf16,
        ),
        from_tensor(
            storage,
            layout=make_layout(
                (2, rows * (SUPPORTED_HEAD_DIM // CHUNK_SIZE), SUPPORTED_HEAD_DIM)
            ),
            offset=after_fp32,
        ),
    )


def _saved_scratch_views(storage, group_gradients, d_beta):
    chunks = storage.shape[0]
    rows = chunks * CHUNK_SIZE
    vectors = make_layout((8, rows, SUPPORTED_HEAD_DIM))
    after_inverse = rows * CHUNK_SIZE * BF16_ELEMENT_BYTES
    after_bf16 = after_inverse + 8 * rows * SUPPORTED_HEAD_DIM * BF16_ELEMENT_BYTES
    after_fp32 = after_bf16 + 8 * rows * SUPPORTED_HEAD_DIM * FP32_ELEMENT_BYTES
    after_matrices = after_fp32 + 2 * rows * CHUNK_SIZE * FP32_ELEMENT_BYTES
    after_gate = after_matrices + chunks * SUPPORTED_HEAD_DIM * FP32_ELEMENT_BYTES
    return _stage_one_views(
        from_tensor(storage, layout=make_layout((rows, CHUNK_SIZE))),
        from_tensor(storage, layout=vectors, offset=after_inverse),
        from_tensor(storage, dtypes.float32, vectors, offset=after_bf16),
        from_tensor(storage, dtypes.float32, make_layout((3, rows)), offset=after_gate),
        from_tensor(
            storage,
            dtypes.float32,
            make_layout((2, rows, CHUNK_SIZE)),
            offset=after_fp32,
        ),
        from_tensor(
            storage,
            dtypes.float32,
            make_layout((chunks, SUPPORTED_HEAD_DIM)),
            offset=after_matrices,
        ),
        group_gradients,
        d_beta,
    )


def _stage_two_views(masked_aqk, masked_bf16, masked_fp32, state_bf16):
    """编译时展开分组暂存，各切片与模板参数一一对应。"""
    return (
        masked_aqk,  # masked_aqk
        _scratch_plane(masked_bf16, 0),  # masked_key
        _scratch_plane(masked_bf16, 1),  # masked_v_new
        _scratch_plane(masked_bf16, 2),  # masked_output_gradient
        _scratch_plane(masked_fp32, 0),  # d_v_new_output
        _scratch_plane(masked_fp32, 1),  # d_kg_scratch
        _scratch_plane(masked_fp32, 2),  # d_v_new_scratch
        _scratch_plane(masked_bf16, 3),  # d_v_new_low
        _scratch_plane(masked_fp32, 3),  # d_qg_scratch
        _scratch_plane(masked_fp32, 4),  # d_w_scratch
        _scratch_plane(state_bf16, 0),  # state_high
        _scratch_plane(state_bf16, 1),  # saved_state_high
    )


def _stage_one_views(
    inverse,
    rows_bf16,
    rows_fp32,
    scalars,
    matrices,
    d_gate_last,
    group_gradients,
    d_beta,
):
    """编译时展开分组暂存，各切片与模板参数一一对应。"""
    return (
        inverse,  # inverse
        _scratch_plane(rows_bf16, 0),  # values
        _scratch_plane(rows_bf16, 1),  # keys
        _scratch_plane(rows_fp32, 0),  # gamma
        _scratch_plane(scalars, 0),  # beta
        _scratch_plane(rows_bf16, 2),  # d_v_new_low
        _scratch_plane(rows_bf16, 3),  # d_w_low
        _scratch_plane(rows_bf16, 4),  # weighted_v
        _scratch_plane(rows_bf16, 5),  # weighted_k
        _scratch_plane(rows_fp32, 1),  # d_beta_v
        _scratch_plane(rows_fp32, 2),  # d_beta_k
        _scratch_plane(scalars, 1),  # d_beta_wy
        _scratch_plane(matrices, 0),  # d_lower_unmasked
        _scratch_plane(rows_fp32, 3),  # d_qg
        _scratch_plane(rows_fp32, 4),  # d_kg
        d_gate_last,  # d_gate_last
        _scratch_plane(group_gradients, 0),  # d_query_base
        _scratch_plane(group_gradients, 1),  # d_key_base
        _scratch_plane(rows_fp32, 5),  # d_gate_base
        _scratch_plane(rows_bf16, 6),  # query
        _scratch_plane(matrices, 1),  # d_Aqk
        _scratch_plane(rows_fp32, 6),  # d_beta_matrix
        _scratch_plane(group_gradients, 2),  # d_query_pair
        _scratch_plane(group_gradients, 3),  # d_key_pair
        _scratch_plane(rows_fp32, 7),  # d_gate_pair
        _scratch_plane(scalars, 2),  # d_beta_pair
        _scratch_plane(rows_bf16, 7),  # d_value
        d_beta,  # d_beta
    )


_AUTO_METADATA_DISPATCH = 2


def _backward_template(staged, *, saved=False):
    """编译跟踪时按 constexpr 策略选择反向实现。"""
    if staged or saved:
        return _staged.run_chunked_flash_gdn_grad
    return _persistent.run_persistent_flash_gdn_grad


# Host 参数准备、kernel 下发与公开 API


@dataclass
class _WorkspaceEntry:
    device: object
    tensors: dict = field(default_factory=dict)
    cached_bytes: int = 0
    bindings: object = None


class _WorkspaceLease:
    def __init__(self, pool, entry, capturing=False, stream=None):
        self.stream = stream
        self.completion = None
        self.pool, self.entry = pool, entry
        self.capturing = capturing
        self.position = 0

    def empty(self, shape, dtype, plane_bytes=None):
        if self.capturing:
            return torch.empty(tuple(shape), dtype=dtype, device=self.entry.device)
        shape = tuple(shape)
        key = (self.position, shape, dtype)
        self.position += 1
        tensor = self.entry.tensors.get(key)
        if tensor is None:
            tensor = torch.empty(shape, dtype=dtype, device=self.entry.device)
            size = tensor.numel() * tensor.element_size()
            # 合并暂存按最大的逻辑切片判断准入，整个池的字节上限保持不变。
            if plane_bytes is None:
                plane_bytes = size // shape[0] if len(shape) == 3 else size
            if plane_bytes > self.pool.item_limit:
                return tensor
            occupied = sum(
                entry.cached_bytes
                for entry in self.pool.entries.values()
                if entry.device == self.entry.device
            )
            if occupied + size <= self.pool.byte_limit:
                self.entry.tensors[key] = tensor
                self.entry.cached_bytes += size
        # 暂存与其他实参在启动前统一登记消费流，避免重复登记。
        return tensor


class WorkspacePool:
    """按设备管理的小型暂存池，按流隔离并限制持有量。

    锁覆盖准备和启动过程，防止完成事件记录前被其他 Host 线程复用。
    各调用流独占暂存，独立流不会因其他计算调用而等待。
    """

    def __init__(self, byte_limit=32 * 1024 * 1024, item_limit=1024 * 1024, limit=2):
        self.entries = OrderedDict()
        self.lock = threading.RLock()
        self.byte_limit, self.item_limit, self.limit = byte_limit, item_limit, limit
        self.pending_events = {}

    @contextmanager
    def acquire(self, ref, key, stream=None):
        if _metadata.is_graph_capturing(ref.device):
            # 图拥有自己的地址，不能从 Eager 缓存借用暂存或记录普通完成事件。
            yield _WorkspaceLease(self, _WorkspaceEntry(ref.device), capturing=True)
            return
        with _metadata.device_guard(ref.device), self.lock:
            if stream is None:
                stream = torch.npu.current_stream(torch.npu.current_device())
            stream_key = (ref.device, int(stream.npu_stream))
            key = (*stream_key, *key)
            entry = self.entries.get(key)
            if entry is None:
                # 被淘汰张量已记录消费流；Host 引用释放后，分配器仍需等流上的使用结束才能回收存储。
                matching = [
                    k for k, value in self.entries.items() if value.device == ref.device
                ]
                if len(matching) >= self.limit:
                    del self.entries[matching[0]]
                entry = _WorkspaceEntry(ref.device)
                self.entries[key] = entry
            self.entries.move_to_end(key)
            # 暂存按设备和流隔离，同一流按提交顺序复用，无需插入等待自身的事件。
            lease = _WorkspaceLease(self, entry, stream=stream)
            try:
                yield lease
                # 程序和暂存使用同一条流。最后一次提交后的完成事件可以同时保护两者。
                finished = lease.completion
                if finished is None:
                    finished = torch.npu.Event()
                    finished.record(stream)
                # 每条流最晚的事件覆盖此前提交（包括已淘汰的暂存），换流时清理旧记录。
                if stream_key not in self.pending_events:
                    self.pending_events = {
                        key: event
                        for key, event in self.pending_events.items()
                        if not event.query()
                    }
                self.pending_events[stream_key] = finished
            except BaseException:
                # 启动失败后，在复用或释放存储前，先等待可能已提交的裸指针任务结束。
                stream.synchronize()
                self.entries.pop(key, None)
                raise

    def clear(self):
        with self.lock:
            # 被淘汰条目的代码也可能仍在执行，清理时必须一并等待。
            for (device, _), event in self.pending_events.items():
                with torch.npu.device(device):
                    event.synchronize()
            self.pending_events.clear()
            self.entries.clear()


def _device_block_num(ref: Optional[torch.Tensor] = None, stream=None) -> int:
    """读取当前设备的 Cube 核数，并限制全网格屏障可参与的核数。"""
    if ref is not None and ref.device.type not in {"npu", "privateuseone"}:
        return MAX_AIC_CORES
    npu = getattr(torch, "npu", None)
    if npu is None:
        return MAX_AIC_CORES
    device_index = ref.device.index if ref is not None else None
    if device_index is None:
        try:
            device_index = npu.current_device()
        except RuntimeError:
            return MAX_AIC_CORES
    if stream is None:
        stream = npu.current_stream(device_index)
    platform_info = get_platform_info(stream=stream)
    try:
        cube_core_num = int(platform_info.cube_core_num)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(f"NPU {device_index} has no valid cube_core_num") from exc
    if cube_core_num <= 0:
        raise RuntimeError(f"NPU {device_index} reports cube_core_num={cube_core_num}")
    return min(cube_core_num, MAX_ACTIVE_AIC_CORES)


# 状态梯度逆序扫描与输出梯度


@dataclass(frozen=True)
class StageTwoResult:
    d_v_new: torch.Tensor
    dh0: torch.Tensor


@dataclass(frozen=True)
class _BackwardCaches:
    """两个阶段共用的设备视图。保存模式复用前向缓存，重算模式提供写入目标。"""

    Aqk: torch.Tensor
    chunk_states: torch.Tensor
    w: torch.Tensor
    v_new: torch.Tensor
    g_cumsum: torch.Tensor
    initial_state_source: Optional[torch.Tensor] = None
    initial_state_target: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class _BackwardViews:
    """传给 kernel 的 token 张量均为 [B,H,S,D]，TND 用 B=1、S=T。"""

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    g: torch.Tensor
    activated_beta: torch.Tensor
    do: torch.Tensor
    Akk: torch.Tensor
    q_rstd: torch.Tensor
    k_rstd: torch.Tensor
    dt_bias: Optional[torch.Tensor]
    dht: torch.Tensor
    dht_source: torch.Tensor
    caches: _BackwardCaches


def _prepare_stage_two(
    views: _BackwardViews,
    metadata: torch.Tensor,
    core_num: int,
    *,
    _workspace=None,
    _needs_masked_chunks: bool = True,
    _staged=False,
    _recompute: bool = False,
    _layout: str = "TND",
):
    """按调度策略分配状态梯度和暂存，直接使用已准备的输入视图。"""
    batch, heads = views.dht.shape[:2]
    device = views.q.device
    caches = views.caches

    if _staged == _AUTO_METADATA_DISPATCH:
        length = views.v.shape[2]
        chunks = (length + CHUNK_SIZE - 1) // CHUNK_SIZE
        max_chunks = chunks + batch if _layout == "TND" else batch * chunks
        gradient_slots = max((max_chunks + batch) * heads, PERSISTENT_WINDOW * core_num)
    else:
        # staged 通过 GM 在任务间传递各 chunk 结果；每个任务额外保留一槽，避免空序列及 TASK_FLAT_CHUNK_START+task 地址冲突。
        gradient_slots = _metadata.backward_gradient_slots(
            metadata, heads, core_num, bool(_staged)
        )

    def scratch(shape, dtype, plane_bytes=None):
        if _workspace is not None:
            return _workspace.empty(shape, dtype, plane_bytes)
        return torch.empty(shape, dtype=dtype, device=device)

    use_bf16_snapshots = bool(_staged)
    gradient_shape = (1, 1, gradient_slots * CHUNK_SIZE, SUPPORTED_HEAD_DIM)
    # staged 保存与重算及设备侧自动路由均按 BF16 写入和读取 dR，直接按快照的实际精度分配。
    d_v_new = scratch(
        gradient_shape, torch.bfloat16 if use_bf16_snapshots else torch.float32
    )
    # dQG、dKG、dW 和 dAqk 在同核同一 chunk 内消费，按核复用。
    local_gradients = scratch(
        (core_num, CHUNK_SIZE * _LOCAL_WIDTH),
        torch.float32,
        None
        if use_bf16_snapshots
        else core_num * CHUNK_SIZE * SUPPORTED_HEAD_DIM * FP32_ELEMENT_BYTES,
    )
    d_gate_last = scratch((1, 1, gradient_slots, SUPPORTED_HEAD_DIM), torch.float32)
    dh0 = torch.empty(
        (batch, heads, SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
        dtype=torch.float32,
        device=device,
    )

    # Staged consumes QTerm inline and publishes only BF16 dH.
    masked_cores = core_num if _needs_masked_chunks or use_bf16_snapshots else 0
    state_slots = gradient_slots if use_bf16_snapshots else 2 * masked_cores
    state_gradients = torch.empty_strided(
        (state_slots * SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
        (SUPPORTED_HEAD_DIM, 1),
        dtype=torch.bfloat16 if use_bf16_snapshots else torch.float32,
        device=device,
    )

    # 相同尺寸和精度的暂存共用一个分配，每片独占存储。
    masked_rows = masked_cores * CHUNK_SIZE
    masked = scratch(
        (masked_rows, _MASK_WIDTH),
        torch.bfloat16,
        masked_rows * SUPPORTED_HEAD_DIM * FP32_ELEMENT_BYTES,
    )

    arguments = (
        caches.Aqk,
        caches.w,
        caches.v_new,
        caches.g_cumsum,
        caches.chunk_states,
        views.do,
        views.dht,
        metadata,
        d_v_new,
        local_gradients,
        d_gate_last,
        dh0,
        state_gradients,
        masked,
    )
    result = StageTwoResult(d_v_new, dh0)
    return result, arguments


# 完整 NPU 反向流程编排


@kernel(
    profile=cannbotdsl.ProfileSpec(
        name="DSL_flash_gdn_grad",
        op_type="FlashGDNGrad",
        inputs=(
            "stage_two_gm_Aqk",
            "stage_two_gm_chunk_states",
            "stage_two_gm_output_gradient",
            "stage_two_gm_final_state_gradient",
            "stage_two_gm_task_metadata",
            "stage_one_gm_effective_query",
            "stage_one_gm_effective_key",
            "stage_one_gm_value",
        ),
        outputs=(
            "stage_one_gm_public_d_query",
            "stage_one_gm_public_d_key",
            "stage_one_gm_public_d_value",
            "stage_two_gm_dh0",
            "stage_one_gm_gate_output",
            "stage_one_gm_public_d_beta",
            "stage_one_gm_public_dA",
            "stage_one_gm_public_dBias",
        ),
    )
)
class flash_gdn_grad_kernel:
    def __call__(
        self,
        stage_two_gm_Aqk,
        stage_two_gm_w,
        stage_two_gm_v_new,
        stage_two_gm_g_cumsum,
        stage_two_gm_chunk_states,
        stage_two_gm_output_gradient,
        stage_two_gm_final_state_gradient,
        stage_two_gm_task_metadata,
        stage_two_gm_d_v_new,
        stage_two_gm_local_gradients,
        stage_two_gm_d_gate_last,
        stage_two_gm_dh0,
        stage_two_gm_state_gradients,
        stage_two_gm_masked,
        stage_one_gm_effective_query,
        stage_one_gm_effective_key,
        stage_one_gm_value,
        stage_one_gm_activated_beta,
        stage_one_gm_Akk,
        stage_one_gm_public_d_value,
        stage_one_gm_public_d_beta,
        stage_one_gm_raw_gate,
        stage_one_gm_A_log,
        stage_one_gm_dt_bias,
        stage_one_gm_q_rstd,
        stage_one_gm_k_rstd,
        stage_one_gm_public_d_query,
        stage_one_gm_public_d_key,
        stage_one_gm_public_d_gate,
        stage_one_gm_public_dA,
        stage_one_gm_public_dBias,
        stage_one_gm_saved_scratch,
        stage_one_gm_group_gradients,
        stage_one_gm_d_beta,
        gm_owner_schedule,
        stage_two_gm_sequence_lengths,
        stage_one_gm_gate_output,
        dht_source,
        stage_one_fused_beta: dtypes.int64,
        stage_one_heads_per_key_head: dtypes.int64,
        stage_one_fused_gate: dtypes.int64,
        stage_one_has_bias: dtypes.int64,
        stage_one_use_l2norm: dtypes.int64,
        stage_one_softplus: dtypes.int64,
        padded_layout: dtypes.int64,
        use_full_chunks: Constexpr[bool],
        needs_masked_chunks: Constexpr[bool],
        staged: Constexpr[int],
        cube_causal: Constexpr[bool],
        stage_two_scale: dtypes.float32,
        stage_one_scale: dtypes.float32,
        stage_one_inverse_factor: dtypes.float32,
        stage_one_lower_bound: dtypes.float32,
    ):
        stage_two_gm_d_qg, stage_two_gm_d_kg, stage_two_gm_d_w, stage_two_gm_d_Aqk = (
            _local_gradient_views(stage_two_gm_local_gradients)
        )
        _prepare_terminal_gradient(stage_two_gm_final_state_gradient, dht_source)
        # 发布各核完成的输入适配结果，反向读取前先完成 Cube/Vector 与全核交接。
        _sync_cube_vector_handoff(3, grid=True, reset_sync_id=True)
        with _SharedCubeScope():
            if const_expr(staged == _AUTO_METADATA_DISPATCH):
                persistent = (
                    stage_two_gm_task_metadata[_metadata.HEADER_PERSIST_BALANCED] != 0
                )
                if persistent:
                    _staged.run_chunked_flash_gdn_grad(
                        stage_two_gm_Aqk,
                        stage_two_gm_w,
                        stage_two_gm_v_new,
                        stage_two_gm_g_cumsum,
                        stage_two_gm_chunk_states,
                        stage_two_gm_output_gradient,
                        stage_two_gm_final_state_gradient,
                        stage_two_gm_task_metadata,
                        stage_two_gm_sequence_lengths,
                        stage_two_gm_d_v_new,
                        _stage_two_aqk_view(stage_two_gm_d_Aqk),
                        stage_two_gm_d_qg,
                        stage_two_gm_d_kg,
                        stage_two_gm_d_w,
                        stage_two_gm_d_gate_last,
                        stage_two_gm_dh0,
                        stage_two_gm_state_gradients,
                        *_masked_scratch_views(stage_two_gm_masked),
                        stage_one_gm_effective_query,
                        stage_one_gm_effective_key,
                        stage_one_gm_value,
                        stage_one_gm_activated_beta,
                        stage_one_gm_Akk,
                        stage_two_gm_g_cumsum,
                        stage_two_gm_d_v_new,
                        stage_two_gm_d_w,
                        stage_two_gm_d_qg,
                        stage_two_gm_d_kg,
                        stage_two_gm_d_Aqk,
                        stage_two_gm_d_gate_last,
                        stage_two_gm_task_metadata,
                        stage_one_gm_public_d_value,
                        stage_one_gm_public_d_beta,
                        stage_one_gm_raw_gate,
                        stage_one_gm_A_log,
                        stage_one_gm_dt_bias,
                        stage_one_gm_q_rstd,
                        stage_one_gm_k_rstd,
                        stage_one_gm_public_d_query,
                        stage_one_gm_public_d_key,
                        stage_one_gm_public_d_gate,
                        stage_one_gm_public_dA,
                        stage_one_gm_public_dBias,
                        *_saved_scratch_views(
                            stage_one_gm_saved_scratch,
                            stage_one_gm_group_gradients,
                            stage_one_gm_d_beta,
                        ),
                        stage_one_fused_beta,
                        stage_one_heads_per_key_head,
                        stage_one_fused_gate,
                        stage_one_has_bias,
                        stage_one_use_l2norm,
                        stage_one_softplus,
                        padded_layout,
                        stage_two_scale,
                        stage_one_scale,
                        stage_one_inverse_factor,
                        stage_one_lower_bound,
                        False,
                        gm_owner_schedule,
                    )
                else:
                    onchip_rewind(reset_sync_id=True)
                    _staged.run_chunked_flash_gdn_grad(
                        stage_two_gm_Aqk,
                        stage_two_gm_w,
                        stage_two_gm_v_new,
                        stage_two_gm_g_cumsum,
                        stage_two_gm_chunk_states,
                        stage_two_gm_output_gradient,
                        stage_two_gm_final_state_gradient,
                        stage_two_gm_task_metadata,
                        stage_two_gm_sequence_lengths,
                        stage_two_gm_d_v_new,
                        _stage_two_aqk_view(stage_two_gm_d_Aqk),
                        stage_two_gm_d_qg,
                        stage_two_gm_d_kg,
                        stage_two_gm_d_w,
                        stage_two_gm_d_gate_last,
                        stage_two_gm_dh0,
                        stage_two_gm_state_gradients,
                        *_masked_scratch_views(stage_two_gm_masked),
                        stage_one_gm_effective_query,
                        stage_one_gm_effective_key,
                        stage_one_gm_value,
                        stage_one_gm_activated_beta,
                        stage_one_gm_Akk,
                        stage_two_gm_g_cumsum,
                        stage_two_gm_d_v_new,
                        stage_two_gm_d_w,
                        stage_two_gm_d_qg,
                        stage_two_gm_d_kg,
                        stage_two_gm_d_Aqk,
                        stage_two_gm_d_gate_last,
                        stage_two_gm_task_metadata,
                        stage_one_gm_public_d_value,
                        stage_one_gm_public_d_beta,
                        stage_one_gm_raw_gate,
                        stage_one_gm_A_log,
                        stage_one_gm_dt_bias,
                        stage_one_gm_q_rstd,
                        stage_one_gm_k_rstd,
                        stage_one_gm_public_d_query,
                        stage_one_gm_public_d_key,
                        stage_one_gm_public_d_gate,
                        stage_one_gm_public_dA,
                        stage_one_gm_public_dBias,
                        *_saved_scratch_views(
                            stage_one_gm_saved_scratch,
                            stage_one_gm_group_gradients,
                            stage_one_gm_d_beta,
                        ),
                        stage_one_fused_beta,
                        stage_one_heads_per_key_head,
                        stage_one_fused_gate,
                        stage_one_has_bias,
                        stage_one_use_l2norm,
                        stage_one_softplus,
                        padded_layout,
                        stage_two_scale,
                        stage_one_scale,
                        stage_one_inverse_factor,
                        stage_one_lower_bound,
                        False,
                    )
            else:
                if const_expr(not staged):
                    # 窗口内快照使用 BF16，跨窗口 dH 递推保持 FP32。
                    stage_two_gm_d_v_new, stage_two_gm_state_gradients = (
                        _persistent_window_views(
                            stage_two_gm_state_gradients,
                            stage_two_gm_masked,
                            stage_two_gm_local_gradients.shape[0],
                        )
                    )
                _backward_template(bool(staged), saved=True)(
                    stage_two_gm_Aqk,
                    stage_two_gm_w,
                    stage_two_gm_v_new,
                    stage_two_gm_g_cumsum,
                    stage_two_gm_chunk_states,
                    stage_two_gm_output_gradient,
                    stage_two_gm_final_state_gradient,
                    stage_two_gm_task_metadata,
                    stage_two_gm_sequence_lengths,
                    stage_two_gm_d_v_new,
                    _stage_two_aqk_view(stage_two_gm_d_Aqk),
                    stage_two_gm_d_qg,
                    stage_two_gm_d_kg,
                    stage_two_gm_d_w,
                    stage_two_gm_d_gate_last,
                    stage_two_gm_dh0,
                    stage_two_gm_state_gradients,
                    *_masked_scratch_views(stage_two_gm_masked),
                    stage_one_gm_effective_query,
                    stage_one_gm_effective_key,
                    stage_one_gm_value,
                    stage_one_gm_activated_beta,
                    stage_one_gm_Akk,
                    stage_two_gm_g_cumsum,
                    stage_two_gm_d_v_new,
                    stage_two_gm_d_w,
                    stage_two_gm_d_qg,
                    stage_two_gm_d_kg,
                    stage_two_gm_d_Aqk,
                    stage_two_gm_d_gate_last,
                    stage_two_gm_task_metadata,
                    stage_one_gm_public_d_value,
                    stage_one_gm_public_d_beta,
                    stage_one_gm_raw_gate,
                    stage_one_gm_A_log,
                    stage_one_gm_dt_bias,
                    stage_one_gm_q_rstd,
                    stage_one_gm_k_rstd,
                    stage_one_gm_public_d_query,
                    stage_one_gm_public_d_key,
                    stage_one_gm_public_d_gate,
                    stage_one_gm_public_dA,
                    stage_one_gm_public_dBias,
                    *_saved_scratch_views(
                        stage_one_gm_saved_scratch,
                        stage_one_gm_group_gradients,
                        stage_one_gm_d_beta,
                    ),
                    stage_one_fused_beta,
                    stage_one_heads_per_key_head,
                    stage_one_fused_gate,
                    stage_one_has_bias,
                    stage_one_use_l2norm,
                    stage_one_softplus,
                    padded_layout,
                    stage_two_scale,
                    stage_one_scale,
                    stage_one_inverse_factor,
                    stage_one_lower_bound,
                    False,
                    *_persistent_args(bool(staged), gm_owner_schedule),
                )
        _finish_deterministic_gate_gradients(
            stage_one_gm_public_dA,
            stage_one_gm_public_dBias,
            stage_one_fused_gate,
            stage_one_has_bias,
        )
        if const_expr(stage_one_gm_gate_output.dtype == dtypes.bfloat16):
            # 读取标量梯度做输出转换前，两个 AIV 及所有 chunk 归属核必须完成 FP32 累加。
            _sync_cube_vector_handoff(3, grid=True, reset_sync_id=True)
            _cast_scalar_gate_output(
                stage_one_gm_gate_output, stage_one_gm_public_d_gate
            )


class FlashGDNGrad:
    @host
    def run(
        self,
        stage_two_gm_Aqk,
        stage_two_gm_w,
        stage_two_gm_v_new,
        stage_two_gm_g_cumsum,
        stage_two_gm_chunk_states,
        stage_two_gm_output_gradient,
        stage_two_gm_final_state_gradient,
        stage_two_gm_task_metadata,
        stage_two_gm_d_v_new,
        stage_two_gm_local_gradients,
        stage_two_gm_d_gate_last,
        stage_two_gm_dh0,
        stage_two_gm_state_gradients,
        stage_two_gm_masked,
        stage_one_gm_effective_query,
        stage_one_gm_effective_key,
        stage_one_gm_value,
        stage_one_gm_activated_beta,
        stage_one_gm_Akk,
        stage_one_gm_public_d_value,
        stage_one_gm_public_d_beta,
        stage_one_gm_raw_gate,
        stage_one_gm_A_log,
        stage_one_gm_dt_bias,
        stage_one_gm_q_rstd,
        stage_one_gm_k_rstd,
        stage_one_gm_public_d_query,
        stage_one_gm_public_d_key,
        stage_one_gm_public_d_gate,
        stage_one_gm_public_dA,
        stage_one_gm_public_dBias,
        stage_one_gm_saved_scratch,
        stage_one_gm_group_gradients,
        stage_one_gm_d_beta,
        gm_owner_schedule,
        stage_two_gm_sequence_lengths,
        stage_one_gm_gate_output,
        dht_source,
        stage_two_scale: dtypes.float32,
        stage_one_scale: dtypes.float32,
        stage_one_fused_beta: dtypes.int64,
        stage_one_inverse_factor: dtypes.float32,
        stage_one_heads_per_key_head: dtypes.int64,
        stage_one_fused_gate: dtypes.int64,
        stage_one_has_bias: dtypes.int64,
        stage_one_use_l2norm: dtypes.int64,
        stage_one_softplus: dtypes.int64,
        stage_one_lower_bound: dtypes.float32,
        padded_layout: dtypes.int64,
        use_full_chunks: Constexpr[bool],
        needs_masked_chunks: Constexpr[bool],
        staged: Constexpr[int],
        cube_causal: Constexpr[bool],
        core_num: int,
    ):
        flash_gdn_grad_kernel()[core_num](
            stage_two_gm_Aqk,
            stage_two_gm_w,
            stage_two_gm_v_new,
            stage_two_gm_g_cumsum,
            stage_two_gm_chunk_states,
            stage_two_gm_output_gradient,
            stage_two_gm_final_state_gradient,
            stage_two_gm_task_metadata,
            stage_two_gm_d_v_new,
            stage_two_gm_local_gradients,
            stage_two_gm_d_gate_last,
            stage_two_gm_dh0,
            stage_two_gm_state_gradients,
            stage_two_gm_masked,
            stage_one_gm_effective_query,
            stage_one_gm_effective_key,
            stage_one_gm_value,
            stage_one_gm_activated_beta,
            stage_one_gm_Akk,
            stage_one_gm_public_d_value,
            stage_one_gm_public_d_beta,
            stage_one_gm_raw_gate,
            stage_one_gm_A_log,
            stage_one_gm_dt_bias,
            stage_one_gm_q_rstd,
            stage_one_gm_k_rstd,
            stage_one_gm_public_d_query,
            stage_one_gm_public_d_key,
            stage_one_gm_public_d_gate,
            stage_one_gm_public_dA,
            stage_one_gm_public_dBias,
            stage_one_gm_saved_scratch,
            stage_one_gm_group_gradients,
            stage_one_gm_d_beta,
            gm_owner_schedule,
            stage_two_gm_sequence_lengths,
            stage_one_gm_gate_output,
            dht_source,
            stage_one_fused_beta,
            stage_one_heads_per_key_head,
            stage_one_fused_gate,
            stage_one_has_bias,
            stage_one_use_l2norm,
            stage_one_softplus,
            padded_layout,
            use_full_chunks,
            needs_masked_chunks,
            staged,
            cube_causal,
            stage_two_scale,
            stage_one_scale,
            stage_one_inverse_factor,
            stage_one_lower_bound,
        )


def _empty_output_like(tensor):
    # 稠密连续输入直接分配 ND 输出，非连续输入保留 empty_like 的布局语义。
    if tensor.is_contiguous():
        return torch.empty(tensor.shape, device=tensor.device, dtype=tensor.dtype)
    return torch.empty_like(tensor)


def _prepare_stage_one(
    inputs: _check.BackwardInputs,
    views: _BackwardViews,
    scale: float,
    core_num: int,
    *,
    _workspace=None,
    _reuse_tracks=False,
):
    """按原输入布局分配返回梯度，两个阶段共用相同的缓存视图。"""
    query, key, values = inputs.q, inputs.k, inputs.v
    layout = inputs.layout
    device = values.device
    beta_dtype = inputs.beta.dtype
    value_heads = views.v.shape[1]
    heads_per_key_head = value_heads // views.q.shape[1]
    # 每核串行处理组内各 head，仅四份待归约的 Q/K 梯度需要保留到组末。
    scratch_chunks = core_num if views.caches.w.numel() else 0
    rows = scratch_chunks * CHUNK_SIZE
    group_rows = rows * heads_per_key_head
    # 单个 V 头按四份梯度的总大小判断缓存准入，限制常驻池占用。
    group_bytes = (
        4 * group_rows * SUPPORTED_HEAD_DIM * FP32_ELEMENT_BYTES
        if heads_per_key_head == 1
        else None
    )

    # Staged recompute finishes reading W and Aqk at the scan's grid barrier.
    # Their storage is private; never reuse the caller's saved forward tensors.
    arena = None
    if _reuse_tracks:
        w = views.caches.w
        if layout == "TND":
            d_value = w[0].transpose(0, 1)
        elif layout == "BSND":
            d_value = w.transpose(1, 2)
        else:
            d_value = w
        if views.caches.Aqk.is_contiguous():
            arena = views.caches.Aqk.view(torch.uint8).view(-1)
    else:
        d_value = _empty_output_like(values)
    beta_rows = views.v.shape[2]
    beta_aligned_rows = beta_rows + beta_rows % 2
    # 直接建立 kernel 所需的四维连续存储，保留奇数行尾部对齐。
    d_beta_storage = torch.empty(
        (views.v.shape[0], value_heads, beta_aligned_rows, 1),
        dtype=beta_dtype,
        device=device,
    )
    beta_head_major = (
        d_beta_storage
        if beta_rows == beta_aligned_rows
        else d_beta_storage.narrow(2, 0, beta_rows)
    )
    if layout == "TND":
        d_beta = beta_head_major.as_strided(
            (beta_rows, value_heads), (1, beta_head_major.stride(1))
        )
    elif layout == "BSND":
        d_beta = beta_head_major.squeeze(-1).transpose(1, 2)
    else:
        d_beta = beta_head_major.squeeze(-1)
    d_query = _empty_output_like(query)
    d_key = _empty_output_like(key)
    # 梯度存储独立于输入 gate 的 stride，保持既有头在前的输出与 Meta 约定，也覆盖空 token 轴。
    gate_shape = (*values.shape[:-1], 1)
    if layout == "TND":
        gate_strides = (1, gate_shape[0], 1)
    elif layout == "BSND":
        gate_strides = (gate_shape[1] * gate_shape[2], 1, gate_shape[1], 1)
    else:
        gate_strides = (gate_shape[1] * gate_shape[2], gate_shape[2], 1, 1)
    d_gate = torch.empty_strided(
        gate_shape, gate_strides, dtype=torch.float32, device=device
    )
    public_d_gate = d_gate
    if inputs.g.dtype != torch.float32:
        public_d_gate = torch.empty_strided(
            gate_shape, gate_strides, dtype=inputs.g.dtype, device=device
        )
    # 前 Hv 行预留给结果，归约时紧密写入前 Hv 个元素。各 AIV 的独立累加行仍按原宽度对齐。
    parameter_rows = value_heads * (1 + 2 * core_num)
    alog_width = 2 * GATE_SCALAR_TRANSFER_WIDTH
    dA_padded = torch.empty_strided(
        (parameter_rows, alog_width),
        (alog_width, 1),
        dtype=torch.float32,
        device=device,
    )
    dBias = torch.empty_strided(
        (parameter_rows, GATE_SCALAR_TRANSFER_WIDTH),
        (GATE_SCALAR_TRANSFER_WIDTH, 1),
        dtype=torch.float32,
        device=device,
    )
    A_log, dt_bias = inputs.A_log, views.dt_bias
    has_bias = dt_bias is not None
    if A_log is None:
        A_log = torch.empty((value_heads,), dtype=torch.float32, device=device)
    if dt_bias is None:
        dt_bias = torch.empty((value_heads, 1), dtype=torch.float32, device=device)

    offset = 0

    def tensor(shape, dtype, plane_bytes=None):
        nonlocal offset
        if 0 in shape:
            # 空序列时 PyTorch 对形如 (4, 0, 128) 会跳过 0 轴给出 stride[0]=128，
            # 显式按行主序构造 stride=(0, 128, 1) 以匹配 DSL 动态规格守卫。
            step, strides = 1, []
            for extent in reversed(shape):
                strides.append(step)
                step *= extent
            return torch.empty_strided(
                shape, tuple(reversed(strides)), dtype=dtype, device=device
            )
        if arena is not None:
            size = math.prod(shape) * dtype.itemsize
            if size and offset + size <= arena.numel():
                view = arena.narrow(0, offset, size).view(dtype).view(shape)
                offset += (size + 511) // 512 * 512
                return view
        if _workspace is not None:
            return _workspace.empty(shape, dtype, plane_bytes)
        return torch.empty(shape, dtype=dtype, device=device)

    if inputs.disable_recompute:
        # GQA 收拢为每核一份后按整块判断缓存准入；单 head 保留按片复用的快速路径。
        plane_bytes = (
            rows * SUPPORTED_HEAD_DIM * FP32_ELEMENT_BYTES
            if heads_per_key_head == 1
            else None
        )
        stage_one_scratch = (
            tensor(
                (scratch_chunks, CHUNK_SIZE * _SAVED_WIDTH), torch.bfloat16, plane_bytes
            ),
            tensor((4, group_rows, SUPPORTED_HEAD_DIM), torch.float32, group_bytes),
            tensor((rows,), beta_dtype),
        )
    else:
        # 重算可能把各片放入 Aqk 的不同剩余区间，保留原有分配顺序和粒度。
        stage_one_scratch = (
            tensor((rows, CHUNK_SIZE), torch.bfloat16),
            tensor((8, rows, SUPPORTED_HEAD_DIM), torch.bfloat16),
            tensor((8, rows, SUPPORTED_HEAD_DIM), torch.float32),
            tensor((3, rows), torch.float32),
            tensor((2, rows, CHUNK_SIZE), torch.float32),
            tensor((scratch_chunks, SUPPORTED_HEAD_DIM), torch.float32),
            tensor((4, group_rows, SUPPORTED_HEAD_DIM), torch.float32, group_bytes),
            tensor((rows,), beta_dtype),
        )
    source_arguments = (
        views.q,
        views.k,
        views.v,
        views.activated_beta,
        views.Akk,
        _as_bnsd_view(d_value, layout),
        beta_head_major,
        views.g,
        A_log,
        dt_bias,
        views.q_rstd,
        views.k_rstd,
        _as_bnsd_view(d_query, layout),
        _as_bnsd_view(d_key, layout),
        _as_bnsd_view(d_gate, layout),
        dA_padded,
        dBias,
    )
    tensor_arguments = source_arguments + stage_one_scratch
    config = (
        scale,
        inputs.use_beta_sigmoid_in_kernel,
        0.5 if inputs.allow_neg_eigval else 1.0,
        heads_per_key_head,
        inputs.use_gate_in_kernel,
        has_bias,
        inputs.use_qk_l2norm_in_kernel,
        True,  # GDN gate 使用 softplus，保留原生 DSL ABI。
        0.0,
        views.activated_beta.dtype == torch.float32,
        layout != "TND",
    )
    result = (
        d_query,
        d_key,
        d_value,
        public_d_gate,
        d_beta,
        dA_padded.as_strided((value_heads,), (1,))
        if inputs.use_gate_in_kernel
        else None,
        dBias.as_strided((value_heads,), (1,))
        if inputs.use_gate_in_kernel and has_bias
        else None,
    )
    return result, tensor_arguments, config


@dataclass
class _BackwardProgramEntry:
    launcher: object
    program: object
    pending_events: list
    graph_owners: object = field(default_factory=weakref.WeakSet)
    retired: bool = False


class _GraphResources:
    """图独占张量与 Native 程序；普通完成事件不能代表后续 replay 已结束。"""

    def __init__(self):
        self.calls = []
        self.streams = {}

    def synchronize(self):
        for device in {device for device, _ in self.streams.values()}:
            with torch.npu.device(device):
                torch.npu.synchronize()

    def clear(self):
        with _BACKWARD_PROGRAM_LOCK:
            entries = {id(entry): entry for entry, _ in self.calls}
            for entry in entries.values():
                entry.graph_owners.discard(self)
                if entry.retired and not entry.graph_owners:
                    entry.program.close()
            self.calls.clear()
            self.streams.clear()

    def release(self):
        self.synchronize()
        self.clear()


def _graph_resources():
    graph_type = getattr(torch.npu, "NPUGraph", None)
    query = getattr(graph_type, "get_currently_capturing_graph", None)
    graph = None if query is None else query()
    if graph is None:
        raise RuntimeError(
            "GDNG NPU Graph requires current graph ownership support in torch_npu"
        )
    resources = getattr(graph, "_gdn_backward_resources", None)
    if resources is not None:
        return resources
    resources = _GraphResources()
    graph._gdn_backward_resources = resources
    # 图重新捕获前先 reset 旧图，在捕获外释放资源；reset/销毁时等待所有重放流。
    # 只包装实际使用 GDNG 的图对象，不修改 torch_npu 的全局 Graph 类。
    reference = weakref.ref(graph)
    reset = type(graph).reset
    begin = type(graph).capture_begin

    def reset_with_resources(*args, **kwargs):
        owner = reference()
        resources.synchronize()
        result = reset(owner, *args, **kwargs)
        resources.clear()
        return result

    def begin_with_resources(*args, **kwargs):
        owner = reference()
        resources.synchronize()
        if resources.calls:
            reset(owner)
        resources.clear()
        return begin(owner, *args, **kwargs)

    graph.reset = reset_with_resources
    graph.capture_begin = begin_with_resources
    weakref.finalize(graph, resources.release)
    return resources


def _launch_captured_program(entry, arguments, scalars, device):
    resources = _graph_resources()
    stream = torch.npu.current_stream(device)
    resources.streams[(str(device), int(stream.npu_stream))] = (device, stream)
    resources.calls.append((entry, tuple(arguments)))
    entry.graph_owners.add(resources)
    # 即使捕获失败，也先由图保有资源，直到 reset/销毁；捕获内不能同步流来清理。
    entry.program(*arguments, *scalars)


@dataclass(eq=False)
class _BackwardWorkspaceLease:
    event: object
    device: object
    arguments: Optional[tuple]
    stream: object = None
    event_recorded: bool = True
    error: Optional[Exception] = None


_BACKWARD_PROGRAMS = OrderedDict()
_BACKWARD_SCRATCH = WorkspacePool()
_BACKWARD_PROGRAM_LOCK = threading.RLock()
_BACKWARD_PROGRAM_LIMIT = 16
_BACKWARD_WORKSPACE_LEASES = OrderedDict()
_BACKWARD_RETIREMENT_QUEUE = None
_BACKWARD_RETIREMENT_THREAD = None


def _release_backward_workspace_lease(lease):
    # 锁内解除关联，锁外在所属设备上析构张量，避免持锁调用分配器或误用设备 0。
    with _metadata.device_guard(lease.device):
        with _BACKWARD_PROGRAM_LOCK:
            arguments = lease.arguments
            lease.arguments = None
            lease.error = None
            _BACKWARD_WORKSPACE_LEASES.pop(id(lease), None)
        del arguments


def _synchronize_backward_workspace_lease(lease):
    with _metadata.device_guard(lease.device):
        if lease.event_recorded:
            lease.event.synchronize()
        else:
            # 启动或事件记录失败后无法信任完成标记，显式清理需重新等待原始流边界。
            lease.stream.synchronize()


def _retire_backward_workspace_lease(lease):
    try:
        _synchronize_backward_workspace_lease(lease)
    except Exception as error:
        # 等待失败不表示资源空闲；必须保留全部所有者，直到显式清理成功同步该调用。
        with _BACKWARD_PROGRAM_LOCK:
            if lease.arguments is not None:
                lease.error = error
    else:
        _release_backward_workspace_lease(lease)


def _backward_workspace_retirement_worker(retirement_queue):
    bound_device = None
    no_request = object()
    lease = retirement_queue.get()
    while True:
        following = no_request
        try:
            if lease is None:
                return
            # 设备和流是线程局部状态，临时事件上下文退出后也要保持清理线程绑定，直到资源和事件析构结束。
            # 当前 rank 的设备不一定是逻辑设备 0。
            if bound_device != lease.device:
                torch.npu.set_device(lease.device)
                torch.npu.current_stream(lease.device)
                bound_device = lease.device
            # 仅在队列空闲且只持有原始输入时让出 CPU。下一笔提交或超时都会唤醒，
            # 完成事件仍是释放资源的唯一依据。积压、异常与程序清理不额外等待。
            if (
                lease.event_recorded
                and isinstance(lease.arguments, _check.BackwardInputs)
                and not lease.event.query()
            ):
                try:
                    following = retirement_queue.get(timeout=0.001)
                except Empty:
                    pass
            _retire_backward_workspace_lease(lease)
        except Exception as error:
            # 初始化失败时保留所有者并向调用方报告，不能让清理线程静默退出。
            with _BACKWARD_PROGRAM_LOCK:
                if lease.arguments is not None:
                    lease.error = error
        finally:
            del lease
        lease = retirement_queue.get() if following is no_request else following


def _queue_backward_workspace_retirement(lease):
    global _BACKWARD_RETIREMENT_QUEUE, _BACKWARD_RETIREMENT_THREAD
    # 记录完成事件后在缓存锁内调用；导入模块或编译代码不会创建线程或队列。
    if _BACKWARD_RETIREMENT_QUEUE is None:
        _BACKWARD_RETIREMENT_QUEUE = SimpleQueue()
    if (
        _BACKWARD_RETIREMENT_THREAD is None
        or not _BACKWARD_RETIREMENT_THREAD.is_alive()
    ):
        _BACKWARD_RETIREMENT_THREAD = threading.Thread(
            target=_backward_workspace_retirement_worker,
            args=(_BACKWARD_RETIREMENT_QUEUE,),
            name="flash_gdn_grad_workspace_retire",
            daemon=True,
        )
        _BACKWARD_RETIREMENT_THREAD.start()
    _BACKWARD_RETIREMENT_QUEUE.put(lease)


def _stop_backward_workspace_retirement():
    global _BACKWARD_RETIREMENT_QUEUE, _BACKWARD_RETIREMENT_THREAD
    with _BACKWARD_PROGRAM_LOCK:
        worker = _BACKWARD_RETIREMENT_THREAD
        retirement_queue = _BACKWARD_RETIREMENT_QUEUE
        _BACKWARD_RETIREMENT_THREAD = None
        _BACKWARD_RETIREMENT_QUEUE = None
        if worker is not None:
            retirement_queue.put(None)
    # 清理线程也需要同一把锁，禁止持锁等待其退出。
    if worker is not None and worker is not threading.current_thread():
        worker.join()


def _limit_pending_recomputes(device, stream):
    """重算同时保留两轮流水空间。仅积压时，分配下一轮前等待较早的完成事件。"""
    if (
        len(_BACKWARD_WORKSPACE_LEASES) < 2
        or stream is None
        or _metadata.is_graph_capturing(device)
    ):
        return
    # 只统计本设备、本流上缩短了租约的重算，避免连续提交时分配器为在途缓存持续扩容。
    events = []
    with _BACKWARD_PROGRAM_LOCK:
        for lease in reversed(_BACKWARD_WORKSPACE_LEASES.values()):
            inputs = lease.arguments
            if (
                isinstance(inputs, _check.BackwardInputs)
                and not inputs.disable_recompute
                and lease.device == device
                and lease.error is None
                and lease.stream.npu_stream == stream.npu_stream
            ):
                events.append(lease.event)
                if len(events) == 2:
                    break
    if len(events) < 2:
        return
    # 先解锁，再检查倒数第二笔提交。最后一笔仍可与下一轮 Host 准备并行。
    with _metadata.device_guard(device):
        if not events[1].query():
            events[1].synchronize()


def _reap_backward_workspaces():
    """分配新的反向 workspace 前，先释放已完成调用持有的资源。"""
    if not _BACKWARD_WORKSPACE_LEASES:
        return
    with _BACKWARD_PROGRAM_LOCK:
        leases = tuple(_BACKWARD_WORKSPACE_LEASES.values())
    # 仅有上一笔输入引用时，由已唤醒的后台线程负责回收。积压、异常与完整租约仍走前台检查。
    if (
        len(leases) == 1
        and leases[0].error is None
        and isinstance(leases[0].arguments, _check.BackwardInputs)
    ):
        return
    if _metadata.is_graph_capturing(f"npu:{torch.npu.current_device()}"):
        return
    for lease in leases:
        if lease.arguments is None:
            continue
        if lease.error is not None:
            raise RuntimeError(
                "GDN backward workspace retirement failed; "
                "clear the backward program cache after resolving the NPU error"
            ) from lease.error
        if lease.event_recorded:
            with _metadata.device_guard(lease.device):
                completed = lease.event.query()
            if completed:
                _release_backward_workspace_lease(lease)


# 保存与重算两种 ABI 在同一张量位置传递原始 gate。
_BACKWARD_STAGE_ONE_INDEX = 14
_BACKWARD_RAW_GATE_INDEX = _BACKWARD_STAGE_ONE_INDEX + 7
_BACKWARD_BETA_GRAD_INDEX = _BACKWARD_STAGE_ONE_INDEX + 6


def _backward_runtime_config(config):
    # 与动态编译请求的标量顺序一致。beta 类型和模板开关仅参与编译。
    return (
        float(config[0]),
        int(config[1]),
        float(config[2]),
        int(config[3]),
        int(config[4]),
        int(config[5]),
        int(config[6]),
        int(config[7]),
        float(config[8]),
        int(config[10]),
    )


def backward_dynamic_compile_request(
    beta_fp32=True,
    use_full_chunks=False,
    needs_masked_chunks=True,
    gate_fp32=False,
    staged=False,
    beta_grad_fp32=False,
    cube_causal=False,
    state_bf16=False,
    *,
    recompute=False,
):
    """AOT 与运行时共享的 ABI，不绑定具体 shape 或 gate 设置。

    Host 将公开布局转换为头在前的视图；输入、token、矩阵和状态缓存的容量必须独立描述。
    逆范数与其他 token 缓存均使用头在前的视图。公开输入及缓存使用实际 stride，内部暂存连续存储。
    """
    dim = cannbotdsl.Dim
    fake = cannbotdsl.TensorSpec
    p, length = dim("P"), dim("L", min=0)
    batch, nq, nv = dim("B"), dim("NQK"), dim("NV")
    cache_p, cache_l = dim("CACHE_P"), dim("CACHE_L", min=0)
    beta_p, beta_l = dim("BETA_P"), dim("BETA_L", min=0)
    matrix_p, matrix_l = dim("MATRIX_P", min=0), dim("MATRIX_L", min=0)
    inverse_p, inverse_l = dim("INVERSE_P", min=0), dim("INVERSE_L", min=0)
    state_p, state_c = dim("STATE_P"), dim("STATE_C", min=0)
    output_p, output_l = dim("DO_P"), dim("DO_L", min=0)
    cores = dim("CORES", min=1, max=MAX_AIC_CORES)
    gradient_slots = dim("STAGED_SLOTS", min=1) if staged else cores
    core_rows = gradient_slots * CHUNK_SIZE
    masked_rows = dim(
        "MASKED_CORE_ROWS",
        min=0,
        max=MAX_AIC_CORES * CHUNK_SIZE,
        multiple_of=CHUNK_SIZE,
    )
    state_gradient_rows = (
        gradient_slots * SUPPORTED_HEAD_DIM
        if staged
        else masked_rows * (2 * SUPPORTED_HEAD_DIM // CHUNK_SIZE)
    )
    scratch_chunks = dim("STAGE_ONE_SCRATCH_CHUNKS", min=0)
    rows = scratch_chunks * CHUNK_SIZE
    bf16, fp32 = dtypes.bfloat16, dtypes.float32

    def sequence(
        dtype, heads=nv, physical=cache_p, size=cache_l, width=SUPPORTED_HEAD_DIM
    ):
        return fake((physical, heads, size, width), dtype)

    cache = sequence(bf16)
    cache_f32 = sequence(fp32, width=1)
    snapshot_dtype = bf16 if staged else fp32
    dr_snapshot = sequence(snapshot_dtype, heads=1, physical=1, size=core_rows)
    gate_last = sequence(fp32, heads=1, physical=1, size=gradient_slots)
    raw_value = sequence(bf16, physical=p, size=length)
    qk = sequence(bf16, heads=nq, physical=p, size=length)
    rstd = sequence(fp32, heads=nq, physical=p, size=length, width=1)
    state = fake((batch, nv, SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM), fp32)
    metadata = fake((METADATA_WORDS,), dtypes.int32)
    group_rows = dim("GQA_GRAD_ROWS", min=0)
    specs = [
        sequence(bf16, physical=matrix_p, size=matrix_l, width=CHUNK_SIZE),
        cache,
        cache,
        cache_f32,
        fake(
            (state_p, nv, state_c, SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
            fp32 if recompute and not staged else bf16,
        ),
        sequence(bf16, physical=output_p, size=output_l),
        state,
        metadata,
        dr_snapshot,
        fake((cores, CHUNK_SIZE * _LOCAL_WIDTH), fp32),
        gate_last,
        state,
        fake((state_gradient_rows, SUPPORTED_HEAD_DIM), snapshot_dtype),
        fake((masked_rows, _MASK_WIDTH), bf16),
        qk,
        qk,
        raw_value,
        sequence(fp32 if beta_fp32 else bf16, physical=beta_p, size=beta_l, width=1),
        sequence(bf16, physical=inverse_p, size=inverse_l, width=CHUNK_SIZE),
        raw_value,
        sequence(fp32 if beta_grad_fp32 else bf16, physical=p, size=length, width=1),
        sequence(fp32 if gate_fp32 else bf16, physical=p, size=length, width=1),
        fake((nv,), fp32),
        fake((nv, 1), fp32),
        rstd,
        rstd,
        qk,
        qk,
        sequence(fp32, physical=p, size=length, width=1),
        fake((dim("PARAMETER_ROWS"), 2 * GATE_SCALAR_TRANSFER_WIDTH), fp32),
        fake((dim("PARAMETER_ROWS"), GATE_SCALAR_TRANSFER_WIDTH), fp32),
    ]
    if recompute:
        specs.extend(
            (
                fake((rows, CHUNK_SIZE), bf16),
                fake((8, rows, SUPPORTED_HEAD_DIM), bf16),
                fake((8, rows, SUPPORTED_HEAD_DIM), fp32),
                fake((3, rows), fp32),
                fake((2, rows, CHUNK_SIZE), fp32),
                fake((scratch_chunks, SUPPORTED_HEAD_DIM), fp32),
                fake((4, group_rows, SUPPORTED_HEAD_DIM), fp32),
                fake((rows,), fp32 if beta_grad_fp32 else bf16),
            )
        )
    else:
        specs.extend(
            (
                fake((scratch_chunks, CHUNK_SIZE * _SAVED_WIDTH), bf16),
                fake((4, group_rows, SUPPORTED_HEAD_DIM), fp32),
                fake((rows,), fp32 if beta_grad_fp32 else bf16),
            )
        )
    specs.append(fake((METADATA_WORDS,), dtypes.int32))
    specs.append(fake((dim("SEQUENCE_LENGTHS", min=1),), dtypes.int32))
    gate_output = sequence(
        fp32 if gate_fp32 else bf16, physical=p, size=length, width=1
    )
    specs.append(
        fake(
            gate_output.shape,
            gate_output.dtype,
            stride=tuple(dim(f"GATE_OUTPUT_S{axis}", min=0) for axis in range(3))
            + (1,),
        )
    )
    # 逐参数 stride 支持 BNSD/BSND/TND 和独立 stride 的前向缓存，包括带 padding 的 beta 梯度分配。
    for index, spec in enumerate(specs):
        if (
            index < 8
            or _BACKWARD_STAGE_ONE_INDEX <= index < _BACKWARD_STAGE_ONE_INDEX + 17
        ):
            if len(spec.shape) > 2:
                stride = tuple(
                    dim(f"ARG{index}_S{axis}", min=0)
                    for axis in range(len(spec.shape) - 1)
                ) + (1,)
                specs[index] = fake(spec.shape, spec.dtype, stride=stride)

    # 两条路径都传 dht，重算另传初态。保存的 chunk_states 已在第 5 个参数中。
    def state_spec(name, prefix, dtype):
        shape = (*prefix, VALUE_DIM, KEY_DIM)
        stride = tuple(dim(f"{name}_S{axis}", min=0) for axis in range(len(shape) - 1))
        return fake(shape, dtype, stride=(*stride, 1))

    state_dtype = bf16 if state_bf16 else fp32
    specs.append(state_spec("DHT", (dim("DHT_BATCH", min=0), nv), state_dtype))
    if recompute:
        specs.append(state_spec("H0", (dim("H0_BATCH", min=0), nv), state_dtype))
        # 复用调用方的 FP32 初态时，它和 dht 可以有不同的 stride。
        specs.append(state_spec("H0_FP32", (batch, nv), fp32))
        specs.append(specs[1])  # 重算 U 的布局与 W 相同。
    _check.validate_backward_variant(
        cube_causal, use_full_chunks, staged, needs_masked_chunks
    )
    # 顺序与两个 Host 启动器一致。beta 的类型已由 TensorSpec 指定。
    i64 = dtypes.int64
    scalars = (
        fp32,
        fp32,  # stage_two_scale, stage_one_scale
        i64,
        fp32,  # fused_beta, inverse_factor
        i64,
        i64,
        i64,
        i64,
        i64,  # heads_per_key_head, fused_gate, has_bias, use_l2norm, softplus
        fp32,
        i64,  # lower_bound, padded_layout
        bool(use_full_chunks),
        bool(needs_masked_chunks),
        int(staged),
        bool(cube_causal),
        i64,  # core_num
    )
    return tuple(specs), scalars


def _cache_backward_scalars(program, plan):
    """仅复用已通过 SDK 校验的同类型、同值标量。张量和地址仍由原生绑定逐次检查。"""
    fields = tuple(getattr(ParameterLoweringPlan, "__slots__", ()))
    if fields != (
        "contract",
        "validation",
        "layout",
        "_host_ctypes",
        "_runtime_parameters",
        "_abi_arguments",
        "_value_checks",
        "_provider_entries",
        "_flat_provider_contracts",
    ):
        return program
    start = len(plan.layout.provider_slot_indices)
    if (
        not plan.layout.positional_identity
        or plan.layout.provider_slot_indices != tuple(range(start))
        or tuple(item[0] for item in plan._value_checks)
        != tuple(range(start, plan.slot_count))
    ):
        return program

    class _ScalarPlan(ParameterLoweringPlan):
        __slots__ = ("_validated",)

        def _validate_values(self, values):
            tail = values[start:]
            types = tuple(map(type, tail))
            if any(t is not int and t is not float for t in types):
                return super()._validate_values(values)
            key = types, tail
            if key != self._validated:
                super()._validate_values(values)
                object.__setattr__(self, "_validated", key)

    cached = _ScalarPlan(plan.contract)
    object.__setattr__(cached, "_validated", None)
    program._parameter_lowering = cached
    return program


def _cache_backward_program_abi(program):
    """按 SDK 版本复用当前反向程序的标量校验或 ABI 描述。"""
    if ProviderCallable is None:
        return program
    # 此适配仅针对已核对的 SDK plan 布局；其他 provider、收集替身及不同布局保持原行为。
    if type(program) is not ProviderCallable or program.closed or program._noop:
        return program
    plan = program._parameter_lowering
    if type(plan) is not ParameterLoweringPlan:
        return program
    if hasattr(plan, "_value_checks"):
        return _cache_backward_scalars(program, plan)
    fields = ("contract", "validation", "layout", "_host_ctypes")
    if tuple(getattr(ParameterLoweringPlan, "__slots__", ())) != fields:
        return program

    class _BackwardCachedLowering(ParameterLoweringPlan):
        __slots__ = ("_cached_abi_arguments",)

        def __init__(self, original):
            for name in fields:
                object.__setattr__(self, name, getattr(original, name))
            object.__setattr__(self, "_cached_abi_arguments", original.abi_arguments)

        @property
        def abi_arguments(self):
            return self._cached_abi_arguments

    program._parameter_lowering = _BackwardCachedLowering(plan)
    return program


def _compile_backward_program(
    beta_fp32,
    use_full_chunks,
    needs_masked_chunks,
    gate_fp32=False,
    staged=False,
    beta_grad_fp32=False,
    cube_causal=False,
    state_bf16=False,
):
    """Native 收集和运行时缓存共用编译工厂。"""
    launcher = FlashGDNGrad()
    # 编译变体只区分配置，shape、stride 和地址在下发时绑定。
    specs, scalar_specs = backward_dynamic_compile_request(
        beta_fp32,
        use_full_chunks,
        needs_masked_chunks,
        gate_fp32,
        staged,
        beta_grad_fp32,
        cube_causal,
        state_bf16,
    )
    program = cannbotdsl.compile(launcher.run, *specs, *scalar_specs)
    return _BackwardProgramEntry(launcher, _cache_backward_program_abi(program), [])


def _close_backward_program(entry):
    for event in entry.pending_events:
        event.synchronize()
    for lease in tuple(_BACKWARD_WORKSPACE_LEASES.values()):
        if any(lease.event is event for event in entry.pending_events):
            _release_backward_workspace_lease(lease)
    entry.pending_events.clear()
    entry.retired = True
    if not entry.graph_owners:
        entry.program.close()
    # 缓存淘汰后仍由图持有 entry；最后一个图释放后才关闭程序。


def _clear_backward_program_cache():
    """等待所有尚未完成的设备调用后，再释放编译代码。"""
    with _BACKWARD_SCRATCH.lock:
        _BACKWARD_SCRATCH.clear()
        with _BACKWARD_PROGRAM_LOCK:
            for lease in tuple(_BACKWARD_WORKSPACE_LEASES.values()):
                _synchronize_backward_workspace_lease(lease)
                _release_backward_workspace_lease(lease)
            while _BACKWARD_PROGRAMS:
                key, entry = next(iter(_BACKWARD_PROGRAMS.items()))
                _close_backward_program(entry)
                del _BACKWARD_PROGRAMS[key]
    _stop_backward_workspace_retirement()


def _submit_eager_backward(entry, arguments, scalars, device, workspace, inputs):
    """在缓存锁内下发，程序淘汰、暂存复用和异步回收共用一个完成事件。"""
    stream = (
        workspace.stream
        if workspace is not None
        else torch.npu.current_stream(torch.npu.current_device())
    )
    provider = ProviderCallable is not None and type(entry.program) is ProviderCallable
    if not provider:
        for tensor in arguments:
            tensor.record_stream(stream)
    finished = torch.npu.Event()
    entry.pending_events[:] = [
        event for event in entry.pending_events if not event.query()
    ]
    lease = _BackwardWorkspaceLease(
        finished, device, arguments, stream, event_recorded=False
    )
    _BACKWARD_WORKSPACE_LEASES[id(lease)] = lease
    try:
        entry.program(*arguments, *scalars)
        finished.record(stream)
        lease.event_recorded = True
        entry.pending_events.append(finished)
        if workspace is not None:
            workspace.completion = finished
        # 仅在成功提交并记录事件后缩短内部张量的生命周期。原始输入可能由外部管理，
        # 始终持有至事件完成。内部暂存由当前流分配，Provider 在提交前登记全部消费流。
        allocator = getattr(
            getattr(torch.npu, "memory", None), "get_allocator_backend", None
        )
        if (
            provider
            and inputs is not None
            and workspace is not None
            and allocator is not None
            and allocator() == "native"
        ):
            # 保存模式下 u 和初态不参与设备计算，不额外延长其生命周期。
            lease.arguments = (
                inputs._replace(u=None, initial_state=None)
                if inputs.disable_recompute
                else inputs
            )
        _queue_backward_workspace_retirement(lease)
    except Exception:
        try:
            stream.synchronize()
        except Exception as error:
            # 无法确认流已结束，显式清理成功前保留全部实参和设备程序。
            lease.arguments = arguments
            lease.error = error
            entry.pending_events.append(stream)
            raise
        _release_backward_workspace_lease(lease)
        raise


def _launch_backward_program(
    device,
    arguments,
    config,
    scale,
    core_num,
    state_bf16=False,
    *,
    workspace=None,
    inputs=None,
):
    gate_fp32 = arguments[_BACKWARD_RAW_GATE_INDEX].dtype == torch.float32
    beta_grad_fp32 = arguments[_BACKWARD_BETA_GRAD_INDEX].dtype == torch.float32
    key = (
        cannbotdsl.compile,
        str(device),
        config[9],  # 有效 beta 操作数是否为 FP32。
        bool(config[11]),  # 是否启用完整 chunk 专用路径。
        bool(config[12]),  # 是否需要支持 mask 的通用路径。
        int(config[13]),  # 0=persistent, 1=staged, 2=device auto-dispatch。
        gate_fp32,
        beta_grad_fp32,
        bool(config[14]),  # 是否启用专用 Cube causal 路径。
        bool(state_bf16),  # 状态源按 BF16 读取并提升，或直接按 FP32 读取。
    )
    with _metadata.device_guard(device), _BACKWARD_PROGRAM_LOCK:
        # 复用相同设备/编译配置的程序；具体 shape 和数据地址不进入此缓存键。
        entry = _BACKWARD_PROGRAMS.get(key)
        capturing = (
            workspace.capturing
            if workspace is not None
            else _metadata.is_graph_capturing(device)
        )
        if entry is None and capturing:
            raise RuntimeError(
                "Warm up GDNG with this compile configuration before NPU Graph capture"
            )
        if entry is None:
            # 冷缓存仅在普通执行时编译；Graph 捕获要求提前按同一配置预热。
            entry = _compile_backward_program(
                config[9],
                config[11],
                config[12],
                gate_fp32,
                config[13],
                beta_grad_fp32,
                config[14],
                state_bf16,
            )
            _BACKWARD_PROGRAMS[key] = entry
        _BACKWARD_PROGRAMS.move_to_end(key)
        if capturing:
            # 图需要覆盖后续 replay 的资源所有权，不能仅凭一次普通完成事件释放张量或代码。
            _launch_captured_program(
                entry,
                arguments,
                (scale, *_backward_runtime_config(config), core_num),
                device,
            )
            return
        _submit_eager_backward(
            entry,
            arguments,
            (scale, *_backward_runtime_config(config), core_num),
            device,
            workspace,
            inputs,
        )
        while len(_BACKWARD_PROGRAMS) > _BACKWARD_PROGRAM_LIMIT:
            _, oldest = _BACKWARD_PROGRAMS.popitem(last=False)
            _close_backward_program(oldest)


atexit.register(_clear_backward_program_cache)


def _validate_backward_metadata(inputs, shape, cu_seqlens, seqused):
    """检查图捕获条件，等待调用方的任务表就绪，再核对表头。"""
    cached = _metadata.eager_snapshot(inputs.metadata)
    if cached is not None:
        info, stream = cached
        _check.validate_backward_metadata(
            info, shape, inputs.layout, cu_seqlens=cu_seqlens, seqused=seqused
        )
        return stream
    metadata = _resolve_backward_metadata(
        inputs.q, inputs.v, inputs.layout, inputs.metadata, cu_seqlens, seqused
    )
    stream = wait_metadata_ready(metadata)
    info = _metadata.metadata_host_info(metadata)
    _check.validate_backward_metadata(
        info, shape, inputs.layout, cu_seqlens=cu_seqlens, seqused=seqused
    )
    return stream


def _resolve_backward_metadata(q, v, layout, metadata, cu_seqlens, seqused):
    """直接使用调用方的快照。图捕获还要求原始快照已在图外预热。"""
    if _metadata.is_graph_capturing(q.device):
        return _metadata.capture_metadata(q, v, layout, metadata, cu_seqlens, seqused)
    return metadata


@dataclass(frozen=True)
class _BackwardPlan:
    """Host 下发和 AOT 导出共用的模板配置。"""

    template: str
    # GDNG 的 softplus gate 始终走通用路径，整块也使用同一个模板。
    use_full_chunks: bool = False
    needs_masked_chunks: bool = True
    cube_causal: bool = False

    @property
    def staged(self):
        if self.template == "auto":
            return _AUTO_METADATA_DISPATCH
        return self.template == "staged"


_BACKWARD_PLANS = {
    name: _BackwardPlan(name) for name in ("auto", "persistent", "staged")
}


def _select_backward_plan(inputs, core_num):
    """Host 不再根据 metadata 读回决定模板，统一交由设备侧读取 HEADER_PERSIST_BALANCED 选择。"""
    return _BACKWARD_PLANS["auto"], None


def _owner_schedule_for_launch(q, v, layout, metadata, core_num, staged, schedule):
    return metadata


# 重算与反向共用单个 kernel，使用独立程序缓存。保存模式直接使用前向的六项缓存。


@kernel(
    profile=cannbotdsl.ProfileSpec(
        name="DSL_flash_gdn_grad_recompute",
        op_type="FlashGDNGradRecompute",
        inputs=(
            "stage_two_gm_Aqk",
            "stage_two_gm_chunk_states",
            "stage_two_gm_output_gradient",
            "stage_two_gm_final_state_gradient",
            "stage_two_gm_task_metadata",
            "stage_one_gm_effective_query",
            "stage_one_gm_effective_key",
            "stage_one_gm_value",
        ),
        outputs=(
            "stage_one_gm_public_d_query",
            "stage_one_gm_public_d_key",
            "stage_one_gm_public_d_value",
            "stage_two_gm_dh0",
            "stage_one_gm_gate_output",
            "stage_one_gm_public_d_beta",
            "stage_one_gm_public_dA",
            "stage_one_gm_public_dBias",
        ),
    )
)
class _RecomputeBackwardKernel:
    def __call__(
        self,
        stage_two_gm_Aqk,
        stage_two_gm_w,
        stage_two_gm_v_new,
        stage_two_gm_g_cumsum,
        stage_two_gm_chunk_states,
        stage_two_gm_output_gradient,
        stage_two_gm_final_state_gradient,
        stage_two_gm_task_metadata,
        stage_two_gm_d_v_new,
        stage_two_gm_local_gradients,
        stage_two_gm_d_gate_last,
        stage_two_gm_dh0,
        stage_two_gm_state_gradients,
        stage_two_gm_masked,
        stage_one_gm_effective_query,
        stage_one_gm_effective_key,
        stage_one_gm_value,
        stage_one_gm_activated_beta,
        stage_one_gm_Akk,
        stage_one_gm_public_d_value,
        stage_one_gm_public_d_beta,
        stage_one_gm_raw_gate,
        stage_one_gm_A_log,
        stage_one_gm_dt_bias,
        stage_one_gm_q_rstd,
        stage_one_gm_k_rstd,
        stage_one_gm_public_d_query,
        stage_one_gm_public_d_key,
        stage_one_gm_public_d_gate,
        stage_one_gm_public_dA,
        stage_one_gm_public_dBias,
        stage_one_gm_inverse,
        stage_one_gm_rows_bf16,
        stage_one_gm_rows_fp32,
        stage_one_gm_scalars,
        stage_one_gm_matrices,
        stage_one_gm_d_gate_last,
        stage_one_gm_group_gradients,
        stage_one_gm_d_beta,
        gm_owner_schedule,
        stage_two_gm_sequence_lengths,
        stage_one_gm_gate_output,
        dht_source,
        initial_state_source,
        initial_state,
        recomputed_u,
        stage_one_fused_beta: dtypes.int64,
        stage_one_heads_per_key_head: dtypes.int64,
        stage_one_fused_gate: dtypes.int64,
        stage_one_has_bias: dtypes.int64,
        stage_one_use_l2norm: dtypes.int64,
        stage_one_softplus: dtypes.int64,
        padded_layout: dtypes.int64,
        use_full_chunks: Constexpr[bool],
        needs_masked_chunks: Constexpr[bool],
        staged: Constexpr[int],
        cube_causal: Constexpr[bool],
        has_initial_state: dtypes.int64,
        stage_two_scale: dtypes.float32,
        stage_one_scale: dtypes.float32,
        stage_one_inverse_factor: dtypes.float32,
        stage_one_lower_bound: dtypes.float32,
    ):
        stage_two_gm_d_qg, stage_two_gm_d_kg, stage_two_gm_d_w, stage_two_gm_d_Aqk = (
            _local_gradient_views(stage_two_gm_local_gradients)
        )
        _prepare_terminal_gradient(stage_two_gm_final_state_gradient, dht_source)
        if const_expr(initial_state_source.dtype == dtypes.bfloat16):
            if has_initial_state:
                _cast_state_to_fp32(initial_state, initial_state_source)
        _sync_cube_vector_handoff(3, grid=True, reset_sync_id=True)
        with _SharedCubeScope():
            _initialize_backward_gradients(
                stage_one_gm_public_dA,
                stage_one_gm_public_dBias,
                stage_one_fused_gate,
                stage_one_gm_public_d_gate,
            )
            if const_expr(staged == _AUTO_METADATA_DISPATCH):
                _recompute_tracks(
                    stage_one_gm_effective_query,
                    stage_one_gm_effective_key,
                    stage_one_gm_value,
                    stage_one_gm_raw_gate,
                    stage_one_gm_activated_beta,
                    stage_one_gm_Akk,
                    stage_two_gm_chunk_states,
                    stage_one_gm_A_log,
                    stage_one_gm_dt_bias,
                    stage_two_gm_task_metadata,
                    stage_two_gm_sequence_lengths,
                    stage_two_gm_w,
                    recomputed_u,
                    stage_two_gm_v_new,
                    stage_two_gm_g_cumsum,
                    stage_two_gm_Aqk,
                    stage_one_scale,
                    initial_state,
                    padded_layout,
                    stage_one_fused_gate,
                    stage_one_has_bias,
                    stage_one_softplus,
                    stage_one_lower_bound,
                    has_initial_state,
                    gm_owner_schedule,
                    True,
                )
                _sync_cube_vector_handoff(2, grid=True, reset_sync_id=False)
                persistent = (
                    stage_two_gm_task_metadata[_metadata.HEADER_PERSIST_BALANCED] != 0
                )
                if persistent:
                    _staged.run_chunked_flash_gdn_grad(
                        stage_two_gm_Aqk,
                        stage_two_gm_w,
                        stage_two_gm_v_new,
                        stage_two_gm_g_cumsum,
                        stage_two_gm_chunk_states,
                        stage_two_gm_output_gradient,
                        stage_two_gm_final_state_gradient,
                        stage_two_gm_task_metadata,
                        stage_two_gm_sequence_lengths,
                        stage_two_gm_d_v_new,
                        _stage_two_aqk_view(stage_two_gm_d_Aqk),
                        stage_two_gm_d_qg,
                        stage_two_gm_d_kg,
                        stage_two_gm_d_w,
                        stage_two_gm_d_gate_last,
                        stage_two_gm_dh0,
                        stage_two_gm_state_gradients,
                        *_masked_scratch_views(stage_two_gm_masked),
                        stage_one_gm_effective_query,
                        stage_one_gm_effective_key,
                        stage_one_gm_value,
                        stage_one_gm_activated_beta,
                        stage_one_gm_Akk,
                        stage_two_gm_g_cumsum,
                        stage_two_gm_d_v_new,
                        stage_two_gm_d_w,
                        stage_two_gm_d_qg,
                        stage_two_gm_d_kg,
                        stage_two_gm_d_Aqk,
                        stage_two_gm_d_gate_last,
                        stage_two_gm_task_metadata,
                        stage_one_gm_public_d_value,
                        stage_one_gm_public_d_beta,
                        stage_one_gm_raw_gate,
                        stage_one_gm_A_log,
                        stage_one_gm_dt_bias,
                        stage_one_gm_q_rstd,
                        stage_one_gm_k_rstd,
                        stage_one_gm_public_d_query,
                        stage_one_gm_public_d_key,
                        stage_one_gm_public_d_gate,
                        stage_one_gm_public_dA,
                        stage_one_gm_public_dBias,
                        *_stage_one_views(
                            stage_one_gm_inverse,
                            stage_one_gm_rows_bf16,
                            stage_one_gm_rows_fp32,
                            stage_one_gm_scalars,
                            stage_one_gm_matrices,
                            stage_one_gm_d_gate_last,
                            stage_one_gm_group_gradients,
                            stage_one_gm_d_beta,
                        ),
                        stage_one_fused_beta,
                        stage_one_heads_per_key_head,
                        stage_one_fused_gate,
                        stage_one_has_bias,
                        stage_one_use_l2norm,
                        stage_one_softplus,
                        padded_layout,
                        stage_two_scale,
                        stage_one_scale,
                        stage_one_inverse_factor,
                        stage_one_lower_bound,
                        True,
                        gm_owner_schedule,
                    )
                else:
                    onchip_rewind(reset_sync_id=True)
                    _staged.run_chunked_flash_gdn_grad(
                        stage_two_gm_Aqk,
                        stage_two_gm_w,
                        stage_two_gm_v_new,
                        stage_two_gm_g_cumsum,
                        stage_two_gm_chunk_states,
                        stage_two_gm_output_gradient,
                        stage_two_gm_final_state_gradient,
                        stage_two_gm_task_metadata,
                        stage_two_gm_sequence_lengths,
                        stage_two_gm_d_v_new,
                        _stage_two_aqk_view(stage_two_gm_d_Aqk),
                        stage_two_gm_d_qg,
                        stage_two_gm_d_kg,
                        stage_two_gm_d_w,
                        stage_two_gm_d_gate_last,
                        stage_two_gm_dh0,
                        stage_two_gm_state_gradients,
                        *_masked_scratch_views(stage_two_gm_masked),
                        stage_one_gm_effective_query,
                        stage_one_gm_effective_key,
                        stage_one_gm_value,
                        stage_one_gm_activated_beta,
                        stage_one_gm_Akk,
                        stage_two_gm_g_cumsum,
                        stage_two_gm_d_v_new,
                        stage_two_gm_d_w,
                        stage_two_gm_d_qg,
                        stage_two_gm_d_kg,
                        stage_two_gm_d_Aqk,
                        stage_two_gm_d_gate_last,
                        stage_two_gm_task_metadata,
                        stage_one_gm_public_d_value,
                        stage_one_gm_public_d_beta,
                        stage_one_gm_raw_gate,
                        stage_one_gm_A_log,
                        stage_one_gm_dt_bias,
                        stage_one_gm_q_rstd,
                        stage_one_gm_k_rstd,
                        stage_one_gm_public_d_query,
                        stage_one_gm_public_d_key,
                        stage_one_gm_public_d_gate,
                        stage_one_gm_public_dA,
                        stage_one_gm_public_dBias,
                        *_stage_one_views(
                            stage_one_gm_inverse,
                            stage_one_gm_rows_bf16,
                            stage_one_gm_rows_fp32,
                            stage_one_gm_scalars,
                            stage_one_gm_matrices,
                            stage_one_gm_d_gate_last,
                            stage_one_gm_group_gradients,
                            stage_one_gm_d_beta,
                        ),
                        stage_one_fused_beta,
                        stage_one_heads_per_key_head,
                        stage_one_fused_gate,
                        stage_one_has_bias,
                        stage_one_use_l2norm,
                        stage_one_softplus,
                        padded_layout,
                        stage_two_scale,
                        stage_one_scale,
                        stage_one_inverse_factor,
                        stage_one_lower_bound,
                        True,
                    )
            else:
                _recompute_tracks(
                    stage_one_gm_effective_query,
                    stage_one_gm_effective_key,
                    stage_one_gm_value,
                    stage_one_gm_raw_gate,
                    stage_one_gm_activated_beta,
                    stage_one_gm_Akk,
                    stage_two_gm_chunk_states,
                    stage_one_gm_A_log,
                    stage_one_gm_dt_bias,
                    stage_two_gm_task_metadata,
                    stage_two_gm_sequence_lengths,
                    stage_two_gm_w,
                    recomputed_u,
                    stage_two_gm_v_new,
                    stage_two_gm_g_cumsum,
                    stage_two_gm_Aqk,
                    stage_one_scale,
                    initial_state,
                    padded_layout,
                    stage_one_fused_gate,
                    stage_one_has_bias,
                    stage_one_softplus,
                    stage_one_lower_bound,
                    has_initial_state,
                    gm_owner_schedule,
                    bool(staged),
                )
                # 全核同步发布重算缓存；staged 保留同步编号以隔离重算和反向通道。
                _sync_cube_vector_handoff(2, grid=True, reset_sync_id=not staged)
                _backward_template(bool(staged))(
                    stage_two_gm_Aqk,
                    stage_two_gm_w,
                    stage_two_gm_v_new,
                    stage_two_gm_g_cumsum,
                    stage_two_gm_chunk_states,
                    stage_two_gm_output_gradient,
                    stage_two_gm_final_state_gradient,
                    stage_two_gm_task_metadata,
                    stage_two_gm_sequence_lengths,
                    stage_two_gm_d_v_new,
                    _stage_two_aqk_view(stage_two_gm_d_Aqk),
                    stage_two_gm_d_qg,
                    stage_two_gm_d_kg,
                    stage_two_gm_d_w,
                    stage_two_gm_d_gate_last,
                    stage_two_gm_dh0,
                    stage_two_gm_state_gradients,
                    *_masked_scratch_views(stage_two_gm_masked),
                    stage_one_gm_effective_query,
                    stage_one_gm_effective_key,
                    stage_one_gm_value,
                    stage_one_gm_activated_beta,
                    stage_one_gm_Akk,
                    stage_two_gm_g_cumsum,
                    stage_two_gm_d_v_new,
                    stage_two_gm_d_w,
                    stage_two_gm_d_qg,
                    stage_two_gm_d_kg,
                    stage_two_gm_d_Aqk,
                    stage_two_gm_d_gate_last,
                    stage_two_gm_task_metadata,
                    stage_one_gm_public_d_value,
                    stage_one_gm_public_d_beta,
                    stage_one_gm_raw_gate,
                    stage_one_gm_A_log,
                    stage_one_gm_dt_bias,
                    stage_one_gm_q_rstd,
                    stage_one_gm_k_rstd,
                    stage_one_gm_public_d_query,
                    stage_one_gm_public_d_key,
                    stage_one_gm_public_d_gate,
                    stage_one_gm_public_dA,
                    stage_one_gm_public_dBias,
                    *_stage_one_views(
                        stage_one_gm_inverse,
                        stage_one_gm_rows_bf16,
                        stage_one_gm_rows_fp32,
                        stage_one_gm_scalars,
                        stage_one_gm_matrices,
                        stage_one_gm_d_gate_last,
                        stage_one_gm_group_gradients,
                        stage_one_gm_d_beta,
                    ),
                    stage_one_fused_beta,
                    stage_one_heads_per_key_head,
                    stage_one_fused_gate,
                    stage_one_has_bias,
                    stage_one_use_l2norm,
                    stage_one_softplus,
                    padded_layout,
                    stage_two_scale,
                    stage_one_scale,
                    stage_one_inverse_factor,
                    stage_one_lower_bound,
                    True,
                    *_persistent_args(bool(staged), gm_owner_schedule),
                )
        _finish_deterministic_gate_gradients(
            stage_one_gm_public_dA,
            stage_one_gm_public_dBias,
            stage_one_fused_gate,
            stage_one_has_bias,
        )
        if const_expr(stage_one_gm_gate_output.dtype == dtypes.bfloat16):
            # 读取标量梯度做输出转换前，两个 AIV 及所有 chunk 归属核必须完成 FP32 累加。
            _sync_cube_vector_handoff(3, grid=True, reset_sync_id=True)
            _cast_scalar_gate_output(
                stage_one_gm_gate_output, stage_one_gm_public_d_gate
            )


class _RecomputeBackward:
    @host
    def run(
        self,
        stage_two_gm_Aqk,
        stage_two_gm_w,
        stage_two_gm_v_new,
        stage_two_gm_g_cumsum,
        stage_two_gm_chunk_states,
        stage_two_gm_output_gradient,
        stage_two_gm_final_state_gradient,
        stage_two_gm_task_metadata,
        stage_two_gm_d_v_new,
        stage_two_gm_local_gradients,
        stage_two_gm_d_gate_last,
        stage_two_gm_dh0,
        stage_two_gm_state_gradients,
        stage_two_gm_masked,
        stage_one_gm_effective_query,
        stage_one_gm_effective_key,
        stage_one_gm_value,
        stage_one_gm_activated_beta,
        stage_one_gm_Akk,
        stage_one_gm_public_d_value,
        stage_one_gm_public_d_beta,
        stage_one_gm_raw_gate,
        stage_one_gm_A_log,
        stage_one_gm_dt_bias,
        stage_one_gm_q_rstd,
        stage_one_gm_k_rstd,
        stage_one_gm_public_d_query,
        stage_one_gm_public_d_key,
        stage_one_gm_public_d_gate,
        stage_one_gm_public_dA,
        stage_one_gm_public_dBias,
        stage_one_gm_inverse,
        stage_one_gm_rows_bf16,
        stage_one_gm_rows_fp32,
        stage_one_gm_scalars,
        stage_one_gm_matrices,
        stage_one_gm_d_gate_last,
        stage_one_gm_group_gradients,
        stage_one_gm_d_beta,
        gm_owner_schedule,
        stage_two_gm_sequence_lengths,
        stage_one_gm_gate_output,
        dht_source,
        initial_state_source,
        initial_state,
        recomputed_u,
        stage_two_scale: dtypes.float32,
        stage_one_scale: dtypes.float32,
        stage_one_fused_beta: dtypes.int64,
        stage_one_inverse_factor: dtypes.float32,
        stage_one_heads_per_key_head: dtypes.int64,
        stage_one_fused_gate: dtypes.int64,
        stage_one_has_bias: dtypes.int64,
        stage_one_use_l2norm: dtypes.int64,
        stage_one_softplus: dtypes.int64,
        stage_one_lower_bound: dtypes.float32,
        padded_layout: dtypes.int64,
        use_full_chunks: Constexpr[bool],
        needs_masked_chunks: Constexpr[bool],
        staged: Constexpr[int],
        cube_causal: Constexpr[bool],
        has_initial_state: dtypes.int64,
        core_num: int,
    ):
        _RecomputeBackwardKernel()[core_num](
            stage_two_gm_Aqk,
            stage_two_gm_w,
            stage_two_gm_v_new,
            stage_two_gm_g_cumsum,
            stage_two_gm_chunk_states,
            stage_two_gm_output_gradient,
            stage_two_gm_final_state_gradient,
            stage_two_gm_task_metadata,
            stage_two_gm_d_v_new,
            stage_two_gm_local_gradients,
            stage_two_gm_d_gate_last,
            stage_two_gm_dh0,
            stage_two_gm_state_gradients,
            stage_two_gm_masked,
            stage_one_gm_effective_query,
            stage_one_gm_effective_key,
            stage_one_gm_value,
            stage_one_gm_activated_beta,
            stage_one_gm_Akk,
            stage_one_gm_public_d_value,
            stage_one_gm_public_d_beta,
            stage_one_gm_raw_gate,
            stage_one_gm_A_log,
            stage_one_gm_dt_bias,
            stage_one_gm_q_rstd,
            stage_one_gm_k_rstd,
            stage_one_gm_public_d_query,
            stage_one_gm_public_d_key,
            stage_one_gm_public_d_gate,
            stage_one_gm_public_dA,
            stage_one_gm_public_dBias,
            stage_one_gm_inverse,
            stage_one_gm_rows_bf16,
            stage_one_gm_rows_fp32,
            stage_one_gm_scalars,
            stage_one_gm_matrices,
            stage_one_gm_d_gate_last,
            stage_one_gm_group_gradients,
            stage_one_gm_d_beta,
            gm_owner_schedule,
            stage_two_gm_sequence_lengths,
            stage_one_gm_gate_output,
            dht_source,
            initial_state_source,
            initial_state,
            recomputed_u,
            stage_one_fused_beta,
            stage_one_heads_per_key_head,
            stage_one_fused_gate,
            stage_one_has_bias,
            stage_one_use_l2norm,
            stage_one_softplus,
            padded_layout,
            use_full_chunks,
            needs_masked_chunks,
            staged,
            cube_causal,
            has_initial_state,
            stage_two_scale,
            stage_one_scale,
            stage_one_inverse_factor,
            stage_one_lower_bound,
        )


def _recompute_dynamic_compile_request(
    beta_fp32,
    use_full_chunks=False,
    needs_masked_chunks=True,
    gate_fp32=False,
    staged=False,
    beta_grad_fp32=False,
    cube_causal=False,
    state_bf16=False,
):
    """重算与反向共用融合 ABI；保存缓存路径保留独立的反向 ABI。"""
    specs, scalars = backward_dynamic_compile_request(
        beta_fp32,
        use_full_chunks,
        needs_masked_chunks,
        gate_fp32,
        staged,
        beta_grad_fp32,
        cube_causal,
        state_bf16,
        recompute=True,
    )
    return specs, (*scalars[:-1], dtypes.int64, scalars[-1])


_RECOMPUTE_PROGRAMS = OrderedDict()
_RECOMPUTE_LOCK = threading.RLock()


def _clear_recompute_program_cache():
    with _RECOMPUTE_LOCK, _BACKWARD_PROGRAM_LOCK:
        while _RECOMPUTE_PROGRAMS:
            key, entry = next(iter(_RECOMPUTE_PROGRAMS.items()))
            for lease in tuple(_BACKWARD_WORKSPACE_LEASES.values()):
                if any(
                    lease.event is pending or lease.stream is pending
                    for pending in entry.pending_events
                ):
                    _synchronize_backward_workspace_lease(lease)
                    _release_backward_workspace_lease(lease)
            _close_backward_program(entry)
            del _RECOMPUTE_PROGRAMS[key]


atexit.register(_clear_recompute_program_cache)


def _launch_recompute_program(
    device,
    arguments,
    config,
    scale,
    core_num,
    has_initial_state,
    state_bf16=False,
    *,
    workspace=None,
    inputs=None,
):
    beta_fp32, full, masked, staged = config[9], config[11], config[12], config[13]
    cube_causal = bool(config[14])
    gate_fp32 = arguments[_BACKWARD_RAW_GATE_INDEX].dtype == torch.float32
    beta_grad_fp32 = arguments[_BACKWARD_BETA_GRAD_INDEX].dtype == torch.float32
    key = (
        cannbotdsl.compile,
        str(device),
        beta_fp32,
        bool(full),
        bool(masked),
        gate_fp32,
        int(staged),
        beta_grad_fp32,
        cube_causal,
        bool(state_bf16),
    )
    with _metadata.device_guard(device), _RECOMPUTE_LOCK, _BACKWARD_PROGRAM_LOCK:
        entry = _RECOMPUTE_PROGRAMS.get(key)
        capturing = (
            workspace.capturing
            if workspace is not None
            else _metadata.is_graph_capturing(device)
        )
        if entry is None and capturing:
            raise RuntimeError(
                "Warm up GDNG recompute with this compile configuration before NPU Graph capture"
            )
        if entry is None:
            launcher = _RecomputeBackward()
            specs, scalars = _recompute_dynamic_compile_request(
                beta_fp32,
                full,
                masked,
                gate_fp32,
                staged,
                beta_grad_fp32,
                cube_causal,
                state_bf16,
            )
            program = cannbotdsl.compile(launcher.run, *specs, *scalars)
            # 保留 Cube 编译变体，并缓存不可变 ABI 描述，避免重复下发时重新构造。
            entry = _BackwardProgramEntry(
                launcher, _cache_backward_program_abi(program), []
            )
            _RECOMPUTE_PROGRAMS[key] = entry
        if capturing:
            _launch_captured_program(
                entry,
                arguments,
                (
                    scale,
                    *_backward_runtime_config(config),
                    int(has_initial_state),
                    core_num,
                ),
                device,
            )
            return
        _submit_eager_backward(
            entry,
            arguments,
            (
                scale,
                *_backward_runtime_config(config),
                int(has_initial_state),
                core_num,
            ),
            device,
            workspace,
            inputs,
        )


def _chunk_state_view(states, layout):
    """把 TND 的 [C,H,Dv,Dk] 视为 [1,H,C,Dv,Dk]，其余布局已是头在前。"""
    if layout != "TND":
        return states
    chunks, heads, dv, dk = states.shape
    sc, sh, sv, sk = states.stride()
    return states.as_strided((1, heads, chunks, dv, dk), (chunks * sc, sh, sc, sv, sk))


def _fp32_state_buffer(state):
    """FP32 直接复用。BF16 只分配同形目标，实际转换由 kernel 完成。"""
    if state.dtype == torch.float32:
        return state
    return state.new_empty(state.shape, dtype=torch.float32)


def _packed_token_view(tensor):
    """[T,H,D] → [1,H,T,D]。"""
    tokens, heads, width = tensor.shape
    st, sh, sd = tensor.stride()
    return tensor.as_strided((1, heads, tokens, width), (tokens * st, sh, st, sd))


def _as_bnsd_view(tensor, layout):
    """主输入按各自的原始布局直接转成 kernel 视图。"""
    if layout == "TND":
        return _packed_token_view(tensor)
    if layout == "BSND":
        return tensor.transpose(1, 2)
    return tensor


def _token_scalar_view(tensor, layout):
    if layout == "TND":
        tokens, heads = tensor.shape
        st, sh = tensor.stride()
        return tensor.as_strided((1, heads, tokens, 1), (tokens * st, sh, st, 1))
    return tensor.transpose(1, 2).unsqueeze(-1)


def _scalar_cache_view(tensor, layout):
    """一次构造头在前的标量缓存视图，保留原始步长。"""
    if layout == "TND":
        heads, tokens = tensor.shape
        sh, st = tensor.stride()
        return tensor.as_strided((1, heads, tokens, 1), (heads * sh, sh, st, 1))
    return tensor.unsqueeze(-1)


def _cache_view(tensor, layout):
    """前向缓存已经头在前，只有 TND 需要将 [H,T,D] 补成 [1,H,T,D]。"""
    return tensor.unsqueeze(0) if layout == "TND" else tensor


def _prepare_saved_caches(inputs):
    """保存模式直接读取前向 BF16 状态，只调整视图，避免整份状态在 GM 升精度。"""
    layout = inputs.layout
    states = inputs.chunk_states
    if layout != "TND":
        states = states.transpose(1, 2)  # [B,C,H,Dv,Dk] → [B,H,C,Dv,Dk]

    gamma = inputs.g_cumsum
    if gamma.ndim < inputs.w.ndim:
        gamma = _scalar_cache_view(gamma, layout)
    elif gamma.shape[-1] != 1 or gamma.stride(-1) != 1:
        # 广播缓存仅取首通道。设备描述要求最后一维步长为 1。
        gamma = _scalar_cache_view(gamma.select(-1, 0), layout)
    else:
        gamma = _cache_view(gamma, layout)
    return _BackwardCaches(
        Aqk=_cache_view(inputs.Aqk, layout),
        chunk_states=_chunk_state_view(states, layout),
        w=_cache_view(inputs.w, layout),
        v_new=_cache_view(inputs.v_new, layout),
        g_cumsum=gamma,
    )


def _allocate_recompute_caches(inputs, shape, dht_source, dht, staged):
    """Allocate recomputed tracks. U is bound to temporary storage at launch."""
    layout, v = inputs.layout, inputs.v
    batch, heads, _, length = shape
    chunks = (length + CHUNK_SIZE - 1) // CHUNK_SIZE
    state_prefix = (
        (chunks + batch, heads) if layout == "TND" else (batch, heads, chunks)
    )
    # Staged 保存供 Cube 消费的 BF16 快照，递推累加仍为 FP32。
    state_dtype = torch.bfloat16 if staged else torch.float32
    states = v.new_empty((*state_prefix, VALUE_DIM, KEY_DIM), dtype=state_dtype)
    aqk = _empty_output_like(inputs.Akk)
    gamma = v.new_empty((*v.shape[:-1], 1), dtype=torch.float32)

    def token_buffer():
        return _as_bnsd_view(v.new_empty(v.shape), layout)

    # 零初态时设备跳过读取，复用 dht 的源和目标作为启动参数。
    initial = inputs.initial_state
    return _BackwardCaches(
        Aqk=_cache_view(aqk, layout),
        chunk_states=_chunk_state_view(states, layout),
        w=token_buffer(),
        v_new=token_buffer(),
        g_cumsum=_as_bnsd_view(gamma, layout),
        initial_state_source=dht_source if initial is None else initial,
        initial_state_target=dht if initial is None else _fp32_state_buffer(initial),
    )


def _prepare_backward_inputs(inputs, shape, staged=False):
    """所有输入检查通过后，集中准备设备视图和状态缓冲区。"""
    layout = inputs.layout
    if inputs.dht is None:
        # 零批次只标记设备端清零，不读取该张量。
        initial = inputs.initial_state
        dtype = initial.dtype if initial is not None else torch.float32
        dht_source = inputs.q.new_empty(
            (0, shape.value_heads, VALUE_DIM, KEY_DIM), dtype=dtype
        )
        dht = inputs.q.new_empty(
            (shape.batch, shape.value_heads, VALUE_DIM, KEY_DIM), dtype=torch.float32
        )
    else:
        dht_source = inputs.dht
        dht = _fp32_state_buffer(dht_source)

    if inputs.disable_recompute:
        caches = _prepare_saved_caches(inputs)
    else:
        caches = _allocate_recompute_caches(inputs, shape, dht_source, dht, staged)

    # do、g、beta 跟随前向输出，padded 固定为 BSND。
    output_layout = "TND" if layout == "TND" else "BSND"
    if inputs.use_beta_sigmoid_in_kernel:
        beta = _scalar_cache_view(inputs.beta_sigmoid, layout)
    else:
        beta = _token_scalar_view(inputs.beta, layout)

    def rstd_view(cache, reference):
        if inputs.use_qk_l2norm_in_kernel:
            return _scalar_cache_view(cache, layout)
        # 关闭归一化时仍需为固定的 kernel 参数列表提供占位张量。
        placeholder = reference.new_empty(
            (*reference.shape[:-1], 1), dtype=torch.float32
        )
        return _as_bnsd_view(placeholder, layout)

    return _BackwardViews(
        q=_as_bnsd_view(inputs.q, layout),
        k=_as_bnsd_view(inputs.k, layout),
        v=_as_bnsd_view(inputs.v, layout),
        g=_token_scalar_view(inputs.g, layout),
        activated_beta=beta,
        do=_as_bnsd_view(inputs.do, output_layout),
        Akk=_cache_view(inputs.Akk, layout),
        q_rstd=rstd_view(inputs.q_rstd, inputs.q),
        k_rstd=rstd_view(inputs.k_rstd, inputs.k),
        dt_bias=inputs.dt_bias.unsqueeze(-1) if inputs.dt_bias is not None else None,
        dht=dht,
        dht_source=dht_source,
        caches=caches,
    )


def _disable_grad_at_call(fn):
    """每次调用时进入 no_grad，避免记录反向实现本身的自动求导图。

    构建时用于 Host 布局发现的 torch 替身没有 no_grad，不能在模块导入时创建上下文。
    """

    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not torch.is_grad_enabled():
            return fn(*args, **kwargs)
        with torch.no_grad():
            return fn(*args, **kwargs)

    return wrapper


class _SavedBindings:
    """同流复用已校验的布局。仅保留池内暂存，输入按本次地址取视图，输出重新分配。"""

    def __init__(self, shape, inputs, arguments, outputs, config, workspace):
        self.shape = shape
        self.config = config[1:]
        self.state_bf16 = arguments[-1].dtype == torch.bfloat16
        self.template = [None] * len(arguments)
        self.direct, self.views, self.allocations, self.aliases = [], [], [], []
        self.outputs = []
        self.output_views = []
        self.valid = False
        # 仅缓存唯一来源的视图关系。每次调用重新获取地址和 storage_offset，多输入共享存储时走通用路径。
        sources = {}
        for j, x in enumerate(inputs):
            if type(x) is torch.Tensor:
                storage = x.untyped_storage()
                if storage in sources:
                    return
                sources[storage] = j
        cached = {id(t) for t in workspace.entry.tensors.values()}
        private = {}
        for i, t in enumerate(arguments):
            if id(t) in cached:
                self.template[i] = t
                continue
            storage = t.untyped_storage()
            j = sources.get(storage)
            if j is not None:
                x = inputs[j]
                if t.dtype != x.dtype or t.storage_offset() != x.storage_offset():
                    return
                if t is x:
                    self.direct.append((i, j))
                else:
                    self.views.append((i, j, t.shape, t.stride()))
                continue
            # 不能把未知的输入视图当作未初始化空间。所有输入视图都应共享原存储。
            if t.storage_offset() or (
                t._base is not None and t._base.untyped_storage() is not storage
            ):
                return
            # FP32 gate 的内部累加与最终输出使用同一片空间。
            source = private.get(storage)
            if source is not None:
                if t.dtype != arguments[source].dtype:
                    return
                self.aliases.append((i, source, t.shape, t.stride()))
                continue
            private[storage] = i
            size = storage.nbytes() // t.element_size()
            if size == t.numel():
                self.allocations.append((i, t.shape, t.stride(), t.dtype))
            else:
                # 奇数长度的 beta 梯度需保留完整的末尾对齐区。
                self.allocations.append((i, (size,), (1,), t.dtype))
                self.aliases.append((i, i, t.shape, t.stride()))
        for t in outputs:
            if t is None:
                self.outputs.append(None)
                continue
            j = private.get(t.untyped_storage())
            if j is None or t.storage_offset() or t.dtype != arguments[j].dtype:
                return
            # 对公开的非视图输出保留原始分配及 stride，向设备传内部视图。
            if t._base is None:
                for pos, (k, size, stride, dtype) in enumerate(self.allocations):
                    if k == j:
                        self.allocations[pos] = (k, t.shape, t.stride(), dtype)
                        if t.shape != size or t.stride() != stride:
                            self.output_views.append((k, size, stride))
                        break
                self.outputs.append((j, None, None))
            else:
                self.outputs.append((j, t.shape, t.stride()))
        self.valid = True

    def launch(self, inputs, scale, core_num, workspace):
        args = self.template.copy()
        device = inputs.q.device
        for i, j in self.direct:
            args[i] = inputs[j]
        for i, j, size, stride in self.views:
            args[i] = inputs[j].as_strided(size, stride)
        for i, size, stride, dtype in self.allocations:
            args[i] = torch.empty_strided(size, stride, dtype=dtype, device=device)
        for i, j, size, stride in self.aliases:
            args[i] = args[j].as_strided(size, stride)
        outputs = []
        for desc in self.outputs:
            if desc is None:
                outputs.append(None)
            else:
                j, size, stride = desc
                outputs.append(
                    args[j] if size is None else args[j].as_strided(size, stride)
                )
        for i, size, stride in self.output_views:
            args[i] = args[i].as_strided(size, stride)
        _launch_backward_program(
            device,
            tuple(args),
            (scale, *self.config),
            scale,
            core_num,
            state_bf16=self.state_bf16,
            workspace=workspace,
            inputs=inputs,
        )
        return tuple(outputs)


def _sequence_lengths_for_launch(inputs, shape, cu_seqlens, seqused):
    """为定长 ABI v2 准备设备端长度张量；无独立长度时复用 metadata 占位。"""
    if cu_seqlens is not None:
        return cu_seqlens
    if seqused is not None:
        return seqused
    if inputs.layout == "TND":
        return torch.tensor(
            [0, shape.storage_length], dtype=torch.int32, device=inputs.q.device
        )
    return inputs.metadata


def _run_backward(inputs, shape, scale, stream, sequence_lengths):
    """选择调度策略，分配两阶段的输出和 workspace，最后下发设备程序。"""
    q, v, layout, metadata = inputs.q, inputs.v, inputs.layout, inputs.metadata
    _reap_backward_workspaces()
    core_num = _device_block_num(q, stream)
    plan, schedule = _select_backward_plan(inputs, core_num)
    with _BACKWARD_SCRATCH.acquire(
        q, (core_num, layout, tuple(q.shape), plan.template), stream
    ) as workspace:
        # 仅对有唯一形状校验记录、无需独立长度张量的 Eager persistent 保存模式复用。
        spec = _check._last_backward_spec
        reuse = (
            inputs.disable_recompute
            and workspace is not None
            and not workspace.capturing
            and sequence_lengths is metadata
            and spec is not None
            and shape is spec[1]
            and not torch.is_inference_mode_enabled()
            and inputs.q.is_contiguous()
            and inputs.k.is_contiguous()
            and inputs.v.is_contiguous()
        )
        if reuse:
            bindings = workspace.entry.bindings
            if bindings is not None and bindings.shape is shape:
                if bindings.valid:
                    return bindings.launch(inputs, scale, core_num, workspace)
                reuse = False
        views = _prepare_backward_inputs(inputs, shape, plan.staged)
        caches = views.caches
        stage_two, stage_two_arguments = _prepare_stage_two(
            views,
            metadata,
            core_num,
            _workspace=workspace,
            _needs_masked_chunks=plan.needs_masked_chunks,
            _staged=plan.staged,
            _recompute=not inputs.disable_recompute,
            _layout=layout,
        )
        stage_one_result, stage_one_arguments, stage_one_config = _prepare_stage_one(
            inputs,
            views,
            scale,
            core_num,
            _workspace=workspace,
            _reuse_tracks=(plan.staged is True) and not inputs.disable_recompute,
        )
        owner_schedule = _owner_schedule_for_launch(
            q, v, layout, metadata, core_num, plan.staged, schedule
        )
        gate_output_view = _as_bnsd_view(stage_one_result[3], layout)
        dht_source = views.dht_source
        arguments = (
            *stage_two_arguments,
            *stage_one_arguments,
            owner_schedule,
            sequence_lengths,
            gate_output_view,
            dht_source,
        )
        state_bf16 = dht_source.dtype == torch.bfloat16
        config = (
            *stage_one_config,
            plan.use_full_chunks,
            plan.needs_masked_chunks,
            plan.staged,
            plan.cube_causal,
        )
        if inputs.disable_recompute:
            _launch_backward_program(
                q.device,
                arguments,
                config,
                scale,
                core_num,
                state_bf16=state_bf16,
                workspace=workspace,
                inputs=inputs,
            )
        else:
            # 重建 U 在全核交接前已消费完。persistent 的 dV 是独立输出，可先借给 U；
            # staged 的 dV 与仍在使用的 W 共用，改借跨阶段 dR 缓冲。非连续输出保留原布局。
            dv = stage_one_result[2]
            if not plan.staged and dv.is_contiguous():
                u = dv
            elif plan.staged and stage_two.d_v_new.nbytes >= v.nbytes:
                u = stage_two.d_v_new.view(v.dtype).view(-1)[: v.numel()].view(v.shape)
            else:
                u = v.new_empty(v.shape)
            _launch_recompute_program(
                q.device,
                (
                    *arguments,
                    caches.initial_state_source,
                    caches.initial_state_target,
                    _as_bnsd_view(u, layout),
                ),
                config,
                scale,
                core_num,
                inputs.initial_state is not None,
                state_bf16=state_bf16,
                workspace=workspace,
                inputs=inputs,
            )
        dq, dk, dv, dg, dbeta, dA, dBias = stage_one_result
        outputs = dq, dk, dv, stage_two.dh0, dg, dbeta, dA, dBias
        if reuse:
            workspace.entry.bindings = _SavedBindings(
                shape, inputs, arguments, outputs, config, workspace
            )
        return outputs


def _gdng_token_major(tensor, layout):
    """供 TTK 参考实现按 token 顺序展平输入。"""
    if layout == "TND":
        return tensor
    if layout == "BNSD":
        tensor = tensor.transpose(1, 2)
    return tensor.reshape(-1, *tensor.shape[2:])


@_disable_grad_at_call
def flash_gdn_grad_npu(
    q,
    k,
    v,
    g,
    beta,
    do,
    Akk,
    metadata,
    *,
    dht=None,
    Aqk=None,
    initial_state=None,
    chunk_states=None,
    w=None,
    u=None,
    v_new=None,
    g_cumsum=None,
    q_rstd=None,
    k_rstd=None,
    beta_sigmoid=None,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    cu_seqlens_cpu: Optional[list[int]] = None,
    seqused=None,
    scale=None,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    disable_recompute=False,
    layout="TND",
):
    """公开 DSL Host 入口：校验、布局和 dtype 适配，随后下发反向计算。

    q/k/v/g/beta/do/Akk/metadata 始终必传，其余参数仅按关键字传入。
    Q/K 的 Dk 和 V/do 的 Dv 均固定为 128，状态矩阵的末两维为 [128,128]。
    do 跟随前向 out：padded 固定为 BSND [B,S,Hv,Dv]，TND 为 [T,Hv,Dv]；dv 仍跟随 v。
    g/beta 及其梯度固定为 TND [T,Hv] 或 padded [B,S,Hv]，不随 BNSD/BSND 改变。
    TND 主输入为 [T,H,D]；不接受 NTD 主输入。
    q/k 为前向有效值，启用归一化反向时必须提供 FP32 q_rstd/k_rstd，关闭时禁止传入。
    启用 beta sigmoid 反向时必须提供 beta_sigmoid；启用 gate 时 A_log 必传，关闭时 A_log/dt_bias 禁传。
    g 在 gate 融合开启时允许 BF16/FP32 原值，BF16 在设备运算中提升至 FP32；关闭时仅允许 FP32 有效值。
    beta 融合开启时允许 BF16/FP32，关闭时要求 FP32。
    保存模式要求 Aqk 与其余五项前向缓存；重算模式禁止传入这六项，由设备重建，Akk 两种模式均必传。
    禁传规则先于张量 shape/dtype/device 检查。cu_seqlens_cpu 预留且只能为 None。
    dht/initial_state 支持 BF16/FP32，同时传入时 dtype 必须一致；内部统一为 FP32。
    dht 缺省时在同一次设备计算中填零；initial_state 缺省表示零初态，并且不返回 dh0，否则 dh0 为 FP32。
    矩阵缓存为 TND [Hv,T,64] 或 padded [B,Hv,S,64]；TND token 缓存为 [Hv,T,D]。
    ACL Graph 要求图外生成原始 metadata，并按相同形状、dtype 和策略预热。
    捕获及重放期间 metadata/序列长度保持不变；数据更新使用原缓冲区的 copy_。
    图 reset 或销毁时等待设备任务结束，再释放该图持有的 workspace 与 Native 程序。
    g_cumsum/beta_sigmoid 为 [Hv,T]，q_rstd/k_rstd 为 [Hq,T]。
    公开 chunk_states 为 BF16，padded 使用 [B,C,Hv,Dv,Dk]，TND 使用 [chunk_capacity,Hv,Dv,Dk]；
    入口构造原生视图，设备在反向计算前将 BF16 状态提升为 FP32。
    调用方先用 flash_gdn_grad_metadata 生成快照，维度或序列边界变化后重新生成。
    反向按传入的 metadata 调度，不重新生成或逐条比对 cu_seqlens、seqused 的值。
    """
    inputs = _check.BackwardInputs(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        do=do,
        dht=dht,
        chunk_states=chunk_states,
        Aqk=Aqk,
        Akk=Akk,
        w=w,
        u=u,
        v_new=v_new,
        g_cumsum=g_cumsum,
        q_rstd=q_rstd,
        k_rstd=k_rstd,
        beta_sigmoid=beta_sigmoid,
        A_log=A_log,
        dt_bias=dt_bias,
        metadata=metadata,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        layout=layout,
        disable_recompute=disable_recompute,
        initial_state=initial_state,
    )

    shape, scale = _check.validate_public_backward_inputs(
        **inputs._asdict(),
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        seqused=seqused,
        scale=scale,
    )
    stream = _validate_backward_metadata(inputs, shape, cu_seqlens, seqused)
    if not inputs.disable_recompute:
        _limit_pending_recomputes(inputs.q.device, stream)
    sequence_lengths = _sequence_lengths_for_launch(inputs, shape, cu_seqlens, seqused)
    outputs = _run_backward(inputs, shape, scale, stream, sequence_lengths)
    return _public_backward_outputs(outputs, layout, initial_state)


def _public_backward_outputs(outputs, layout, initial_state):
    """将标量梯度恢复到公开布局，未传初态时不返回 dh0。"""
    dq, dk, dv, dh0, dg, dbeta, da, dbias = outputs
    dg = dg.squeeze(-1)
    if layout == "BNSD":
        dg = dg.transpose(1, 2)
        dbeta = dbeta.transpose(1, 2)
    return (
        dq,
        dk,
        dv,
        dh0 if initial_state is not None else None,
        dg,
        dbeta,
        da,
        dbias,
    )


def _backward_variants():
    """保存和重算各导出自动调度模板及其 gate、dbeta、状态的精度组合。"""
    for plan in (_BACKWARD_PLANS["auto"],):
        # 开启融合时读 FP32 beta_sigmoid，关闭时入口要求 beta 本身为 FP32。
        # dbeta 仍跟随原始 beta 的类型，必须保留 BF16 和 FP32 两种输出。
        for beta_grad_fp32 in (False, True):
            for gate_fp32 in (False, True):
                for state_bf16 in (False, True):
                    yield (
                        True,  # beta_fp32
                        plan.use_full_chunks,
                        plan.needs_masked_chunks,
                        gate_fp32,
                        plan.staged,
                        beta_grad_fp32,
                        plan.cube_causal,
                        state_bf16,
                    )


def _compile_export_variant(kind, *variant):
    """仅编译一个 AOT 变体，作为并行变体池的入口。"""
    _check.validate_export_kind(kind)
    if kind == "backward":
        _close_backward_program(_compile_backward_program(*variant))
    else:
        specs, scalars = _recompute_dynamic_compile_request(*variant)
        cannbotdsl.compile(_RecomputeBackward().run, *specs, *scalars).close()


def _export_variant_calls():
    """普通导出和并行变体池按相同的全局顺序分片，先保存再重算。"""
    variants = [
        (kind, *variant)
        for kind in ("backward", "recompute")
        for variant in _backward_variants()
    ]
    shard = os.environ.get("CANNBOTDSL_FLASH_GDN_GRAD_EXPORT_SHARD", "0/1")
    index, count = _check.validate_export_shard(shard, len(variants))
    for args in variants[index::count]:
        yield args, {}


@aot.export("flash_gdn_grad")
def export_flash_gdn_grad():
    """按照当前分片编译 Host 可下发的保存和重算程序。"""
    for args, kwargs in _export_variant_calls():
        _compile_export_variant(*args, **kwargs)


# 声明可逐个编译的变体供构建进程池调度，避免串行执行整个导出函数。
# 不支持此属性的构建系统仍调用上面的 export_flash_gdn_grad。
export_flash_gdn_grad.__cannbot_aot_variants__ = (
    "_compile_export_variant",
    _export_variant_calls,
)


__all__ = ["flash_gdn_grad_npu"]
