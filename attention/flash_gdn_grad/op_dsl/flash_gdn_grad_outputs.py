# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FlashGDNGrad 公共输出收尾层（StageOneVector、基础梯度、beta/gate/L2Norm/GQA 收尾）。"""

from __future__ import annotations

from cannbotdsl import (
    Buffer,
    Constexpr,
    MemLoc,
    RoundingMode,
    const_expr,
    dtypes,
    from_tensor,
    make_layout,
    range_constexpr,
)
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import (
    get_block_num,
    get_subblock_dim,
    get_subblock_id,
)
from cannbotdsl.ops.memcpy import (
    copy_options,
    mem_copy,
)
from cannbotdsl.ops.reg import (
    PackMode,
    UnpackMode,
    create_mask,
    update_mask,
    vadd,
    vadds,
    varange,
    vcast,
    vdiv,
    vdup,
    vdups,
    veqs,
    vexp,
    vgather_reg,
    vload,
    vload_broadcast,
    vload_unpack,
    vlog,
    vlts,
    vmaxs,
    vmem_bar,
    vmins,
    vmul,
    vmuls,
    vneg,
    vpack,
    vreduce_sum,
    vreinterpret,
    vreinterpret_lanes,
    vselect,
    vstore,
    vstore_first,
    vstore_pack,
    vstore_strided,
    vsub,
)
from cannbotdsl.ops.sync import vec_sync_all
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import tile_slice

if __package__:
    from . import flash_gdn_grad as _flash_gdn_grad
    from . import flash_gdn_grad_metadata as _metadata
else:
    import flash_gdn_grad as _flash_gdn_grad
    import flash_gdn_grad_metadata as _metadata


_WY_NO_RESIDUAL = -1
_WY_NEGATE_BEFORE_CAST = -2
_WY_LOAD_ENTRY_STATE = -3
_ROWS_PER_VECTOR = 32


def _round_head_gradient(value, mask):
    """在共享头求和前和归一化反向前按 BF16 舍入，后续运算仍用 FP32。"""
    low = vcast(value, dtypes.bfloat16, mask=mask, rounding=RoundingMode.RN)
    return vcast(low, dtypes.float32, mask=mask)


class StageOneVector:
    """阶段 1 有依赖关系的 Vector 阶段共享 UB 通道。

    前一生产者和消费者均结束后才允许复用；16 个通道不超过每 Vector 核的深度限制。
    """

    def __init__(
        self,
        batch_rows: bool = False,
        direct_results=False,
        fuse_base=False,
        resident_dr=None,
        resident_dw=None,
    ):
        self.direct_results = direct_results
        self.fuse_base = fuse_base
        if fuse_base:
            self.fused_terminal = _flash_gdn_grad._stage_one_scratch(
                "terminal", dtypes.float32, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            )
        # 只有 d_query/d_key 驻留、使用两个 feature 平面时，16 行批量才放得下 32 KiB 直接结果池。
        # 非驻留 epilogue 需要四个平面，因此保持八行批量。
        self.head_batch_rows = (
            32
            if fuse_base
            else (16 if direct_results else _flash_gdn_grad.CAUSAL_BATCH_ROWS)
        )
        self.causal_results = None
        if direct_results:
            result_pool = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout(
                    (
                        3 * _flash_gdn_grad.CHUNK_SIZE // 2,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    )
                ),
                depth=1,
            ).next_write()
            self.causal_results = tuple(
                tile_slice(
                    result_pool,
                    (
                        _flash_gdn_grad.CHUNK_SIZE // 2,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    ),
                    (plane, 0),
                )
                for plane in range(3)
            )
        self.causal_l1 = None
        self.stacked_matrix = None
        if direct_results:
            # 显式 chunk 交接保护 persistent 共享 L1 tile；两个 AIV 分别发布互不重叠的 32 行。
            operand_pool = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout(
                    (8 * _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
                ),
                depth=1,
            ).next_write()
            self.causal_l1 = tuple(
                tile_slice(
                    operand_pool, (_flash_gdn_grad.CHUNK_SIZE, width), (index, 0)
                )
                for index, width in enumerate((128, 128, 128, 128, 128, 128, 64, 64))
            )
            if fuse_base:
                self.stacked_matrix = tile_slice(
                    operand_pool,
                    (2 * _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
                    (3, 0),
                )
        self.batch_rows = batch_rows
        self.cache_causal_inputs = False
        self.correct_wy_diagonal = batch_rows
        batch_height = _flash_gdn_grad.CHUNK_SIZE // 2
        fp32_capacity = 15 + (3 * batch_height if batch_rows else 0)
        if self.correct_wy_diagonal:
            fp32_capacity += batch_height if resident_dr is None else 0
            fp32_capacity += batch_height if resident_dw is None else 0
        bf16_capacity = 8 + (2 * batch_height if batch_rows else 0)
        split_fp32 = (
            batch_rows
            and not fuse_base
            and resident_dr is None
            and resident_dw is None
            and _flash_gdn_grad._stage_one_split_fp32()
        )
        if split_fp32:
            # gate的小行池与Q/K收尾池独立；容量不变，只增加一个依赖资源。
            fp32_row_pool = _flash_gdn_grad._stage_one_scratch(
                "fp32_rows", dtypes.float32, (15, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            )
            fp32_storage = _flash_gdn_grad._stage_one_scratch(
                "fp32_main",
                dtypes.float32,
                (5 * batch_height, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
            )
        else:
            fp32_storage = _flash_gdn_grad._stage_one_scratch(
                "fp32",
                dtypes.float32,
                (fp32_capacity, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
            )
            fp32_row_pool = fp32_storage[:15, None]
        bf16_storage = _flash_gdn_grad._stage_one_scratch(
            "bf16", dtypes.bfloat16, (bf16_capacity, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
        )
        bf16_row_pool = bf16_storage[:8, None]
        # WY/因果计算结束后，复用其行池存放单贡献者 Q/K 的 32 行输入。
        # 避开前15行；gate 的 bias/参数归约仍会使用这些小行槽。
        self.head_io_pool = None
        if batch_rows and not fuse_base and resident_dr is None and resident_dw is None:
            self.head_io_pool = from_tensor(
                fp32_storage[(0 if split_fp32 else 15) :, None],
                layout=make_layout(
                    (
                        4
                        * (_flash_gdn_grad.CHUNK_SIZE // 2)
                        * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        + 2 * (_flash_gdn_grad.CHUNK_SIZE // 2) * 8,
                    )
                ),
            )
        offset = 0 if split_fp32 else 15
        if self.correct_wy_diagonal:
            residual_v = resident_dr
            if resident_dr is None:
                residual_v = fp32_storage[offset : offset + batch_height, None]
                offset += batch_height
            residual_w = resident_dw
            if resident_dw is None:
                residual_w = fp32_storage[offset : offset + batch_height, None]
                offset += batch_height
            self.wy_diagonal_residual = (residual_v, residual_w)
        if batch_rows:
            self.batch_fp32 = tuple(
                fp32_storage[
                    offset + i * batch_height : offset + (i + 1) * batch_height, None
                ]
                for i in range(3)
            )
            self.batch_bf16 = tuple(
                bf16_storage[8 + i * batch_height : 8 + (i + 1) * batch_height, None]
                for i in range(2)
            )
            self.batch_scalar = _flash_gdn_grad._stage_one_scratch(
                "batch_scalar", dtypes.float32, (1, batch_height)
            ).view(batch_height)
        self.bf16_rows = tuple(
            tile_slice(
                bf16_row_pool, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (index, 0)
            )
            for index in range(8)
        )
        self.fp32_rows = tuple(
            tile_slice(
                fp32_row_pool, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (index, 0)
            )
            for index in range(15)
        )
        scalar_storage = _flash_gdn_grad._stage_one_scratch(
            "scalars", dtypes.float32, (1, 5 * _flash_gdn_grad.CHUNK_SIZE + 16 + 592)
        )
        beta_storage = scalar_storage[None, : 5 * _flash_gdn_grad.CHUNK_SIZE + 16]
        self.beta_values = _flash_gdn_grad._FixedScratchSlot(
            beta_storage[None, : _flash_gdn_grad.CHUNK_SIZE].view(
                _flash_gdn_grad.CHUNK_SIZE
            )
        )
        self.beta_tile = beta_storage[
            None, 2 * _flash_gdn_grad.CHUNK_SIZE : 3 * _flash_gdn_grad.CHUNK_SIZE
        ].view(_flash_gdn_grad.CHUNK_SIZE)
        self.beta_gradient = _flash_gdn_grad._FixedScratchSlot(
            beta_storage[
                None, _flash_gdn_grad.CHUNK_SIZE : 2 * _flash_gdn_grad.CHUNK_SIZE
            ].view(_flash_gdn_grad.CHUNK_SIZE)
        )
        self.fp32_scalars = tuple(
            _flash_gdn_grad._FixedScratchSlot(
                beta_storage[
                    None,
                    3 * _flash_gdn_grad.CHUNK_SIZE + 8 * i : 3
                    * _flash_gdn_grad.CHUNK_SIZE
                    + 8 * i
                    + 1,
                ].view(1)
            )
            for i in range(2)
        )
        self.beta_gradient_sum = beta_storage[
            None,
            3 * _flash_gdn_grad.CHUNK_SIZE + 16 : 4 * _flash_gdn_grad.CHUNK_SIZE + 16,
        ].view(_flash_gdn_grad.CHUNK_SIZE)
        self.partial_beta = beta_storage[
            None,
            4 * _flash_gdn_grad.CHUNK_SIZE + 16 : 5 * _flash_gdn_grad.CHUNK_SIZE + 16,
        ]
        self.bf16_scalars = _flash_gdn_grad._FixedScratchSlot(
            _flash_gdn_grad._stage_one_scratch(
                "low_scalars", dtypes.bfloat16, (1, _flash_gdn_grad.CHUNK_SIZE)
            ).view(_flash_gdn_grad.CHUNK_SIZE)
        )
        # FP32 gate 复用三个 64×64 平面，当前批次结束后才能切换槽位。
        self.value_gradient = _flash_gdn_grad._FixedScratchSlot(
            _flash_gdn_grad._stage_one_scratch(
                "value_gradient",
                dtypes.float32,
                (
                    max(
                        3 * _flash_gdn_grad.CHUNK_SIZE // 2,
                        12 * _flash_gdn_grad.CAUSAL_BATCH_ROWS,
                    ),
                    _flash_gdn_grad.VALUE_DIM,
                ),
            )
        )
        output_rows = (
            2 * _flash_gdn_grad.CHUNK_SIZE
            if direct_results or fuse_base
            else _flash_gdn_grad.CHUNK_SIZE
        )
        self.value_output = _flash_gdn_grad._FixedScratchSlot(
            _flash_gdn_grad._stage_one_scratch(
                "value_output",
                dtypes.bfloat16,
                (output_rows, _flash_gdn_grad.VALUE_DIM),
            )[:output_rows, None]
        )
        # 标量累加器使用同一固定槽位中互不重叠的视图，保持完整字节容量并共用一个 Vector Buffer 编号。
        accumulator_fields = (
            ("terminal_sum", _flash_gdn_grad.LANES),
            ("gate_running", _flash_gdn_grad.D_HALF),
            ("gate_bias_sum", _flash_gdn_grad.D_HALF),
            ("gate_alog_sum", _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH),
            ("gate_task_bias_sum", _flash_gdn_grad.SUPPORTED_HEAD_DIM),
            ("gate_task_alog_sum", _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH),
            ("head_query_sum", _flash_gdn_grad.SUPPORTED_HEAD_DIM),
            ("head_key_sum", _flash_gdn_grad.SUPPORTED_HEAD_DIM),
        )
        accumulator_pool = scalar_storage[None, 5 * _flash_gdn_grad.CHUNK_SIZE + 16 :]
        offset = 0
        for name, width in accumulator_fields:
            setattr(self, name, accumulator_pool[None, offset : offset + width])
            offset += width

        # 输入搬运使用第二组独立小槽；下一张量的MTE2可与上一张量的MTE3重叠。
        # 仅增加24 KiB UB，不增加GM workspace；其他阶段仍使用原有共享槽。
        self.transfer_fp32 = _flash_gdn_grad._stage_one_scratch(
            "transfer_fp32",
            dtypes.float32,
            (
                _flash_gdn_grad.CHUNK_SIZE
                if not fuse_base and not direct_results
                else _flash_gdn_grad.CHUNK_SIZE // 2,
                _flash_gdn_grad.SUPPORTED_HEAD_DIM,
            ),
        )
        self.transfer_bf16 = _flash_gdn_grad._stage_one_scratch(
            "transfer_bf16",
            dtypes.bfloat16,
            (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
        )

    @jit
    def load_causal_cache(self, gm_query, gm_key, gm_gamma, chunk):
        # WY 归约已结束，私有 tile 可复用到因果轮次结束，不增加分配或运算。
        shape = (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
        half_tile = chunk * 2 + get_subblock_id()
        mem_copy(self.batch_bf16[0], tile_slice(gm_query, shape, (half_tile, 0)))
        mem_copy(self.batch_bf16[1], tile_slice(gm_key, shape, (half_tile, 0)))
        _flash_gdn_grad._load_gate_cache(
            self.wy_diagonal_residual[0],
            gm_gamma,
            half_tile * shape[0],
            shape[0],
            shape[1],
            0,
        )

    @jit
    def publish_wy_pair(self, dvb, dest, v_new, start, live, panels, negative_l1=None):
        # 两个 AIV 各负责 32 行，直接把 dvb 和 v_new 打包进因果计算稍后复用的 L1 面板。
        width = _flash_gdn_grad.VALUE_DIM
        shape = (_ROWS_PER_VECTOR, width)
        self._load_chunk_input(self.transfer_fp32, dvb, dest, width, live)
        self._load_chunk_input(self.transfer_bf16, v_new, start, width, live)
        storage = self.value_output.next_write()
        left = from_tensor(storage, layout=make_layout(shape), data_format="nz")
        right = from_tensor(
            storage,
            offset=_ROWS_PER_VECTOR * width * _flash_gdn_grad.BF16_ELEMENT_BYTES,
            layout=make_layout(shape),
            data_format="nz",
        )
        if const_expr(negative_l1 is not None):
            # dvb 只读一次。逆矩阵链使用正值，dkb 先取负再转 BF16，直接送到原有 L1 槽。
            negative = from_tensor(
                self.value_gradient.next_write(),
                dtype=dtypes.bfloat16,
                layout=make_layout(shape),
                data_format="nz",
            )
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for row in range(_ROWS_PER_VECTOR):
                for half in range_constexpr(2):
                    offset = row * width + half * _flash_gdn_grad.LANES
                    gradient = vload(self.transfer_fp32, offset)
                    low = vcast(gradient, dtypes.bfloat16, mask=full)
                    if const_expr(negative_l1 is not None):
                        neg = vcast(
                            vmuls(gradient, -1.0, mask=full), dtypes.bfloat16, mask=full
                        )
                        self._store_nz_half_row(negative, row, half, neg)
                    value = vload_unpack(
                        self.transfer_bf16, offset, unpack_mode=UnpackMode.B16_TO_B32
                    )
                    self._store_nz_half_row(left, row, half, low)
                    self._store_nz_half_row(right, row, half, value)
        if const_expr(negative_l1 is not None):
            mem_copy(negative_l1.partition(dim=0, part_id=get_subblock_id()), negative)
        mem_copy(panels[0].partition(dim=0, part_id=get_subblock_id()), left)
        mem_copy(panels[1].partition(dim=0, part_id=get_subblock_id()), right)

    @jit
    def _store_nz_half_row(self, destination, row, half, low):
        mask, _ = update_mask(_flash_gdn_grad.LANES, elem_bits=16)
        packed = vreinterpret(
            vpack(vreinterpret_lanes(low, dtypes.uint32), dtypes.uint16),
            dtypes.bfloat16,
        )
        offset = (
            row * _flash_gdn_grad.NZ_BLOCK_WIDTH
            + half * _ROWS_PER_VECTOR * _flash_gdn_grad.LANES
        )
        vstore_strided(
            destination,
            offset,
            packed,
            mask,
            block_stride=_ROWS_PER_VECTOR,
            repeat_stride=0,
        )

    @jit
    def load_full_chunk_rows(
        self,
        gm_source,
        source_row,
        gm_destination,
        destination_row,
        width: Constexpr[int],
        cast_bf16: Constexpr[bool] = False,
        wy_residual: Constexpr[int] = _WY_NO_RESIDUAL,
        valid_rows: dtypes.int64 = _ROWS_PER_VECTOR,
        resident=None,
        transfer_slot: Constexpr[int] = 0,
    ):
        """每个 AIV 复制半块内的有效行，保留 stride 并清零尾部。"""
        rows = _ROWS_PER_VECTOR
        if const_expr(gm_source.dtype == dtypes.bfloat16):
            write = from_tensor(
                (
                    self.transfer_bf16
                    if transfer_slot
                    else self.value_output.next_write()
                ),
                layout=make_layout((rows, width)),
            )
            self._load_chunk_input(write, gm_source, source_row, width, valid_rows)
            read = from_tensor(
                (
                    self.transfer_bf16
                    if transfer_slot
                    else self.value_output.next_read()
                ),
                layout=make_layout((rows, width)),
            )
            mem_copy(
                tile_slice(gm_destination, (rows, width), (destination_row // rows, 0)),
                read,
            )
        else:
            if const_expr(resident is None):
                write = from_tensor(
                    (
                        self.transfer_fp32
                        if transfer_slot
                        else self.value_gradient.next_write()
                    ),
                    layout=make_layout((rows, width)),
                )
                if const_expr(wy_residual == _WY_LOAD_ENTRY_STATE):
                    mem_copy(
                        write,
                        tile_slice(gm_source, (rows, width), (source_row // rows, 0)),
                    )
                else:
                    self._load_chunk_input(
                        write, gm_source, source_row, width, valid_rows
                    )
                read = from_tensor(
                    (
                        self.transfer_fp32
                        if transfer_slot
                        else self.value_gradient.next_read()
                    ),
                    layout=make_layout((rows, width)),
                )
            else:
                read = resident
            if const_expr(cast_bf16):
                output = from_tensor(
                    (
                        self.transfer_bf16
                        if transfer_slot
                        else self.value_output.next_write()
                    ),
                    layout=make_layout((rows, width)),
                )
                with vf(mode="simd"):
                    mask = create_mask(pattern="all")
                    for lane_block in range(rows * width // _flash_gdn_grad.LANES):
                        offset = lane_block * _flash_gdn_grad.LANES
                        value = vload(read, offset)
                        if const_expr(wy_residual == _WY_NEGATE_BEFORE_CAST):
                            value = vmuls(value, -1.0, mask=mask)
                        low = vcast(value, dtypes.bfloat16, mask=mask)
                        if const_expr(self.correct_wy_diagonal and wy_residual >= 0):
                            restored = vcast(low, dtypes.float32, mask=mask)
                            vstore(
                                self.wy_diagonal_residual[wy_residual],
                                offset,
                                vsub(value, restored, mask=mask),
                                mask,
                            )
                        vstore_pack(
                            output,
                            offset,
                            low,
                            mask,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                    if const_expr(self.correct_wy_diagonal and wy_residual >= 0):
                        vmem_bar("vst_vld")
                result = from_tensor(
                    (
                        self.transfer_bf16
                        if transfer_slot
                        else self.value_output.next_read()
                    ),
                    layout=make_layout((rows, width)),
                )
            else:
                result = read
            mem_copy(
                tile_slice(gm_destination, (rows, width), (destination_row // rows, 0)),
                result,
            )

    @jit
    def _load_chunk_input(
        self, write, gm_source, source_row, width: Constexpr[int], valid_rows
    ):
        rows = _flash_gdn_grad.CHUNK_SIZE // 2
        if const_expr(gm_source.shape[-1] == 1 and width > 1):
            _flash_gdn_grad._load_scalar_gate(
                write, gm_source, source_row, valid_rows, rows, width
            )
        else:
            self._load_channel_chunk_input(
                write, gm_source, source_row, width, valid_rows
            )

    @jit
    def _load_channel_chunk_input(
        self, write, gm_source, source_row, width: Constexpr[int], valid_rows
    ):
        rows = _flash_gdn_grad.CHUNK_SIZE // 2
        if valid_rows > 0:
            if const_expr(gm_source.rank == 4):
                window = gm_source[
                    None, None, source_row : source_row + valid_rows, None
                ]
            else:
                window = gm_source[source_row : source_row + valid_rows, None]
            source = tile_slice(window, (rows, width), (0, 0))
            if valid_rows == rows:
                mem_copy(write, source)
            else:
                _flash_gdn_grad._load_zero_padded(write, source[:valid_rows, None])
        else:
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                zero = vdups(0.0, dtypes.float32, mask=full)
                for lane_block in range(rows * width // _flash_gdn_grad.LANES):
                    if const_expr(gm_source.dtype == dtypes.bfloat16):
                        low = vcast(zero, dtypes.bfloat16, mask=full)
                        vstore_pack(
                            write,
                            lane_block * _flash_gdn_grad.LANES,
                            low,
                            full,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                    else:
                        vstore(write, lane_block * _flash_gdn_grad.LANES, zero, full)

    @jit
    def load_beta_window(
        self, gm_source, source_row, gm_destination, chunk, valid_rows
    ):
        window = gm_source[None, None, source_row : source_row + valid_rows, None]
        source = tile_slice(window, (_flash_gdn_grad.CHUNK_SIZE, 1), (0, 0))[
            :valid_rows, None
        ]
        output = self.beta_values.next_write()
        if const_expr(gm_source.dtype == dtypes.float32):
            _flash_gdn_grad._load_zero_padded(
                output.view(1, _flash_gdn_grad.CHUNK_SIZE), source.permute((1, 0))
            )
        else:
            _flash_gdn_grad._load_zero_padded(
                self.bf16_scalars.next_write().view(1, _flash_gdn_grad.CHUNK_SIZE),
                source.permute((1, 0)),
            )
            low = self.bf16_scalars.next_read()
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                value = vcast(
                    vload_unpack(low, 0, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=full,
                )
                vstore(output, 0, value, full)
        mem_copy(
            tile_slice(gm_destination, (_flash_gdn_grad.CHUNK_SIZE,), (chunk,)),
            self.beta_values.next_read(),
        )

    @jit
    def store_beta_window(
        self, gm_source, chunk, gm_destination, destination_row, valid_rows
    ):
        if const_expr(gm_source.dtype == dtypes.float32):
            channel = self.beta_gradient
        else:
            channel = self.bf16_scalars
        mem_copy(
            channel.next_write(),
            tile_slice(gm_source, (_flash_gdn_grad.CHUNK_SIZE,), (chunk,)),
        )
        packed = channel.next_read()
        if gm_destination.physical_layout.stride[-2] == 1:
            destination = gm_destination.view(gm_destination.shape[-2])
            mem_copy(
                destination[destination_row : destination_row + valid_rows,],
                packed[:valid_rows,],
            )
        else:
            for row in range(valid_rows):
                self.store_beta_scalar(
                    gm_source,
                    chunk * _flash_gdn_grad.CHUNK_SIZE + row,
                    gm_destination,
                    destination_row + row,
                )

    @jit
    def load_fp32_row(
        self,
        gm_source,
        source_row,
        gm_destination,
        destination_row,
        valid,
        width: Constexpr[int],
        channel_index: Constexpr[int] = 0,
    ):
        row = tile_slice(self.fp32_rows[channel_index], (1, width), (0, 0))
        if valid:
            mem_copy(row, tile_slice(gm_source, (1, width), (source_row, 0)))
        else:
            self._zero_fp32_row(row, width)
        mem_copy(
            tile_slice(gm_destination, (1, width), (destination_row, 0)),
            tile_slice(self.fp32_rows[channel_index], (1, width), (0, 0)),
        )

    @jit
    def zero_output_row(self, gm_destination, destination_row):
        if const_expr(gm_destination.dtype == dtypes.float32):
            channel = self.fp32_rows[0]
            self._zero_fp32_row(channel, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
        else:
            channel = self.bf16_rows[0]
            self._zero_bf16_row(channel, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
        mem_copy(
            tile_slice(
                gm_destination,
                (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                (destination_row, 0),
            ),
            channel,
        )

    @jit
    def store_contiguous_beta_chunk(
        self, gm_source, chunk, gm_destination, destination_row
    ):
        """按原输出 dtype 写入 64 个 beta 梯度。"""
        if const_expr(gm_source.dtype == dtypes.float32):
            channel = self.beta_gradient
        else:
            channel = self.bf16_scalars
        mem_copy(
            channel.next_write(),
            tile_slice(gm_source, (_flash_gdn_grad.CHUNK_SIZE,), (chunk,)),
        )
        mem_copy(
            tile_slice(
                gm_destination.view(gm_destination.shape[-2])[
                    destination_row : destination_row + _flash_gdn_grad.CHUNK_SIZE,
                ],
                (_flash_gdn_grad.CHUNK_SIZE,),
                (0,),
            ),
            channel.next_read(),
        )

    @jit
    def store_beta_scalar(self, gm_source, source_row, gm_destination, destination_row):
        if const_expr(gm_source.dtype == dtypes.float32):
            channel = self.beta_gradient
        else:
            channel = self.bf16_scalars
        scalar = tile_slice(channel.next_write(), (1,), (0,))
        mem_copy(scalar, tile_slice(gm_source, (1,), (source_row,)))
        mem_copy(
            tile_slice(gm_destination, (1,), (destination_row,)),
            tile_slice(channel.next_read(), (1,), (0,)),
        )

    @jit
    def zero_beta_scalar(self, gm_destination, destination_row):
        if const_expr(gm_destination.dtype == dtypes.float32):
            channel = self.beta_gradient
            self._zero_fp32_row(tile_slice(channel.next_write(), (1,), (0,)), 1)
        else:
            channel = self.bf16_scalars
            self._zero_bf16_row(tile_slice(channel.next_write(), (1,), (0,)), 1)
        mem_copy(
            tile_slice(gm_destination, (1,), (destination_row,)),
            tile_slice(channel.next_read(), (1,), (0,)),
        )

    @jit
    def load_contiguous_beta_chunk(self, gm_source, source_row, gm_destination, chunk):
        """整段加载连续 beta 向量，避免 64 次标量 DMA。"""
        # SDK 的保留索引切片会保留前导单元素轴；调用方约束保证 tile 恰好包含 64 个连续标量。
        source = _flash_gdn_grad._full_token_tile(gm_source, source_row, 1).view(
            _flash_gdn_grad.CHUNK_SIZE
        )
        output = self.beta_values.next_write()
        if const_expr(gm_source.dtype == dtypes.float32):
            mem_copy(output, source)
        else:
            mem_copy(self.bf16_scalars.next_write(), source)
            low = self.bf16_scalars.next_read()
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                value = vcast(
                    vload_unpack(low, 0, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=full,
                )
                vstore(output, 0, value, full)
        mem_copy(
            tile_slice(gm_destination, (_flash_gdn_grad.CHUNK_SIZE,), (chunk,)),
            self.beta_values.next_read(),
        )

    @jit
    def load_strided_beta_chunk(self, gm_source, source_row, gm_destination, chunk):
        """DMA 时收集带 stride 的 beta 列，仅在需要时转换 dtype。"""
        source = _flash_gdn_grad._full_token_tile(gm_source, source_row, 1)
        output = self.beta_values.next_write()
        if const_expr(gm_source.dtype == dtypes.float32):
            mem_copy(
                output.view(1, _flash_gdn_grad.CHUNK_SIZE),
                source.permute((1, 0)),
                options=copy_options(engine="nddma"),
            )
        else:
            mem_copy(
                self.bf16_scalars.next_write().view(1, _flash_gdn_grad.CHUNK_SIZE),
                source.permute((1, 0)),
                options=copy_options(engine="nddma"),
            )
            read = self.bf16_scalars.next_read()
            with vf(mode="simd"):
                mask = create_mask(pattern="all")
                value = vcast(
                    vload_unpack(read, 0, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=mask,
                )
                vstore(output, 0, value, mask)
        mem_copy(
            tile_slice(gm_destination, (_flash_gdn_grad.CHUNK_SIZE,), (chunk,)),
            self.beta_values.next_read(),
        )

    @jit
    def _zero_bf16_row(self, row, width: Constexpr[int]):
        with vf(mode="simd"):
            mask, _ = update_mask(width, elem_bits=16)
            vstore(row, 0, vdups(0.0, dtypes.bfloat16, mask=mask), mask)

    @jit
    def _zero_fp32_row(self, row, width: Constexpr[int]):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=mask)
            for half in range_constexpr(width // _flash_gdn_grad.LANES):
                vstore(row, half * _flash_gdn_grad.LANES, zero, mask)
            if const_expr(width % _flash_gdn_grad.LANES):
                tail_mask, _ = update_mask(width % _flash_gdn_grad.LANES, elem_bits=32)
                vstore(
                    row,
                    (width // _flash_gdn_grad.LANES) * _flash_gdn_grad.LANES,
                    zero,
                    tail_mask,
                )

    @jit
    def begin_gate_chunk(self):
        with vf(mode="simd"):
            mask, _ = update_mask(
                _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH, elem_bits=32
            )
            vstore(self.gate_alog_sum, 0, vdups(0.0, dtypes.float32, mask=mask), mask)

    @jit
    def begin_gate_task(self):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=mask)
            for half in range(2):
                vstore(
                    self.gate_task_bias_sum, half * _flash_gdn_grad.D_HALF, zero, mask
                )
            scalar_mask, _ = update_mask(
                _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH, elem_bits=32
            )
            vstore(
                self.gate_task_alog_sum,
                0,
                vdups(0.0, dtypes.float32, mask=scalar_mask),
                scalar_mask,
            )

    @jit
    def begin_gate_task_chunk(self):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=mask)
            scalar_mask, _ = update_mask(
                _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH, elem_bits=32
            )
            vstore(self.gate_running, 0, zero, mask)
            vstore(self.gate_bias_sum, 0, zero, mask)
            vstore(
                self.gate_alog_sum,
                0,
                vdups(0.0, dtypes.float32, mask=scalar_mask),
                scalar_mask,
            )

    @jit
    def reduce_gate_bias(self):
        # 当前半区已完成逆扫，直接把通道归约为标量，复用原行的前 8 个 FP32 作为对齐传输区。
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            one, _ = update_mask(1, elem_bits=32)
            lanes, _ = update_mask(
                _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH, elem_bits=32
            )
            subtotal = vreduce_sum(vload(self.gate_bias_sum, 0), mask=full)
            zeros = vdups(0.0, dtypes.float32, mask=full)
            vstore(
                self.gate_bias_sum, 0, vselect(subtotal, zeros, cond_mask=one), lanes
            )

    @jit
    def accumulate_gate_chunk(self, half):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            offset = half * _flash_gdn_grad.D_HALF
            vmem_bar("vst_vld")
            vstore(
                self.gate_task_bias_sum,
                offset,
                vadd(
                    vload(self.gate_task_bias_sum, offset),
                    vload(self.gate_bias_sum, 0),
                    mask=mask,
                ),
                mask,
            )
            scalar_mask, _ = update_mask(
                _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH, elem_bits=32
            )
            vstore(
                self.gate_task_alog_sum,
                0,
                vadd(
                    vload(self.gate_task_alog_sum, 0),
                    vload(self.gate_alog_sum, 0),
                    mask=scalar_mask,
                ),
                scalar_mask,
            )

    @jit
    def finish_gate_task_atomic(
        self,
        gm_public_dA,
        gm_public_dBias,
        value_head,
        has_bias: dtypes.int64,
        store_alog: Constexpr[bool] = True,
    ):
        # 每个 AIV 独立累加 dA_log 和 dBias，最后按 AIV 编号归约。
        parameter_row = _flash_gdn_grad._gate_parameter_row(gm_public_dA, value_head)
        if has_bias:
            # dBias 是每 value head 的标量；归约当前 AIV 的 feature 半区后，在对齐传输行中发布一个标量。
            with vf(mode="simd"):
                transfer_mask, _ = update_mask(
                    _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH, elem_bits=32
                )
                vstore(
                    self.fp32_rows[0],
                    0,
                    vdups(0.0, dtypes.float32, mask=transfer_mask),
                    transfer_mask,
                )
            for half in range(get_subblock_id(), 2, get_subblock_dim()):
                with vf(mode="simd"):
                    full = create_mask(pattern="all")
                    scalar, _ = update_mask(1, elem_bits=32)
                    subtotal = vreduce_sum(
                        vload(self.gate_task_bias_sum, half * _flash_gdn_grad.D_HALF),
                        mask=full,
                    )
                    total = vadd(
                        vload_broadcast(self.fp32_rows[0], 0),
                        subtotal,
                        mask=scalar,
                    )
                    vstore_first(self.fp32_rows[0], 0, total)
            mem_copy(
                tile_slice(
                    gm_public_dBias,
                    (1, _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH),
                    (parameter_row, 0),
                ),
                tile_slice(
                    self.fp32_rows[0],
                    (1, _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH),
                    (0, 0),
                ),
                options=copy_options(atomic_add=True),
            )
        if const_expr(store_alog):
            mem_copy(
                tile_slice(
                    self.fp32_rows[0],
                    (1, _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH),
                    (0, 0),
                ),
                self.gate_task_alog_sum,
            )
            mem_copy(
                tile_slice(
                    gm_public_dA,
                    (1, _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH),
                    (parameter_row, 0),
                ),
                tile_slice(
                    self.fp32_rows[0],
                    (1, _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH),
                    (0, 0),
                ),
                options=copy_options(atomic_add=True),
            )

    @jit
    def begin_gate_half(self):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=mask)
            vstore(self.gate_running, 0, zero, mask)
            vstore(self.gate_bias_sum, 0, zero, mask)

    @jit
    def gate_row(
        self,
        gm_d_gate_base,
        gm_d_gate_pair,
        gm_raw_gate,
        gm_dt_bias,
        gm_public_d_gate,
        flat_row,
        raw_row,
        raw_half,
        raw_head,
        alog,
        fused: dtypes.int64,
        has_bias: dtypes.int64,
        softplus: dtypes.int64,
        lower_bound: dtypes.float32,
    ):
        # 按 token 倒序累计 d_g_cumsum，得到当前步的 gate 梯度。
        mem_copy(
            tile_slice(self.fp32_rows[0], (1, _flash_gdn_grad.D_HALF), (0, 0)),
            tile_slice(
                gm_d_gate_base, (1, _flash_gdn_grad.D_HALF), (flat_row, raw_half)
            ),
        )
        mem_copy(
            tile_slice(self.fp32_rows[1], (1, _flash_gdn_grad.D_HALF), (0, 0)),
            tile_slice(
                gm_d_gate_pair, (1, _flash_gdn_grad.D_HALF), (flat_row, raw_half)
            ),
        )
        if const_expr(gm_raw_gate.dtype == dtypes.float32):
            if fused:
                _flash_gdn_grad._load_scalar_gate(
                    tile_slice(self.fp32_rows[3], (1, _flash_gdn_grad.D_HALF), (0, 0)),
                    gm_raw_gate,
                    raw_row,
                    1,
                    1,
                    _flash_gdn_grad.D_HALF,
                )
            else:
                self._zero_fp32_row(self.fp32_rows[3], _flash_gdn_grad.D_HALF)
            raw = self.fp32_rows[3]
        else:
            if fused:
                _flash_gdn_grad._load_scalar_gate(
                    tile_slice(self.bf16_rows[0], (1, _flash_gdn_grad.D_HALF), (0, 0)),
                    gm_raw_gate,
                    raw_row,
                    1,
                    1,
                    _flash_gdn_grad.D_HALF,
                )
            else:
                self._zero_bf16_row(self.bf16_rows[0], _flash_gdn_grad.D_HALF)
            raw = self.bf16_rows[0]
        if fused and has_bias:
            _flash_gdn_grad._load_scalar_gate(
                tile_slice(self.fp32_rows[2], (1, _flash_gdn_grad.D_HALF), (0, 0)),
                gm_dt_bias,
                raw_head,
                1,
                1,
                _flash_gdn_grad.D_HALF,
            )
        else:
            self._zero_fp32_row(self.fp32_rows[2], _flash_gdn_grad.D_HALF)
        if const_expr(gm_public_d_gate.dtype == dtypes.float32):
            output_channel = self.fp32_rows[4]
        else:
            output_channel = self.bf16_rows[1]
        self._compute_gate_row(
            self.fp32_rows[0],
            self.fp32_rows[1],
            raw,
            self.fp32_rows[2],
            output_channel,
            alog,
            fused,
            softplus,
            lower_bound,
        )
        _flash_gdn_grad._store_scalar_gate(
            gm_public_d_gate, output_channel, raw_row, 1, 1
        )

    @jit
    def gate_full_chunk(
        self,
        gm_d_gate_base,
        gm_d_gate_pair,
        gm_raw_gate,
        gm_dt_bias,
        gm_public_d_gate,
        flat_chunk,
        raw_row_start,
        raw_half,
        raw_head,
        alog,
        has_bias: dtypes.int64,
        softplus: dtypes.int64,
        lower_bound: dtypes.float32,
        head_prefetch=None,
    ):
        """批量处理 gate 行，保持 FP32 逆序递推不变。"""
        # FP32 gate 复用 value_gradient 的第三个平面，BF16 gate 复用 value_output。
        if const_expr(head_prefetch is not None):
            bias_value = 0.0
            if has_bias:
                bias_value = gm_dt_bias[raw_head, 0]
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                vstore(
                    self.fp32_rows[2],
                    0,
                    vdups(bias_value, dtypes.float32, mask=full),
                    full,
                )
        elif has_bias:
            _flash_gdn_grad._load_scalar_gate(
                tile_slice(self.fp32_rows[2], (1, _flash_gdn_grad.D_HALF), (0, 0)),
                gm_dt_bias,
                raw_head,
                1,
                1,
                _flash_gdn_grad.D_HALF,
            )
        else:
            self._zero_fp32_row(self.fp32_rows[2], _flash_gdn_grad.D_HALF)
        bias = self.fp32_rows[2]
        groups = _flash_gdn_grad.CHUNK_SIZE // _flash_gdn_grad.GATE_BATCH_ROWS
        shape = (_flash_gdn_grad.GATE_BATCH_ROWS, _flash_gdn_grad.D_HALF)
        for reverse_group in range(groups):
            group = groups - reverse_group - 1
            flat_tile = flat_chunk * groups + group
            raw_row = raw_row_start + group * _flash_gdn_grad.GATE_BATCH_ROWS
            fp_write = self.value_gradient.next_write()
            if const_expr(not self.fuse_base):
                mem_copy(
                    from_tensor(fp_write, layout=make_layout(shape)),
                    tile_slice(gm_d_gate_base, shape, (flat_tile, raw_half)),
                )
            mem_copy(
                from_tensor(
                    fp_write,
                    offset=_flash_gdn_grad.GATE_BATCH_ROWS
                    * _flash_gdn_grad.D_HALF
                    * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                    layout=make_layout(shape),
                ),
                tile_slice(gm_d_gate_pair, shape, (flat_tile, raw_half)),
            )
            low_write = self.value_output.next_write()
            if const_expr(head_prefetch is not None):
                # 完整块会覆盖全部 64 个 gate，直接按 token 步长取数。
                packed_layout = make_layout((1, _flash_gdn_grad.GATE_BATCH_ROWS))
                if const_expr(gm_raw_gate.dtype == dtypes.float32):
                    raw_dst = from_tensor(
                        fp_write,
                        offset=2
                        * _flash_gdn_grad.GATE_BATCH_ROWS
                        * _flash_gdn_grad.D_HALF
                        * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                        layout=packed_layout,
                    )
                else:
                    raw_dst = from_tensor(low_write, layout=packed_layout)
                raw_src = from_tensor(
                    gm_raw_gate,
                    layout=make_layout(
                        (gm_raw_gate.shape[-2], 1),
                        stride=(gm_raw_gate.physical_layout.stride[-2], 1),
                    ),
                )
                window = raw_src[
                    raw_row : raw_row + _flash_gdn_grad.GATE_BATCH_ROWS, None
                ]
                mem_copy(
                    raw_dst,
                    window.permute((1, 0)),
                    options=copy_options(engine="nddma"),
                )
            elif const_expr(gm_raw_gate.dtype == dtypes.float32):
                _flash_gdn_grad._load_scalar_gate(
                    from_tensor(
                        fp_write,
                        offset=2
                        * _flash_gdn_grad.GATE_BATCH_ROWS
                        * _flash_gdn_grad.D_HALF
                        * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                        layout=make_layout(shape),
                    ),
                    gm_raw_gate,
                    raw_row,
                    _flash_gdn_grad.GATE_BATCH_ROWS,
                    _flash_gdn_grad.GATE_BATCH_ROWS,
                    _flash_gdn_grad.D_HALF,
                    broadcast=False,
                )
            else:
                _flash_gdn_grad._load_scalar_gate(
                    from_tensor(low_write, layout=make_layout(shape)),
                    gm_raw_gate,
                    raw_row,
                    _flash_gdn_grad.GATE_BATCH_ROWS,
                    _flash_gdn_grad.GATE_BATCH_ROWS,
                    _flash_gdn_grad.D_HALF,
                    broadcast=False,
                )
            fp_read = self.value_gradient.next_read()
            low_read = self.value_output.next_read()
            base = from_tensor(fp_read, layout=make_layout(shape))
            pair = from_tensor(
                fp_read,
                offset=_flash_gdn_grad.GATE_BATCH_ROWS
                * _flash_gdn_grad.D_HALF
                * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                layout=make_layout(shape),
            )
            if const_expr(gm_raw_gate.dtype == dtypes.float32):
                raw = from_tensor(
                    fp_read,
                    offset=2
                    * _flash_gdn_grad.GATE_BATCH_ROWS
                    * _flash_gdn_grad.D_HALF
                    * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                    layout=make_layout(shape),
                )
            else:
                raw = from_tensor(low_read, layout=make_layout(shape))
            # 完整块逆扫前已一次读完原始 gate。复用同一 UB 槽保存 64 个 FP32 通道和。
            packed = const_expr(
                head_prefetch is not None and gm_public_d_gate.dtype == dtypes.float32
            )
            if const_expr(packed):
                compact = make_layout((_flash_gdn_grad.GATE_BATCH_ROWS,))
                output = from_tensor(
                    low_read,
                    dtype=dtypes.float32,
                    layout=compact,
                    physical_layout=compact,
                )
            elif const_expr(gm_public_d_gate.dtype == dtypes.float32):
                # 每行原始值完成导数计算后即可复用。
                if const_expr(gm_raw_gate.dtype == dtypes.float32):
                    output = raw
                else:
                    output = base
            else:
                output = from_tensor(
                    low_read,
                    offset=_flash_gdn_grad.GATE_BATCH_ROWS
                    * _flash_gdn_grad.D_HALF
                    * _flash_gdn_grad.BF16_ELEMENT_BYTES,
                    layout=make_layout(shape),
                )
            # 保持 token 63..0 的逆序和逐行 FP32 归约，当前批量的 gate 与参数累计值保存在寄存器。
            self._compute_gate_batch(
                base, pair, raw, bias, output, alog, True, softplus, lower_bound
            )
            if const_expr(head_prefetch is not None):
                if head_prefetch.enabled:
                    head_prefetch.load()
            if const_expr(packed):
                # 内部 dg 按 head 连续存放，每个 AIV 只发布 64 个有效的 FP32 标量。
                rows = _flash_gdn_grad.GATE_BATCH_ROWS
                target = gm_public_d_gate.view(gm_public_d_gate.shape[-2])[
                    raw_row : raw_row + rows,
                ]
                mem_copy(
                    tile_slice(target, (rows,), (0,)),
                    output,
                    options=copy_options(atomic_add=True),
                )
            else:
                _flash_gdn_grad._store_scalar_gate(
                    gm_public_d_gate,
                    output,
                    raw_row,
                    _flash_gdn_grad.GATE_BATCH_ROWS,
                    _flash_gdn_grad.GATE_BATCH_ROWS,
                )

    @jit
    def _compute_gate_batch(
        self,
        base,
        pair,
        raw,
        bias,
        out,
        alog,
        fused: dtypes.int64,
        softplus: dtypes.int64,
        lower_bound: dtypes.float32,
    ):
        # 运行时开关在 VF 边界外的标量侧解析。
        if fused:
            if softplus:
                self._compute_gate_batch_constexpr(
                    base,
                    pair,
                    raw,
                    bias,
                    out,
                    alog,
                    True,
                    True,
                    lower_bound,
                )
            else:
                self._compute_gate_batch_constexpr(
                    base,
                    pair,
                    raw,
                    bias,
                    out,
                    alog,
                    True,
                    False,
                    lower_bound,
                )
        else:
            if softplus:
                self._compute_gate_batch_constexpr(
                    base,
                    pair,
                    raw,
                    bias,
                    out,
                    alog,
                    False,
                    True,
                    lower_bound,
                )
            else:
                self._compute_gate_batch_constexpr(
                    base,
                    pair,
                    raw,
                    bias,
                    out,
                    alog,
                    False,
                    False,
                    lower_bound,
                )

    @jit
    def _compute_gate_batch_constexpr(
        self,
        base,
        pair,
        raw,
        bias,
        out,
        alog,
        fused: Constexpr[bool],
        softplus: Constexpr[bool],
        lower_bound: dtypes.float32,
    ):
        # base 已并入 pair 时，逆扫只累加 pair，避免重复计入。
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            vmem_bar("vst_vld")
            running = vload(self.gate_running, 0)
            bias_sum = vload(self.gate_bias_sum, 0)
            scalar_mask, _ = update_mask(1, elem_bits=32)
            alog_sum = vload_broadcast(self.gate_alog_sum, 0)
            alpha = vexp(vdups(alog, dtypes.float32, mask=mask), mask=mask)
            if const_expr(fused):
                # 激活函数只依赖每个 token 的标量 gate；沿 token 维并行计算一次。
                # 两个已释放的行槽保存导数系数，逆序扫描仍按原 feature 顺序累加。
                factor = self.fp32_rows[4]
                alog_factor = self.fp32_rows[5]
                packed_raw = from_tensor(
                    raw, layout=make_layout((1, _flash_gdn_grad.GATE_BATCH_ROWS))
                )
                if const_expr(raw.dtype == dtypes.float32):
                    raw32 = vload(packed_raw, 0)
                else:
                    raw32 = vcast(
                        vload_unpack(packed_raw, 0, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=mask,
                    )
                pre = vadd(raw32, vload(bias, 0), mask=mask)
                x = vmul(alpha, pre, mask=mask)
                if const_expr(softplus):
                    x = pre
                negative = vmins(x, 0.0, mask=mask)
                positive = vmaxs(x, 0.0, mask=mask)
                tiny_exp = vexp(vsub(negative, positive, mask=mask), mask=mask)
                sigmoid = vdiv(
                    vselect(
                        tiny_exp,
                        vdups(1.0, dtypes.float32, mask=mask),
                        cond_mask=vlts(x, 0.0, mask=mask),
                    ),
                    vadds(tiny_exp, 1.0, mask=mask),
                    mask=mask,
                )
                if const_expr(softplus):
                    # 将负号提前到逐 token 系数上，避免逆扫中每个通道再取负。
                    negative_alpha = vmuls(alpha, -1.0, mask=mask)
                    derivative = vmul(negative_alpha, sigmoid, mask=mask)
                    softplus_value = vadd(
                        positive,
                        vlog(vadds(tiny_exp, 1.0, mask=mask), mask=mask),
                        mask=mask,
                    )
                    parameter = vmul(negative_alpha, softplus_value, mask=mask)
                else:
                    one_minus = vadds(vmuls(sigmoid, -1.0, mask=mask), 1.0, mask=mask)
                    derivative = vmul(sigmoid, one_minus, mask=mask)
                    parameter = x
                vstore(factor, 0, derivative, mask)
                vstore(alog_factor, 0, parameter, mask)
                vmem_bar("vst_vld")
            for reverse_row in range(_flash_gdn_grad.GATE_BATCH_ROWS):
                offset = (
                    _flash_gdn_grad.GATE_BATCH_ROWS - reverse_row - 1
                ) * _flash_gdn_grad.D_HALF
                if const_expr(self.fuse_base):
                    # 前缀和的反向是后缀和。
                    step = vadd(running, vload(pair, offset), mask=mask)
                else:
                    step = vadd(
                        running,
                        vadd(vload(base, offset), vload(pair, offset), mask=mask),
                        mask=mask,
                    )
                running = step
                grad = step
                if const_expr(fused):
                    row = _flash_gdn_grad.GATE_BATCH_ROWS - reverse_row - 1
                    derivative = vload_broadcast(factor, row)
                    parameter = vload_broadcast(alog_factor, row)
                    if const_expr(softplus):
                        # dg = -step * exp(A_log) * sigmoid(g + dt_bias)。
                        grad = vmul(step, derivative, mask=mask)
                        # dA_log 按 head 累加 step * effective_gate。
                        dA_channel = vmul(step, parameter, mask=mask)
                    else:
                        dz = vmuls(
                            vmul(step, derivative, mask=mask), lower_bound, mask=mask
                        )
                        grad = vmul(alpha, dz, mask=mask)
                        dA_channel = vmul(dz, parameter, mask=mask)
                    bias_sum = vadd(bias_sum, grad, mask=mask)
                    scalar = vreduce_sum(dA_channel, mask=mask)
                    alog_sum = vadd(alog_sum, scalar, mask=scalar_mask)
                if const_expr(out.rank == 1):
                    # 一维输出对应 persistent 完整块，直接写每个 token 的通道和。
                    index = _flash_gdn_grad.GATE_BATCH_ROWS - reverse_row - 1
                    vstore_first(out, index, vreduce_sum(grad, mask=mask))
                elif const_expr(out.dtype == dtypes.float32):
                    vstore(out, offset, grad, mask)
                else:
                    vstore_pack(
                        out,
                        offset,
                        vcast(grad, dtypes.bfloat16, mask=mask),
                        mask,
                        pack_mode=PackMode.B32_TO_B16,
                    )
            vstore(self.gate_running, 0, running, mask)
            if const_expr(fused):
                vstore(self.gate_bias_sum, 0, bias_sum, mask)
                vstore_first(self.gate_alog_sum, 0, alog_sum)

    @jit
    def _compute_gate_row(
        self,
        base,
        pair,
        raw,
        bias,
        out,
        alog,
        fused: dtypes.int64,
        softplus: dtypes.int64,
        lower_bound: dtypes.float32,
    ):
        # 运行时开关在 VF 边界外的标量侧解析。
        if fused:
            if softplus:
                self._compute_gate_row_constexpr(
                    base,
                    pair,
                    raw,
                    bias,
                    out,
                    alog,
                    True,
                    True,
                    lower_bound,
                )
            else:
                self._compute_gate_row_constexpr(
                    base,
                    pair,
                    raw,
                    bias,
                    out,
                    alog,
                    True,
                    False,
                    lower_bound,
                )
        else:
            if softplus:
                self._compute_gate_row_constexpr(
                    base,
                    pair,
                    raw,
                    bias,
                    out,
                    alog,
                    False,
                    True,
                    lower_bound,
                )
            else:
                self._compute_gate_row_constexpr(
                    base,
                    pair,
                    raw,
                    bias,
                    out,
                    alog,
                    False,
                    False,
                    lower_bound,
                )

    @jit
    def _compute_gate_row_constexpr(
        self,
        base,
        pair,
        raw,
        bias,
        out,
        alog,
        fused: Constexpr[bool],
        softplus: Constexpr[bool],
        lower_bound: dtypes.float32,
    ):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            vmem_bar("vst_vld")
            # 先合并当前行的 base 和 pair，再应用激活函数的导数。
            step = vadd(
                vload(self.gate_running, 0),
                vadd(vload(base, 0), vload(pair, 0), mask=mask),
                mask=mask,
            )
            vstore(self.gate_running, 0, step, mask)
            grad = step
            if const_expr(fused):
                if const_expr(raw.dtype == dtypes.float32):
                    raw32 = vload(raw, 0)
                else:
                    raw32 = vcast(
                        vload_unpack(raw, 0, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=mask,
                    )
                pre = vadd(raw32, vload(bias, 0), mask=mask)
                alpha = vexp(vdups(alog, dtypes.float32, mask=mask), mask=mask)
                x = vmul(alpha, pre, mask=mask)
                if const_expr(softplus):
                    x = pre
                negative = vmins(x, 0.0, mask=mask)
                positive = vmaxs(x, 0.0, mask=mask)
                tiny_exp = vexp(vsub(negative, positive, mask=mask), mask=mask)
                sigmoid = vdiv(
                    vselect(
                        tiny_exp,
                        vdups(1.0, dtypes.float32, mask=mask),
                        cond_mask=vlts(x, 0.0, mask=mask),
                    ),
                    vadds(tiny_exp, 1.0, mask=mask),
                    mask=mask,
                )
                one_minus = vadds(vmuls(sigmoid, -1.0, mask=mask), 1.0, mask=mask)
                dz = vmuls(
                    vmul(step, vmul(sigmoid, one_minus, mask=mask), mask=mask),
                    lower_bound,
                    mask=mask,
                )
                grad = vmul(alpha, dz, mask=mask)
                dA_channel = vmul(dz, x, mask=mask)
                if const_expr(softplus):
                    grad = vmuls(
                        vmul(step, vmul(alpha, sigmoid, mask=mask), mask=mask),
                        -1.0,
                        mask=mask,
                    )
                    softplus_value = vadd(
                        positive,
                        vlog(vadds(tiny_exp, 1.0, mask=mask), mask=mask),
                        mask=mask,
                    )
                    dA_channel = vmuls(
                        vmul(step, vmul(alpha, softplus_value, mask=mask), mask=mask),
                        -1.0,
                        mask=mask,
                    )
                vstore(
                    self.gate_bias_sum,
                    0,
                    vadd(vload(self.gate_bias_sum, 0), grad, mask=mask),
                    mask,
                )
                scalar = vreduce_sum(dA_channel, mask=mask)
                scalar_mask, _ = update_mask(1, elem_bits=32)
                vmem_bar("vst_vld")
                vstore_first(
                    self.gate_alog_sum,
                    0,
                    vadd(
                        vload_broadcast(self.gate_alog_sum, 0), scalar, mask=scalar_mask
                    ),
                )
            if const_expr(out.dtype == dtypes.float32):
                vstore(out, 0, grad, mask)
            else:
                vstore_pack(
                    out,
                    0,
                    vcast(grad, dtypes.bfloat16, mask=mask),
                    mask,
                    pack_mode=PackMode.B32_TO_B16,
                )

    @jit
    def finish_gate_head(self, gm_public_dA, gm_public_dBias, value_head, half):
        mem_copy(
            tile_slice(self.fp32_rows[0], (1, _flash_gdn_grad.D_HALF), (0, 0)),
            self.gate_bias_sum,
        )
        mem_copy(
            tile_slice(
                gm_public_dBias, (1, _flash_gdn_grad.D_HALF), (value_head, half)
            ),
            tile_slice(self.fp32_rows[0], (1, _flash_gdn_grad.D_HALF), (0, 0)),
        )
        if half == 1:
            mem_copy(
                tile_slice(
                    self.fp32_rows[0],
                    (1, _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH),
                    (0, 0),
                ),
                self.gate_alog_sum,
            )
            mem_copy(
                tile_slice(
                    gm_public_dA,
                    (1, _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH),
                    (value_head, 0),
                ),
                tile_slice(
                    self.fp32_rows[0],
                    (1, _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH),
                    (0, 0),
                ),
            )

    @jit
    def begin_head_row(self):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=mask)
            for half in range_constexpr(2):
                vstore(self.head_query_sum, half * _flash_gdn_grad.D_HALF, zero, mask)
                vstore(self.head_key_sum, half * _flash_gdn_grad.D_HALF, zero, mask)

    @jit
    def add_head_row(
        self, gm_d_query_base, gm_d_query_pair, gm_d_key_base, gm_d_key_pair, flat_row
    ):
        mem_copy(
            self.fp32_rows[0],
            tile_slice(
                gm_d_query_base, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (flat_row, 0)
            ),
        )
        mem_copy(
            self.fp32_rows[1],
            tile_slice(
                gm_d_query_pair, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (flat_row, 0)
            ),
        )
        mem_copy(
            self.fp32_rows[2],
            tile_slice(
                gm_d_key_base, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (flat_row, 0)
            ),
        )
        mem_copy(
            self.fp32_rows[3],
            tile_slice(
                gm_d_key_pair, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (flat_row, 0)
            ),
        )
        self._add_head_row(
            self.fp32_rows[0],
            self.fp32_rows[1],
            self.fp32_rows[2],
            self.fp32_rows[3],
        )

    @jit
    def _add_head_row(self, query_base, query_pair, key_base, key_pair):
        # 共享 Q/K 的各 value head 贡献按 FP32 求和。
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            for half in range_constexpr(2):
                offset = half * _flash_gdn_grad.D_HALF
                # 合并每个值头的两项梯度后先舍入，再按共享头用 FP32 求和。
                dq = vadd(
                    vload(query_base, offset), vload(query_pair, offset), mask=mask
                )
                dk = vadd(vload(key_base, offset), vload(key_pair, offset), mask=mask)
                q = vadd(
                    vload(self.head_query_sum, offset),
                    _round_head_gradient(dq, mask),
                    mask=mask,
                )
                k = vadd(
                    vload(self.head_key_sum, offset),
                    _round_head_gradient(dk, mask),
                    mask=mask,
                )
                vstore(self.head_query_sum, offset, q, mask)
                vstore(self.head_key_sum, offset, k, mask)

    @jit
    def finish_head_row(
        self,
        gm_effective_query,
        gm_effective_key,
        gm_q_rstd,
        gm_k_rstd,
        gm_public_d_query,
        gm_public_d_key,
        effective_batch,
        effective_head,
        effective_row,
        raw_batch,
        raw_row,
        use_l2norm: dtypes.int64,
    ):
        if use_l2norm:
            query_source = gm_effective_query[
                effective_batch, effective_head, None, None
            ]
            key_source = gm_effective_key[effective_batch, effective_head, None, None]
            mem_copy(
                self.bf16_rows[0],
                tile_slice(
                    query_source,
                    (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (effective_row, 0),
                ),
            )
            mem_copy(
                self.bf16_rows[1],
                tile_slice(
                    key_source,
                    (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (effective_row, 0),
                ),
            )
            query_rstd = gm_q_rstd[effective_batch, effective_head, effective_row, 0]
            key_rstd = gm_k_rstd[effective_batch, effective_head, effective_row, 0]
            self._finish_head_row_normalized(
                self.bf16_rows[0],
                self.bf16_rows[1],
                self.bf16_rows[2],
                self.bf16_rows[3],
                query_rstd,
                key_rstd,
            )
        else:
            self._finish_head_row_direct(self.bf16_rows[2], self.bf16_rows[3])
        query_destination = gm_public_d_query[raw_batch, effective_head, None, None]
        key_destination = gm_public_d_key[raw_batch, effective_head, None, None]
        mem_copy(
            tile_slice(
                query_destination, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (raw_row, 0)
            ),
            self.bf16_rows[2],
        )
        mem_copy(
            tile_slice(
                key_destination, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (raw_row, 0)
            ),
            self.bf16_rows[3],
        )

    @jit
    def _finish_head_row_direct(self, query_out, key_out):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            vmem_bar("vst_vld")
            for half in range(2):
                offset = half * _flash_gdn_grad.D_HALF
                vstore_pack(
                    query_out,
                    offset,
                    vcast(
                        vload(self.head_query_sum, offset), dtypes.bfloat16, mask=mask
                    ),
                    mask,
                    pack_mode=PackMode.B32_TO_B16,
                )
                vstore_pack(
                    key_out,
                    offset,
                    vcast(vload(self.head_key_sum, offset), dtypes.bfloat16, mask=mask),
                    mask,
                    pack_mode=PackMode.B32_TO_B16,
                )

    @jit
    def _finish_single_head_batch(
        self,
        query_base,
        query_pair,
        key_base,
        key_pair,
        query_norm,
        key_norm,
        query_out,
        key_out,
        query_rstd,
        key_rstd,
        use_l2norm: dtypes.int64,
    ):
        # 运行时开关在 VF 边界外的标量侧解析。
        if use_l2norm:
            self._finish_single_head_batch_constexpr(
                query_base,
                query_pair,
                key_base,
                key_pair,
                query_norm,
                key_norm,
                query_out,
                key_out,
                query_rstd,
                key_rstd,
                True,
            )
        else:
            self._finish_single_head_batch_constexpr(
                query_base,
                query_pair,
                key_base,
                key_pair,
                query_norm,
                key_norm,
                query_out,
                key_out,
                query_rstd,
                key_rstd,
                False,
            )

    @jit
    def _finish_single_head_batch_constexpr(
        self,
        query_base,
        query_pair,
        key_base,
        key_pair,
        query_norm,
        key_norm,
        query_out,
        key_out,
        query_rstd,
        key_rstd,
        use_l2norm: Constexpr[bool],
        batch_rows: Constexpr[int] = 0,
    ):
        # 单个 value head 可跳过组内累加，保留原有舍入顺序。
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=mask)
            for row in range(self.head_batch_rows if batch_rows == 0 else batch_rows):
                offset = row * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                if const_expr(self.fuse_base):
                    q0 = vadd(zero, vload(query_pair, offset), mask=mask)
                else:
                    q0 = vadd(
                        zero,
                        vadd(
                            vload(query_base, offset),
                            vload(query_pair, offset),
                            mask=mask,
                        ),
                        mask=mask,
                    )
                if const_expr(self.fuse_base):
                    q1 = vadd(
                        zero,
                        vload(query_pair, offset + _flash_gdn_grad.D_HALF),
                        mask=mask,
                    )
                else:
                    q1 = vadd(
                        zero,
                        vadd(
                            vload(query_base, offset + _flash_gdn_grad.D_HALF),
                            vload(query_pair, offset + _flash_gdn_grad.D_HALF),
                            mask=mask,
                        ),
                        mask=mask,
                    )
                if const_expr(self.fuse_base):
                    k0 = vadd(zero, vload(key_pair, offset), mask=mask)
                else:
                    k0 = vadd(
                        zero,
                        vadd(
                            vload(key_base, offset), vload(key_pair, offset), mask=mask
                        ),
                        mask=mask,
                    )
                if const_expr(self.fuse_base):
                    k1 = vadd(
                        zero,
                        vload(key_pair, offset + _flash_gdn_grad.D_HALF),
                        mask=mask,
                    )
                else:
                    k1 = vadd(
                        zero,
                        vadd(
                            vload(key_base, offset + _flash_gdn_grad.D_HALF),
                            vload(key_pair, offset + _flash_gdn_grad.D_HALF),
                            mask=mask,
                        ),
                        mask=mask,
                    )
                qout0 = q0
                qout1 = q1
                kout0 = k0
                kout1 = k1
                if const_expr(use_l2norm):
                    qscale = vload_broadcast(query_rstd, row * 8)
                    kscale = vload_broadcast(key_rstd, row * 8)
                    qn0 = vcast(
                        vload_unpack(
                            query_norm, offset, unpack_mode=UnpackMode.B16_TO_B32
                        ),
                        dtypes.float32,
                        mask=mask,
                    )
                    qn1 = vcast(
                        vload_unpack(
                            query_norm,
                            offset + _flash_gdn_grad.D_HALF,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        ),
                        dtypes.float32,
                        mask=mask,
                    )
                    kn0 = vcast(
                        vload_unpack(
                            key_norm, offset, unpack_mode=UnpackMode.B16_TO_B32
                        ),
                        dtypes.float32,
                        mask=mask,
                    )
                    kn1 = vcast(
                        vload_unpack(
                            key_norm,
                            offset + _flash_gdn_grad.D_HALF,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        ),
                        dtypes.float32,
                        mask=mask,
                    )
                    qdot = vdup(
                        vadd(
                            vreduce_sum(vmul(qn0, q0, mask=mask), mask=mask),
                            vreduce_sum(vmul(qn1, q1, mask=mask), mask=mask),
                            mask=mask,
                        ),
                        mask=mask,
                    )
                    kdot = vdup(
                        vadd(
                            vreduce_sum(vmul(kn0, k0, mask=mask), mask=mask),
                            vreduce_sum(vmul(kn1, k1, mask=mask), mask=mask),
                            mask=mask,
                        ),
                        mask=mask,
                    )
                    qout0 = vmul(
                        vsub(q0, vmul(qn0, qdot, mask=mask), mask=mask),
                        qscale,
                        mask=mask,
                    )
                    qout1 = vmul(
                        vsub(q1, vmul(qn1, qdot, mask=mask), mask=mask),
                        qscale,
                        mask=mask,
                    )
                    kout0 = vmul(
                        vsub(k0, vmul(kn0, kdot, mask=mask), mask=mask),
                        kscale,
                        mask=mask,
                    )
                    kout1 = vmul(
                        vsub(k1, vmul(kn1, kdot, mask=mask), mask=mask),
                        kscale,
                        mask=mask,
                    )
                vstore_pack(
                    query_out,
                    offset,
                    vcast(qout0, dtypes.bfloat16, mask=mask),
                    mask,
                    pack_mode=PackMode.B32_TO_B16,
                )
                vstore_pack(
                    query_out,
                    offset + _flash_gdn_grad.D_HALF,
                    vcast(qout1, dtypes.bfloat16, mask=mask),
                    mask,
                    pack_mode=PackMode.B32_TO_B16,
                )
                vstore_pack(
                    key_out,
                    offset,
                    vcast(kout0, dtypes.bfloat16, mask=mask),
                    mask,
                    pack_mode=PackMode.B32_TO_B16,
                )
                vstore_pack(
                    key_out,
                    offset + _flash_gdn_grad.D_HALF,
                    vcast(kout1, dtypes.bfloat16, mask=mask),
                    mask,
                    pack_mode=PackMode.B32_TO_B16,
                )

    @jit
    def _finish_head_row_normalized(
        self, query_norm, key_norm, query_out, key_out, query_rstd, key_rstd
    ):
        # q0 和 q1 是同一向量的两个半区，点积需要覆盖完整的 128 维。
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            vmem_bar("vst_vld")
            q0 = vload(self.head_query_sum, 0)
            q1 = vload(self.head_query_sum, _flash_gdn_grad.D_HALF)
            k0 = vload(self.head_key_sum, 0)
            k1 = vload(self.head_key_sum, _flash_gdn_grad.D_HALF)
            # 归一化反向使用已按输出类型舍入的共享头梯度。
            q0 = _round_head_gradient(q0, mask)
            q1 = _round_head_gradient(q1, mask)
            k0 = _round_head_gradient(k0, mask)
            k1 = _round_head_gradient(k1, mask)
            qn0 = vcast(
                vload_unpack(query_norm, 0, unpack_mode=UnpackMode.B16_TO_B32),
                dtypes.float32,
                mask=mask,
            )
            qn1 = vcast(
                vload_unpack(
                    query_norm,
                    _flash_gdn_grad.D_HALF,
                    unpack_mode=UnpackMode.B16_TO_B32,
                ),
                dtypes.float32,
                mask=mask,
            )
            kn0 = vcast(
                vload_unpack(key_norm, 0, unpack_mode=UnpackMode.B16_TO_B32),
                dtypes.float32,
                mask=mask,
            )
            kn1 = vcast(
                vload_unpack(
                    key_norm, _flash_gdn_grad.D_HALF, unpack_mode=UnpackMode.B16_TO_B32
                ),
                dtypes.float32,
                mask=mask,
            )
            qdot = vdup(
                vadd(
                    vreduce_sum(vmul(qn0, q0, mask=mask), mask=mask),
                    vreduce_sum(vmul(qn1, q1, mask=mask), mask=mask),
                    mask=mask,
                ),
                mask=mask,
            )
            kdot = vdup(
                vadd(
                    vreduce_sum(vmul(kn0, k0, mask=mask), mask=mask),
                    vreduce_sum(vmul(kn1, k1, mask=mask), mask=mask),
                    mask=mask,
                ),
                mask=mask,
            )
            # dq_raw = rstd * (dq - q * <q, dq>)，K 同理。
            qout0 = vmuls(
                vsub(q0, vmul(qn0, qdot, mask=mask), mask=mask), query_rstd, mask=mask
            )
            qout1 = vmuls(
                vsub(q1, vmul(qn1, qdot, mask=mask), mask=mask), query_rstd, mask=mask
            )
            kout0 = vmuls(
                vsub(k0, vmul(kn0, kdot, mask=mask), mask=mask), key_rstd, mask=mask
            )
            kout1 = vmuls(
                vsub(k1, vmul(kn1, kdot, mask=mask), mask=mask), key_rstd, mask=mask
            )
            vstore_pack(
                query_out,
                0,
                vcast(qout0, dtypes.bfloat16, mask=mask),
                mask,
                pack_mode=PackMode.B32_TO_B16,
            )
            vstore_pack(
                query_out,
                _flash_gdn_grad.D_HALF,
                vcast(qout1, dtypes.bfloat16, mask=mask),
                mask,
                pack_mode=PackMode.B32_TO_B16,
            )
            vstore_pack(
                key_out,
                0,
                vcast(kout0, dtypes.bfloat16, mask=mask),
                mask,
                pack_mode=PackMode.B32_TO_B16,
            )
            vstore_pack(
                key_out,
                _flash_gdn_grad.D_HALF,
                vcast(kout1, dtypes.bfloat16, mask=mask),
                mask,
                pack_mode=PackMode.B32_TO_B16,
            )

    @jit
    def _head_batch_plane(self, slot, plane: Constexpr[int]):
        return tile_slice(
            slot, (self.head_batch_rows, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (plane, 0)
        )

    @jit
    def finish_single_head_chunk(
        self,
        gm_d_query_base,
        gm_d_query_pair,
        gm_d_key_base,
        gm_d_key_pair,
        gm_effective_query,
        gm_effective_key,
        gm_q_rstd,
        gm_k_rstd,
        gm_public_d_query,
        gm_public_d_key,
        flat_chunk,
        effective_batch,
        effective_head,
        effective_row_start,
        raw_batch,
        raw_row_start,
        use_l2norm: dtypes.int64,
        resident_pair: Constexpr[bool] = False,
        valid_rows: dtypes.int64 = _metadata.CHUNK_SIZE,
    ):
        # q/k 仅有一个贡献者时，按完整行组处理；两个 AIV 各负责连续、不重叠的 32 行。
        # GM 视图保留公开布局的实际 stride，包括带 stride 的有效 q/k 和逆范数缓存。
        query_destination = gm_public_d_query[raw_batch, effective_head, None, None]
        key_destination = gm_public_d_key[raw_batch, effective_head, None, None]
        query_source = gm_effective_query[effective_batch, effective_head, None, None]
        key_source = gm_effective_key[effective_batch, effective_head, None, None]
        # 驻留 q/k 对仅需两个 FP32 输入平面，16 行及补齐后的逆范数标量可放入快速 32 KiB 槽。
        # 缓存的有效 q/k 正是归一化反向操作数，需一直保留到这里。
        fp_planes = 0 if self.fuse_base else (2 if resident_pair else 4)
        for group in range(_flash_gdn_grad.CHUNK_SIZE // (2 * self.head_batch_rows)):
            first_row = (
                get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
                + group * self.head_batch_rows
            )
            if first_row + self.head_batch_rows <= valid_rows:
                flat_tile = (
                    flat_chunk * (_flash_gdn_grad.CHUNK_SIZE // self.head_batch_rows)
                    + first_row // self.head_batch_rows
                )
                effective_row = effective_row_start + first_row
                raw_row = raw_row_start + first_row
                shape = (self.head_batch_rows, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
                fp_write = self.value_gradient.next_write()
                if const_expr(not self.fuse_base):
                    mem_copy(
                        self._head_batch_plane(fp_write, 0),
                        tile_slice(gm_d_query_base, shape, (flat_tile, 0)),
                    )
                if const_expr(not resident_pair):
                    mem_copy(
                        self._head_batch_plane(fp_write, 1),
                        tile_slice(gm_d_query_pair, shape, (flat_tile, 0)),
                    )
                if const_expr(not self.fuse_base):
                    mem_copy(
                        self._head_batch_plane(fp_write, 1 if resident_pair else 2),
                        tile_slice(gm_d_key_base, shape, (flat_tile, 0)),
                    )
                if const_expr(not resident_pair):
                    mem_copy(
                        self._head_batch_plane(fp_write, 3),
                        tile_slice(gm_d_key_pair, shape, (flat_tile, 0)),
                    )
                q_rstd_tile = tile_slice(
                    from_tensor(
                        fp_write,
                        offset=fp_planes
                        * self.head_batch_rows
                        * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                        layout=make_layout((self.head_batch_rows, 8)),
                    ),
                    (self.head_batch_rows, 1),
                    (0, 0),
                )
                k_rstd_tile = tile_slice(
                    from_tensor(
                        fp_write,
                        offset=(
                            fp_planes
                            * self.head_batch_rows
                            * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                            + self.head_batch_rows * 8
                        )
                        * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                        layout=make_layout((self.head_batch_rows, 8)),
                    ),
                    (self.head_batch_rows, 1),
                    (0, 0),
                )
                if use_l2norm:
                    mem_copy(
                        q_rstd_tile,
                        _flash_gdn_grad._token_rows_tile(
                            gm_q_rstd[effective_batch, effective_head, None, None],
                            effective_row,
                            self.head_batch_rows,
                            1,
                        ),
                    )
                    mem_copy(
                        k_rstd_tile,
                        _flash_gdn_grad._token_rows_tile(
                            gm_k_rstd[effective_batch, effective_head, None, None],
                            effective_row,
                            self.head_batch_rows,
                            1,
                        ),
                    )
                low_write = self.value_output.next_write()
                if const_expr(not resident_pair):
                    if use_l2norm:
                        mem_copy(
                            self._head_batch_plane(low_write, 0),
                            _flash_gdn_grad._token_rows_tile(
                                query_source,
                                effective_row,
                                self.head_batch_rows,
                                _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                            ),
                        )
                        mem_copy(
                            self._head_batch_plane(low_write, 1),
                            _flash_gdn_grad._token_rows_tile(
                                key_source,
                                effective_row,
                                self.head_batch_rows,
                                _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                            ),
                        )
                fp_read = self.value_gradient.next_read()
                # 选择 VF 变体前只消费一次输出槽；两个变体写同一平面，条件 Channel 游标会妨碍同步验证识别共享资源。
                low_rows = self.value_output.next_read()
                query_base = self._head_batch_plane(fp_read, 0)
                query_pair = self._head_batch_plane(fp_read, 1)
                key_base = self._head_batch_plane(fp_read, 1 if resident_pair else 2)
                key_pair = self._head_batch_plane(fp_read, 3)
                query_out = self._head_batch_plane(low_rows, 2)
                key_out = self._head_batch_plane(low_rows, 3)
                query_norm = self._head_batch_plane(low_rows, 0)
                key_norm = self._head_batch_plane(low_rows, 1)
                if const_expr(resident_pair):
                    query_norm = tile_slice(self.batch_bf16[0], shape, (group, 0))
                    key_norm = tile_slice(self.batch_bf16[1], shape, (group, 0))
                query_rstd = from_tensor(
                    fp_read,
                    offset=fp_planes
                    * self.head_batch_rows
                    * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                    * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                    layout=make_layout((self.head_batch_rows, 8)),
                )
                key_rstd = from_tensor(
                    fp_read,
                    offset=(
                        fp_planes
                        * self.head_batch_rows
                        * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        + self.head_batch_rows * 8
                    )
                    * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                    layout=make_layout((self.head_batch_rows, 8)),
                )
                if const_expr(self.batch_rows):
                    if const_expr(resident_pair):
                        self._finish_single_head_batch(
                            query_base,
                            tile_slice(self.batch_fp32[0], shape, (group, 0)),
                            key_base,
                            tile_slice(self.batch_fp32[1], shape, (group, 0)),
                            query_norm,
                            key_norm,
                            query_out,
                            key_out,
                            query_rstd,
                            key_rstd,
                            use_l2norm,
                        )
                    else:
                        self._finish_single_head_batch(
                            query_base,
                            query_pair,
                            key_base,
                            key_pair,
                            query_norm,
                            key_norm,
                            query_out,
                            key_out,
                            query_rstd,
                            key_rstd,
                            use_l2norm,
                        )
                else:
                    self._finish_single_head_batch(
                        query_base,
                        query_pair,
                        key_base,
                        key_pair,
                        query_norm,
                        key_norm,
                        query_out,
                        key_out,
                        query_rstd,
                        key_rstd,
                        use_l2norm,
                    )
                mem_copy(
                    _flash_gdn_grad._token_rows_tile(
                        query_destination,
                        raw_row,
                        self.head_batch_rows,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    ),
                    self._head_batch_plane(low_rows, 2),
                )
                mem_copy(
                    _flash_gdn_grad._token_rows_tile(
                        key_destination,
                        raw_row,
                        self.head_batch_rows,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    ),
                    self._head_batch_plane(low_rows, 3),
                )

    @jit
    def _load_gate_window(self, destination, source, row, valid_rows, half):
        if const_expr(source.rank == 4):
            window = source[
                None,
                None,
                row : row + valid_rows,
                half * _flash_gdn_grad.D_HALF : (half + 1) * _flash_gdn_grad.D_HALF,
            ]
        else:
            window = source[
                row : row + valid_rows,
                half * _flash_gdn_grad.D_HALF : (half + 1) * _flash_gdn_grad.D_HALF,
            ]
        _flash_gdn_grad._load_zero_padded(
            destination,
            tile_slice(
                window, (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF), (0, 0)
            )[:valid_rows, None],
        )

    @jit
    def finish_external_gate(
        self, valid_rows, gm_base, gm_pair, destination, chunk, start, half
    ):
        """外部激活的 gate 只需逆扫和通道归约。每个 AIV 一次处理半个特征面。"""
        rows = _flash_gdn_grad.CHUNK_SIZE
        width = _flash_gdn_grad.D_HALF
        shape = make_layout((rows, width))
        plane = rows * width * _flash_gdn_grad.FP32_ELEMENT_BYTES
        # WY 已释放 value_gradient。前两个平面分别装入 base 和 pair，第三个平面保存标量输出。
        inputs = self.value_gradient.next_write()
        self._load_gate_window(
            from_tensor(inputs, layout=shape), gm_base, chunk * rows, valid_rows, half
        )
        self._load_gate_window(
            from_tensor(inputs, offset=plane, layout=shape),
            gm_pair,
            chunk * rows,
            valid_rows,
            half,
        )
        data = self.value_gradient.next_read()
        base = from_tensor(data, layout=shape)
        pair = from_tensor(data, offset=plane, layout=shape)
        out = from_tensor(data, offset=2 * plane, layout=make_layout((rows,)))
        # 尾块已补零。先逐通道执行原有 FP32 逆序递推，再沿特征维归约，避免改变加法顺序。
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            running = vdups(0.0, dtypes.float32, mask=full)
            for rev in range(rows):
                row = rows - rev - 1
                step = vadd(
                    vload(base, row * width), vload(pair, row * width), mask=full
                )
                running = vadd(running, step, mask=full)
                vstore_first(out, row, vreduce_sum(running, mask=full))
        target = destination.view(destination.shape[-2])[start : start + valid_rows,]
        mem_copy(target, out[:valid_rows], options=copy_options(atomic_add=True))

    @jit
    def finish_compact_softplus_gate(
        self,
        valid_rows,
        gm_d_gate_pair,
        gm_raw_gate,
        gm_dt_bias,
        gm_public_d_gate,
        flat_chunk,
        raw_row_start,
        raw_half,
        raw_head,
        alog,
        has_bias: dtypes.int64,
        gm_d_gate_base=None,
        by_token=None,
    ):
        # 两种模式共用标量扫描和梯度写回，重算先将两个特征平面分别归约。
        rows = _flash_gdn_grad.CHUNK_SIZE
        inputs = self.value_gradient.next_write()
        scalar_tile = (1, rows)
        row_bytes = rows * _flash_gdn_grad.FP32_ELEMENT_BYTES
        pair_bin = from_tensor(
            inputs, offset=row_bytes, layout=make_layout(scalar_tile)
        )
        if const_expr(gm_d_gate_base is None):
            mem_copy(
                pair_bin,
                tile_slice(gm_d_gate_pair, scalar_tile, (flat_chunk * rows, raw_half)),
            )
        else:
            if const_expr(by_token is not None) and by_token:
                shape = (_ROWS_PER_VECTOR, _flash_gdn_grad.KEY_DIM)
                pair_rows = from_tensor(
                    inputs,
                    offset=row_bytes * _flash_gdn_grad.D_HALF,
                    layout=make_layout(shape),
                )
                mem_copy(
                    pair_rows,
                    tile_slice(gm_d_gate_pair, shape, (2 * flat_chunk + raw_half, 0)),
                )
                first = raw_half * _ROWS_PER_VECTOR
                with vf(mode="simd"):
                    full = create_mask(pattern="all")
                    active, _ = update_mask(_ROWS_PER_VECTOR, elem_bits=32)
                    vstore(
                        pair_bin,
                        _ROWS_PER_VECTOR - first,
                        vdups(0.0, dtypes.float32, mask=active),
                        active,
                    )
                    for row in range(_ROWS_PER_VECTOR):
                        offset = row * _flash_gdn_grad.KEY_DIM
                        lo = vreduce_sum(vload(pair_rows, offset), mask=full)
                        hi = vreduce_sum(
                            vload(pair_rows, offset + _flash_gdn_grad.D_HALF), mask=full
                        )
                        vstore_first(pair_bin, first + row, vadd(lo, hi, mask=full))
                    vmem_bar("vst_vld")
            else:
                # 复用门控暂存区。首个平面留给标量和输出，后两个平面存放当前半区的特征。
                shape = (rows, _flash_gdn_grad.D_HALF)
                plane_bytes = row_bytes * _flash_gdn_grad.D_HALF
                base_rows = from_tensor(
                    inputs, offset=plane_bytes, layout=make_layout(shape)
                )
                pair_rows = from_tensor(
                    inputs, offset=2 * plane_bytes, layout=make_layout(shape)
                )
                # 两个工作区均按完整 chunk 分配。尾行在逆扫前按 valid_rows 清零。
                mem_copy(
                    base_rows, tile_slice(gm_d_gate_base, shape, (flat_chunk, raw_half))
                )
                mem_copy(
                    pair_rows, tile_slice(gm_d_gate_pair, shape, (flat_chunk, raw_half))
                )
                with vf(mode="simd"):
                    full = create_mask(pattern="all")
                    for row in range(rows):
                        offset = row * _flash_gdn_grad.D_HALF
                        base_sum = vreduce_sum(vload(base_rows, offset), mask=full)
                        pair_sum = vreduce_sum(vload(pair_rows, offset), mask=full)
                        vstore_first(self.fp32_rows[7], row, base_sum)
                        vstore_first(pair_bin, row, pair_sum)
                    vmem_bar("vst_vld")
        raw = from_tensor(
            self.value_output.next_write(),
            dtype=gm_raw_gate.dtype,
            layout=make_layout((1, rows)),
        )
        scalar_source = from_tensor(
            gm_raw_gate,
            layout=make_layout(
                (gm_raw_gate.shape[-2], 1),
                stride=(gm_raw_gate.physical_layout.stride[-2], 1),
            ),
        )
        window = scalar_source[raw_row_start : raw_row_start + valid_rows, None]
        mem_copy(
            raw[None, :valid_rows],
            window.permute((1, 0)),
            options=copy_options(engine="nddma"),
        )
        if has_bias:
            _flash_gdn_grad._load_scalar_gate(
                tile_slice(self.fp32_rows[2], (1, _flash_gdn_grad.D_HALF), (0, 0)),
                gm_dt_bias,
                raw_head,
                1,
                1,
                _flash_gdn_grad.D_HALF,
            )
        else:
            self._zero_fp32_row(self.fp32_rows[2], _flash_gdn_grad.D_HALF)
        inputs = self.value_gradient.next_read()
        base = self.fp32_rows[7]
        pair = from_tensor(
            inputs,
            offset=rows * _flash_gdn_grad.FP32_ELEMENT_BYTES,
            layout=make_layout(scalar_tile),
        )
        packed = from_tensor(
            inputs,
            offset=2 * rows * _flash_gdn_grad.FP32_ELEMENT_BYTES,
            layout=make_layout((rows,)),
        )
        raw_read = from_tensor(
            self.value_output.next_read(),
            dtype=gm_raw_gate.dtype,
            layout=make_layout((1, rows)),
        )
        self._scan_softplus_scalar(
            base, pair, raw_read, self.fp32_rows[2], packed, alog, valid_rows
        )
        scalar_destination = from_tensor(
            gm_public_d_gate,
            layout=make_layout(
                (gm_public_d_gate.shape[-2], 1),
                stride=(gm_public_d_gate.physical_layout.stride[-2], 1),
            ),
        )
        mem_copy(
            scalar_destination[raw_row_start : raw_row_start + valid_rows, None],
            from_tensor(packed, layout=make_layout((rows, 1)))[:valid_rows, None],
            options=copy_options(atomic_add=True),
        )

    @jit
    def _scan_softplus_scalar(self, base, pair, raw, bias, packed, alog, valid_rows):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            one, _ = update_mask(1, elem_bits=32)
            step = vadd(vload(base, 0), vload(pair, 0), mask=full)
            live, _ = update_mask(valid_rows, elem_bits=32)
            zero = vdups(0.0, dtypes.float32, mask=full)
            step = vselect(step, zero, cond_mask=live)
            # 每轮将逆向累加的跨度翻倍，无效行已清零。
            for power in range_constexpr(6):
                lanes, _ = update_mask(64 - (1 << power), elem_bits=32)
                idx = varange(1 << power, dtypes.int32)
                idx = vselect(idx, vdups(0, dtypes.int32, mask=full), cond_mask=lanes)
                carry = vgather_reg(step, vreinterpret(idx, dtypes.uint32))
                step = vselect(vadd(step, carry, mask=full), step, cond_mask=lanes)
            if const_expr(raw.dtype == dtypes.float32):
                raw_values = vload(raw, 0)
            else:
                raw_values = vcast(
                    vload_unpack(raw, 0, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=full,
                )
            raw_values = vselect(raw_values, zero, cond_mask=live)
            alpha = vexp(vdups(alog, dtypes.float32, mask=full), mask=full)
            x = vadd(raw_values, vload_broadcast(bias, 0), mask=full)
            negative = vmins(x, 0.0, mask=full)
            positive = vmaxs(x, 0.0, mask=full)
            tiny_exp = vexp(vsub(negative, positive, mask=full), mask=full)
            denom = vadds(tiny_exp, 1.0, mask=full)
            sigmoid = vdiv(
                vselect(
                    tiny_exp,
                    vdups(1.0, dtypes.float32, mask=full),
                    cond_mask=vlts(x, 0.0, mask=full),
                ),
                denom,
                mask=full,
            )
            d_raw = vmuls(
                vmul(step, vmul(alpha, sigmoid, mask=full), mask=full), -1.0, mask=full
            )
            softplus = vadd(positive, vlog(denom, mask=full), mask=full)
            d_alog = vmuls(
                vmul(step, vmul(alpha, softplus, mask=full), mask=full), -1.0, mask=full
            )
            lanes, _ = update_mask(
                _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH, elem_bits=32
            )
            zeros = vdups(0.0, dtypes.float32, mask=full)
            vstore(
                self.gate_bias_sum,
                0,
                vselect(vreduce_sum(d_raw, mask=full), zeros, cond_mask=one),
                lanes,
            )
            vstore(
                self.gate_alog_sum,
                0,
                vselect(vreduce_sum(d_alog, mask=full), zeros, cond_mask=one),
                lanes,
            )
            vstore(packed, 0, d_raw, full)
            vmem_bar("vst_vld")

    @jit
    def store_compact_gate_parameters(
        self, gm_public_dA, gm_public_dBias, value_head, has_bias
    ):
        # 每个半区的标量结果只写一次，避免再次按特征通道累加。
        row = _flash_gdn_grad._gate_parameter_row(gm_public_dA, value_head)
        dims = (1, _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH)
        if has_bias:
            mem_copy(
                tile_slice(gm_public_dBias, dims, (row, 0)),
                tile_slice(self.gate_bias_sum, dims, (0, 0)),
                options=copy_options(atomic_add=True),
            )
        mem_copy(
            tile_slice(gm_public_dA, dims, (row, 0)),
            tile_slice(self.gate_alog_sum, dims, (0, 0)),
            options=copy_options(atomic_add=True),
        )

    @jit
    def gate_padded_chunk(
        self,
        gm_d_gate_base,
        gm_d_gate_pair,
        gm_raw_gate,
        gm_dt_bias,
        gm_public_d_gate,
        flat_chunk,
        raw_row_start,
        valid_rows,
        raw_half,
        raw_head,
        alog,
        has_bias: dtypes.int64,
        softplus: dtypes.int64,
        lower_bound: dtypes.float32,
    ):
        if has_bias:
            _flash_gdn_grad._load_scalar_gate(
                tile_slice(self.fp32_rows[2], (1, _flash_gdn_grad.D_HALF), (0, 0)),
                gm_dt_bias,
                raw_head,
                1,
                1,
                _flash_gdn_grad.D_HALF,
            )
        else:
            self._zero_fp32_row(self.fp32_rows[2], _flash_gdn_grad.D_HALF)
        bias = self.fp32_rows[2]
        shape = (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF)
        fp_write = self.value_gradient.next_write()
        self._load_gate_window(
            from_tensor(fp_write, layout=make_layout(shape)),
            gm_d_gate_base,
            flat_chunk * _flash_gdn_grad.CHUNK_SIZE,
            valid_rows,
            raw_half,
        )
        self._load_gate_window(
            from_tensor(
                fp_write,
                offset=_flash_gdn_grad.CHUNK_SIZE
                * _flash_gdn_grad.D_HALF
                * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                layout=make_layout(shape),
            ),
            gm_d_gate_pair,
            flat_chunk * _flash_gdn_grad.CHUNK_SIZE,
            valid_rows,
            raw_half,
        )
        low_write = self.value_output.next_write()
        if const_expr(gm_raw_gate.dtype == dtypes.float32):
            _flash_gdn_grad._load_scalar_gate(
                from_tensor(
                    fp_write,
                    offset=2
                    * _flash_gdn_grad.CHUNK_SIZE
                    * _flash_gdn_grad.D_HALF
                    * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                    layout=make_layout(shape),
                ),
                gm_raw_gate,
                raw_row_start,
                valid_rows,
                _flash_gdn_grad.CHUNK_SIZE,
                _flash_gdn_grad.D_HALF,
                broadcast=False,
            )
        else:
            _flash_gdn_grad._load_scalar_gate(
                from_tensor(low_write, layout=make_layout(shape)),
                gm_raw_gate,
                raw_row_start,
                valid_rows,
                _flash_gdn_grad.CHUNK_SIZE,
                _flash_gdn_grad.D_HALF,
                broadcast=False,
            )
        fp_read = self.value_gradient.next_read()
        low_read = self.value_output.next_read()
        base = from_tensor(fp_read, layout=make_layout(shape))
        pair = from_tensor(
            fp_read,
            offset=_flash_gdn_grad.CHUNK_SIZE
            * _flash_gdn_grad.D_HALF
            * _flash_gdn_grad.FP32_ELEMENT_BYTES,
            layout=make_layout(shape),
        )
        if const_expr(gm_raw_gate.dtype == dtypes.float32):
            raw = from_tensor(
                fp_read,
                offset=2
                * _flash_gdn_grad.CHUNK_SIZE
                * _flash_gdn_grad.D_HALF
                * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                layout=make_layout(shape),
            )
        else:
            raw = from_tensor(low_read, layout=make_layout(shape))
        if const_expr(gm_public_d_gate.dtype == dtypes.float32):
            if const_expr(gm_raw_gate.dtype == dtypes.float32):
                output = raw
            else:
                output = base
        else:
            output = from_tensor(
                low_read,
                offset=_flash_gdn_grad.CHUNK_SIZE
                * _flash_gdn_grad.D_HALF
                * _flash_gdn_grad.BF16_ELEMENT_BYTES,
                layout=make_layout(shape),
            )
        # 两个梯度平面的无效行均为零，在首个有效逆序扫描行之前恰好贡献零。
        self._compute_gate_batch(
            base, pair, raw, bias, output, alog, True, softplus, lower_bound
        )

        _flash_gdn_grad._store_scalar_gate(
            gm_public_d_gate,
            output,
            raw_row_start,
            valid_rows,
            _flash_gdn_grad.CHUNK_SIZE,
        )

    @jit
    def store_value_window(
        self, source, source_row, destination, destination_row, valid_rows
    ):
        rows = _flash_gdn_grad.CHUNK_SIZE // 2
        if valid_rows > 0:
            mem_copy(
                from_tensor(
                    self.value_output.next_write(),
                    layout=make_layout((rows, _flash_gdn_grad.VALUE_DIM)),
                ),
                tile_slice(
                    source, (rows, _flash_gdn_grad.VALUE_DIM), (source_row // rows, 0)
                ),
            )
            packed = from_tensor(
                self.value_output.next_read(),
                layout=make_layout((rows, _flash_gdn_grad.VALUE_DIM)),
            )
            window = destination[
                None, None, destination_row : destination_row + valid_rows, None
            ]
            mem_copy(
                tile_slice(
                    window,
                    (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.VALUE_DIM),
                    (0, 0),
                )[:valid_rows, None],
                packed[:valid_rows, None],
            )

    @jit
    def zero_task_padding(
        self,
        gm_d_value,
        gm_d_beta,
        gm_d_query,
        gm_d_key,
        sequence,
        value_head,
        heads_per_key_head,
        length,
    ):
        value_destination = gm_d_value[sequence, value_head, None, None]

        beta_destination = gm_d_beta[sequence, value_head, None, 0]
        for row in range(
            length + get_subblock_id(), gm_d_value.shape[2], get_subblock_dim()
        ):
            self.zero_output_row(value_destination, row)

        if get_subblock_id() == 0:
            for row in range(length, gm_d_beta.shape[2]):
                self.zero_beta_scalar(beta_destination, row)
        if value_head % heads_per_key_head == heads_per_key_head - 1:
            qk_head = value_head // heads_per_key_head
            query_destination = gm_d_query[sequence, qk_head, None, None]
            key_destination = gm_d_key[sequence, qk_head, None, None]
            for row in range(
                length + get_subblock_id(), gm_d_query.shape[2], get_subblock_dim()
            ):
                self.zero_output_row(query_destination, row)
                self.zero_output_row(key_destination, row)

    @jit
    def prefetch_fused_base(
        self, gm_query, gm_key, gm_gamma, gm_dkbeta, gm_dkg, gm_dgamma, chunk
    ):
        # 因果操作数和 d_value 已释放这些深度为一的 UB 槽；完整缓存因果合并既不读取也不写入它们。
        _flash_gdn_grad._load_gate_cache(
            self.fp32_rows[0],
            gm_gamma,
            chunk * _flash_gdn_grad.CHUNK_SIZE + _flash_gdn_grad.CHUNK_SIZE - 1,
            1,
            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
            0,
        )
        self._reset_fused_terminal()
        if get_subblock_id() == 1:
            shape = (
                _flash_gdn_grad.CHUNK_SIZE // 2,
                _flash_gdn_grad.SUPPORTED_HEAD_DIM,
            )
            mem_copy(
                from_tensor(self.value_output.next_write(), layout=make_layout(shape)),
                tile_slice(gm_key, shape, (chunk * 2, 0)),
            )
            prefix = self.value_gradient.next_write()
            mem_copy(
                tile_slice(prefix, shape, (0, 0)),
                tile_slice(gm_dkg, shape, (chunk * 2, 0)),
            )
            # 因果合并仍需保存的 WY 行；前缀 gate 放在已释放的 value 梯度槽中，直到此次归约结束。
            _flash_gdn_grad._load_gate_cache(
                tile_slice(prefix, shape, (1, 0)),
                gm_gamma,
                chunk * _flash_gdn_grad.CHUNK_SIZE,
                shape[0],
                shape[1],
                0,
            )
            prefix = self.value_gradient.next_read()
            self._fused_terminal_prefix(
                from_tensor(self.value_output.next_read(), layout=make_layout(shape)),
                tile_slice(prefix, shape, (0, 0)),
                tile_slice(prefix, shape, (1, 0)),
                self.fp32_rows[0],
            )
        shape = (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
        tile = chunk * 2 + get_subblock_id()
        fp = self.value_gradient.next_write()
        low = self.value_output.next_write()
        mem_copy(tile_slice(fp, shape, (0, 0)), tile_slice(gm_dkbeta, shape, (tile, 0)))
        mem_copy(tile_slice(fp, shape, (1, 0)), tile_slice(gm_dkg, shape, (tile, 0)))
        mem_copy(tile_slice(low, shape, (0, 0)), tile_slice(gm_query, shape, (tile, 0)))
        mem_copy(
            self.fp32_rows[1],
            tile_slice(gm_dgamma, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (chunk, 0)),
        )

    @jit
    def fuse_base_chunk(
        self,
        gm_gamma,
        gm_gate_pair,
        chunk,
        resident_dqg=None,
    ):
        # 因果交接处预取已完成；因果缓存用逆指数覆盖了 g_cumsum，此时重新加载原始 g_cumsum。
        shape = (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
        fp = self.value_gradient.next_read()
        low = self.value_output.next_read()
        _flash_gdn_grad._load_gate_cache(
            self.wy_diagonal_residual[0],
            gm_gamma,
            (chunk * 2 + get_subblock_id()) * shape[0],
            shape[0],
            shape[1],
            0,
        )
        self._fuse_base_batch(
            self.batch_bf16[1],
            tile_slice(low, shape, (0, 0)),
            self.wy_diagonal_residual[0],
            tile_slice(fp, shape, (0, 0)),
            resident_dqg,
            tile_slice(fp, shape, (1, 0)),
            self.fp32_rows[0],
            self.fp32_rows[1],
            get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2),
            self.batch_fp32[0],
            self.batch_fp32[1],
            self.batch_fp32[2],
        )
        mem_copy(
            tile_slice(gm_gate_pair, shape, (chunk * 2 + get_subblock_id(), 0)),
            self.batch_fp32[2],
        )

    @jit
    def _reset_fused_terminal(self):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=mask)
            vstore(self.fused_terminal, 0, zero, mask)
            vstore(self.fused_terminal, _flash_gdn_grad.D_HALF, zero, mask)

    @jit
    def _fused_terminal_prefix(self, key, dkg, gamma, last_gamma):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            for half in range(2):
                terminal = vload(self.fused_terminal, half * _flash_gdn_grad.D_HALF)
                last_g = vload(last_gamma, half * _flash_gdn_grad.D_HALF)
                for row in range(_flash_gdn_grad.CHUNK_SIZE // 2):
                    offset = (
                        row * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        + half * _flash_gdn_grad.D_HALF
                    )
                    key_v = vcast(
                        vload_unpack(key, offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=mask,
                    )
                    rho = vexp(vsub(last_g, vload(gamma, offset), mask=mask), mask=mask)
                    state_kgrad = vmul(rho, vload(dkg, offset), mask=mask)
                    # 与逐 token 项保持一致，包括 FP32 乘法顺序。
                    kr_term = vmul(state_kgrad, key_v, mask=mask)
                    terminal = vadd(terminal, kr_term, mask=mask)
                vstore(
                    self.fused_terminal, half * _flash_gdn_grad.D_HALF, terminal, mask
                )

    @jit
    def _fuse_base_batch(
        self,
        key,
        query,
        gamma,
        dkbeta,
        dqg,
        dkg,
        last_gamma,
        dgamma,
        first,
        out_q,
        out_k,
        out_g,
    ):
        # gate 梯度先保留各特征的贡献，末行另加状态衰减项和所有 kg 的贡献。
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            for half in range(2):
                terminal = vload(self.fused_terminal, half * _flash_gdn_grad.D_HALF)
                last_g = vload(last_gamma, half * _flash_gdn_grad.D_HALF)
                dg = vload(dgamma, half * _flash_gdn_grad.D_HALF)
                for row in range(32):
                    offset = (
                        row * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        + half * _flash_gdn_grad.D_HALF
                    )
                    token = first + row
                    key_v = vcast(
                        vload_unpack(key, offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=mask,
                    )
                    query_v = vcast(
                        vload_unpack(query, offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=mask,
                    )
                    g = vload(gamma, offset)
                    eg = vexp(g, mask=mask)
                    ktilde = vmul(eg, key_v, mask=mask)
                    dkt = vmul(
                        vload_broadcast(self.beta_tile, token),
                        vload(dkbeta, offset),
                        mask=mask,
                    )
                    dq = vload(dqg, offset)
                    dk = vload(dkg, offset)
                    rho = vexp(vsub(last_g, g, mask=mask), mask=mask)
                    state_kgrad = vmul(rho, dk, mask=mask)
                    # 对状态 k 梯度中的 FP32 gate 缩放求导。
                    kr_term = vmul(state_kgrad, key_v, mask=mask)
                    qgrad = vmul(eg, dq, mask=mask)
                    kgrad = vadd(vmul(eg, dkt, mask=mask), state_kgrad, mask=mask)
                    ggrad = vsub(
                        vadd(
                            vmul(query_v, qgrad, mask=mask),
                            vmul(ktilde, dkt, mask=mask),
                            mask=mask,
                        ),
                        kr_term,
                        mask=mask,
                    )
                    terminal = vadd(terminal, kr_term, mask=mask)
                    last_row = veqs(
                        vdups(token, dtypes.int32, mask=mask),
                        _flash_gdn_grad.CHUNK_SIZE - 1,
                        mask=mask,
                    )
                    old_ggrad = ggrad
                    ggrad = vadd(ggrad, terminal, mask=mask)
                    ggrad = vadd(ggrad, vmul(eg, dg, mask=mask), mask=mask)
                    ggrad = vselect(ggrad, old_ggrad, cond_mask=last_row)
                    vstore(
                        out_q,
                        offset,
                        vadd(qgrad, vload(out_q, offset), mask=mask),
                        mask,
                    )
                    vstore(
                        out_k,
                        offset,
                        vadd(kgrad, vload(out_k, offset), mask=mask),
                        mask,
                    )
                    vstore(
                        out_g,
                        offset,
                        vadd(ggrad, vload(out_g, offset), mask=mask),
                        mask,
                    )
                vstore(
                    self.fused_terminal, half * _flash_gdn_grad.D_HALF, terminal, mask
                )


def _sum_gqa_pair(base0, pair0, base1, pair1, offset, mask):
    """与逐行路径一致，先合并并舍入每个 value head，再以 FP32 相加。"""
    first = vadd(vload(base0, offset), vload(pair0, offset), mask=mask)
    second = vadd(vload(base1, offset), vload(pair1, offset), mask=mask)
    return vadd(
        _round_head_gradient(first, mask), _round_head_gradient(second, mask), mask=mask
    )


@jit
def _gqa_base_rows(key, query, gamma, projection, beta, dqg, dkg, kb, oq, ok, gate):
    # 每个 AIV 负责 32 行。两个特征半区先逐通道相加，再归约，末项最后合并。
    rows = _ROWS_PER_VECTOR
    width = _flash_gdn_grad.KEY_DIM
    first = get_subblock_id() * rows
    with vf(mode="simd"):
        full = create_mask(pattern="all")
        mask, _ = update_mask(rows, elem_bits=32)
        zero = vdups(0.0, dtypes.float32, mask=full)
        vstore(gate, rows - first, zero, mask)
        glast = vload_broadcast(gamma, 63)
        terminal = zero
        for row in range(rows):
            g = vload_broadcast(gamma, first + row)
            b = vload_broadcast(beta, first + row)
            eg = vexp(g, mask=full)
            rho = vexp(vsub(glast, g, mask=full), mask=full)
            gate_row = zero
            for h in range_constexpr(2):
                offset = row * width + h * _flash_gdn_grad.D_HALF
                k = vcast(
                    vload_unpack(key, offset, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=full,
                )
                q = vcast(
                    vload_unpack(query, offset, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=full,
                )
                dq = vmul(eg, vload(dqg, offset), mask=full)
                dkt = vmul(b, vload(kb, offset), mask=full)
                state = vmul(rho, vload(dkg, offset), mask=full)
                dk = vadd(vmul(eg, dkt, mask=full), state, mask=full)
                kr = vmul(state, k, mask=full)
                dg = vsub(
                    vadd(
                        vmul(q, dq, mask=full),
                        vmul(vmul(eg, k, mask=full), dkt, mask=full),
                        mask=full,
                    ),
                    kr,
                    mask=full,
                )
                terminal = vadd(terminal, kr, mask=full)
                gate_row = vadd(gate_row, dg, mask=full)
                vstore(oq, offset, dq, full)
                vstore(ok, offset, dk, full)
            vstore_first(gate, first + row, vreduce_sum(gate_row, mask=full))
        vmem_bar("vst_vld")
        terminal = vadd(
            terminal,
            vmul(vexp(glast, mask=full), vload(projection, 0), mask=full),
            mask=full,
        )
        last = vadd(
            vload_broadcast(gate, 63), vreduce_sum(terminal, mask=full), mask=full
        )
        vstore_first(gate, 63, last)
        vmem_bar("vst_vld")


class BaseGradientVector:
    """管理 FP32 value、query、key 和 gate 梯度的 UB 行存储。"""

    def __init__(self, shared: StageOneVector, direct_tiles=False, packed_gate=False):
        self.packed_gate = packed_gate
        self.packed_base = shared.fp32_rows[7]
        self.by_token = None
        self.gate_table = shared.batch_fp32[2]
        self.direct_tiles = direct_tiles
        self.batch_rows = (
            16
            if not shared.fuse_base and not shared.direct_results
            else _flash_gdn_grad.CAUSAL_BATCH_ROWS
        )
        self.enable_pingpong = False
        self.batch_float = shared.value_gradient
        self.batch_low = shared.value_output
        # 8 行批量只需 14 KiB FP32 和 2 KiB BF16；复用外层搬运用的独立槽。
        self.prefetch_float = shared.transfer_fp32
        self.prefetch_low = shared.transfer_bf16
        self.last_gamma, self.dgamma = shared.fp32_rows[4:6]
        self.beta = shared.beta_values
        self.terminal_sum = shared.terminal_sum

    @jit
    def process_chunk(
        self,
        gm_key,
        gm_query,
        gm_gamma,
        gm_beta,
        gm_dkbeta,
        gm_dqg,
        gm_dkg,
        gm_dgamma,
        gm_out_q,
        gm_out_k,
        gm_out_g,
        chunk,
        length,
        raw_qk=None,
    ):
        row_base = chunk * _flash_gdn_grad.CHUNK_SIZE
        mem_copy(
            self.beta.next_write(),
            tile_slice(gm_beta, (_flash_gdn_grad.CHUNK_SIZE,), (chunk,)),
        )
        beta = self.beta.next_read()
        for half in range(get_subblock_id(), 2, get_subblock_dim()):
            col = half
            if const_expr(not self.packed_gate):
                _flash_gdn_grad._load_gate_cache(
                    tile_slice(self.last_gamma, (1, _flash_gdn_grad.LANES), (0, 0)),
                    gm_gamma,
                    row_base + length - 1,
                    1,
                    _flash_gdn_grad.LANES,
                    col,
                )
            mem_copy(
                tile_slice(self.dgamma, (1, _flash_gdn_grad.LANES), (0, 0)),
                tile_slice(
                    gm_dgamma,
                    (1, _flash_gdn_grad.LANES),
                    (0 if self.direct_tiles else chunk, col),
                ),
            )
            last_gamma = self.last_gamma
            dgamma = self.dgamma
            self._reset_terminal()
            self._process_chunk_batch(
                gm_key,
                gm_query,
                gm_gamma,
                gm_dkbeta,
                gm_dqg,
                gm_dkg,
                gm_out_q,
                gm_out_k,
                gm_out_g,
                beta,
                last_gamma,
                dgamma,
                chunk,
                col,
                length,
                raw_qk,
            )

    @jit
    def _batch_plane(self, slot, plane: Constexpr[int], element_bytes: Constexpr[int]):
        # 紧凑的 batch×64 平面不继承槽位的 128 列 stride。
        return from_tensor(
            slot,
            offset=plane * self.batch_rows * _flash_gdn_grad.LANES * element_bytes,
            layout=make_layout((self.batch_rows, _flash_gdn_grad.LANES)),
        )

    @jit
    def _process_chunk_batch(
        self,
        gm_key,
        gm_query,
        gm_gamma,
        gm_dkbeta,
        gm_dqg,
        gm_dkg,
        gm_out_q,
        gm_out_k,
        gm_out_g,
        beta,
        last_gamma,
        dgamma,
        chunk,
        col,
        length,
        raw_qk,
    ):
        if const_expr(self.by_token is not None):
            if self.by_token:
                self._gqa_full_chunk(
                    raw_qk,
                    gm_dkbeta,
                    gm_dqg,
                    gm_dkg,
                    gm_out_q,
                    gm_out_k,
                    beta,
                    dgamma,
                    chunk,
                    col,
                )
            else:
                self._feature_groups(
                    gm_key,
                    gm_query,
                    gm_gamma,
                    gm_dkbeta,
                    gm_dqg,
                    gm_dkg,
                    gm_out_q,
                    gm_out_k,
                    gm_out_g,
                    beta,
                    last_gamma,
                    dgamma,
                    chunk,
                    col,
                    length,
                    raw_qk,
                )
        else:
            self._feature_groups(
                gm_key,
                gm_query,
                gm_gamma,
                gm_dkbeta,
                gm_dqg,
                gm_dkg,
                gm_out_q,
                gm_out_k,
                gm_out_g,
                beta,
                last_gamma,
                dgamma,
                chunk,
                col,
                length,
                raw_qk,
            )

    @jit
    def _gqa_full_chunk(
        self,
        raw_qk,
        gm_dkbeta,
        gm_dqg,
        gm_dkg,
        gm_out_q,
        gm_out_k,
        beta,
        projection,
        chunk,
        side,
    ):
        # 复用已有的三个 FP32 平面，dQg/dKg 在读取后原位写回基础梯度。
        shape = (_ROWS_PER_VECTOR, _flash_gdn_grad.KEY_DIM)
        row = raw_qk[2] + side * _ROWS_PER_VECTOR
        tile = (2 * chunk + side, 0)
        low = self.batch_low.next_write()
        query = tile_slice(low, shape, (0, 0))
        key = tile_slice(low, shape, (1, 0))
        mem_copy(
            query, _flash_gdn_grad._token_rows_tile(raw_qk[0], row, shape[0], shape[1])
        )
        mem_copy(
            key, _flash_gdn_grad._token_rows_tile(raw_qk[1], row, shape[0], shape[1])
        )
        fp = self.batch_float.next_write()
        dq = tile_slice(fp, shape, (0, 0))
        dk = tile_slice(fp, shape, (1, 0))
        kb = tile_slice(fp, shape, (2, 0))
        mem_copy(dq, tile_slice(gm_dqg, shape, (side, 0)))
        mem_copy(dk, tile_slice(gm_dkg, shape, (side, 0)))
        mem_copy(kb, tile_slice(gm_dkbeta, shape, tile))
        _gqa_base_rows(
            key,
            query,
            self.gate_table,
            projection,
            beta,
            dq,
            dk,
            kb,
            dq,
            dk,
            self.packed_base,
        )
        mem_copy(tile_slice(gm_out_q, shape, tile), dq)
        mem_copy(tile_slice(gm_out_k, shape, tile), dk)

    @jit
    def _feature_groups(
        self,
        gm_key,
        gm_query,
        gm_gamma,
        gm_dkbeta,
        gm_dqg,
        gm_dkg,
        gm_out_q,
        gm_out_k,
        gm_out_g,
        beta,
        last_gamma,
        dgamma,
        chunk,
        col,
        length,
        raw_qk,
    ):
        # 仍按 0..63 顺序处理 token，terminal_sum 的 FP32 累加顺序不变。
        # 两个批量使用不同依赖资源，让下一批 MTE2 可与当前 VF/MTE3 重叠。
        if const_expr(self.enable_pingpong):
            for pair in range(_flash_gdn_grad.CHUNK_SIZE // (2 * self.batch_rows)):
                self._process_group(
                    gm_key,
                    gm_query,
                    gm_gamma,
                    gm_dkbeta,
                    gm_dqg,
                    gm_dkg,
                    gm_out_q,
                    gm_out_k,
                    gm_out_g,
                    beta,
                    last_gamma,
                    dgamma,
                    chunk,
                    col,
                    length,
                    raw_qk,
                    2 * pair,
                    self.batch_float.next_write(),
                    self.batch_low.next_write(),
                )
                self._process_group(
                    gm_key,
                    gm_query,
                    gm_gamma,
                    gm_dkbeta,
                    gm_dqg,
                    gm_dkg,
                    gm_out_q,
                    gm_out_k,
                    gm_out_g,
                    beta,
                    last_gamma,
                    dgamma,
                    chunk,
                    col,
                    length,
                    raw_qk,
                    2 * pair + 1,
                    self.prefetch_float,
                    self.prefetch_low,
                )

        else:
            for group in range(_flash_gdn_grad.CHUNK_SIZE // self.batch_rows):
                self._process_group(
                    gm_key,
                    gm_query,
                    gm_gamma,
                    gm_dkbeta,
                    gm_dqg,
                    gm_dkg,
                    gm_out_q,
                    gm_out_k,
                    gm_out_g,
                    beta,
                    last_gamma,
                    dgamma,
                    chunk,
                    col,
                    length,
                    raw_qk,
                    group,
                    self.batch_float.next_write(),
                    self.batch_low.next_write(),
                )

    @jit
    def _process_group(
        self,
        gm_key,
        gm_query,
        gm_gamma,
        gm_dkbeta,
        gm_dqg,
        gm_dkg,
        gm_out_q,
        gm_out_k,
        gm_out_g,
        beta,
        last_gamma,
        dgamma,
        chunk,
        col,
        length,
        raw_qk,
        group,
        fp_slot,
        low_slot,
    ):
        token_start = group * self.batch_rows
        row_tile = chunk * (_flash_gdn_grad.CHUNK_SIZE // self.batch_rows) + group
        shape = (self.batch_rows, _flash_gdn_grad.LANES)
        low_write = low_slot
        if const_expr(raw_qk is not None) and length == _flash_gdn_grad.CHUNK_SIZE:
            row = raw_qk[2] + token_start
            mem_copy(
                self._batch_plane(low_write, 0, _flash_gdn_grad.BF16_ELEMENT_BYTES),
                _flash_gdn_grad._token_rows_tile(
                    raw_qk[1], row, self.batch_rows, _flash_gdn_grad.LANES, col
                ),
            )
            mem_copy(
                self._batch_plane(low_write, 1, _flash_gdn_grad.BF16_ELEMENT_BYTES),
                _flash_gdn_grad._token_rows_tile(
                    raw_qk[0], row, self.batch_rows, _flash_gdn_grad.LANES, col
                ),
            )
        else:
            mem_copy(
                self._batch_plane(low_write, 0, _flash_gdn_grad.BF16_ELEMENT_BYTES),
                tile_slice(gm_key, shape, (row_tile, col)),
            )
            mem_copy(
                self._batch_plane(low_write, 1, _flash_gdn_grad.BF16_ELEMENT_BYTES),
                tile_slice(gm_query, shape, (row_tile, col)),
            )
        fp_write = fp_slot
        if const_expr(not self.packed_gate):
            _flash_gdn_grad._load_gate_cache(
                self._batch_plane(fp_write, 0, _flash_gdn_grad.FP32_ELEMENT_BYTES),
                gm_gamma,
                row_tile * shape[0],
                shape[0],
                shape[1],
                col,
            )
        mem_copy(
            self._batch_plane(fp_write, 1, _flash_gdn_grad.FP32_ELEMENT_BYTES),
            tile_slice(gm_dkbeta, shape, (row_tile, col)),
        )
        mem_copy(
            self._batch_plane(fp_write, 2, _flash_gdn_grad.FP32_ELEMENT_BYTES),
            tile_slice(gm_dqg, shape, (group if self.direct_tiles else row_tile, col)),
        )
        mem_copy(
            self._batch_plane(fp_write, 3, _flash_gdn_grad.FP32_ELEMENT_BYTES),
            tile_slice(gm_dkg, shape, (group if self.direct_tiles else row_tile, col)),
        )
        low_read = low_slot
        fp_read = fp_slot
        key = self._batch_plane(low_read, 0, _flash_gdn_grad.BF16_ELEMENT_BYTES)
        query = self._batch_plane(low_read, 1, _flash_gdn_grad.BF16_ELEMENT_BYTES)
        gamma = self._batch_plane(fp_read, 0, _flash_gdn_grad.FP32_ELEMENT_BYTES)
        dkbeta = self._batch_plane(fp_read, 1, _flash_gdn_grad.FP32_ELEMENT_BYTES)
        dqg = self._batch_plane(fp_read, 2, _flash_gdn_grad.FP32_ELEMENT_BYTES)
        dkg = self._batch_plane(fp_read, 3, _flash_gdn_grad.FP32_ELEMENT_BYTES)
        out_q = self._batch_plane(fp_read, 4, _flash_gdn_grad.FP32_ELEMENT_BYTES)
        out_k = self._batch_plane(fp_read, 5, _flash_gdn_grad.FP32_ELEMENT_BYTES)
        out_g = self._batch_plane(fp_read, 6, _flash_gdn_grad.FP32_ELEMENT_BYTES)
        self._compute_batch(
            key,
            query,
            gamma,
            dkbeta,
            dqg,
            dkg,
            beta,
            last_gamma,
            dgamma,
            token_start,
            length,
            out_q,
            out_k,
            out_g,
        )
        mem_copy(
            tile_slice(gm_out_q, shape, (row_tile, col)),
            self._batch_plane(fp_read, 4, _flash_gdn_grad.FP32_ELEMENT_BYTES),
        )
        mem_copy(
            tile_slice(gm_out_k, shape, (row_tile, col)),
            self._batch_plane(fp_read, 5, _flash_gdn_grad.FP32_ELEMENT_BYTES),
        )
        # base 的半区由本 AIV 消费，保留在 UB。
        if self.compact:
            packed = tile_slice(self.packed_base, (1, self.batch_rows), (0, group))
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                for r in range(self.batch_rows):
                    vstore_first(
                        packed,
                        r,
                        vreduce_sum(
                            vload(out_g, r * _flash_gdn_grad.D_HALF), mask=full
                        ),
                    )
                vmem_bar("vst_vld")
        else:
            mem_copy(tile_slice(gm_out_g, shape, (row_tile, col)), out_g)

    @jit
    def _reset_terminal(self):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            vstore(self.terminal_sum, 0, vdups(0.0, dtypes.float32, mask=mask), mask)

    @jit
    def _compute_batch(
        self,
        key,
        query,
        gamma,
        dkbeta,
        dqg,
        dkg,
        beta,
        last_gamma,
        dgamma,
        token_start,
        length,
        out_q,
        out_k,
        out_g,
    ):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            terminal = vload(self.terminal_sum, 0)
            for row in range(self.batch_rows):
                token = token_start + row
                offset = row * _flash_gdn_grad.LANES
                qgrad = vdups(0.0, dtypes.float32, mask=mask)
                kgrad = vdups(0.0, dtypes.float32, mask=mask)
                ggrad = vdups(0.0, dtypes.float32, mask=mask)
                row_valid = vlts(
                    vdups(token, dtypes.int32, mask=mask), length, mask=mask
                )
                row_valid_qgrad = qgrad
                row_valid_kgrad = kgrad
                row_valid_ggrad = ggrad
                row_valid_terminal = terminal
                key_v = vcast(
                    vload_unpack(key, offset, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=mask,
                )
                query_v = vcast(
                    vload_unpack(query, offset, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=mask,
                )
                if const_expr(self.packed_gate):
                    eg = vload_broadcast(
                        self.gate_table, _flash_gdn_grad.CHUNK_SIZE + token
                    )
                    rho = vload_broadcast(
                        self.gate_table, 2 * _flash_gdn_grad.CHUNK_SIZE + token
                    )
                else:
                    g = vload(gamma, offset)
                    eg = vexp(g, mask=mask)
                    rho = vexp(vsub(vload(last_gamma, 0), g, mask=mask), mask=mask)
                beta_v = vload_broadcast(beta, token)
                dkb = vload(dkbeta, offset)
                dq = vload(dqg, offset)
                dk = vload(dkg, offset)
                ktilde = vmul(eg, key_v, mask=mask)
                dkt = vmul(beta_v, dkb, mask=mask)
                state_kgrad = vmul(rho, dk, mask=mask)
                # token 贡献和末项贡献使用同一个 FP32 项。
                kr_term = vmul(state_kgrad, key_v, mask=mask)
                qgrad = vmul(eg, dq, mask=mask)
                kgrad = vadd(vmul(eg, dkt, mask=mask), state_kgrad, mask=mask)
                # 逐特征保留 d_qg * qg + d_beta_k * weighted_k - d_kg * kg，收尾时再归约。
                ggrad = vsub(
                    vadd(
                        vmul(query_v, qgrad, mask=mask),
                        vmul(ktilde, dkt, mask=mask),
                        mask=mask,
                    ),
                    kr_term,
                    mask=mask,
                )
                # 只有最后一个有效 token 还要累加状态衰减项和所有 token 的 d_kg * kg。
                terminal = vadd(terminal, kr_term, mask=mask)
                last_row = veqs(
                    vdups(token, dtypes.int32, mask=mask), length - 1, mask=row_valid
                )
                last_row_ggrad = ggrad
                ggrad = vadd(ggrad, terminal, mask=mask)
                ggrad = vadd(ggrad, vmul(eg, vload(dgamma, 0), mask=mask), mask=mask)
                ggrad = vselect(ggrad, last_row_ggrad, cond_mask=last_row)
                qgrad = vselect(qgrad, row_valid_qgrad, cond_mask=row_valid)
                kgrad = vselect(kgrad, row_valid_kgrad, cond_mask=row_valid)
                ggrad = vselect(ggrad, row_valid_ggrad, cond_mask=row_valid)
                terminal = vselect(terminal, row_valid_terminal, cond_mask=row_valid)
                vstore(out_q, offset, qgrad, mask)
                vstore(out_k, offset, kgrad, mask)
                vstore(out_g, offset, ggrad, mask)
            vstore(self.terminal_sum, 0, terminal, mask)


class ValueBetaEpilogueVector:
    """管理当前 AIV 负责的一半 FP32 value 梯度及 BF16 输出存储。"""

    def __init__(self, shared: StageOneVector):
        self.beta = shared.beta_values
        self.d_value = shared.value_gradient
        self.d_value_out = shared.value_output

    @jit
    def process_chunk(self, gm_beta, gm_d_value, gm_d_value_out, chunk, valid_rows):
        subblock_idx = get_subblock_id()
        row_tile = chunk * get_subblock_dim() + subblock_idx
        source = tile_slice(
            gm_d_value,
            (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.VALUE_DIM),
            (row_tile, 0),
        )
        destination = tile_slice(
            gm_d_value_out,
            (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.VALUE_DIM),
            (row_tile, 0),
        )
        mem_copy(
            self.beta.next_write(),
            tile_slice(gm_beta, (_flash_gdn_grad.CHUNK_SIZE,), (chunk,)),
        )
        mem_copy(
            tile_slice(
                self.d_value.next_write(),
                (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.VALUE_DIM),
                (0, 0),
            ),
            source,
        )
        self._compute(
            self.beta.next_read(),
            self.d_value.next_read(),
            self.d_value_out.next_write(),
            valid_rows,
            subblock_idx * (_flash_gdn_grad.CHUNK_SIZE // 2),
        )
        mem_copy(
            destination,
            tile_slice(
                self.d_value_out.next_read(),
                (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.VALUE_DIM),
                (0, 0),
            ),
        )

    @jit
    def _compute(self, beta, d_value, output, valid_rows, row_start):
        # 使用激活后的 beta，尾块无效行写零。
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for token in range(_flash_gdn_grad.CHUNK_SIZE // 2):
                row_valid = vlts(
                    vdups(row_start + token, dtypes.int32, mask=full),
                    valid_rows,
                    mask=full,
                )
                weight = vload_broadcast(beta, row_start + token)
                for half in range_constexpr(2):
                    offset = (
                        token * _flash_gdn_grad.VALUE_DIM + half * _flash_gdn_grad.LANES
                    )
                    value = vmul(
                        vload(d_value, offset),
                        weight,
                        mask=full,
                    )
                    value = vselect(value, zero, cond_mask=row_valid)
                    vstore_pack(
                        output,
                        offset,
                        vcast(value, dtypes.bfloat16, mask=full),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )


class BetaCombineVector:
    """合并 FP32 beta 分支，仅在输出要求 BF16 时舍入。"""

    def __init__(self, shared: StageOneVector):
        self.beta = shared.beta_values
        self.d_beta_wy = shared.beta_gradient
        self.d_beta_out = shared.bf16_scalars
        self.beta_gradient_sum = shared.beta_gradient_sum

    @jit
    def process_chunk_single_pair(
        self,
        gm_beta,
        gm_d_beta_wy,
        gm_d_beta_pair,
        gm_d_beta_out,
        chunk,
        valid_rows,
        fused: dtypes.int64,
        inverse_factor: dtypes.float32,
    ):
        mem_copy(
            self.beta.next_write(),
            tile_slice(gm_beta, (_flash_gdn_grad.CHUNK_SIZE,), (chunk,)),
        )
        mem_copy(
            self.d_beta_wy.next_write(),
            tile_slice(gm_d_beta_wy, (_flash_gdn_grad.CHUNK_SIZE,), (chunk,)),
        )
        self._save_wy_gradient(self.d_beta_wy.next_read())
        mem_copy(
            self.d_beta_wy.next_write(),
            tile_slice(gm_d_beta_pair, (_flash_gdn_grad.CHUNK_SIZE,), (chunk,)),
        )
        if const_expr(gm_d_beta_out.dtype == dtypes.float32):
            output = self.beta_gradient_sum
        else:
            output = self.d_beta_out.next_write()
        self._combine_single_pair(
            self.beta.next_read(),
            self.d_beta_wy.next_read(),
            output,
            valid_rows,
            fused,
            inverse_factor,
        )
        if const_expr(gm_d_beta_out.dtype != dtypes.float32):
            output = self.d_beta_out.next_read()
        mem_copy(
            tile_slice(gm_d_beta_out, (_flash_gdn_grad.CHUNK_SIZE,), (chunk,)),
            output,
        )

    @jit
    def _save_wy_gradient(self, d_beta_wy):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            vstore(self.beta_gradient_sum, 0, vload(d_beta_wy, 0), mask)

    @jit
    def _combine_single_pair(
        self,
        beta,
        d_beta_pair,
        output,
        valid_rows,
        fused: dtypes.int64,
        inverse_factor: dtypes.float32,
    ):
        # 运行时开关在 VF 边界外的标量侧解析。
        if fused:
            self._combine_single_pair_constexpr(
                beta,
                d_beta_pair,
                output,
                valid_rows,
                True,
                inverse_factor,
            )
        else:
            self._combine_single_pair_constexpr(
                beta,
                d_beta_pair,
                output,
                valid_rows,
                False,
                inverse_factor,
            )

    @jit
    def _combine_single_pair_constexpr(
        self,
        beta,
        d_beta_pair,
        output,
        valid_rows,
        fused: Constexpr[bool],
        inverse_factor: dtypes.float32,
    ):
        # 先合并 WY 和 lower_kk 的贡献，再应用一次 sigmoid 导数。
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            total = vadd(
                vload(self.beta_gradient_sum, 0), vload(d_beta_pair, 0), mask=full
            )
            if const_expr(fused):
                activated = vload(beta, 0)
                derivative = vmul(
                    activated,
                    vadds(vmuls(activated, -inverse_factor, mask=full), 1.0, mask=full),
                    mask=full,
                )
                total = vmul(total, derivative, mask=full)
            valid, _ = update_mask(valid_rows, elem_bits=32)
            total = vselect(
                total, vdups(0.0, dtypes.float32, mask=full), cond_mask=valid
            )
            if const_expr(output.dtype == dtypes.float32):
                vstore(output, 0, total, full)
            else:
                vstore_pack(
                    output,
                    0,
                    vcast(total, dtypes.bfloat16, mask=full),
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )


class SingleHeadOutputPipeline:
    """单贡献者完整chunk的搬算接力；所有存储复用原有UB，不新增GM或UB分配。"""

    def __init__(
        self,
        vector,
        qbase,
        qpair,
        kbase,
        kpair,
        query,
        key,
        qrstd,
        krstd,
        outq,
        outk,
        chunk,
        batch,
        head,
        row_start,
        ratio,
        use_l2norm,
        retained=False,
    ):
        self.retained = retained
        self.vector = vector
        self.enabled = ratio == 1
        self.qbase, self.qpair, self.kbase, self.kpair = qbase, qpair, kbase, kpair
        self.query, self.key, self.qrstd, self.krstd = query, key, qrstd, krstd
        self.outq, self.outk = outq, outk
        self.chunk, self.batch, self.head, self.row_start = (
            chunk,
            batch,
            head,
            row_start,
        )
        self.use_l2norm = use_l2norm
        rows, width = (
            _flash_gdn_grad.CHUNK_SIZE // 2,
            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
        )
        pool = vector.head_io_pool
        if retained:
            # 每个 AIV 持有自己 32 行的因果梯度及原始 Q/K，仅需再加载基础梯度。
            self.fp = (
                vector.batch_fp32[0],
                vector.wy_diagonal_residual[0],
                vector.batch_fp32[1],
                vector.wy_diagonal_residual[1],
            )
        else:
            self.fp = tuple(
                from_tensor(
                    pool,
                    offset=i * rows * width * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                    layout=make_layout((rows, width)),
                )
                for i in range(4)
            )
        self.rs = tuple(
            from_tensor(
                pool,
                offset=(4 * rows * width + i * rows * 8)
                * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                layout=make_layout((rows, 8)),
            )
            for i in range(2)
        )
        self.low = vector.batch_bf16

    @jit
    def load(self):
        rows, width = (
            _flash_gdn_grad.CHUNK_SIZE // 2,
            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
        )
        first = get_subblock_id() * rows
        row = self.row_start + first
        shape = (rows, width)
        # 与gate不同的BF16行池先发射，保留可重叠的DMA窗口。
        if const_expr(not self.retained):
            if self.use_l2norm:
                mem_copy(
                    self.low[0],
                    _flash_gdn_grad._token_rows_tile(
                        self.query[self.batch, self.head, None, None], row, rows, width
                    ),
                )
                mem_copy(
                    self.low[1],
                    _flash_gdn_grad._token_rows_tile(
                        self.key[self.batch, self.head, None, None], row, rows, width
                    ),
                )
        tile = self.chunk * 2 + get_subblock_id()
        mem_copy(self.fp[0], tile_slice(self.qbase, shape, (tile, 0)))
        if const_expr(not self.retained):
            mem_copy(self.fp[1], tile_slice(self.qpair, shape, (tile, 0)))
        mem_copy(self.fp[2], tile_slice(self.kbase, shape, (tile, 0)))
        if const_expr(not self.retained):
            mem_copy(self.fp[3], tile_slice(self.kpair, shape, (tile, 0)))
        if self.use_l2norm:
            mem_copy(
                tile_slice(self.rs[0], (rows, 1), (0, 0)),
                _flash_gdn_grad._token_rows_tile(
                    self.qrstd[self.batch, self.head, None, None], row, rows, 1
                ),
            )
            mem_copy(
                tile_slice(self.rs[1], (rows, 1), (0, 0)),
                _flash_gdn_grad._token_rows_tile(
                    self.krstd[self.batch, self.head, None, None], row, rows, 1
                ),
            )

    @jit
    def finish(self):
        # 每行128维操作数先读入寄存器，再复用Q/K归一化输入所在行写出BF16结果。
        if self.use_l2norm:
            self.vector._finish_single_head_batch_constexpr(
                self.fp[0],
                self.fp[1],
                self.fp[2],
                self.fp[3],
                self.low[0],
                self.low[1],
                self.low[0],
                self.low[1],
                self.rs[0],
                self.rs[1],
                True,
                _flash_gdn_grad.CHUNK_SIZE // 2,
            )
        else:
            self.vector._finish_single_head_batch_constexpr(
                self.fp[0],
                self.fp[1],
                self.fp[2],
                self.fp[3],
                self.low[0],
                self.low[1],
                self.low[0],
                self.low[1],
                self.rs[0],
                self.rs[1],
                False,
                _flash_gdn_grad.CHUNK_SIZE // 2,
            )
        rows, width = (
            _flash_gdn_grad.CHUNK_SIZE // 2,
            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
        )
        row = self.row_start + get_subblock_id() * rows
        mem_copy(
            _flash_gdn_grad._token_rows_tile(
                self.outq[self.batch, self.head, None, None], row, rows, width
            ),
            self.low[0],
        )
        mem_copy(
            _flash_gdn_grad._token_rows_tile(
                self.outk[self.batch, self.head, None, None], row, rows, width
            ),
            self.low[1],
        )


class SingleChunkGateSensitivity:
    """计算阶段 1 中单个 chunk 的 FP32 gate 参数导数。

    加载 BF16 Q/K，在 VF 中逐寄存器提升；使用保存的入状态和出状态梯度，
    通过局部单位下三角求解对 chunk 输出、状态更新求 A_log/bias 导数。
    不保留整序列敏感度状态，不增加独立 kernel 启动。
    """

    def __init__(self):
        # 所有 DMA 槽均为深度一且仅供 Vector 使用；不重叠的字节窗口按 32 字节对齐，共用一个逻辑 Buffer 编号。
        # q/k 保持 BF16，VF 逐寄存器提升为 FP32；这些 DMA 窗口合计 67,872 字节，算术暂存另计。
        io_storage = RingBuffer(
            MemLoc.UB, dtypes.uint8, make_layout((67872,)), depth=1
        ).next_write()
        self.qk = from_tensor(
            io_storage,
            dtype=dtypes.bfloat16,
            layout=make_layout(
                (2 * _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            ),
            offset=0,
        )
        self.gamma = from_tensor(
            io_storage,
            dtype=dtypes.float32,
            layout=make_layout(
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            ),
            offset=32768,
        )
        # 系数与 value 通道无关，按 FP32 缓存。
        self.coefficients = Buffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((4, _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)),
        )
        self.beta_partial = from_tensor(
            io_storage,
            dtype=dtypes.float32,
            layout=make_layout((1, _flash_gdn_grad.CHUNK_SIZE)),
            offset=65536,
        )
        self.beta = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((1, _flash_gdn_grad.CHUNK_SIZE))
        )
        self.corrected = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((2, _flash_gdn_grad.CHUNK_SIZE))
        )
        # 保存 u、dZ 及跨 value 的 beta 和；只有最后一个输出消费结束后，Zdot 存储才能复用为三角矩阵梯度。
        self.beta_work = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((3, _flash_gdn_grad.CHUNK_SIZE))
        )
        self.low_io = from_tensor(
            io_storage,
            dtype=dtypes.bfloat16,
            layout=make_layout((2, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
            offset=65792,
        )
        self.state_io = from_tensor(
            io_storage,
            dtype=dtypes.float32,
            layout=make_layout((2, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
            offset=66304,
        )
        self.value_output = Buffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((2, _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF)),
        )
        self.loss = Buffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((1, _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH)),
        )
        # 长序列 dA 累加使用 Kahan 补偿；否则大量相互抵消的 FP32 项会产生与参考自身误差同量级的漂移，
        # cross_check 比值会进一步放大这种差异。
        self.loss_error = Buffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((1, _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH)),
        )
        self.publish = from_tensor(
            io_storage,
            dtype=dtypes.float32,
            layout=make_layout((1, _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH)),
            offset=67328,
        )
        # 构造有界 gate 时，暂存一行原始 gate 或 bias 的 FP32 值。
        self.gate_io = from_tensor(
            io_storage,
            dtype=dtypes.float32,
            layout=make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
            offset=67360,
        )
        # 累计 d(g_cumsum)/d(A_log)，softplus 下等于 g_cumsum。
        # 普通暂存在 g_cumsum 加载后由 Vector 写入，无需跨流水同步。
        self.gate_dot = Buffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout(
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            ),
        )
        self.gate_running = Buffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
        )
        self.gate_bias = Buffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
        )

    @jit
    def _copy_gate_dot(self, gamma, valid_rows):
        """softplus 下逐行满足 d(gamma)/d(A_log)=gamma。"""
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for row in range(valid_rows):
                for half in range(2):
                    offset = (
                        row * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        + half * _flash_gdn_grad.D_HALF
                    )
                    vstore(
                        self.gate_dot,
                        offset,
                        vload(gamma, offset),
                        full,
                    )

    @jit
    def _zero_gate_bias(self):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for half in range(2):
                vstore(
                    self.gate_bias,
                    half * _flash_gdn_grad.D_HALF,
                    vdups(0.0, dtypes.float32, mask=full),
                    full,
                )

    @jit
    def _load_gate_bias(self, bias_source, value_head):
        _flash_gdn_grad._load_scalar_gate(
            tile_slice(self.gate_io, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (0, 0)),
            bias_source,
            value_head,
            1,
            1,
            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
        )
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for half in range(2):
                offset = half * _flash_gdn_grad.D_HALF
                vstore(
                    self.gate_bias,
                    offset,
                    vload(self.gate_io, offset),
                    full,
                )

    @jit
    def _build_gate_dot_bounded_rows(
        self,
        gate_source,
        alog,
        bound,
        token_start,
        valid_rows,
        fp32_gate: Constexpr[bool],
    ):
        """每步暂存完整原始 gate 行，并扩展 gamma_dot。"""
        for row in range(valid_rows):
            if const_expr(fp32_gate):
                _flash_gdn_grad._load_scalar_gate(
                    tile_slice(
                        self.gate_io, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (0, 0)
                    ),
                    gate_source,
                    token_start + row,
                    1,
                    1,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                )
                staged = self.gate_io
            else:
                _flash_gdn_grad._load_scalar_gate(
                    tile_slice(
                        self.low_io, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (0, 0)
                    ),
                    gate_source,
                    token_start + row,
                    1,
                    1,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                )
                staged = self.low_io
            self._gate_dot_row(staged, row, alog, bound, fp32_gate)

    @jit
    def _gate_dot_row(self, staged, row, alog, bound, fp32_gate: Constexpr[bool]):
        # 两个 AIV 都生成完整的两个半区；系数及求解阶段读取完整 gate_dot 行，因此各 AIV 必须发布完整本地副本。
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for half in range(2):
                offset = half * _flash_gdn_grad.D_HALF
                if const_expr(fp32_gate):
                    raw = vload(staged, offset)
                else:
                    raw = vcast(
                        vload_unpack(staged, offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                bias = vload(self.gate_bias, offset)
                pre = vadd(raw, bias, mask=full)
                # 沿用通用 dA 路径的 logit 约定：有界 gate=B*sigmoid(+alpha*(bias+g))，
                # 因此 x=d(logit)/d(A_log)=alpha*(bias+g)，并保留其自身符号。
                alpha = vexp(vdups(alog, dtypes.float32, mask=full), mask=full)
                x = vmul(alpha, pre, mask=full)
                sigmoid = vdiv(
                    vdups(1.0, dtypes.float32, mask=full),
                    vadds(vexp(x, mask=full), 1.0, mask=full),
                    mask=full,
                )
                one_minus = vadds(vmuls(sigmoid, -1.0, mask=full), 1.0, mask=full)
                # G_dot=x*B*s*(1-s)；x 自带符号，边界系数使用公开的负值。
                step = vmuls(
                    vmul(vmul(x, sigmoid, mask=full), one_minus, mask=full),
                    bound,
                    mask=full,
                )
                running = vadd(vload(self.gate_running, offset), step, mask=full)
                vstore(self.gate_running, offset, running, full)
                vstore(
                    self.gate_dot,
                    row * _flash_gdn_grad.SUPPORTED_HEAD_DIM + offset,
                    running,
                    full,
                )

    @jit
    def _build_gate_dot(
        self,
        gamma,
        gate_source,
        bias_source,
        alog,
        bound,
        softplus,
        has_bias,
        value_head,
        token_start,
        valid_rows,
    ):
        """两种模式均将累计 d(gamma)/d(A_log) 发布到 gate_dot。"""
        # softplus 模式下 g_cumsum 对 A_log 的导数等于自身，有界模式需逐步累加。
        self._zero_gate_running()
        if softplus:
            self._copy_gate_dot(gamma, valid_rows)
        else:
            if has_bias:
                self._load_gate_bias(bias_source, value_head)
            else:
                self._zero_gate_bias()
            if const_expr(gate_source.dtype == dtypes.float32):
                self._build_gate_dot_bounded_rows(
                    gate_source, alog, bound, token_start, valid_rows, True
                )
            else:
                self._build_gate_dot_bounded_rows(
                    gate_source, alog, bound, token_start, valid_rows, False
                )

    @jit
    def process_chunk(
        self,
        q_source,
        k_source,
        gamma_source,
        value_source,
        output_source,
        initial_state_source,
        final_gradient_source,
        gm_beta,
        gm_dA,
        gm_dBias,
        raw_gate_source,
        gm_A_log,
        gm_dt_bias,
        raw_batch,
        value_head,
        token_start,
        valid_rows,
        scale,
        beta_fp32: Constexpr[bool],
        lower_bound,
        softplus,
        has_bias,
    ):
        """利用已有入状态和出状态梯度，对当前 chunk 求导。

        单位下三角求解在 VF 中提升前向有效 BF16 Q/K，无需额外整序列状态扫描或独立 kernel。
        """
        # dot 表示中间量对 A_log 或 bias 的导数。
        for row in range(valid_rows):
            mem_copy(
                tile_slice(self.qk, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (row, 0)),
                tile_slice(
                    q_source,
                    (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (token_start + row, 0),
                ),
            )
            mem_copy(
                tile_slice(
                    self.qk,
                    (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (_flash_gdn_grad.CHUNK_SIZE + row, 0),
                ),
                tile_slice(
                    k_source,
                    (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (token_start + row, 0),
                ),
            )
            _flash_gdn_grad._load_gate_cache(
                tile_slice(
                    self.gamma, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (row, 0)
                ),
                gamma_source,
                token_start + row,
                1,
                _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                0,
            )
            if const_expr(beta_fp32):
                self._save_beta(
                    row, gm_beta[raw_batch, value_head, token_start + row, 0]
                )
            else:
                beta_source = gm_beta[raw_batch, value_head, None, None]
                mem_copy(
                    tile_slice(self.low_io, (1, 1), (0, 0)),
                    tile_slice(beta_source, (1, 1), (token_start + row, 0)),
                )
                self._save_beta_low(row, self.low_io)
            mem_copy(
                tile_slice(
                    self.low_io, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (0, 0)
                ),
                tile_slice(
                    value_source,
                    (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (token_start + row, 0),
                ),
            )
            mem_copy(
                tile_slice(
                    self.low_io, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (1, 0)
                ),
                tile_slice(
                    output_source,
                    (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (token_start + row, 0),
                ),
            )
            self._convert_value_output(self.low_io, row)
        gate_alog = gm_A_log[value_head]
        for parameter in range(1 + has_bias):
            if parameter == 0:
                self._build_gate_dot(
                    self.gamma,
                    raw_gate_source,
                    gm_dt_bias,
                    gate_alog,
                    lower_bound,
                    softplus,
                    has_bias,
                    value_head,
                    token_start,
                    valid_rows,
                )
            else:
                self._build_bias_dot(
                    raw_gate_source,
                    gm_dt_bias,
                    gate_alog,
                    lower_bound,
                    softplus,
                    value_head,
                    token_start,
                    valid_rows,
                )
            self._build_coefficients(self.qk, self.gamma, valid_rows)
            self._zero_loss()
            for value in range(
                get_subblock_id() * _flash_gdn_grad.D_HALF,
                (get_subblock_id() + 1) * _flash_gdn_grad.D_HALF,
            ):
                mem_copy(
                    tile_slice(
                        self.state_io, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (0, 0)
                    ),
                    tile_slice(
                        initial_state_source,
                        (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                        (value, 0),
                    ),
                )
                mem_copy(
                    tile_slice(
                        self.state_io, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (1, 0)
                    ),
                    tile_slice(
                        final_gradient_source,
                        (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                        (value, 0),
                    ),
                )
                self._begin_value(self.state_io, self.gamma, valid_rows)
                for row in range(valid_rows):
                    self._solve_row(
                        self.qk,
                        self.gamma,
                        self.state_io,
                        row,
                        value,
                        valid_rows,
                        scale,
                    )
            mem_copy(self.publish, self.loss)
            parameter_row = _flash_gdn_grad._gate_parameter_row(gm_dA, value_head)
            if parameter == 0:
                mem_copy(
                    tile_slice(
                        gm_dA,
                        (1, _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH),
                        (parameter_row, 0),
                    ),
                    self.publish,
                    options=copy_options(atomic_add=True),
                )
            else:
                mem_copy(
                    tile_slice(
                        gm_dBias,
                        (1, _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH),
                        (parameter_row, 0),
                    ),
                    self.publish,
                    options=copy_options(atomic_add=True),
                )
            vec_sync_all()

    @jit
    def _zero_gate_running(self):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for half in range_constexpr(2):
                vstore(self.gate_running, half * _flash_gdn_grad.D_HALF, zero, full)

    @jit
    def _build_bias_dot(
        self,
        gate_source,
        bias_source,
        alog,
        bound,
        softplus,
        value_head,
        token_start,
        valid_rows,
    ):
        self._zero_gate_running()
        self._load_gate_bias(bias_source, value_head)
        for row in range(valid_rows):
            if const_expr(gate_source.dtype == dtypes.float32):
                _flash_gdn_grad._load_scalar_gate(
                    self.gate_io,
                    gate_source,
                    token_start + row,
                    1,
                    1,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                )
            else:
                _flash_gdn_grad._load_scalar_gate(
                    tile_slice(
                        self.low_io, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (0, 0)
                    ),
                    gate_source,
                    token_start + row,
                    1,
                    1,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                )
                self._convert_gate_row()
            if softplus:
                self._bias_dot_row(row, alog, bound, True)
            else:
                self._bias_dot_row(row, alog, bound, False)

    @jit
    def _convert_gate_row(self):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for half in range(2):
                offset = half * _flash_gdn_grad.D_HALF
                raw = vcast(
                    vload_unpack(
                        self.low_io, offset, unpack_mode=UnpackMode.B16_TO_B32
                    ),
                    dtypes.float32,
                    mask=full,
                )
                vstore(self.gate_io, offset, raw, full)

    @jit
    def _bias_dot_row(self, row, alog, bound, softplus: Constexpr[bool]):
        # 对偏置的敏感度：softplus 模式 dot(effective_gate_i)=-exp(A_log)*sigmoid(g_i+dt_bias)。
        # gate_running 累加 sum_{j<=i}dot(effective_gate_j)，得到 dot(g_cumsum_i)；有界分支使用 bound*alpha*s*(1-s)。
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            one = vdups(1.0, dtypes.float32, mask=full)
            rate = vexp(vdups(alog, dtypes.float32, mask=full), mask=full)
            for half in range(2):
                offset = half * _flash_gdn_grad.D_HALF
                shifted = vadd(
                    vload(self.gate_io, offset),
                    vload(self.gate_bias, offset),
                    mask=full,
                )
                step = vdups(0.0, dtypes.float32, mask=full)
                if const_expr(softplus):
                    sigmoid = vdiv(
                        one,
                        vadds(
                            vexp(vneg(shifted, mask=full), mask=full), 1.0, mask=full
                        ),
                        mask=full,
                    )
                    step = vneg(vmul(rate, sigmoid, mask=full), mask=full)
                else:
                    logit = vmul(rate, shifted, mask=full)
                    sigmoid = vdiv(
                        one,
                        vadds(vexp(vneg(logit, mask=full), mask=full), 1.0, mask=full),
                        mask=full,
                    )
                    slope = vmul(sigmoid, vsub(one, sigmoid, mask=full), mask=full)
                    step = vmuls(vmul(rate, slope, mask=full), bound, mask=full)
                running = vadd(vload(self.gate_running, offset), step, mask=full)
                vstore(self.gate_running, offset, running, full)
                vstore(
                    self.gate_dot,
                    row * _flash_gdn_grad.SUPPORTED_HEAD_DIM + offset,
                    running,
                    full,
                )

    @jit
    def _combine_beta_partials(self, other):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            combined = vadd(
                vload(self.beta_work, 2 * _flash_gdn_grad.CHUNK_SIZE),
                vload(other, 0),
                mask=full,
            )
            vstore(self.beta_work, 2 * _flash_gdn_grad.CHUNK_SIZE, combined, full)

    @jit
    def _save_beta(self, row, beta):
        with vf(mode="simd"):
            scalar, _ = update_mask(1, elem_bits=32)
            vstore_first(
                self.beta,
                row,
                vdups(beta, dtypes.float32, mask=scalar),
            )
            # vstore_first 在 32 字节存储单元内更新一个标量。

    @jit
    def _zero_loss(self):
        with vf(mode="simd"):
            scalar_storage, _ = update_mask(
                _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH, elem_bits=32
            )
            vstore(
                self.loss,
                0,
                vdups(0.0, dtypes.float32, mask=scalar_storage),
                scalar_storage,
            )
            vstore(
                self.loss_error,
                0,
                vdups(0.0, dtypes.float32, mask=scalar_storage),
                scalar_storage,
            )
            full = create_mask(pattern="all")
            vstore(
                self.beta_work,
                2 * _flash_gdn_grad.CHUNK_SIZE,
                vdups(0.0, dtypes.float32, mask=full),
                full,
            )

    @jit
    def _save_beta_low(self, row, beta_source):
        with vf(mode="simd"):
            scalar, _ = update_mask(1, elem_bits=32)
            beta = vcast(
                vload_unpack(beta_source, 0, unpack_mode=UnpackMode.B16_TO_B32),
                dtypes.float32,
                mask=scalar,
            )
            vstore_first(self.beta, row, beta)

    @jit
    def _convert_value_output(self, io, row):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            offset = get_subblock_id() * _flash_gdn_grad.D_HALF
            value = vcast(
                vload_unpack(io, offset, unpack_mode=UnpackMode.B16_TO_B32),
                dtypes.float32,
                mask=full,
            )
            output = vcast(
                vload_unpack(
                    io,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM + offset,
                    unpack_mode=UnpackMode.B16_TO_B32,
                ),
                dtypes.float32,
                mask=full,
            )
            vstore(self.value_output, row * _flash_gdn_grad.D_HALF, value, full)
            vstore(
                self.value_output,
                (_flash_gdn_grad.CHUNK_SIZE + row) * _flash_gdn_grad.D_HALF,
                output,
                full,
            )

    @jit
    def _begin_value(
        self,
        state,
        gamma,
        valid_rows,
    ):
        # 状态直接项：dot(next_chunk_state) 含 exp(last_g_cumsum)*dot(last_g_cumsum)*chunk_state。
        # 先把它与出口梯度 d_chunk_state_out 的内积计入 loss；v_new.T@kg 的参数敏感度随后按 token 加入。
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            scalar, _ = update_mask(1, elem_bits=32)
            zero = vdups(0.0, dtypes.float32, mask=full)
            vstore(self.corrected, 0, zero, full)
            vstore(self.corrected, _flash_gdn_grad.CHUNK_SIZE, zero, full)
            vstore(self.beta_work, 0, zero, full)
            vstore(self.beta_work, _flash_gdn_grad.CHUNK_SIZE, zero, full)
            loss = vload_broadcast(self.loss, 0)
            loss_error = vload_broadcast(self.loss_error, 0)
            for half in range(2):
                offset = half * _flash_gdn_grad.D_HALF
                last = vload(
                    gamma,
                    (valid_rows - 1) * _flash_gdn_grad.SUPPORTED_HEAD_DIM + offset,
                )
                last_dot = vload(
                    self.gate_dot,
                    (valid_rows - 1) * _flash_gdn_grad.SUPPORTED_HEAD_DIM + offset,
                )
                initial = vload(state, offset)
                seed = vload(state, _flash_gdn_grad.SUPPORTED_HEAD_DIM + offset)
                direct = vmul(
                    vmul(
                        vmul(vexp(last, mask=full), last_dot, mask=full),
                        initial,
                        mask=full,
                    ),
                    seed,
                    mask=full,
                )
                increment = vsub(
                    vreduce_sum(direct, mask=full), loss_error, mask=scalar
                )
                updated = vadd(loss, increment, mask=scalar)
                loss_error = vsub(
                    vsub(updated, loss, mask=scalar), increment, mask=scalar
                )
                loss = updated
            vstore_first(self.loss, 0, loss)
            vstore_first(self.loss_error, 0, loss_error)

    @jit
    def _build_coefficients(self, qk, gamma, valid_rows):
        # 面板顺序为 KK、KK 导数、QK、QK 导数。beta 和 scale 在 _solve_row 中应用。
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            scalar, _ = update_mask(1, elem_bits=32)
            for row in range(valid_rows):
                for col in range(row):
                    lower = vdups(0.0, dtypes.float32, mask=scalar)
                    lower_dot = vdups(0.0, dtypes.float32, mask=scalar)
                    output = vdups(0.0, dtypes.float32, mask=scalar)
                    output_dot = vdups(0.0, dtypes.float32, mask=scalar)
                    for half in range(2):
                        offset = half * _flash_gdn_grad.D_HALF
                        qi = vcast(
                            vload_unpack(
                                qk,
                                row * _flash_gdn_grad.SUPPORTED_HEAD_DIM + offset,
                                unpack_mode=UnpackMode.B16_TO_B32,
                            ),
                            dtypes.float32,
                            mask=full,
                        )
                        ki = vcast(
                            vload_unpack(
                                qk,
                                (_flash_gdn_grad.CHUNK_SIZE + row)
                                * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                                + offset,
                                unpack_mode=UnpackMode.B16_TO_B32,
                            ),
                            dtypes.float32,
                            mask=full,
                        )
                        kj = vcast(
                            vload_unpack(
                                qk,
                                (_flash_gdn_grad.CHUNK_SIZE + col)
                                * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                                + offset,
                                unpack_mode=UnpackMode.B16_TO_B32,
                            ),
                            dtypes.float32,
                            mask=full,
                        )
                        delta = vsub(
                            vload(
                                gamma, row * _flash_gdn_grad.SUPPORTED_HEAD_DIM + offset
                            ),
                            vload(
                                gamma, col * _flash_gdn_grad.SUPPORTED_HEAD_DIM + offset
                            ),
                            mask=full,
                        )
                        delta_dot = vsub(
                            vload(
                                self.gate_dot,
                                row * _flash_gdn_grad.SUPPORTED_HEAD_DIM + offset,
                            ),
                            vload(
                                self.gate_dot,
                                col * _flash_gdn_grad.SUPPORTED_HEAD_DIM + offset,
                            ),
                            mask=full,
                        )
                        key_ratio = vmul(kj, vexp(delta, mask=full), mask=full)
                        kk = vmul(ki, key_ratio, mask=full)
                        lower = vadd(lower, vreduce_sum(kk, mask=full), mask=scalar)
                        lower_dot = vadd(
                            lower_dot,
                            vreduce_sum(vmul(kk, delta_dot, mask=full), mask=full),
                            mask=scalar,
                        )
                        query_key = vmul(qi, key_ratio, mask=full)
                        output = vadd(
                            output, vreduce_sum(query_key, mask=full), mask=scalar
                        )
                        output_dot = vadd(
                            output_dot,
                            vreduce_sum(
                                vmul(query_key, delta_dot, mask=full), mask=full
                            ),
                            mask=scalar,
                        )
                    offset = row * _flash_gdn_grad.CHUNK_SIZE + col
                    vstore_first(self.coefficients, offset, lower)
                    vstore_first(
                        self.coefficients,
                        _flash_gdn_grad.CHUNK_SIZE * _flash_gdn_grad.CHUNK_SIZE
                        + offset,
                        lower_dot,
                    )
                    vstore_first(
                        self.coefficients,
                        2 * _flash_gdn_grad.CHUNK_SIZE * _flash_gdn_grad.CHUNK_SIZE
                        + offset,
                        output,
                    )
                    vstore_first(
                        self.coefficients,
                        3 * _flash_gdn_grad.CHUNK_SIZE * _flash_gdn_grad.CHUNK_SIZE
                        + offset,
                        output_dot,
                    )
                    vmem_bar("vst_vld")

    @jit
    def _solve_row(
        self,
        qk,
        gamma,
        state,
        row,
        value,
        valid_rows,
        scale: dtypes.float32,
    ):
        # 逐通道求解单位下三角系统，z 保存当前 v_new，seed 为该行 do。
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            scalar, _ = update_mask(1, elem_bits=32)
            beta = vload_broadcast(self.beta, row)
            # 直接构造未乘有效 beta 的局部修正量，不能由 v_new/beta 还原，因为 beta 可能为零。
            u = vload_broadcast(
                self.value_output,
                row * _flash_gdn_grad.D_HALF
                + value
                - get_subblock_id() * _flash_gdn_grad.D_HALF,
            )
            z = vmul(beta, u, mask=scalar)
            zdot = vdups(0.0, dtypes.float32, mask=scalar)
            odot = vdups(0.0, dtypes.float32, mask=scalar)
            diagonal_m = vdups(0.0, dtypes.float32, mask=scalar)
            final_coefficient = vdups(0.0, dtypes.float32, mask=scalar)
            final_coefficient_dot = vdups(0.0, dtypes.float32, mask=scalar)
            # 使用调用方提供的有效 q/k，以 FP32 构造右端项和直接敏感度。
            for half in range(2):
                offset = half * _flash_gdn_grad.D_HALF
                q = vcast(
                    vload_unpack(
                        qk,
                        row * _flash_gdn_grad.SUPPORTED_HEAD_DIM + offset,
                        unpack_mode=UnpackMode.B16_TO_B32,
                    ),
                    dtypes.float32,
                    mask=full,
                )
                k = vcast(
                    vload_unpack(
                        qk,
                        (_flash_gdn_grad.CHUNK_SIZE + row)
                        * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        + offset,
                        unpack_mode=UnpackMode.B16_TO_B32,
                    ),
                    dtypes.float32,
                    mask=full,
                )
                g = vload(gamma, row * _flash_gdn_grad.SUPPORTED_HEAD_DIM + offset)
                g_dot = vload(
                    self.gate_dot, row * _flash_gdn_grad.SUPPORTED_HEAD_DIM + offset
                )
                e = vexp(g, mask=full)
                initial = vload(state, offset)
                key_initial = vmul(vmul(e, k, mask=full), initial, mask=full)
                u = vsub(u, vreduce_sum(key_initial, mask=full), mask=scalar)
                z = vsub(
                    z,
                    vmul(beta, vreduce_sum(key_initial, mask=full), mask=scalar),
                    mask=scalar,
                )
                zdot = vsub(
                    zdot,
                    vmul(
                        beta,
                        vreduce_sum(vmul(g_dot, key_initial, mask=full), mask=full),
                        mask=scalar,
                    ),
                    mask=scalar,
                )
                q_direct = vmul(
                    vmul(vmul(g_dot, e, mask=full), q, mask=full),
                    initial,
                    mask=full,
                )
                odot = vadd(
                    odot,
                    vmuls(vreduce_sum(q_direct, mask=full), scale, mask=scalar),
                    mask=scalar,
                )
                diagonal_m = vadd(
                    diagonal_m,
                    vmuls(
                        vreduce_sum(vmul(q, k, mask=full), mask=full),
                        scale,
                        mask=scalar,
                    ),
                    mask=scalar,
                )
                last = vload(
                    gamma,
                    (valid_rows - 1) * _flash_gdn_grad.SUPPORTED_HEAD_DIM + offset,
                )
                last_dot = vload(
                    self.gate_dot,
                    (valid_rows - 1) * _flash_gdn_grad.SUPPORTED_HEAD_DIM + offset,
                )
                delta = vsub(last, g, mask=full)
                delta_dot = vsub(last_dot, g_dot, mask=full)
                kg = vmul(vexp(delta, mask=full), k, mask=full)
                seed = vload(state, _flash_gdn_grad.SUPPORTED_HEAD_DIM + offset)
                kg_seed = vmul(kg, seed, mask=full)
                final_coefficient = vadd(
                    final_coefficient, vreduce_sum(kg_seed, mask=full), mask=scalar
                )
                final_coefficient_dot = vadd(
                    final_coefficient_dot,
                    vreduce_sum(vmul(delta_dot, kg_seed, mask=full), mask=full),
                    mask=scalar,
                )
            # 仅依赖已解出的 j < i 各行，同时递推 v_new 及其参数导数。
            for col in range(row):
                offset = row * _flash_gdn_grad.CHUNK_SIZE + col
                lower = vload_broadcast(self.coefficients, offset)
                lower_dot = vload_broadcast(
                    self.coefficients,
                    _flash_gdn_grad.CHUNK_SIZE * _flash_gdn_grad.CHUNK_SIZE + offset,
                )
                output = vload_broadcast(
                    self.coefficients,
                    2 * _flash_gdn_grad.CHUNK_SIZE * _flash_gdn_grad.CHUNK_SIZE
                    + offset,
                )
                output_dot = vload_broadcast(
                    self.coefficients,
                    3 * _flash_gdn_grad.CHUNK_SIZE * _flash_gdn_grad.CHUNK_SIZE
                    + offset,
                )
                previous = vload_broadcast(self.corrected, col)
                previous_dot = vload_broadcast(
                    self.corrected, _flash_gdn_grad.CHUNK_SIZE + col
                )
                lower = vmul(beta, lower, mask=scalar)
                lower_dot = vmul(beta, lower_dot, mask=scalar)
                z = vsub(z, vmul(lower, previous, mask=scalar), mask=scalar)
                zdot = vsub(
                    zdot,
                    vadd(
                        vmul(lower_dot, previous, mask=scalar),
                        vmul(lower, previous_dot, mask=scalar),
                        mask=scalar,
                    ),
                    mask=scalar,
                )
                pair = vadd(
                    vmul(output_dot, previous, mask=scalar),
                    vmul(output, previous_dot, mask=scalar),
                    mask=scalar,
                )
                odot = vadd(odot, vmuls(pair, scale, mask=scalar), mask=scalar)
            vstore_first(self.corrected, row, z)
            vstore_first(self.corrected, _flash_gdn_grad.CHUNK_SIZE + row, zdot)
            loss = vload_broadcast(self.loss, 0)
            odot = vadd(odot, vmul(diagonal_m, zdot, mask=scalar), mask=scalar)
            seed = vload_broadcast(
                self.value_output,
                (_flash_gdn_grad.CHUNK_SIZE + row) * _flash_gdn_grad.D_HALF
                + value
                - get_subblock_id() * _flash_gdn_grad.D_HALF,
            )
            loss_error = vload_broadcast(self.loss_error, 0)
            increment = vsub(vmul(seed, odot, mask=scalar), loss_error, mask=scalar)
            updated = vadd(loss, increment, mask=scalar)
            loss_error = vsub(vsub(updated, loss, mask=scalar), increment, mask=scalar)
            loss = updated
            term = vadd(
                vmul(final_coefficient_dot, z, mask=scalar),
                vmul(final_coefficient, zdot, mask=scalar),
                mask=scalar,
            )
            increment = vsub(term, loss_error, mask=scalar)
            updated = vadd(loss, increment, mask=scalar)
            loss_error = vsub(vsub(updated, loss, mask=scalar), increment, mask=scalar)
            loss = updated
            vstore_first(self.loss, 0, loss)
            vstore_first(self.loss_error, 0, loss_error)

    @jit
    def _accumulate_beta_adjoint(self, valid_rows):
        """求解 L.T*a=dZ，并累加 a*U，不使用已舍入的 WY 缓存。"""
        # 逆序求解 (I + lower_kk).T @ a = d_v_new_seed，累加 a * residual 得到 beta 梯度。
        with vf(mode="simd"):
            scalar, _ = update_mask(1, elem_bits=32)
            for reverse_row in range(valid_rows):
                row = valid_rows - reverse_row - 1
                adjoint = vload_broadcast(
                    self.beta_work, _flash_gdn_grad.CHUNK_SIZE + row
                )
                for later in range(row + 1, valid_rows):
                    lower = vload_broadcast(
                        self.coefficients, later * _flash_gdn_grad.CHUNK_SIZE + row
                    )
                    beta_later = vload_broadcast(self.beta, later)
                    adjoint_later = vload_broadcast(
                        self.corrected, _flash_gdn_grad.CHUNK_SIZE + later
                    )
                    adjoint = vsub(
                        adjoint,
                        vmul(
                            vmul(beta_later, lower, mask=scalar),
                            adjoint_later,
                            mask=scalar,
                        ),
                        mask=scalar,
                    )
                vstore_first(self.corrected, _flash_gdn_grad.CHUNK_SIZE + row, adjoint)
                residual = vload_broadcast(self.beta_work, row)
                total = vload_broadcast(
                    self.beta_work, 2 * _flash_gdn_grad.CHUNK_SIZE + row
                )
                total = vadd(total, vmul(adjoint, residual, mask=scalar), mask=scalar)
                vstore_first(
                    self.beta_work, 2 * _flash_gdn_grad.CHUNK_SIZE + row, total
                )
                # 下一逆序行消费刚写入的梯度。
                vmem_bar("vst_vld")

    @jit
    def _cast_beta_gradient(
        self, output, row, fused_beta: dtypes.int64, inverse_factor: dtypes.float32
    ):
        # 运行时开关在 VF 边界外的标量侧解析。
        if fused_beta:
            self._cast_beta_gradient_constexpr(
                output,
                row,
                True,
                inverse_factor,
            )
        else:
            self._cast_beta_gradient_constexpr(
                output,
                row,
                False,
                inverse_factor,
            )

    @jit
    def _cast_beta_gradient_constexpr(
        self, output, row, fused_beta: Constexpr[bool], inverse_factor: dtypes.float32
    ):
        with vf(mode="simd"):
            scalar, _ = update_mask(1, elem_bits=32)
            total = vload_broadcast(
                self.beta_work, 2 * _flash_gdn_grad.CHUNK_SIZE + row
            )
            if const_expr(fused_beta):
                beta = vload_broadcast(self.beta, row)
                derivative = vmul(
                    beta,
                    vadds(vmuls(beta, -inverse_factor, mask=scalar), 1.0, mask=scalar),
                    mask=scalar,
                )
                total = vmul(total, derivative, mask=scalar)
            if const_expr(output.dtype == dtypes.float32):
                vstore(output, 0, total, scalar)
            else:
                vstore_pack(
                    output,
                    0,
                    vcast(total, dtypes.bfloat16, mask=scalar),
                    scalar,
                    pack_mode=PackMode.B32_TO_B16,
                )


class _StagedStageOneVector(StageOneVector):
    """阶段 1 有依赖关系的 Vector 阶段共享 UB 通道。

    前一生产者和消费者均结束后才允许复用；16 个通道不超过每 Vector 核的深度限制。
    """

    def __init__(
        self,
        batch_rows: bool = False,
        direct_results=False,
        fuse_base=False,
        resident_dr=None,
        resident_dw=None,
        reuse_result_planes=False,
        staged_scalar=False,
    ):
        self.direct_results = direct_results
        self.staged_scalar = staged_scalar
        self.reuse_result_planes = reuse_result_planes
        self.fuse_base = fuse_base
        if fuse_base:
            self.fused_terminal = _flash_gdn_grad._stage_one_scratch(
                "terminal", dtypes.float32, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            )
        # 只有 dQ/dK 驻留、使用两个 feature 平面时，16 行批量才放得下 32 KiB 直接结果池。
        # 非驻留 epilogue 需要四个平面，因此保持八行批量。
        self.head_batch_rows = (
            32
            if fuse_base
            else (16 if direct_results else _flash_gdn_grad.CAUSAL_BATCH_ROWS)
        )
        self.causal_results = None
        if direct_results:
            result_pool = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout(
                    (
                        3 * _flash_gdn_grad.CHUNK_SIZE // 2,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    )
                ),
                depth=1,
            ).next_write()
            self.causal_results = tuple(
                tile_slice(
                    result_pool,
                    (
                        _flash_gdn_grad.CHUNK_SIZE // 2,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    ),
                    (plane, 0),
                )
                for plane in range(3)
            )
        # raw gate 仅在归一化和基础梯度之后使用，独立分配避免与 packed gate 同锁。
        self.raw_gate_ub = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((1, _flash_gdn_grad.CHUNK_SIZE))
        )
        self.causal_l1 = None
        self.stacked_matrix = None
        if direct_results:
            n = _flash_gdn_grad.CHUNK_SIZE
            d = _flash_gdn_grad.KEY_DIM
            # 系数与特征面板由同一组 AIV 发布给 Cube，合用一个同步编号。
            # 保留原有的 NZ 布局和 L1 偏移，重算与反向融合时不再申请第 17 个编号。
            panels = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((2 * n, n + d)),
                depth=1,
            ).next_write()
            self.causal_l1 = (
                from_tensor(panels, layout=make_layout((2 * n, n)), data_format="nz"),
                from_tensor(
                    panels,
                    offset=2 * n * n * _flash_gdn_grad.BF16_ELEMENT_BYTES,
                    layout=make_layout((2 * n, d)),
                    data_format="nz",
                ),
                RingBuffer(
                    MemLoc.L1, dtypes.bfloat16, make_layout((n, d)), depth=1
                ).next_write(),
            )
        self.batch_rows = batch_rows
        self.cache_causal_inputs = False
        self.correct_wy_diagonal = batch_rows
        batch_height = _flash_gdn_grad.CHUNK_SIZE // 2
        batch_planes = 2 if reuse_result_planes else 3
        fp32_capacity = 15 + (batch_planes * batch_height if batch_rows else 0)
        if self.correct_wy_diagonal:
            fp32_capacity += batch_height if resident_dr is None else 0
            fp32_capacity += batch_height if resident_dw is None else 0
        bf16_capacity = 8 + (2 * batch_height if batch_rows else 0)
        fp32_storage = _flash_gdn_grad._stage_one_scratch(
            "fp32", dtypes.float32, (fp32_capacity, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
        )
        bf16_storage = _flash_gdn_grad._stage_one_scratch(
            "bf16", dtypes.bfloat16, (bf16_capacity, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
        )
        fp32_row_pool = fp32_storage[:15, None]
        bf16_row_pool = bf16_storage[:8, None]
        offset = 15
        if self.correct_wy_diagonal:
            residual_v = resident_dr
            residual_w = resident_dw
            self.wy_diagonal_residual = (residual_v, residual_w)
        if batch_rows:
            batch_indices = (0, 0, 1) if reuse_result_planes else (0, 1, 2)
            self.batch_fp32 = tuple(
                fp32_storage[
                    offset + i * batch_height : offset + (i + 1) * batch_height, None
                ]
                for i in batch_indices
            )
            self.batch_bf16 = tuple(
                bf16_storage[8 + i * batch_height : 8 + (i + 1) * batch_height, None]
                for i in range(2)
            )
            self.gqa_pair_storage = bf16_storage[8 : 8 + 2 * batch_height, None]
            self.batch_scalar = _flash_gdn_grad._stage_one_scratch(
                "batch_scalar", dtypes.float32, (1, batch_height)
            ).view(batch_height)
        self.bf16_rows = tuple(
            tile_slice(
                bf16_row_pool, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (index, 0)
            )
            for index in range(8)
        )
        self.fp32_rows = tuple(
            tile_slice(
                fp32_row_pool, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (index, 0)
            )
            for index in range(15)
        )
        scalar_storage = _flash_gdn_grad._stage_one_scratch(
            "scalars", dtypes.float32, (1, 5 * _flash_gdn_grad.CHUNK_SIZE + 16 + 592)
        )
        beta_storage = scalar_storage[None, : 5 * _flash_gdn_grad.CHUNK_SIZE + 16]
        self.beta_values = _flash_gdn_grad._FixedScratchSlot(
            beta_storage[None, : _flash_gdn_grad.CHUNK_SIZE].view(
                _flash_gdn_grad.CHUNK_SIZE
            )
        )
        self.beta_tile = beta_storage[
            None, 2 * _flash_gdn_grad.CHUNK_SIZE : 3 * _flash_gdn_grad.CHUNK_SIZE
        ].view(_flash_gdn_grad.CHUNK_SIZE)
        self.beta_gradient = _flash_gdn_grad._FixedScratchSlot(
            beta_storage[
                None, _flash_gdn_grad.CHUNK_SIZE : 2 * _flash_gdn_grad.CHUNK_SIZE
            ].view(_flash_gdn_grad.CHUNK_SIZE)
        )
        self.fp32_scalars = tuple(
            _flash_gdn_grad._FixedScratchSlot(
                beta_storage[
                    None,
                    3 * _flash_gdn_grad.CHUNK_SIZE + 8 * i : 3
                    * _flash_gdn_grad.CHUNK_SIZE
                    + 8 * i
                    + 1,
                ].view(1)
            )
            for i in range(2)
        )
        self.beta_gradient_sum = beta_storage[
            None,
            3 * _flash_gdn_grad.CHUNK_SIZE + 16 : 4 * _flash_gdn_grad.CHUNK_SIZE + 16,
        ].view(_flash_gdn_grad.CHUNK_SIZE)
        self.partial_beta = beta_storage[
            None,
            4 * _flash_gdn_grad.CHUNK_SIZE + 16 : 5 * _flash_gdn_grad.CHUNK_SIZE + 16,
        ]
        self.bf16_scalars = _flash_gdn_grad._FixedScratchSlot(
            _flash_gdn_grad._stage_one_scratch(
                "low_scalars", dtypes.bfloat16, (1, _flash_gdn_grad.CHUNK_SIZE)
            ).view(_flash_gdn_grad.CHUNK_SIZE)
        )
        # FP32 gate 复用三个 64×64 平面，当前批次结束后才能切换槽位。
        self.value_gradient = _flash_gdn_grad._FixedScratchSlot(
            _flash_gdn_grad._stage_one_scratch(
                "value_gradient",
                dtypes.float32,
                (
                    max(
                        3 * _flash_gdn_grad.CHUNK_SIZE // 2,
                        12 * _flash_gdn_grad.CAUSAL_BATCH_ROWS,
                    ),
                    _flash_gdn_grad.VALUE_DIM,
                ),
            )
        )
        output_rows = (
            2 * _flash_gdn_grad.CHUNK_SIZE
            if direct_results or fuse_base
            else _flash_gdn_grad.CHUNK_SIZE
        )
        self.value_output = _flash_gdn_grad._FixedScratchSlot(
            _flash_gdn_grad._stage_one_scratch(
                "value_output",
                dtypes.bfloat16,
                (2 * _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.VALUE_DIM),
            )[:output_rows, None]
        )
        # 标量累加器使用同一固定槽位中互不重叠的视图，保持完整字节容量并共用一个 Vector Buffer 编号。
        accumulator_fields = (
            ("terminal_sum", _flash_gdn_grad.LANES),
            ("gate_running", _flash_gdn_grad.D_HALF),
            ("gate_bias_sum", _flash_gdn_grad.D_HALF),
            ("gate_alog_sum", _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH),
            ("gate_task_bias_sum", _flash_gdn_grad.SUPPORTED_HEAD_DIM),
            ("gate_task_alog_sum", _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH),
            ("head_query_sum", _flash_gdn_grad.SUPPORTED_HEAD_DIM),
            ("head_key_sum", _flash_gdn_grad.SUPPORTED_HEAD_DIM),
        )
        accumulator_pool = scalar_storage[None, 5 * _flash_gdn_grad.CHUNK_SIZE + 16 :]
        offset = 0
        for name, width in accumulator_fields:
            setattr(self, name, accumulator_pool[None, offset : offset + width])
            offset += width

    @jit
    def load_causal_cache(self, gm_query, gm_key, gm_gamma, chunk):
        # WY 归约已结束，私有 tile 可复用到因果轮次结束，不增加分配或运算。
        shape = (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
        half_tile = chunk * 2 + get_subblock_id()
        mem_copy(self.batch_bf16[0], tile_slice(gm_query, shape, (half_tile, 0)))
        # WY 的 beta 归约已加载 K，后续 causal 继续复用。

    @jit
    def prepare_saved_dw_residual(self):
        residual = self.wy_diagonal_residual[1]
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            for block in range(
                _ROWS_PER_VECTOR * _flash_gdn_grad.KEY_DIM // _flash_gdn_grad.LANES
            ):
                offset = block * _flash_gdn_grad.LANES
                value = vneg(vload(residual, offset), mask=mask)
                low = vcast(value, dtypes.bfloat16, mask=mask)
                restored = vcast(low, dtypes.float32, mask=mask)
                vstore(residual, offset, vsub(value, restored, mask=mask), mask)
            vmem_bar("vst_vld")

    @jit
    def load_full_chunk_rows(
        self,
        gm_source,
        source_row,
        gm_destination,
        destination_row,
        width: Constexpr[int],
        cast_bf16: Constexpr[bool] = False,
        wy_residual: Constexpr[int] = -1,
        valid_rows: dtypes.int64 = _ROWS_PER_VECTOR,
        resident=None,
    ):
        """每个 AIV 最多复制 32 个有效行，保留 stride 并清零尾部。"""
        rows = _flash_gdn_grad.CHUNK_SIZE // 2
        if const_expr(gm_source.dtype == dtypes.bfloat16):
            write = from_tensor(
                self.value_output.next_write(), layout=make_layout((rows, width))
            )
            self._load_chunk_input(write, gm_source, source_row, width, valid_rows)
            read = from_tensor(
                self.value_output.next_read(), layout=make_layout((rows, width))
            )
            mem_copy(
                tile_slice(gm_destination, (rows, width), (destination_row // rows, 0)),
                read,
            )
        else:
            if const_expr(resident is None):
                write = from_tensor(
                    self.value_gradient.next_write(), layout=make_layout((rows, width))
                )
                self._load_chunk_input(write, gm_source, source_row, width, valid_rows)
                read = from_tensor(
                    self.value_gradient.next_read(), layout=make_layout((rows, width))
                )
            else:
                read = resident
            if const_expr(cast_bf16):
                output = from_tensor(
                    self.value_output.next_write(), layout=make_layout((rows, width))
                )
                with vf(mode="simd"):
                    mask = create_mask(pattern="all")
                    for lane_block in range(rows * width // _flash_gdn_grad.LANES):
                        offset = lane_block * _flash_gdn_grad.LANES
                        value = vload(read, offset)
                        low = vcast(value, dtypes.bfloat16, mask=mask)
                        if const_expr(self.correct_wy_diagonal and wy_residual >= 0):
                            restored = vcast(low, dtypes.float32, mask=mask)
                            vstore(
                                self.wy_diagonal_residual[wy_residual],
                                offset,
                                vsub(value, restored, mask=mask),
                                mask,
                            )
                        vstore_pack(
                            output,
                            offset,
                            low,
                            mask,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                    if const_expr(self.correct_wy_diagonal and wy_residual >= 0):
                        vmem_bar("vst_vld")
                result = from_tensor(
                    self.value_output.next_read(), layout=make_layout((rows, width))
                )
            else:
                result = read
            mem_copy(
                tile_slice(gm_destination, (rows, width), (destination_row // rows, 0)),
                result,
            )

    @jit
    def load_beta_window(
        self, gm_source, source_row, gm_destination, chunk, valid_rows
    ):
        window = gm_source[None, None, source_row : source_row + valid_rows, None]
        source = tile_slice(window, (_flash_gdn_grad.CHUNK_SIZE, 1), (0, 0))[
            :valid_rows, None
        ]
        output = self.beta_values.next_write()
        if const_expr(gm_source.dtype == dtypes.float32):
            _flash_gdn_grad._load_zero_padded(
                output.view(1, _flash_gdn_grad.CHUNK_SIZE), source.permute((1, 0))
            )
        else:
            _flash_gdn_grad._load_zero_padded(
                self.bf16_scalars.next_write().view(1, _flash_gdn_grad.CHUNK_SIZE),
                source.permute((1, 0)),
            )
            low = self.bf16_scalars.next_read()
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                value = vcast(
                    vload_unpack(low, 0, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=full,
                )
                vstore(output, 0, value, full)

    @jit
    def load_contiguous_beta_chunk(self, gm_source, source_row, gm_destination, chunk):
        """整段加载连续 beta 向量，避免 64 次标量 DMA。"""
        # SDK 的保留索引切片会保留前导单元素轴；调用方约束保证 tile 恰好包含 64 个连续标量。
        source = _flash_gdn_grad._full_token_tile(gm_source, source_row, 1).view(
            _flash_gdn_grad.CHUNK_SIZE
        )
        output = self.beta_values.next_write()
        if const_expr(gm_source.dtype == dtypes.float32):
            mem_copy(output, source)
        else:
            mem_copy(self.bf16_scalars.next_write(), source)
            low = self.bf16_scalars.next_read()
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                value = vcast(
                    vload_unpack(low, 0, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=full,
                )
                vstore(output, 0, value, full)

    @jit
    def load_strided_beta_chunk(self, gm_source, source_row, gm_destination, chunk):
        """DMA 时收集带 stride 的 beta 列，仅在需要时转换 dtype。"""
        source = _flash_gdn_grad._full_token_tile(gm_source, source_row, 1)
        output = self.beta_values.next_write()
        if const_expr(gm_source.dtype == dtypes.float32):
            mem_copy(
                output.view(1, _flash_gdn_grad.CHUNK_SIZE),
                source.permute((1, 0)),
                options=copy_options(engine="nddma"),
            )
        else:
            mem_copy(
                self.bf16_scalars.next_write().view(1, _flash_gdn_grad.CHUNK_SIZE),
                source.permute((1, 0)),
                options=copy_options(engine="nddma"),
            )
            read = self.bf16_scalars.next_read()
            with vf(mode="simd"):
                mask = create_mask(pattern="all")
                value = vcast(
                    vload_unpack(read, 0, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=mask,
                )
                vstore(output, 0, value, mask)

    @jit
    def load_compact_softplus_gate(
        self,
        valid_rows,
        gm_raw_gate,
        gm_dt_bias,
        raw_row_start,
        raw_head,
        has_bias: dtypes.int64,
    ):
        rows = _flash_gdn_grad.CHUNK_SIZE
        raw = from_tensor(
            self.raw_gate_ub, dtype=gm_raw_gate.dtype, layout=make_layout((1, rows))
        )
        scalar_source = from_tensor(
            gm_raw_gate,
            layout=make_layout(
                (gm_raw_gate.shape[-2], 1),
                stride=(gm_raw_gate.physical_layout.stride[-2], 1),
            ),
        )
        window = scalar_source[raw_row_start : raw_row_start + valid_rows, None]
        mem_copy(
            raw[None, :valid_rows],
            window.permute((1, 0)),
            options=copy_options(engine="nddma"),
        )

    @jit
    def finish_compact_softplus_gate(
        self,
        valid_rows,
        gm_d_gate_pair,
        gm_raw_gate,
        gm_dt_bias,
        gm_public_d_gate,
        flat_chunk,
        raw_row_start,
        raw_half,
        raw_head,
        alog,
        has_bias: dtypes.int64,
        row_path: dtypes.int64,
    ):
        rows = _flash_gdn_grad.CHUNK_SIZE
        inputs = self.value_gradient.next_write()
        base = self.fp32_rows[7]
        pair = self.fp32_rows[6]
        if not row_path:
            mem_copy(
                pair,
                tile_slice(gm_d_gate_pair, (1, rows), (flat_chunk * rows, raw_half)),
            )
        packed = from_tensor(
            inputs,
            offset=2 * rows * _flash_gdn_grad.FP32_ELEMENT_BYTES,
            layout=make_layout((rows,)),
        )
        raw_read = from_tensor(
            self.raw_gate_ub, dtype=gm_raw_gate.dtype, layout=make_layout((1, rows))
        )
        bias_value = 0.0
        if has_bias:
            bias = from_tensor(
                gm_dt_bias,
                layout=make_layout(
                    (gm_dt_bias.shape[-2], 1),
                    stride=(gm_dt_bias.physical_layout.stride[-2], 1),
                ),
            )
            bias_value = bias[raw_head, 0]
        self._scan_softplus_scalar(
            base, pair, raw_read, bias_value, packed, alog, valid_rows
        )
        scalar_destination = from_tensor(
            gm_public_d_gate,
            layout=make_layout(
                (gm_public_d_gate.shape[-2], 1),
                stride=(gm_public_d_gate.physical_layout.stride[-2], 1),
            ),
        )
        mem_copy(
            scalar_destination[raw_row_start : raw_row_start + valid_rows, None],
            from_tensor(packed, layout=make_layout((rows, 1)))[:valid_rows, None],
            options=copy_options(atomic_add=True),
        )

    @jit
    def _scan_softplus_scalar(self, base, pair, raw, bias, packed, alog, valid_rows):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            one, _ = update_mask(1, elem_bits=32)
            step = vadd(vload(base, 0), vload(pair, 0), mask=full)
            live, _ = update_mask(valid_rows, elem_bits=32)
            zero = vdups(0.0, dtypes.float32, mask=full)
            step = vselect(step, zero, cond_mask=live)
            # Inclusive suffix sum over 64 tokens, doubling the span each round.
            for power in range_constexpr(6):
                lanes, _ = update_mask(64 - (1 << power), elem_bits=32)
                idx = varange(1 << power, dtypes.int32)
                idx = vselect(idx, vdups(0, dtypes.int32, mask=full), cond_mask=lanes)
                carry = vgather_reg(step, vreinterpret(idx, dtypes.uint32))
                step = vselect(vadd(step, carry, mask=full), step, cond_mask=lanes)
            if const_expr(raw.dtype == dtypes.float32):
                raw_values = vload(raw, 0)
            else:
                raw_values = vcast(
                    vload_unpack(raw, 0, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=full,
                )
            raw_values = vselect(raw_values, zero, cond_mask=live)
            alpha = vexp(vdups(alog, dtypes.float32, mask=full), mask=full)
            x = vadds(raw_values, bias, mask=full)
            negative = vmins(x, 0.0, mask=full)
            positive = vmaxs(x, 0.0, mask=full)
            tiny_exp = vexp(vsub(negative, positive, mask=full), mask=full)
            denom = vadds(tiny_exp, 1.0, mask=full)
            sigmoid = vdiv(
                vselect(
                    tiny_exp,
                    vdups(1.0, dtypes.float32, mask=full),
                    cond_mask=vlts(x, 0.0, mask=full),
                ),
                denom,
                mask=full,
            )
            d_raw = vmuls(
                vmul(step, vmul(alpha, sigmoid, mask=full), mask=full), -1.0, mask=full
            )
            softplus = vadd(positive, vlog(denom, mask=full), mask=full)
            d_alog = vmuls(
                vmul(step, vmul(alpha, softplus, mask=full), mask=full), -1.0, mask=full
            )
            lanes, _ = update_mask(
                _flash_gdn_grad.GATE_SCALAR_TRANSFER_WIDTH, elem_bits=32
            )
            zeros = vdups(0.0, dtypes.float32, mask=full)
            vstore(
                self.gate_bias_sum,
                0,
                vselect(vreduce_sum(d_raw, mask=full), zeros, cond_mask=one),
                lanes,
            )
            vstore(
                self.gate_alog_sum,
                0,
                vselect(vreduce_sum(d_alog, mask=full), zeros, cond_mask=one),
                lanes,
            )
            vstore(packed, 0, d_raw, full)
            vmem_bar("vst_vld")

    @jit
    def _finish_gqa_batch(
        self,
        inputs,
        query_norm,
        query_out,
        query_rstd,
        use_l2norm: dtypes.int64,
        live,
    ):
        if use_l2norm:
            self._finish_gqa_batch_constexpr(
                inputs, query_norm, query_out, query_rstd, True, live
            )
        else:
            self._finish_gqa_batch_constexpr(
                inputs, query_norm, query_out, query_rstd, False, live
            )

    @jit
    def _finish_gqa_batch_constexpr(
        self,
        inputs,
        query_norm,
        query_out,
        query_rstd,
        use_l2norm: Constexpr[bool],
        live,
    ):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            for row in range(live):
                offset = row * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                high = offset + _flash_gdn_grad.D_HALF
                if const_expr(len(inputs) == 2):
                    q0 = vadd(
                        _round_head_gradient(vload(inputs[0], offset), mask),
                        _round_head_gradient(vload(inputs[1], offset), mask),
                        mask=mask,
                    )
                    q1 = vadd(
                        _round_head_gradient(vload(inputs[0], high), mask),
                        _round_head_gradient(vload(inputs[1], high), mask),
                        mask=mask,
                    )
                else:
                    q0 = _sum_gqa_pair(
                        inputs[0], inputs[1], inputs[2], inputs[3], offset, mask
                    )
                    q1 = _sum_gqa_pair(
                        inputs[0], inputs[1], inputs[2], inputs[3], high, mask
                    )
                qout0 = q0
                qout1 = q1
                if const_expr(use_l2norm):
                    q0 = _round_head_gradient(q0, mask)
                    q1 = _round_head_gradient(q1, mask)
                    qscale = vload_broadcast(query_rstd, row * 8)
                    qn0 = vcast(
                        vload_unpack(
                            query_norm, offset, unpack_mode=UnpackMode.B16_TO_B32
                        ),
                        dtypes.float32,
                        mask=mask,
                    )
                    qn1 = vcast(
                        vload_unpack(
                            query_norm,
                            offset + _flash_gdn_grad.D_HALF,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        ),
                        dtypes.float32,
                        mask=mask,
                    )
                    qdot = vdup(
                        vadd(
                            vreduce_sum(vmul(qn0, q0, mask=mask), mask=mask),
                            vreduce_sum(vmul(qn1, q1, mask=mask), mask=mask),
                            mask=mask,
                        ),
                        mask=mask,
                    )
                    qout0 = vmul(
                        vsub(q0, vmul(qn0, qdot, mask=mask), mask=mask),
                        qscale,
                        mask=mask,
                    )
                    qout1 = vmul(
                        vsub(q1, vmul(qn1, qdot, mask=mask), mask=mask),
                        qscale,
                        mask=mask,
                    )
                vstore_pack(
                    query_out,
                    offset,
                    vcast(qout0, dtypes.bfloat16, mask=mask),
                    mask,
                    pack_mode=PackMode.B32_TO_B16,
                )
                vstore_pack(
                    query_out,
                    offset + _flash_gdn_grad.D_HALF,
                    vcast(qout1, dtypes.bfloat16, mask=mask),
                    mask,
                    pack_mode=PackMode.B32_TO_B16,
                )

    @jit
    def finish_gqa_pair_chunk(
        self,
        gm_q_base,
        gm_q_pair,
        gm_k_base,
        gm_k_pair,
        gm_effective_query,
        gm_effective_key,
        gm_q_rstd,
        gm_k_rstd,
        gm_public_d_query,
        gm_public_d_key,
        block_idx,
        raw_batch,
        qk_head,
        start_token,
        use_l2norm: dtypes.int64,
        live_rows,
        resident_dqg,
        resident_dkg,
        row_path: dtypes.int64,
    ):
        """Reduce a pair of value heads in batches, then apply the common Q/K normalization."""
        rows = 32
        features = _flash_gdn_grad.SUPPORTED_HEAD_DIM
        shape = (rows, features)
        groups = _flash_gdn_grad.CHUNK_SIZE // rows
        q = gm_effective_query[raw_batch, qk_head, None, None]
        k = gm_effective_key[raw_batch, qk_head, None, None]
        q_scale = gm_q_rstd[raw_batch, qk_head, None, None]
        k_scale = gm_k_rstd[raw_batch, qk_head, None, None]
        dq = gm_public_d_query[raw_batch, qk_head, None, None]
        dk = gm_public_d_key[raw_batch, qk_head, None, None]
        for group in range(
            get_subblock_id(), (live_rows + rows - 1) // rows, get_subblock_dim()
        ):
            live = min(rows, live_rows - group * rows)
            first = block_idx * groups + group
            second = first + get_block_num() * groups
            row = start_token + group * rows
            fp = self.value_gradient.next_write()
            low = self.value_output.next_write()
            # 复用 WY、dQg 和两块连续的 BF16 暂存区，一次处理每个 AIV 的 32 行。
            inputs = (
                tile_slice(fp, shape, (0, 0)),
                tile_slice(fp, shape, (1, 0)),
                from_tensor(resident_dqg, layout=make_layout(shape)),
                self.batch_fp32[0],
                self.wy_diagonal_residual[0],
                from_tensor(low, dtype=dtypes.float32, layout=make_layout(shape)),
                self.batch_fp32[2],
                self.wy_diagonal_residual[1],
            )
            if not row_path:
                mem_copy(inputs[0], tile_slice(gm_q_base, shape, (first, 0)))
                mem_copy(inputs[1], tile_slice(gm_q_pair, shape, (first, 0)))
                mem_copy(inputs[2], tile_slice(gm_q_base, shape, (second, 0)))
            scales = from_tensor(
                fp,
                offset=2 * rows * features * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                layout=make_layout((2 * rows, 8)),
            )
            q_s = tile_slice(scales, (rows, 8), (0, 0))
            k_s = tile_slice(scales, (rows, 8), (1, 0))
            if use_l2norm:
                mem_copy(
                    q_s[:live, :1],
                    _flash_gdn_grad._token_rows_tile(q_scale, row, rows, 1)[
                        :live, None
                    ],
                )
                mem_copy(
                    k_s[:live, :1],
                    _flash_gdn_grad._token_rows_tile(k_scale, row, rows, 1)[
                        :live, None
                    ],
                )
            if not row_path:
                mem_copy(inputs[5], tile_slice(gm_k_pair, shape, (first, 0)))
            fp = self.value_gradient.next_read()
            low = self.value_output.next_read()
            scales = from_tensor(
                fp,
                offset=2 * rows * features * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                layout=make_layout((2 * rows, 8)),
            )
            query_out = tile_slice(low, shape, (2, 0))
            key_out = tile_slice(low, shape, (3, 0))
            if row_path:
                self._finish_gqa_batch(
                    (from_tensor(resident_dqg, layout=make_layout(shape)), inputs[3]),
                    self.batch_bf16[0],
                    query_out,
                    q_s,
                    use_l2norm,
                    live,
                )
                self._finish_gqa_batch(
                    (from_tensor(resident_dkg, layout=make_layout(shape)), inputs[6]),
                    self.batch_bf16[1],
                    key_out,
                    k_s,
                    use_l2norm,
                    live,
                )
            else:
                self._finish_gqa_batch(
                    (inputs[0], inputs[1], inputs[2], inputs[3]),
                    self.batch_bf16[0],
                    query_out,
                    q_s,
                    use_l2norm,
                    live,
                )
                mem_copy(inputs[4], tile_slice(gm_k_base, shape, (first, 0)))
                mem_copy(inputs[6], tile_slice(gm_k_base, shape, (second, 0)))
                self._finish_gqa_batch(
                    (inputs[4], inputs[5], inputs[6], inputs[7]),
                    self.batch_bf16[1],
                    key_out,
                    k_s,
                    use_l2norm,
                    live,
                )
            mem_copy(
                _flash_gdn_grad._token_rows_tile(dq, row, rows, features)[:live, None],
                query_out[:live, None],
            )
            mem_copy(
                _flash_gdn_grad._token_rows_tile(dk, row, rows, features)[:live, None],
                key_out[:live, None],
            )

    @jit
    def finish_single_head_chunk(
        self,
        gm_d_query_base,
        gm_d_query_pair,
        gm_d_key_base,
        gm_d_key_pair,
        gm_effective_query,
        gm_effective_key,
        gm_q_rstd,
        gm_k_rstd,
        gm_public_d_query,
        gm_public_d_key,
        flat_chunk,
        effective_batch,
        effective_head,
        effective_row_start,
        raw_batch,
        raw_row_start,
        use_l2norm: dtypes.int64,
        resident_pair: Constexpr[bool] = False,
        valid_rows: dtypes.int64 = _metadata.CHUNK_SIZE,
    ):
        # Q/K 仅有一个贡献者时，按完整行组处理；两个 AIV 各负责连续、不重叠的 32 行。
        # GM 视图保留公开布局的实际 stride，包括带 stride 的有效 Q/K 和逆范数缓存。
        query_destination = gm_public_d_query[raw_batch, effective_head, None, None]
        key_destination = gm_public_d_key[raw_batch, effective_head, None, None]
        query_source = gm_effective_query[effective_batch, effective_head, None, None]
        key_source = gm_effective_key[effective_batch, effective_head, None, None]
        # 驻留 Q/K 对仅需两个 FP32 输入平面，16 行及补齐后的逆范数标量可放入快速 32 KiB 槽。
        # 缓存的有效 Q/K 正是归一化反向操作数，需一直保留到这里。
        fp_planes = 0 if self.fuse_base else (2 if resident_pair else 4)
        for group in range(_flash_gdn_grad.CHUNK_SIZE // (2 * self.head_batch_rows)):
            first_row = (
                get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
                + group * self.head_batch_rows
            )
            if first_row + self.head_batch_rows <= valid_rows:
                flat_tile = (
                    flat_chunk * (_flash_gdn_grad.CHUNK_SIZE // self.head_batch_rows)
                    + first_row // self.head_batch_rows
                )
                effective_row = effective_row_start + first_row
                raw_row = raw_row_start + first_row
                shape = (self.head_batch_rows, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
                fp_write = self.value_gradient.next_write()
                mem_copy(
                    self._head_batch_plane(fp_write, 0),
                    tile_slice(gm_d_query_base, shape, (flat_tile, 0)),
                )
                if const_expr(not resident_pair):
                    mem_copy(
                        self._head_batch_plane(fp_write, 1),
                        tile_slice(gm_d_query_pair, shape, (flat_tile, 0)),
                    )
                mem_copy(
                    self._head_batch_plane(fp_write, 1 if resident_pair else 2),
                    tile_slice(gm_d_key_base, shape, (flat_tile, 0)),
                )
                if const_expr(not resident_pair):
                    mem_copy(
                        self._head_batch_plane(fp_write, 3),
                        tile_slice(gm_d_key_pair, shape, (flat_tile, 0)),
                    )
                q_rstd_tile = tile_slice(
                    from_tensor(
                        fp_write,
                        offset=fp_planes
                        * self.head_batch_rows
                        * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                        layout=make_layout((self.head_batch_rows, 8)),
                    ),
                    (self.head_batch_rows, 1),
                    (0, 0),
                )
                k_rstd_tile = tile_slice(
                    from_tensor(
                        fp_write,
                        offset=(
                            fp_planes
                            * self.head_batch_rows
                            * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                            + self.head_batch_rows * 8
                        )
                        * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                        layout=make_layout((self.head_batch_rows, 8)),
                    ),
                    (self.head_batch_rows, 1),
                    (0, 0),
                )
                if use_l2norm:
                    mem_copy(
                        q_rstd_tile,
                        _flash_gdn_grad._token_rows_tile(
                            gm_q_rstd[effective_batch, effective_head, None, None],
                            effective_row,
                            self.head_batch_rows,
                            1,
                        ),
                    )
                    mem_copy(
                        k_rstd_tile,
                        _flash_gdn_grad._token_rows_tile(
                            gm_k_rstd[effective_batch, effective_head, None, None],
                            effective_row,
                            self.head_batch_rows,
                            1,
                        ),
                    )
                low_write = self.value_output.next_write()
                if use_l2norm and not resident_pair:
                    mem_copy(
                        self._head_batch_plane(low_write, 0),
                        _flash_gdn_grad._token_rows_tile(
                            query_source,
                            effective_row,
                            self.head_batch_rows,
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        ),
                    )
                    mem_copy(
                        self._head_batch_plane(low_write, 1),
                        _flash_gdn_grad._token_rows_tile(
                            key_source,
                            effective_row,
                            self.head_batch_rows,
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        ),
                    )
                fp_read = self.value_gradient.next_read()
                # 选择 VF 变体前只消费一次输出槽；两个变体写同一平面，条件 Channel 游标会妨碍同步验证识别共享资源。
                low_rows = self.value_output.next_read()
                query_base = self._head_batch_plane(fp_read, 0)
                query_pair = self._head_batch_plane(fp_read, 1)
                key_base = self._head_batch_plane(fp_read, 1 if resident_pair else 2)
                key_pair = self._head_batch_plane(fp_read, 3)
                query_out = self._head_batch_plane(low_rows, 2)
                key_out = self._head_batch_plane(low_rows, 3)
                query_norm = self._head_batch_plane(low_rows, 0)
                key_norm = self._head_batch_plane(low_rows, 1)
                if const_expr(resident_pair):
                    query_norm = tile_slice(self.batch_bf16[0], shape, (group, 0))
                    key_norm = tile_slice(self.batch_bf16[1], shape, (group, 0))
                query_rstd = from_tensor(
                    fp_read,
                    offset=fp_planes
                    * self.head_batch_rows
                    * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                    * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                    layout=make_layout((self.head_batch_rows, 8)),
                )
                key_rstd = from_tensor(
                    fp_read,
                    offset=(
                        fp_planes
                        * self.head_batch_rows
                        * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        + self.head_batch_rows * 8
                    )
                    * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                    layout=make_layout((self.head_batch_rows, 8)),
                )
                if const_expr(self.batch_rows):
                    if const_expr(resident_pair):
                        self._finish_single_head_batch(
                            query_base,
                            tile_slice(self.batch_fp32[0], shape, (group, 0)),
                            key_base,
                            tile_slice(self.batch_fp32[1], shape, (group, 0)),
                            query_norm,
                            key_norm,
                            query_out,
                            key_out,
                            query_rstd,
                            key_rstd,
                            use_l2norm,
                        )
                    else:
                        self._finish_single_head_batch(
                            query_base,
                            query_pair,
                            key_base,
                            key_pair,
                            query_norm,
                            key_norm,
                            query_out,
                            key_out,
                            query_rstd,
                            key_rstd,
                            use_l2norm,
                        )
                else:
                    self._finish_single_head_batch(
                        query_base,
                        query_pair,
                        key_base,
                        key_pair,
                        query_norm,
                        key_norm,
                        query_out,
                        key_out,
                        query_rstd,
                        key_rstd,
                        use_l2norm,
                    )
                mem_copy(
                    _flash_gdn_grad._token_rows_tile(
                        query_destination,
                        raw_row,
                        self.head_batch_rows,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    ),
                    self._head_batch_plane(low_rows, 2),
                )
                mem_copy(
                    _flash_gdn_grad._token_rows_tile(
                        key_destination,
                        raw_row,
                        self.head_batch_rows,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    ),
                    self._head_batch_plane(low_rows, 3),
                )

    @jit
    def zero_task_padding(
        self,
        gm_d_value,
        gm_d_beta,
        gm_d_gate,
        gm_d_query,
        gm_d_key,
        sequence,
        value_head,
        heads_per_key_head,
        length,
    ):
        value_destination = gm_d_value[sequence, value_head, None, None]

        beta_destination = gm_d_beta[sequence, value_head, None, 0]
        for row in range(
            length + get_subblock_id(), gm_d_value.shape[2], get_subblock_dim()
        ):
            self.zero_output_row(value_destination, row)

        if get_subblock_id() == 0:
            for row in range(length, gm_d_beta.shape[2]):
                self.zero_beta_scalar(beta_destination, row)
        if value_head % heads_per_key_head == heads_per_key_head - 1:
            qk_head = value_head // heads_per_key_head
            query_destination = gm_d_query[sequence, qk_head, None, None]
            key_destination = gm_d_key[sequence, qk_head, None, None]
            for row in range(
                length + get_subblock_id(), gm_d_query.shape[2], get_subblock_dim()
            ):
                self.zero_output_row(query_destination, row)
                self.zero_output_row(key_destination, row)


class _StagedBaseGradientVector(BaseGradientVector):
    """管理 FP32 value、query、key 和 gate 梯度的 UB 行存储。"""

    def __init__(
        self,
        shared: _StagedStageOneVector,
        resident_dqg=None,
        enable_prefetch=True,
        resident_dkg=None,
    ):
        self.resident_dqg = resident_dqg
        self.staged_scalar = shared.staged_scalar
        self.batch_rows = (
            32 if shared.staged_scalar else _flash_gdn_grad.CAUSAL_BATCH_ROWS
        )
        self.batch_float = shared.value_gradient
        self.batch_low = shared.value_output
        self.last_gamma, self.dgamma = shared.fp32_rows[4:6]
        self.beta = shared.beta_values
        self.terminal_sum = shared.terminal_sum
        # Retain the 64 base reductions until finish_compact_softplus_gate.
        self.packed_gate = shared.fp32_rows[7]
        self.prefetch_low = None
        self.resident_dkg = resident_dkg
        if resident_dqg is not None and enable_prefetch:
            # Reuse the idle BF16 output tile for two alternating Q/K panels.
            self.prefetch_low = shared.value_output

    @jit
    def _base_by_token(self, key, query, gamma, projection, valid_rows):
        # 尾块的状态衰减和末项梯度都使用最后一个有效 token。
        rows = _flash_gdn_grad.CHUNK_SIZE // 2
        width = _flash_gdn_grad.KEY_DIM
        shape = (rows, width)
        first = get_subblock_id() * rows
        scratch = from_tensor(
            self.batch_float.next_read(), layout=make_layout((3 * rows, width))
        )
        oq = tile_slice(scratch, shape, (1, 0))
        ok = tile_slice(scratch, shape, (0, 0))
        kb = tile_slice(scratch, shape, (2, 0))
        beta = self.beta.next_read()
        _gqa_base_rows(
            key,
            query,
            gamma,
            projection,
            beta,
            self.resident_dqg,
            self.resident_dkg,
            kb,
            oq,
            ok,
            self.packed_gate,
        )

    @jit
    def _dkbeta_panel(self, group):
        shape = (self.batch_rows, _flash_gdn_grad.LANES)
        storage = from_tensor(
            self.batch_float.next_write(),
            layout=make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.LANES)),
        )
        return tile_slice(storage, shape, (group, 0))

    @jit
    def _low_panel(self, index: Constexpr[int]):
        rows = _flash_gdn_grad.CHUNK_SIZE
        layout = make_layout((2 * rows, _flash_gdn_grad.LANES))
        storage = from_tensor(self.prefetch_low.next_write(), layout=layout)
        return tile_slice(storage, (rows, _flash_gdn_grad.LANES), (index, 0))

    @jit
    def process_chunk(
        self,
        gm_key,
        gm_query,
        gm_gamma,
        gm_beta,
        gm_dkbeta,
        gm_dqg,
        gm_dkg,
        gm_dgamma,
        gm_out_q,
        gm_out_k,
        gm_out_g,
        chunk,
        length,
        compact_gate: dtypes.int64 = 0,
        packed_gamma=None,
    ):
        row_base = chunk * _flash_gdn_grad.CHUNK_SIZE
        beta = self.beta.next_read()
        for half in range(get_subblock_id(), 2, get_subblock_dim()):
            col = half
            if const_expr(packed_gamma is None):
                _flash_gdn_grad._load_gate_cache(
                    tile_slice(self.last_gamma, (1, _flash_gdn_grad.LANES), (0, 0)),
                    gm_gamma,
                    row_base + length - 1,
                    1,
                    _flash_gdn_grad.LANES,
                    col,
                )
            last_gamma = self.last_gamma
            dgamma = gm_dgamma
            self._reset_terminal()
            use_prefetch = 0
            if const_expr(self.prefetch_low is not None and packed_gamma is not None):
                if length == _flash_gdn_grad.CHUNK_SIZE:
                    self._prefetch_full_chunk(
                        gm_key,
                        gm_query,
                        gm_gamma,
                        gm_dkbeta,
                        gm_dkg,
                        gm_out_q,
                        gm_out_k,
                        gm_out_g,
                        beta,
                        last_gamma,
                        dgamma,
                        chunk,
                        col,
                        length,
                        compact_gate,
                        packed_gamma,
                    )
                    use_prefetch = 1
            if not use_prefetch:
                self._process_chunk_batch(
                    gm_key,
                    gm_query,
                    gm_gamma,
                    gm_dkbeta,
                    gm_dqg,
                    gm_dkg,
                    gm_out_q,
                    gm_out_k,
                    gm_out_g,
                    beta,
                    last_gamma,
                    dgamma,
                    chunk,
                    col,
                    length,
                    compact_gate,
                    packed_gamma,
                )

    @jit
    def _load_batch_inputs(
        self,
        low,
        fp,
        gm_key,
        gm_query,
        gm_gamma,
        gm_dkbeta,
        gm_dkg,
        row_tile,
        col,
        dkg_plane: Constexpr[int],
        packed_gamma=None,
    ):
        shape = (self.batch_rows, _flash_gdn_grad.LANES)
        mem_copy(
            self._batch_plane(low, 0, _flash_gdn_grad.BF16_ELEMENT_BYTES),
            tile_slice(gm_key, shape, (row_tile, col)),
        )
        mem_copy(
            self._batch_plane(low, 1, _flash_gdn_grad.BF16_ELEMENT_BYTES),
            tile_slice(gm_query, shape, (row_tile, col)),
        )
        if const_expr(packed_gamma is None):
            _flash_gdn_grad._load_gate_cache(
                self._batch_plane(fp, 0, _flash_gdn_grad.FP32_ELEMENT_BYTES),
                gm_gamma,
                row_tile * self.batch_rows,
                self.batch_rows,
                _flash_gdn_grad.LANES,
                col,
            )

    @jit
    def _prefetch_full_chunk(
        self,
        gm_key,
        gm_query,
        gm_gamma,
        gm_dkbeta,
        gm_dkg,
        gm_out_q,
        gm_out_k,
        gm_out_g,
        beta,
        last_gamma,
        dgamma,
        chunk,
        col,
        length,
        compact_gate: dtypes.int64 = 0,
        packed_gamma=None,
    ):
        panel = (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.LANES)
        mem_copy(self._low_panel(0), tile_slice(gm_key, panel, (chunk, col)))
        mem_copy(self._low_panel(1), tile_slice(gm_query, panel, (chunk, col)))
        storage = from_tensor(
            self.batch_float.next_read(), layout=make_layout((3 * panel[0], panel[1]))
        )
        dkbeta = tile_slice(storage, panel, (2, 0))
        out_q = tile_slice(storage, panel, (1, 0))
        out_k = tile_slice(storage, panel, (0, 0))
        out_g = from_tensor(
            self.batch_low.next_write(),
            offset=panel[0] * panel[1] * _flash_gdn_grad.FP32_ELEMENT_BYTES,
            dtype=dtypes.float32,
            layout=make_layout(panel),
        )
        self._compute_batch(
            self._low_panel(0),
            self._low_panel(1),
            dkbeta,
            dkbeta,
            self.resident_dqg,
            self.resident_dkg,
            beta,
            last_gamma,
            dgamma,
            0,
            length,
            out_q,
            out_k,
            out_g,
            packed_gamma,
            full_batch=True,
        )
        mem_copy(tile_slice(gm_out_q, panel, (chunk, col)), out_q)
        mem_copy(tile_slice(gm_out_k, panel, (chunk, col)), out_k)
        self._publish_gate_rows(gm_out_g, out_g, chunk, 0, col, compact_gate)

    @jit
    def _process_chunk_batch(
        self,
        gm_key,
        gm_query,
        gm_gamma,
        gm_dkbeta,
        gm_dqg,
        gm_dkg,
        gm_out_q,
        gm_out_k,
        gm_out_g,
        beta,
        last_gamma,
        dgamma,
        chunk,
        col,
        length,
        compact_gate: dtypes.int64 = 0,
        packed_gamma=None,
    ):
        # 每个 AIV 仍负责 64 个 feature，并按 token 0..63 遍历；批量 DMA 不能改变 terminal_sum 的 FP32 递推。
        # The tail uses a single slot with four FP32 input and three output planes.
        for group in range(_flash_gdn_grad.CHUNK_SIZE // self.batch_rows):
            token_start = group * self.batch_rows
            row_tile = chunk * (_flash_gdn_grad.CHUNK_SIZE // self.batch_rows) + group
            shape = (self.batch_rows, _flash_gdn_grad.LANES)
            fp_write = self.batch_float.next_write()
            self._load_batch_inputs(
                self.batch_low.next_write(),
                fp_write,
                gm_key,
                gm_query,
                gm_gamma,
                gm_dkbeta,
                gm_dkg,
                row_tile,
                col,
                3,
                packed_gamma,
            )
            low_read = self.batch_low.next_read()
            fp_read = self.batch_float.next_read()
            key = self._batch_plane(low_read, 0, _flash_gdn_grad.BF16_ELEMENT_BYTES)
            query = self._batch_plane(low_read, 1, _flash_gdn_grad.BF16_ELEMENT_BYTES)
            gamma = self._batch_plane(fp_read, 0, _flash_gdn_grad.FP32_ELEMENT_BYTES)
            dkbeta = tile_slice(
                from_tensor(
                    fp_read,
                    offset=32768,
                    layout=make_layout(
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.LANES)
                    ),
                ),
                shape,
                (group, 0),
            )
            dqg = tile_slice(self.resident_dqg, shape, (group, 0))
            dkg = tile_slice(self.resident_dkg, shape, (group, 0))
            out_q = self._batch_plane(fp_read, 1, _flash_gdn_grad.FP32_ELEMENT_BYTES)
            out_k = self._batch_plane(fp_read, 2, _flash_gdn_grad.FP32_ELEMENT_BYTES)
            out_g = self._batch_plane(fp_read, 3, _flash_gdn_grad.FP32_ELEMENT_BYTES)
            self._compute_batch(
                key,
                query,
                gamma,
                dkbeta,
                dqg,
                dkg,
                beta,
                last_gamma,
                dgamma,
                token_start,
                length,
                out_q,
                out_k,
                out_g,
                packed_gamma,
            )
            mem_copy(
                tile_slice(gm_out_q, shape, (row_tile, col)),
                self._batch_plane(fp_read, 1, _flash_gdn_grad.FP32_ELEMENT_BYTES),
            )
            mem_copy(
                tile_slice(gm_out_k, shape, (row_tile, col)),
                self._batch_plane(fp_read, 2, _flash_gdn_grad.FP32_ELEMENT_BYTES),
            )
            self._publish_gate_rows(
                gm_out_g,
                self._batch_plane(fp_read, 3, _flash_gdn_grad.FP32_ELEMENT_BYTES),
                chunk * (_flash_gdn_grad.CHUNK_SIZE // self.batch_rows),
                group,
                col,
                compact_gate,
            )

    @jit
    def _publish_gate_rows(
        self, destination, values, first_tile, group, col, compact_gate: dtypes.int64
    ):
        if compact_gate:
            rows = values.shape[0]
            packed = tile_slice(self.packed_gate, (1, rows), (0, group))
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                for token in range(rows):
                    vstore_first(
                        packed,
                        token,
                        vreduce_sum(
                            vload(values, token * _flash_gdn_grad.LANES), mask=full
                        ),
                    )
                vmem_bar("vst_vld")
        else:
            mem_copy(
                tile_slice(
                    destination,
                    (values.shape[0], _flash_gdn_grad.LANES),
                    (first_tile + group, col),
                ),
                values,
            )

    @jit
    def _compute_batch(
        self,
        key,
        query,
        gamma,
        dkbeta,
        dqg,
        dkg,
        beta,
        last_gamma,
        dgamma,
        token_start,
        length,
        out_q,
        out_k,
        out_g,
        packed_gamma=None,
        full_batch: Constexpr[bool] = False,
        apply_last: Constexpr[bool] = True,
    ):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            terminal = vload(self.terminal_sum, 0)
            if const_expr(packed_gamma is not None):
                glast = vload_broadcast(packed_gamma, length - 1)
            else:
                glast = vload(last_gamma, 0)
            for row in range(out_q.shape[0]):
                token = token_start + row
                offset = row * _flash_gdn_grad.LANES
                if const_expr(not full_batch):
                    qgrad = vdups(0.0, dtypes.float32, mask=mask)
                    kgrad = vdups(0.0, dtypes.float32, mask=mask)
                    ggrad = vdups(0.0, dtypes.float32, mask=mask)
                    row_valid = vlts(
                        vdups(token, dtypes.int32, mask=mask), length, mask=mask
                    )
                    row_valid_qgrad = qgrad
                    row_valid_kgrad = kgrad
                    row_valid_ggrad = ggrad
                    row_valid_terminal = terminal
                key_v = vcast(
                    vload_unpack(key, offset, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=mask,
                )
                query_v = vcast(
                    vload_unpack(query, offset, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=mask,
                )
                if const_expr(packed_gamma is not None):
                    g = vload_broadcast(packed_gamma, token)
                else:
                    g = vload(gamma, offset)
                beta_v = vload_broadcast(beta, token)
                dkb = vload(dkbeta, offset)
                dq = vload(dqg, offset)
                dk = vload(dkg, offset)
                eg = vexp(g, mask=mask)
                ktilde = vmul(eg, key_v, mask=mask)
                dkt = vmul(beta_v, dkb, mask=mask)
                rho = vexp(vsub(glast, g, mask=mask), mask=mask)
                state_kgrad = vmul(rho, dk, mask=mask)
                # token 贡献和末项贡献使用同一个 FP32 项。
                kr_term = vmul(state_kgrad, key_v, mask=mask)
                qgrad = vmul(eg, dq, mask=mask)
                kgrad = vadd(vmul(eg, dkt, mask=mask), state_kgrad, mask=mask)
                ggrad = vsub(
                    vadd(
                        vmul(query_v, qgrad, mask=mask),
                        vmul(ktilde, dkt, mask=mask),
                        mask=mask,
                    ),
                    kr_term,
                    mask=mask,
                )
                terminal = vadd(terminal, kr_term, mask=mask)
                if const_expr(apply_last and not full_batch):
                    last_row = veqs(
                        vdups(token, dtypes.int32, mask=mask), length - 1, mask=mask
                    )
                    last_row_ggrad = ggrad
                    # 与 BaseGradientVector 一致，在跨特征归约前按通道合并末项。
                    ggrad = vadd(ggrad, terminal, mask=mask)
                    ggrad = vadd(
                        ggrad, vmul(eg, vload(dgamma, 0), mask=mask), mask=mask
                    )
                    ggrad = vselect(ggrad, last_row_ggrad, cond_mask=last_row)
                if const_expr(not full_batch):
                    qgrad = vselect(qgrad, row_valid_qgrad, cond_mask=row_valid)
                    kgrad = vselect(kgrad, row_valid_kgrad, cond_mask=row_valid)
                    ggrad = vselect(ggrad, row_valid_ggrad, cond_mask=row_valid)
                    terminal = vselect(
                        terminal, row_valid_terminal, cond_mask=row_valid
                    )
                vstore(out_q, offset, qgrad, mask)
                vstore(out_k, offset, kgrad, mask)
                vstore(out_g, offset, ggrad, mask)
            if const_expr(full_batch):
                vmem_bar("vst_vld")
                last = (_flash_gdn_grad.CHUNK_SIZE - 1) * _flash_gdn_grad.LANES
                total = vadd(vload(out_g, last), terminal, mask=mask)
                total = vadd(
                    total,
                    vmul(vexp(glast, mask=mask), vload(dgamma, 0), mask=mask),
                    mask=mask,
                )
                vstore(out_g, last, total, mask)
            vstore(self.terminal_sum, 0, terminal, mask)
            vmem_bar("vst_vld")


class _StagedValueBetaEpilogueVector(ValueBetaEpilogueVector):
    """管理当前 AIV 负责的一半 FP32 value 梯度及 BF16 输出存储。"""

    def __init__(self, shared: _StagedStageOneVector):
        self.staged_scalar = shared.staged_scalar
        self.beta = shared.beta_values
        self.d_value = shared.value_gradient
        self.d_value_out = shared.value_output

    @jit
    def process_chunk(
        self, gm_beta, gm_d_value, gm_d_value_out, chunk, valid_rows, resident_dv=None
    ):
        subblock_idx = get_subblock_id()
        row_tile = chunk * get_subblock_dim() + subblock_idx
        source = tile_slice(
            gm_d_value,
            (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.VALUE_DIM),
            (row_tile, 0),
        )
        destination = tile_slice(
            gm_d_value_out,
            (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.VALUE_DIM),
            (row_tile, 0),
        )
        if const_expr(resident_dv is None):
            mem_copy(
                tile_slice(
                    self.d_value.next_write(),
                    (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.VALUE_DIM),
                    (0, 0),
                ),
                source,
            )
            d_value = self.d_value.next_read()
        else:
            d_value = resident_dv
        self._compute(
            self.beta.next_read(),
            d_value,
            self.d_value_out.next_write(),
            valid_rows,
            subblock_idx * (_flash_gdn_grad.CHUNK_SIZE // 2),
        )
        mem_copy(
            destination,
            tile_slice(
                self.d_value_out.next_read(),
                (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.VALUE_DIM),
                (0, 0),
            ),
        )


class _StagedBetaCombineVector(BetaCombineVector):
    """合并 FP32 beta 分支，仅在输出要求 BF16 时舍入。"""

    def __init__(self, shared: _StagedStageOneVector):
        self.staged_scalar = shared.staged_scalar
        self.beta = shared.beta_values
        self.d_beta_wy = shared.beta_gradient
        self.d_beta_out = shared.bf16_scalars
        self.beta_gradient_sum = shared.beta_gradient_sum

    @jit
    def finish_resident_half(
        self,
        causal,
        beta,
        destination,
        start,
        fused: dtypes.int64,
        inverse_factor: dtypes.float32,
        valid_rows,
        complete: Constexpr[bool],
    ):
        half = _flash_gdn_grad.CHUNK_SIZE // 2
        activated = tile_slice(beta, (half,), (get_subblock_id(),))
        wy = tile_slice(self.beta_gradient_sum, (half,), (0,))
        if const_expr(destination.dtype == dtypes.float32):
            output = tile_slice(self.beta_gradient_sum, (half,), (1,))
        else:
            output = tile_slice(self.d_beta_out.next_write(), (half,), (0,))
        if fused:
            self._finish_half(wy, causal, activated, output, True, inverse_factor)
        else:
            self._finish_half(wy, causal, activated, output, False, inverse_factor)
        if const_expr(destination.dtype != dtypes.float32):
            output = tile_slice(self.d_beta_out.next_read(), (half,), (0,))
        row = start + get_subblock_id() * half
        live = max(0, min(half, valid_rows - get_subblock_id() * half))
        if const_expr(complete):
            target = destination.view(destination.shape[-2])[row : row + half]
            mem_copy(tile_slice(target, (half,), (0,)), output)
        elif live > 0:
            target = destination.view(destination.shape[-2])[row : row + live]
            mem_copy(tile_slice(target, (half,), (0,))[:live], output[:live])

    @jit
    def _finish_half(
        self, wy, causal, beta, output, fused: Constexpr[bool], inverse_factor
    ):
        with vf(mode="simd"):
            mask, _ = update_mask(_flash_gdn_grad.CHUNK_SIZE // 2, elem_bits=32)
            total = vadd(vload(wy, 0), vload(causal, 0), mask=mask)
            if const_expr(fused):
                activated = vload(beta, 0)
                derivative = vmul(
                    activated,
                    vadds(vmuls(activated, -inverse_factor, mask=mask), 1.0, mask=mask),
                    mask=mask,
                )
                total = vmul(total, derivative, mask=mask)
            if const_expr(output.dtype == dtypes.float32):
                vstore(output, 0, total, mask)
            else:
                vstore_pack(
                    output,
                    0,
                    vcast(total, dtypes.bfloat16, mask=mask),
                    mask,
                    pack_mode=PackMode.B32_TO_B16,
                )

    @jit
    def process_chunk_single_pair(
        self,
        gm_beta,
        gm_d_beta_wy,
        gm_d_beta_pair,
        gm_d_beta_out,
        chunk,
        valid_rows,
        fused: dtypes.int64,
        inverse_factor: dtypes.float32,
    ):
        mem_copy(
            self.d_beta_wy.next_write(),
            tile_slice(gm_d_beta_wy, (_flash_gdn_grad.CHUNK_SIZE,), (chunk,)),
        )
        self._save_wy_gradient(self.d_beta_wy.next_read())
        mem_copy(
            self.d_beta_wy.next_write(),
            tile_slice(gm_d_beta_pair, (_flash_gdn_grad.CHUNK_SIZE,), (chunk,)),
        )
        if const_expr(gm_d_beta_out.dtype == dtypes.float32):
            output = self.beta_gradient_sum
        else:
            output = self.d_beta_out.next_write()
        self._combine_single_pair(
            self.beta.next_read(),
            self.d_beta_wy.next_read(),
            output,
            valid_rows,
            fused,
            inverse_factor,
        )
        if const_expr(gm_d_beta_out.dtype != dtypes.float32):
            output = self.d_beta_out.next_read()
        mem_copy(
            tile_slice(gm_d_beta_out, (_flash_gdn_grad.CHUNK_SIZE,), (chunk,)),
            output,
        )
