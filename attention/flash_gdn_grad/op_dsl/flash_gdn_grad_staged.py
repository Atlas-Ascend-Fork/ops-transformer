# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FlashGDNGrad 分段反向计算。staged 使用全局快照，persistent 保存模式按核复用小窗口。"""

from __future__ import annotations

from cannbotdsl import (
    Buffer,
    Constexpr,
    MemLoc,
    PIPE,
    RoundingMode,
    const_expr,
    dtypes,
    from_tensor,
    make_layout,
    onchip_rewind,
    range_constexpr,
)
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import (
    get_block_idx,
    get_block_num,
    get_subblock_id,
)
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    UnpackMode,
    create_mask,
    update_mask,
    vadd,
    vcast,
    vdups,
    vexp,
    vload,
    vload_broadcast,
    vload_unpack,
    vmem_bar,
    vmul,
    vmuls,
    vpack,
    vreinterpret,
    vreinterpret_lanes,
    vselect,
    vstore,
    vstore_pack,
    vstore_strided,
    vsub,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import tile_slice

if __package__:
    from . import flash_gdn_grad as _flash_gdn_grad
    from . import flash_gdn_grad_metadata as _metadata
    from .flash_gdn_grad_chunk import _finish_staged_stage_one_chunk
    from .flash_gdn_grad_state import (
        StageTwoMatmulResources,
        StageTwoPipelineMatmul,
        StageTwoVector,
        _finish_staged_track_chunk,
    )
else:
    import flash_gdn_grad as _flash_gdn_grad
    import flash_gdn_grad_metadata as _metadata
    from flash_gdn_grad_chunk import _finish_staged_stage_one_chunk
    from flash_gdn_grad_state import (
        StageTwoMatmulResources,
        StageTwoPipelineMatmul,
        StageTwoVector,
        _finish_staged_track_chunk,
    )

_ROWS_PER_VECTOR = _metadata.CHUNK_SIZE // 2


def _value_columns(tensor, value_rows):
    """按 value 分片宽度截取共享缓冲；整宽时直接返回原视图。"""
    if value_rows == tensor.shape[-1]:
        return tensor
    return tile_slice(tensor, (tensor.shape[-2], value_rows), (0, 0))


def _window_output_l1():
    """为当前窗口的 dO 保留 L1 前缀，逆扫写入，块内梯度阶段按同一槽位读取。"""
    width = _flash_gdn_grad.PERSISTENT_WINDOW * _flash_gdn_grad.VALUE_DIM
    return RingBuffer(
        MemLoc.L1,
        dtypes.bfloat16,
        make_layout((_flash_gdn_grad.CHUNK_SIZE, width)),
        depth=1,
    ).next_write()


def _query_panel(location, rows):
    return RingBuffer(
        location,
        dtypes.bfloat16,
        make_layout((rows, _flash_gdn_grad.KEY_DIM)),
        depth=1,
        data_format="nz",
        physical_layout=make_layout(
            (_flash_gdn_grad.KEY_DIM // 16, rows // 16, 16, 16)
        ),
    ).next_write()


class _StagedReverseWorkspace:
    """逆序阶段的跨核缓冲，按整宽 value 分片分配一次，供不同分片宽度的分支共用。

    重算路径在同一 kernel 内先运行 recompute/Aqk 流水，同步编号不能复位；
    两个分支共用这些缓冲及其同步编号，保证总同步资源不超过硬件上限。
    """

    def __init__(self):
        half = _flash_gdn_grad.CHUNK_SIZE // 2
        full = _metadata.STAGED_FULL_VALUE_ROWS
        width = _flash_gdn_grad.KEY_DIM
        self.resources = StageTwoMatmulResources(full, retain_state=True)
        # Cube->Vector FP32 缓冲合并为一块 (128, 128) UB：前 64 行为 state_term/local_term，后 64 行为 output_state_gradient。
        c2v_ub = Buffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout(
                (
                    _flash_gdn_grad.CHUNK_SIZE + full // 2,
                    max(_flash_gdn_grad.D_HALF, full),
                )
            ),
        )
        self.terms = c2v_ub[: _flash_gdn_grad.CHUNK_SIZE, None]
        self.state_gradient = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((full // 2, width))
        )
        self.output_state_gradient = c2v_ub[_flash_gdn_grad.CHUNK_SIZE :, :width]
        self.tail_vector = StageTwoVector()
        self.history_window = self.tail_vector.fp_window.next_write()
        self.query_raw = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((half, width)))
        self.query_high_nz = _query_panel(MemLoc.UB, half)
        self.query_low_nz = _query_panel(MemLoc.UB, half)
        self.query_tail_nz = _query_panel(MemLoc.UB, half)
        # 三段 Q 面板与 value_l1 均为 Vector->Cube 的 L1 缓冲，共用同一 L1 槽和同步编号。
        panel_bytes = _flash_gdn_grad.CHUNK_SIZE * width * 2
        panel_layout = make_layout((_flash_gdn_grad.CHUNK_SIZE, width))
        panel_phys = make_layout(
            (width // 16, _flash_gdn_grad.CHUNK_SIZE // 16, 16, 16)
        )
        v2c_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((4 * _flash_gdn_grad.CHUNK_SIZE, width)),
            depth=1,
        ).next_write()
        self.query_high_l1 = from_tensor(
            v2c_l1,
            offset=0,
            layout=panel_layout,
            data_format="nz",
            physical_layout=panel_phys,
        )
        self.query_low_l1 = from_tensor(
            v2c_l1,
            offset=panel_bytes,
            layout=panel_layout,
            data_format="nz",
            physical_layout=panel_phys,
        )
        self.query_tail_l1 = from_tensor(
            v2c_l1,
            offset=2 * panel_bytes,
            layout=panel_layout,
            data_format="nz",
            physical_layout=panel_phys,
        )
        self.aqk_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)),
            depth=1,
        )
        self.do_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, full)),
            depth=1,
        )
        self.value_l1 = _flash_gdn_grad._FixedScratchSlot(
            from_tensor(
                v2c_l1,
                offset=3 * panel_bytes,
                layout=make_layout((_flash_gdn_grad.CHUNK_SIZE, full)),
            )
        )


class StagedQTerm:
    """复用 L1 中的 dO，按三段 BF16 展开 qg，降低 dH 逆序累积误差。"""

    def __init__(self, value_rows, product, workspace=None):
        half = _flash_gdn_grad.CHUNK_SIZE // 2
        width = _flash_gdn_grad.KEY_DIM
        self.gate = product.gate_rows
        if workspace is not None:
            self.query_raw = workspace.query_raw
            self.query_high_nz = workspace.query_high_nz
            self.query_low_nz = workspace.query_low_nz
            self.query_tail_nz = workspace.query_tail_nz
            self.query_high_l1 = workspace.query_high_l1
            self.query_low_l1 = workspace.query_low_l1
            self.query_tail_l1 = workspace.query_tail_l1
        else:
            self.query_raw = Buffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((half, width))
            )
            self.query_high_nz = _query_panel(MemLoc.UB, half)
            self.query_low_nz = _query_panel(MemLoc.UB, half)
            self.query_tail_nz = _query_panel(MemLoc.UB, half)
            self.query_high_l1 = _query_panel(MemLoc.L1, _flash_gdn_grad.CHUNK_SIZE)
            self.query_low_l1 = _query_panel(MemLoc.L1, _flash_gdn_grad.CHUNK_SIZE)
            self.query_tail_l1 = _query_panel(MemLoc.L1, _flash_gdn_grad.CHUNK_SIZE)
        self.left = _flash_gdn_grad._cube_ring(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((value_rows, _flash_gdn_grad.CHUNK_SIZE)),
            depth=1,
        )
        self.right = _flash_gdn_grad._cube_ring(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((width, 2 * _flash_gdn_grad.CHUNK_SIZE)),
            depth=1,
        )
        self.result = _flash_gdn_grad._cube_ring(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((value_rows, width)),
            depth=1,
            _slot=1,
        )

    @jit
    def _split_query(self, live, packed: Constexpr[bool]):
        half = _flash_gdn_grad.CHUNK_SIZE // 2
        first = get_subblock_id() * half
        stride = self.query_high_nz.physical_layout.stride[0]
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            packed_mask, _ = update_mask(_flash_gdn_grad.D_HALF, elem_bits=16)
            for row in range(half):
                if const_expr(packed):
                    gain = vload_broadcast(
                        self.gate, 2 * _flash_gdn_grad.CHUNK_SIZE + first + row
                    )
                else:
                    active, _ = update_mask(
                        _flash_gdn_grad.D_HALF * max(0, min(1, live - row)),
                        elem_bits=32,
                    )
                for col in range_constexpr(
                    0, _flash_gdn_grad.KEY_DIM, _flash_gdn_grad.D_HALF
                ):
                    offset = row * _flash_gdn_grad.KEY_DIM + col
                    query = vcast(
                        vload_unpack(
                            self.query_raw, offset, unpack_mode=UnpackMode.B16_TO_B32
                        ),
                        dtypes.float32,
                        mask=full,
                    )
                    if const_expr(packed):
                        # Both query and scalar gate were zero-padded during load.
                        weighted = vmul(query, gain, mask=full)
                    else:
                        gamma = vload(self.gate, offset)
                        weighted = vmul(query, vexp(gamma, mask=full), mask=full)
                        weighted = vselect(
                            weighted,
                            vdups(0.0, dtypes.float32, mask=full),
                            cond_mask=active,
                        )
                    high = vcast(
                        weighted, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                    )
                    residual = vsub(
                        weighted, vcast(high, dtypes.float32, mask=full), mask=full
                    )
                    low = vcast(
                        residual,
                        dtypes.bfloat16,
                        mask=full,
                        rounding=RoundingMode.RN,
                    )
                    tail = vcast(
                        vsub(
                            residual, vcast(low, dtypes.float32, mask=full), mask=full
                        ),
                        dtypes.bfloat16,
                        mask=full,
                        rounding=RoundingMode.RN,
                    )
                    high_packed = vreinterpret(
                        vpack(vreinterpret_lanes(high, dtypes.uint32), dtypes.uint16),
                        dtypes.bfloat16,
                    )
                    low_packed = vreinterpret(
                        vpack(vreinterpret_lanes(low, dtypes.uint32), dtypes.uint16),
                        dtypes.bfloat16,
                    )
                    tail_packed = vreinterpret(
                        vpack(vreinterpret_lanes(tail, dtypes.uint32), dtypes.uint16),
                        dtypes.bfloat16,
                    )
                    panel_offset = row * 16 + (col // 16) * stride
                    vstore_strided(
                        self.query_high_nz,
                        panel_offset,
                        high_packed,
                        packed_mask,
                        block_stride=stride // 16,
                        repeat_stride=0,
                    )
                    vstore_strided(
                        self.query_low_nz,
                        panel_offset,
                        low_packed,
                        packed_mask,
                        block_stride=stride // 16,
                        repeat_stride=0,
                    )
                    vstore_strided(
                        self.query_tail_nz,
                        panel_offset,
                        tail_packed,
                        packed_mask,
                        block_stride=stride // 16,
                        repeat_stride=0,
                    )
            vmem_bar("vst_vld")

    @jit
    def load_query(self, query_source, row_start, valid_rows):
        half = _flash_gdn_grad.CHUNK_SIZE // 2
        first = get_subblock_id() * half
        live = max(0, min(half, valid_rows - first))
        if live == half:
            mem_copy(
                self.query_raw,
                _flash_gdn_grad._token_rows_tile(
                    query_source, row_start + first, half, _flash_gdn_grad.KEY_DIM
                ),
            )
        elif live > 0:
            _flash_gdn_grad._load_zero_padded(
                self.query_raw,
                _flash_gdn_grad._token_rows_tile(
                    query_source, row_start + first, half, _flash_gdn_grad.KEY_DIM
                )[:live, None],
            )
        else:
            _flash_gdn_grad._load_zero_padded(self.query_raw, self.query_raw[:0, None])

    @jit
    def prepare(self, valid_rows, packed: Constexpr[bool]):
        half = _flash_gdn_grad.CHUNK_SIZE // 2
        first = get_subblock_id() * half
        live = max(0, min(half, valid_rows - first))
        # Scalar gates were prepared by load_scalar_chunk. Other layouts need merge_local_product first.
        self._split_query(live, packed)
        mem_copy(
            self.query_high_l1.partition(dim=0, part_id=get_subblock_id()),
            self.query_high_nz,
        )
        mem_copy(
            self.query_low_l1.partition(dim=0, part_id=get_subblock_id()),
            self.query_low_nz,
        )
        mem_copy(
            self.query_tail_l1.partition(dim=0, part_id=get_subblock_id()),
            self.query_tail_nz,
        )

    @jit
    def compute(self, output_l1, destination):
        left = self.left.next_write()
        mem_copy(left, output_l1.permute((1, 0)))
        # L0B 的两个 16 KiB 区交替承载 QTerm 的三个 BF16 分量。
        pool = self.right.next_write()
        right = from_tensor(
            pool,
            layout=make_layout((_flash_gdn_grad.KEY_DIM, _flash_gdn_grad.CHUNK_SIZE)),
            data_format="nz",
            physical_layout=make_layout((4, 8, 16, 16)),
        )
        second = from_tensor(
            pool,
            offset=16384,
            layout=make_layout((_flash_gdn_grad.KEY_DIM, _flash_gdn_grad.CHUNK_SIZE)),
            data_format="nz",
            physical_layout=make_layout((4, 8, 16, 16)),
        )
        mem_copy(right, self.query_high_l1.permute((1, 0)))
        mem_copy(second, self.query_low_l1.permute((1, 0)))
        result = self.result.next_write()
        matmul(result, self.left.next_read(), right, init=True)
        mem_copy(right, self.query_tail_l1.permute((1, 0)))
        matmul(result, self.left.next_read(), second, init=False)
        matmul(result, self.left.next_read(), right, init=False)
        mem_copy(destination, self.result.next_read().partition(dim=0))


class StagedReverseState:
    """逆序扫描期间，把按 value 分片的 FP32 dH 常驻片上。"""

    def __init__(self, scale, value_shard_rows, bf16_history=False, workspace=None):
        self.scale = scale
        self.workspace = workspace
        self.value_parts = _flash_gdn_grad.VALUE_DIM // value_shard_rows
        self.live_rows = value_shard_rows // 2
        self.cube_rows = max(_flash_gdn_grad.CUBE_TILE_ROWS, value_shard_rows)
        self.aiv_rows = self.cube_rows // 2
        # 状态按 value 分片，token 在前的 dR 按 token 分片；两次矩阵乘在 Cube/FIXP 处转换归属，无需 VF 转置。
        self.value_rows = value_shard_rows
        if workspace is not None:
            resources = workspace.resources
            shared_terms = workspace.terms
        else:
            resources = StageTwoMatmulResources(value_shard_rows)
            shared_terms = None
        self.d_v_new_state_matmul = StageTwoPipelineMatmul(
            value_shard_rows, True, resources, shared_terms=shared_terms
        )
        self.d_state_value_matmul = StageTwoPipelineMatmul(
            value_shard_rows, False, resources
        )
        if workspace is not None:
            self.state_gradient = workspace.state_gradient
            self.output_state_gradient = workspace.output_state_gradient
        else:
            self.state_gradient = Buffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((self.aiv_rows, _flash_gdn_grad.KEY_DIM)),
            )
            self.output_state_gradient = Buffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((self.aiv_rows, _flash_gdn_grad.KEY_DIM)),
            )
        self.gate_last = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((1, _flash_gdn_grad.KEY_DIM))
        )

        self.qterm = StagedQTerm(value_shard_rows, self.d_v_new_state_matmul, workspace)
        self.bf16_history = bf16_history

        # 尾块仅用 low_window，独立的 FP32 槽可容纳 64 行 BF16 历史。
        self.scalar_input = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((1, _flash_gdn_grad.CHUNK_SIZE))
        )
        if workspace is not None:
            self.tail_vector = workspace.tail_vector
            history_window = workspace.history_window
        else:
            self.tail_vector = StageTwoVector()
            history_window = self.tail_vector.fp_window.next_write()
        self.history_low = from_tensor(
            history_window,
            dtype=dtypes.bfloat16,
            layout=make_layout((self.live_rows, _flash_gdn_grad.KEY_DIM)),
        )

    @jit
    def _prefetch_previous_query(self, query_source, source_row_start, chunk, bottom):
        # 逆序首块之后均为完整块，当前 Q 打包完即可覆盖 UB 输入槽。
        if chunk > bottom:
            next_row = (
                source_row_start
                - _flash_gdn_grad.CHUNK_SIZE
                + get_subblock_id() * _ROWS_PER_VECTOR
            )
            mem_copy(
                self.qterm.query_raw,
                _flash_gdn_grad._token_rows_tile(
                    query_source, next_row, _ROWS_PER_VECTOR, _flash_gdn_grad.KEY_DIM
                ),
            )

    @jit
    def _pack_initial_history(self):
        state = tile_slice(
            self.state_gradient, (self.live_rows, _flash_gdn_grad.KEY_DIM), (0, 0)
        )
        rows = self.live_rows
        shape = (rows, _flash_gdn_grad.KEY_DIM)
        packed = self.history_low
        panel = self.d_v_new_state_matmul.operand_nz
        stride = panel.physical_layout.stride[0]
        for group in range(self.live_rows // rows):
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                mask16, _ = update_mask(_flash_gdn_grad.D_HALF, elem_bits=16)
                for row in range(rows):
                    token = group * rows + row
                    for col in range_constexpr(
                        0, _flash_gdn_grad.KEY_DIM, _flash_gdn_grad.D_HALF
                    ):
                        value = vcast(
                            vload(state, token * _flash_gdn_grad.KEY_DIM + col),
                            dtypes.bfloat16,
                            mask=full,
                            rounding=RoundingMode.RN,
                        )
                        vstore_pack(
                            packed,
                            row * _flash_gdn_grad.KEY_DIM + col,
                            value,
                            full,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                        low = vreinterpret(
                            vpack(
                                vreinterpret_lanes(value, dtypes.uint32), dtypes.uint16
                            ),
                            dtypes.bfloat16,
                        )
                        vstore_strided(
                            panel,
                            token * 16 + (col // 16) * stride,
                            low,
                            mask16,
                            block_stride=stride // 16,
                            repeat_stride=0,
                        )
                vmem_bar("vst_vld")

    @jit
    def _publish_history(self, destination, direct):
        product = self.d_v_new_state_matmul
        mem_copy(
            product.operand_l1.next_write()[
                : self.value_rows, : _flash_gdn_grad.KEY_DIM
            ].partition(dim=0, part_id=get_subblock_id()),
            tile_slice(
                product.operand_nz, (self.live_rows, _flash_gdn_grad.KEY_DIM), (0, 0)
            ),
        )
        if direct == 0:
            mem_copy(destination, self.history_low)

    @jit
    def _begin_state_product(self, key_source, source_row_start, key_tile, direct):
        product = self.d_v_new_state_matmul
        if direct == 1:
            mem_copy(
                product.token_gm_l1.next_write(),
                _flash_gdn_grad._full_token_tile(
                    key_source, source_row_start, _flash_gdn_grad.KEY_DIM
                ),
            )
        else:
            mem_copy(product.token_gm_l1.next_write(), key_tile)
        mem_copy(product.left_l0a.next_write(), product.token_gm_l1.next_read())
        mem_copy(
            product.right_l0b.next_write(),
            tile_slice(product.operand_l1.next_read(), product.operand_shape, (0, 0)),
        )
        matmul(
            product.result_l0c.next_write(),
            product.left_l0a.next_read(),
            product.right_l0b.next_read(),
            init=True,
        )

    @jit
    def load_scalar_chunk(self, source, start, rows):
        packed = self.scalar_input
        if rows < _flash_gdn_grad.CHUNK_SIZE:
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                vstore(packed, 0, vdups(0.0, dtypes.float32, mask=full), full)
                vmem_bar("vst_vld")
        scalar = from_tensor(
            source,
            layout=make_layout(
                (source.shape[-2], 1), stride=(source.physical_layout.stride[-2], 1)
            ),
        )
        window = scalar[start : start + rows, None]
        mem_copy(
            packed[None, :rows],
            window.permute((1, 0)),
            options=copy_options(engine="nddma"),
        )

    @jit
    def prepare_scalar_chunk(self, rows):
        packed = self.scalar_input
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            last = vload_broadcast(packed, rows - 1)
            # Evaluate both scalar factors once across all 64 tokens.
            gamma = vload(packed, 0)
            vstore(
                self.qterm.gate,
                _flash_gdn_grad.CHUNK_SIZE,
                vexp(vsub(last, gamma, mask=full), mask=full),
                full,
            )
            vstore(
                self.qterm.gate,
                2 * _flash_gdn_grad.CHUNK_SIZE,
                vexp(gamma, mask=full),
                full,
            )
            vstore(self.gate_last, 0, last, full)
            vstore(self.gate_last, _flash_gdn_grad.D_HALF, last, full)
            vmem_bar("vst_vld")

    @jit
    def merge_scalar_chunk(self, valid_rows, full: Constexpr[bool] = False):
        product = self.d_v_new_state_matmul
        half = _flash_gdn_grad.CHUNK_SIZE // 2
        first = get_subblock_id() * half
        packed_dr = from_tensor(
            product.gate_rows,
            offset=1024,
            dtype=dtypes.bfloat16,
            layout=make_layout((half, self.value_rows)),
        )
        stride = product.operand_nz.physical_layout.stride[0]
        with vf(mode="simd"):
            width = min(_flash_gdn_grad.D_HALF, self.value_rows)
            mask, _ = update_mask(width, elem_bits=32)
            packed_mask, _ = update_mask(width, elem_bits=16)
            zero = vdups(0.0, dtypes.float32, mask=mask)
            for row in range(half):
                if const_expr(not full):
                    active, _ = update_mask(
                        width * max(0, min(1, valid_rows - first - row)), elem_bits=32
                    )
                decay = vload_broadcast(
                    product.gate_rows, _flash_gdn_grad.CHUNK_SIZE + first + row
                )
                for col in range_constexpr(0, self.value_rows, _flash_gdn_grad.D_HALF):
                    offset = row * product.local_term.physical_layout.stride[0] + col
                    local = vcast(
                        vcast(
                            vload(product.local_term, offset),
                            dtypes.bfloat16,
                            mask=mask,
                            rounding=RoundingMode.RN,
                        ),
                        dtypes.float32,
                        mask=mask,
                    )
                    state = vmul(vload(product.state_term, offset), decay, mask=mask)
                    value = vadd(state, local, mask=mask)
                    if const_expr(not full):
                        value = vselect(value, zero, cond_mask=active)
                    low = vcast(
                        value, dtypes.bfloat16, mask=mask, rounding=RoundingMode.RN
                    )
                    vstore_pack(
                        packed_dr,
                        row * self.value_rows + col,
                        low,
                        mask,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    packed = vreinterpret(
                        vpack(vreinterpret_lanes(low, dtypes.uint32), dtypes.uint16),
                        dtypes.bfloat16,
                    )
                    vstore_strided(
                        product.operand_nz,
                        row * 16 + (col // 16) * stride,
                        packed,
                        packed_mask,
                        block_stride=stride // 16,
                        repeat_stride=0,
                    )
            vmem_bar("vst_vld")

    @jit
    def finish_state_update(self, contribution):
        # Preserve state * decay + (scale * QTerm - dR.T @ W) in one pass.
        panel = self.d_v_new_state_matmul.operand_nz
        stride = panel.physical_layout.stride[0]
        with vf(mode="simd"):
            mask16, _ = update_mask(_flash_gdn_grad.D_HALF, elem_bits=16)
            mask = create_mask(pattern="all")
            decay_lo = vexp(vload(self.gate_last, 0), mask=mask)
            decay_hi = vexp(vload(self.gate_last, _flash_gdn_grad.D_HALF), mask=mask)
            for row in range(self.live_rows):
                for key in range_constexpr(
                    0, _flash_gdn_grad.KEY_DIM, _flash_gdn_grad.D_HALF
                ):
                    if const_expr(key == 0):
                        decay = decay_lo
                    else:
                        decay = decay_hi
                    offset = row * _flash_gdn_grad.KEY_DIM + key
                    state = vmul(vload(self.state_gradient, offset), decay, mask=mask)
                    output = vmuls(
                        vload(self.output_state_gradient, offset), self.scale, mask=mask
                    )
                    delta = vsub(output, vload(contribution, offset), mask=mask)
                    updated = vadd(state, delta, mask=mask)
                    vstore(self.state_gradient, offset, updated, mask)
                    # FP32 递推不变。下一步的 NZ 操作数和 ND 历史共用一次舍入。
                    value = vcast(
                        updated, dtypes.bfloat16, mask=mask, rounding=RoundingMode.RN
                    )
                    vstore_pack(
                        self.history_low,
                        offset,
                        value,
                        mask,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    low = vreinterpret(
                        vpack(vreinterpret_lanes(value, dtypes.uint32), dtypes.uint16),
                        dtypes.bfloat16,
                    )
                    vstore_strided(
                        panel,
                        row * 16 + (key // 16) * stride,
                        low,
                        mask16,
                        block_stride=stride // 16,
                        repeat_stride=0,
                    )
            vmem_bar("vst_vld")

    @jit
    def run(
        self,
        gm_raw_key,
        gm_raw_query,
        gm_w,
        gm_g_cumsum,
        gm_d_v_new,
        gm_final_state_gradient,
        gm_task_metadata,
        gm_sequence_lengths,
        gm_state_gradients,
        gm_dh0,
        gm_Aqk,
        gm_output_gradient,
        gm_masked_aqk,
        gm_masked_output_gradient,
        gm_masked_key,
        gm_masked_w,
        gm_value_scratch,
        padded_layout: dtypes.int64,
        task_count: dtypes.int64,
        window=None,
    ):
        vector = self.tail_vector
        workspace = self.workspace
        if const_expr(workspace is not None):
            aqk_l1 = workspace.aqk_l1
            do_l1 = workspace.do_l1
        else:
            aqk_l1 = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)),
                depth=1,
            )
            do_l1 = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((_flash_gdn_grad.CHUNK_SIZE, self.value_rows)),
                depth=1,
            )
        aqk_l0a = _flash_gdn_grad._cube_ring(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)),
            depth=1,
        )
        do_l0b = _flash_gdn_grad._cube_ring(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((self.value_rows, _flash_gdn_grad.CHUNK_SIZE)),
            depth=1,
        )
        if const_expr(workspace is not None):
            value_l1 = workspace.value_l1
        else:
            value_l1 = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((_flash_gdn_grad.CHUNK_SIZE, self.value_rows)),
                depth=1,
            )

        if const_expr(window is None):
            begin, end, step = _metadata._staged_reverse_loop_bounds(
                task_count, self.value_parts
            )
        else:
            # 当前核独占一条序列的一个 Q/K head 及其所有 V head。
            begin, end, step = window[0], window[0] + window[3], 1
        for owner in range(begin, end, step):
            task, value_part = _metadata._staged_reverse_owner(owner, self.value_parts)
            value_tile = value_part * 2 + get_subblock_id()
            (
                seq_idx,
                compact_token_start,
                _,
                chunks,
                seq_len,
                value_head,
                flat_chunk_start,
            ) = _metadata._task_info(gm_task_metadata, gm_sequence_lengths, task)
            top, bottom = chunks, 0
            if const_expr(window is not None):
                top, bottom = window[1], window[2]
            # 第一个窗口读 dht，后续窗口读本核上次写出的 FP32 dH。窗口内 dH 常驻 UB。
            state_tile = tile_slice(
                self.state_gradient, (self.live_rows, _flash_gdn_grad.KEY_DIM), (0, 0)
            )
            if const_expr(window is not None) and top < chunks:
                mem_copy(
                    state_tile,
                    tile_slice(
                        gm_dh0[seq_idx, value_head, None, None],
                        (self.live_rows, _flash_gdn_grad.KEY_DIM),
                        (value_tile, 0),
                    ),
                )
            else:
                mem_copy(
                    state_tile,
                    tile_slice(
                        gm_final_state_gradient[seq_idx, value_head, None, None],
                        (self.live_rows, _flash_gdn_grad.KEY_DIM),
                        (value_tile, 0),
                    ),
                )
            storage_batch = seq_idx
            source_token_start = 0
            if not padded_layout:
                storage_batch = 0
                source_token_start = compact_token_start
            # 与 FLA 一致，先完成原始 K 的矩阵乘，再以 FP32 应用 gate。
            key_source = gm_raw_key[
                storage_batch,
                value_head // (gm_w.shape[1] // gm_raw_key.shape[1]),
                None,
                None,
            ]
            w_source = gm_w[storage_batch, value_head, None, None]
            gate_source = gm_g_cumsum[storage_batch, value_head, None, None]
            d_v_new_destination = gm_d_v_new[0, 0, None, None]
            initial_state_gradient = gm_dh0[seq_idx, value_head, None, None]
            output_state_gradient_rows = tile_slice(
                self.output_state_gradient,
                (self.live_rows, _flash_gdn_grad.KEY_DIM),
                (0, 0),
            )
            query_source = gm_raw_query[
                storage_batch,
                value_head // (gm_w.shape[1] // gm_raw_query.shape[1]),
                None,
                None,
            ]
            if chunks > 0:
                self._pack_initial_history()
                last_start = (top - 1) * _flash_gdn_grad.CHUNK_SIZE
                last_rows = min(seq_len - last_start, _flash_gdn_grad.CHUNK_SIZE)
                self.qterm.load_query(
                    query_source, source_token_start + last_start, last_rows
                )
                if const_expr(
                    gate_source.shape[-1] == 1 and gate_source.dtype == dtypes.float32
                ):
                    self.load_scalar_chunk(
                        gate_source, source_token_start + last_start, last_rows
                    )
            for reverse_index in range(top - bottom):
                chunk = top - reverse_index - 1
                if const_expr(window is None):
                    gradient_slot = flat_chunk_start + task + chunk
                else:
                    slot = (chunk - bottom) * window[3] + (owner - begin)
                    gradient_slot = get_block_idx() + get_block_num() * slot
                valid_rows = seq_len - chunk * _flash_gdn_grad.CHUNK_SIZE
                if valid_rows > _flash_gdn_grad.CHUNK_SIZE:
                    valid_rows = _flash_gdn_grad.CHUNK_SIZE
                source_row_start = (
                    source_token_start + chunk * _flash_gdn_grad.CHUNK_SIZE
                )
                compact_row_start = gradient_slot * _flash_gdn_grad.CHUNK_SIZE
                current_state_tile = tile_slice(
                    gm_state_gradients,
                    (self.live_rows, _flash_gdn_grad.KEY_DIM),
                    (
                        gradient_slot * (_flash_gdn_grad.VALUE_DIM // self.live_rows)
                        + value_tile,
                        0,
                    ),
                )
                matrix_batch = dtypes.int64(storage_batch)
                matrix_row = source_row_start
                matrix_source = gm_Aqk[matrix_batch, value_head, None, None]
                output_source = gm_output_gradient[
                    storage_batch, value_head, None, None
                ]
                direct = 0
                if (
                    valid_rows == _flash_gdn_grad.CHUNK_SIZE
                    and key_source.physical_layout.stride[-1] == 1
                    and w_source.physical_layout.stride[-1] == 1
                    and matrix_source.physical_layout.stride[-1] == 1
                    and output_source.physical_layout.stride[-1] == 1
                ):
                    direct = 1
                self._publish_history(current_state_tile, direct)
                key_tile = tile_slice(
                    gm_masked_key,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                    (get_block_idx(), 0),
                )
                w_tile = tile_slice(
                    gm_masked_w,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                    (get_block_idx(), 0),
                )
                aqk_tile = tile_slice(
                    gm_masked_aqk,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
                    (get_block_idx(), 0),
                )
                do_tile = tile_slice(
                    gm_masked_output_gradient,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.VALUE_DIM),
                    (get_block_idx(), 0),
                )
                if direct == 0:
                    row = get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
                    valid = max(
                        0, min(_flash_gdn_grad.CHUNK_SIZE // 2, valid_rows - row)
                    )
                    vector.copy_window(
                        key_source,
                        source_row_start + row,
                        key_tile,
                        row,
                        valid,
                        _flash_gdn_grad.KEY_DIM,
                        False,
                    )
                    vector.copy_window(
                        w_source,
                        source_row_start + row,
                        w_tile,
                        row,
                        valid,
                        _flash_gdn_grad.KEY_DIM,
                        False,
                    )
                    vector.copy_window(
                        matrix_source,
                        matrix_row + row,
                        aqk_tile,
                        row,
                        valid,
                        _flash_gdn_grad.CHUNK_SIZE,
                        False,
                    )
                    vector.copy_window(
                        output_source,
                        source_row_start + row,
                        do_tile,
                        row,
                        valid,
                        _flash_gdn_grad.KEY_DIM,
                        False,
                    )
                    _flash_gdn_grad._sync_cube_vector_handoff(0)
                if const_expr(
                    gate_source.shape[-1] == 1 and gate_source.dtype == dtypes.float32
                ):
                    self.prepare_scalar_chunk(valid_rows)
                    if chunk > bottom:
                        self.load_scalar_chunk(
                            gate_source,
                            source_row_start - _flash_gdn_grad.CHUNK_SIZE,
                            _flash_gdn_grad.CHUNK_SIZE,
                        )
                else:
                    _flash_gdn_grad._load_gate_cache(
                        self.gate_last,
                        gate_source,
                        source_row_start + valid_rows - 1,
                        1,
                        _flash_gdn_grad.KEY_DIM,
                        0,
                    )
                if direct == 1:
                    mem_copy(
                        aqk_l1.next_write(),
                        _flash_gdn_grad._full_token_tile(
                            matrix_source, matrix_row, _flash_gdn_grad.CHUNK_SIZE
                        ),
                    )
                else:
                    mem_copy(aqk_l1.next_write(), aqk_tile)
                if const_expr(window is not None):
                    do_tile_l1 = tile_slice(
                        window[4],
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.VALUE_DIM),
                        (0, gradient_slot // get_block_num()),
                    )
                else:
                    do_tile_l1 = _value_columns(do_l1.next_write(), self.value_rows)
                if direct == 1:
                    mem_copy(
                        do_tile_l1,
                        _flash_gdn_grad._token_rows_tile(
                            output_source,
                            source_row_start,
                            _flash_gdn_grad.CHUNK_SIZE,
                            self.value_rows,
                            value_part,
                        ),
                    )
                else:
                    mem_copy(
                        do_tile_l1,
                        tile_slice(
                            do_tile,
                            (_flash_gdn_grad.CHUNK_SIZE, self.value_rows),
                            (0, value_part),
                        ),
                    )
                product = self.d_v_new_state_matmul
                if const_expr(
                    not (
                        gate_source.shape[-1] == 1
                        and gate_source.dtype == dtypes.float32
                    )
                ):
                    self._begin_state_product(
                        key_source, source_row_start, key_tile, direct
                    )
                    product.capture_state_product()
                mem_copy(aqk_l0a.next_write(), aqk_l1.next_read().permute((1, 0)))
                if const_expr(window is None):
                    do_operand = _value_columns(do_l1.next_read(), self.value_rows)
                else:
                    do_operand = do_tile_l1
                mem_copy(do_l0b.next_write(), do_operand.permute((1, 0)))
                matmul(
                    product.result_l0c.next_write(),
                    aqk_l0a.next_read(),
                    do_l0b.next_read(),
                    init=True,
                )
                if const_expr(
                    gate_source.shape[-1] == 1 and gate_source.dtype == dtypes.float32
                ):
                    # Aqk.T @ dO 不依赖当前 dH，优先使用已到达 L1 的两个操作数。
                    mem_copy(
                        tile_slice(
                            product.local_term,
                            (_ROWS_PER_VECTOR, self.value_rows),
                            (0, 0),
                        ),
                        product.result_l0c.next_read().partition(dim=0),
                    )
                    self._begin_state_product(
                        key_source, source_row_start, key_tile, direct
                    )
                    product.capture_state_product()
                state_product = self.d_state_value_matmul
                if direct == 1:
                    mem_copy(
                        state_product.token_gm_l1.next_write(),
                        _flash_gdn_grad._full_token_tile(
                            w_source, source_row_start, _flash_gdn_grad.KEY_DIM
                        ),
                    )
                else:
                    mem_copy(state_product.token_gm_l1.next_write(), w_tile)
                if const_expr(
                    gate_source.shape[-1] == 1 and gate_source.dtype == dtypes.float32
                ):
                    # Stage Q while Cube finishes the two dR products. L1 dependencies guard the reads.
                    self.qterm.prepare(valid_rows, True)
                    if const_expr(window is not None):
                        self._prefetch_previous_query(
                            query_source, source_row_start, chunk, bottom
                        )
                    # QTerm 与 dR 合成独立，先发出矩阵乘。
                    self.qterm.compute(do_operand, output_state_gradient_rows)
                    # 完整块的 64 行均有效，避免在 VF 内逐行构造有效掩码。
                    if const_expr(window is not None):
                        if direct == 1:
                            self.merge_scalar_chunk(valid_rows, True)
                        else:
                            self.merge_scalar_chunk(valid_rows)
                    else:
                        self.merge_scalar_chunk(valid_rows)
                else:
                    product.merge_local_product(
                        gate_source, source_row_start, valid_rows, self.gate_last
                    )
                if const_expr(gm_d_v_new.dtype == dtypes.bfloat16):
                    summed = from_tensor(
                        product.gate_rows,
                        offset=1024,
                        dtype=dtypes.bfloat16,
                        layout=make_layout(
                            (_flash_gdn_grad.CHUNK_SIZE // 2, self.value_rows)
                        ),
                    )
                else:
                    summed = tile_slice(
                        product.local_term,
                        (_flash_gdn_grad.CHUNK_SIZE // 2, self.value_rows),
                        (0, 0),
                    )
                mem_copy(
                    _value_columns(value_l1.next_write(), self.value_rows).partition(
                        dim=0, part_id=get_subblock_id()
                    ),
                    tile_slice(
                        product.operand_nz,
                        (_flash_gdn_grad.CHUNK_SIZE // 2, self.value_rows),
                        (0, 0),
                    ),
                )
                mem_copy(
                    (
                        _flash_gdn_grad._token_rows_tile(
                            d_v_new_destination,
                            compact_row_start,
                            _flash_gdn_grad.CHUNK_SIZE,
                            self.value_rows,
                            value_part,
                        )
                    ).partition(dim=0, part_id=get_subblock_id()),
                    summed,
                )
                if direct == 1:
                    mem_copy(current_state_tile, self.history_low)
                state_product._compute(
                    _value_columns(value_l1.next_read(), self.value_rows),
                    state_product.token_gm_l1.next_read(),
                )
                if const_expr(
                    not (
                        gate_source.shape[-1] == 1
                        and gate_source.dtype == dtypes.float32
                    )
                ):
                    self.qterm.prepare(valid_rows, False)
                    _flash_gdn_grad._sync_cube_vector_handoff(2, reset_sync_id=True)
                if const_expr(
                    window is None
                    or not (
                        gate_source.shape[-1] == 1
                        and gate_source.dtype == dtypes.float32
                    )
                ):
                    self._prefetch_previous_query(
                        query_source, source_row_start, chunk, bottom
                    )
                if const_expr(
                    not (
                        gate_source.shape[-1] == 1
                        and gate_source.dtype == dtypes.float32
                    )
                ):
                    self.qterm.compute(do_operand, output_state_gradient_rows)
                self.finish_state_update(self.d_state_value_matmul.next_read())
            mem_copy(
                tile_slice(
                    initial_state_gradient,
                    (self.live_rows, _flash_gdn_grad.KEY_DIM),
                    (value_tile, 0),
                ),
                tile_slice(
                    self.state_gradient,
                    (self.live_rows, _flash_gdn_grad.KEY_DIM),
                    (0, 0),
                ),
            )
            _flash_gdn_grad._sync_cube_vector_handoff(3)


@jit
def run_chunked_flash_gdn_grad(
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
    stage_two_gm_d_Aqk,
    stage_two_gm_d_qg,
    stage_two_gm_d_kg,
    stage_two_gm_d_w,
    stage_two_gm_d_gate_last,
    stage_two_gm_dh0,
    stage_two_gm_state_gradients,
    stage_two_gm_masked_aqk,
    stage_two_gm_masked_key,
    stage_two_gm_masked_v_new,
    stage_two_gm_masked_output_gradient,
    stage_two_gm_d_v_new_output,
    stage_two_gm_d_kg_scratch,
    stage_two_gm_d_v_new_scratch,
    stage_two_gm_d_v_new_low,
    stage_two_gm_d_qg_scratch,
    stage_two_gm_d_w_scratch,
    stage_two_gm_state_high,
    stage_two_gm_saved_state_high,
    stage_one_gm_effective_query,
    stage_one_gm_effective_key,
    stage_one_gm_value,
    stage_one_gm_activated_beta,
    stage_one_gm_Akk,
    stage_one_gm_g_cumsum,
    stage_one_gm_stage_two_d_v_new,
    stage_one_gm_stage_two_d_w,
    stage_one_gm_stage_two_d_qg,
    stage_one_gm_stage_two_d_kg,
    stage_one_gm_stage_two_d_Aqk,
    stage_one_gm_stage_two_d_gate_last,
    stage_one_gm_task_metadata,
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
    stage_one_gm_values,
    stage_one_gm_keys,
    stage_one_gm_gamma,
    stage_one_gm_beta,
    stage_one_gm_d_v_new_low,
    stage_one_gm_d_w_low,
    stage_one_gm_weighted_v,
    stage_one_gm_weighted_k,
    stage_one_gm_d_beta_v,
    stage_one_gm_d_beta_k,
    stage_one_gm_d_beta_wy,
    stage_one_gm_d_lower_unmasked,
    stage_one_gm_d_qg,
    stage_one_gm_d_kg,
    stage_one_gm_d_gate_last,
    stage_one_gm_d_query_base,
    stage_one_gm_d_key_base,
    stage_one_gm_d_gate_base,
    stage_one_gm_query,
    stage_one_gm_d_Aqk,
    stage_one_gm_d_beta_matrix,
    stage_one_gm_d_query_pair,
    stage_one_gm_d_key_pair,
    stage_one_gm_d_gate_pair,
    stage_one_gm_d_beta_pair,
    stage_one_gm_d_value,
    stage_one_gm_d_beta,
    stage_one_fused_beta: dtypes.int64,
    stage_one_heads_per_key_head: dtypes.int64,
    stage_one_fused_gate: dtypes.int64,
    stage_one_has_bias: dtypes.int64,
    stage_one_use_l2norm: dtypes.int64,
    stage_one_softplus: dtypes.int64,
    padded_layout: dtypes.int64,
    stage_two_scale: dtypes.float32,
    stage_one_scale: dtypes.float32,
    stage_one_inverse_factor: dtypes.float32,
    stage_one_lower_bound: dtypes.float32,
    recomputed: Constexpr[bool],
    gm_owner_schedule=None,
):
    """共享块内计算。只有 persistent 保存模式传入 owner 调度表，按核循环使用快照。"""
    windowed = const_expr(gm_owner_schedule is not None)
    block_idx = get_block_idx()
    block_num = get_block_num()
    if const_expr(not recomputed):
        _flash_gdn_grad._initialize_backward_gradients(
            stage_one_gm_public_dA,
            stage_one_gm_public_dBias,
            stage_one_fused_gate,
            stage_one_gm_public_d_gate,
        )
        # 梯度初始化已完成全局交接；逆序阶段从新的同步资源 epoch 开始。
        onchip_rewind(reset_sync_id=True)
    task_count = (
        stage_two_gm_task_metadata[_flash_gdn_grad.HEADER_BATCH]
        * stage_two_gm_task_metadata[_flash_gdn_grad.HEADER_VALUE_HEADS]
    )
    if (
        stage_two_gm_task_metadata[_flash_gdn_grad.HEADER_STATUS]
        != _flash_gdn_grad.STATUS_OK
        or stage_two_gm_task_metadata[_flash_gdn_grad.HEADER_MAGIC]
        != _flash_gdn_grad.MAGIC
        or stage_two_gm_task_metadata[_flash_gdn_grad.HEADER_ABI_VERSION]
        != _flash_gdn_grad.ABI_VERSION
    ):
        task_count = 0
    groups = task_count // stage_one_heads_per_key_head
    if const_expr(windowed):
        first, limit, stride = _flash_gdn_grad._owner_loop_bounds(
            gm_owner_schedule, groups
        )
        # 每组先逆扫，再连续处理各 V head，避免逆扫覆盖同组 Q/K 归约暂存在 UB 的贡献。
        # 组内 head 多于窗口槽数时逐头处理，跨 head 的贡献走原有 GM 槽。
        batch_heads = dtypes.int64(1)
        width = dtypes.int64(1)
        if stage_one_heads_per_key_head <= _flash_gdn_grad.PERSISTENT_WINDOW:
            batch_heads = stage_one_heads_per_key_head
            width = _flash_gdn_grad.PERSISTENT_WINDOW // batch_heads
    else:
        first, limit, stride = 0, groups, 1
        # 重算路径的 recompute/Aqk 同步编号仍在使用，逆序阶段不复位编号：压缩交接深度，
        # 并让整宽/窄分片两个分支共用同一组跨核缓冲。saved 路径保持双缓冲。
        compact_token = _flash_gdn_grad._COMPACT_SYNC.set(bool(recomputed))
        workspace = None
        if const_expr(recomputed):
            workspace = _StagedReverseWorkspace()
        # 阶段 1/2：在逆序循环中计算 QTerm 并直接消费；较小的 batch×head 使用每 head 八个 value 分片，各分片状态跨 chunk 驻留 UB。
        if task_count * 2 >= block_num:
            reverse = StagedReverseState(
                stage_two_scale,
                _metadata.STAGED_FULL_VALUE_ROWS,
                bf16_history=stage_two_gm_state_gradients.dtype == dtypes.bfloat16,
                workspace=workspace,
            )
            reverse.run(
                stage_one_gm_effective_key,
                stage_one_gm_effective_query,
                stage_two_gm_w,
                stage_two_gm_g_cumsum,
                stage_two_gm_d_v_new,
                stage_two_gm_final_state_gradient,
                stage_two_gm_task_metadata,
                stage_two_gm_sequence_lengths,
                stage_two_gm_state_gradients,
                stage_two_gm_dh0,
                stage_two_gm_Aqk,
                stage_two_gm_output_gradient,
                stage_two_gm_masked_aqk,
                stage_two_gm_masked_output_gradient,
                stage_two_gm_masked_key,
                stage_two_gm_masked_v_new,
                stage_two_gm_d_v_new_output,
                padded_layout,
                task_count,
            )
        else:
            if const_expr(not recomputed):
                onchip_rewind(reset_sync_id=True)
            reverse = StagedReverseState(
                stage_two_scale,
                _metadata.STAGED_SPLIT_VALUE_ROWS,
                bf16_history=stage_two_gm_state_gradients.dtype == dtypes.bfloat16,
                workspace=workspace,
            )
            reverse.run(
                stage_one_gm_effective_key,
                stage_one_gm_effective_query,
                stage_two_gm_w,
                stage_two_gm_g_cumsum,
                stage_two_gm_d_v_new,
                stage_two_gm_final_state_gradient,
                stage_two_gm_task_metadata,
                stage_two_gm_sequence_lengths,
                stage_two_gm_state_gradients,
                stage_two_gm_dh0,
                stage_two_gm_Aqk,
                stage_two_gm_output_gradient,
                stage_two_gm_masked_aqk,
                stage_two_gm_masked_output_gradient,
                stage_two_gm_masked_key,
                stage_two_gm_masked_v_new,
                stage_two_gm_d_v_new_output,
                padded_layout,
                task_count,
            )
        _flash_gdn_grad._COMPACT_SYNC.reset(compact_token)
        _flash_gdn_grad._sync_cube_vector_handoff(1, grid=True)
        # 阶段 2/2：同一 chunk 内计算 dAqk、状态相关梯度和 WY/causal 收尾。
        _flash_gdn_grad._sync_cube_vector_handoff(2, reset_sync_id=True)
    group_phase = 0
    for group_slot in range(first, limit, stride):
        if const_expr(windowed):
            group = _flash_gdn_grad._scheduled_owner(gm_owner_schedule, group_slot)
        else:
            group = group_slot
        first_task = group * stage_one_heads_per_key_head
        _, _, _, chunks, seq_len, _, _ = _metadata._task_info(
            stage_two_gm_task_metadata, stage_two_gm_sequence_lengths, first_task
        )
        if const_expr(windowed):
            begin, end, step = 0, max(chunks, 1), 1
        else:
            first_chunk = _metadata._staged_chunk_start(
                stage_two_gm_task_metadata,
                stage_two_gm_sequence_lengths,
                first_task,
                stage_one_heads_per_key_head,
                block_idx,
                block_num,
            )
            if stage_one_heads_per_key_head > 1:
                # Distribute the flattened (GQA group, chunk) stream evenly.
                # Both value heads still share the same block and scratch slots.
                first_chunk = (block_idx + block_num - group_phase) % block_num
                group_phase = (group_phase + chunks) % block_num
            # Keep the same number of tasks per block, but spread the padded chunks
            # over blocks at the high end of the grid, away from the extra full tiles.
            swap = dtypes.int64(chunks - 1)
            if stage_one_heads_per_key_head > 1 and chunks >= block_num:
                preferred = block_num - 1 - group % block_num
                swap = (
                    chunks - 1 - (group_phase + block_num - 1 - preferred) % block_num
                )
            # 尾块有补零和回写开销。每组从相邻的尾块核取一个完整块，交给低负载核。
            # 偏移一个网格，给接收核预留一次额外迭代。
            begin = first_chunk + block_num
            extra = dtypes.int64(0)
            if (
                stage_one_heads_per_key_head == 2
                and groups > 1
                and groups * 2 <= block_num
                and chunks >= block_num
            ):
                if seq_len % _flash_gdn_grad.CHUNK_SIZE != 0:
                    donor = block_num - 1 - (group + 1) % groups
                    receiver = donor - groups
                    if block_idx == donor:
                        begin = begin + block_num
                    elif block_idx == receiver:
                        begin = first_chunk
                        extra = (donor + block_num - group_phase + chunks) % block_num
            end, step = max(chunks, 1) + block_num, block_num
        top, bottom, offset = dtypes.int64(chunks), dtypes.int64(0), dtypes.int64(0)
        for logical_slot in range(begin, end, step):
            if const_expr(windowed):
                # 窗口从尾向前移动。先逆序更新 dH，再按块内正序读取本窗口的 dH、dR 快照。
                offset = logical_slot % width
                top = chunks - logical_slot + offset
                bottom = max(top - width, 0)
                chunk = bottom + offset
            else:
                slot = logical_slot - block_num
                if logical_slot < block_num:
                    slot = extra
                chunk = dtypes.int64(slot)
                if slot == swap:
                    chunk = dtypes.int64(chunks - 1)
                elif slot == chunks - 1:
                    chunk = swap
            for local_head in range(stage_one_heads_per_key_head):
                task = first_task + local_head
                local_slot = None
                if const_expr(windowed):
                    head_offset = local_head % batch_heads
                    local_slot = block_idx + block_num * (
                        offset * batch_heads + head_offset
                    )
                    if chunk == bottom and head_offset == 0:
                        # 两个 AIV 和 Cube 均结束上一窗口后，才能复用前缀和 L1 操作数。
                        _flash_gdn_grad._sync_cube_vector_handoff(
                            2, reset_sync_id=not recomputed
                        )
                        compact_token = _flash_gdn_grad._COMPACT_SYNC.set(
                            bool(recomputed)
                        )
                        do_reverse_pool = _window_output_l1()
                        workspace = (
                            _StagedReverseWorkspace()
                            if const_expr(recomputed)
                            else None
                        )
                        reverse = StagedReverseState(
                            stage_two_scale,
                            _metadata.STAGED_FULL_VALUE_ROWS,
                            bf16_history=True,
                            workspace=workspace,
                        )
                        reverse.run(
                            stage_one_gm_effective_key,
                            stage_one_gm_effective_query,
                            stage_two_gm_w,
                            stage_two_gm_g_cumsum,
                            stage_two_gm_d_v_new,
                            stage_two_gm_final_state_gradient,
                            stage_two_gm_task_metadata,
                            stage_two_gm_sequence_lengths,
                            stage_two_gm_state_gradients,
                            stage_two_gm_dh0,
                            stage_two_gm_Aqk,
                            stage_two_gm_output_gradient,
                            stage_two_gm_masked_aqk,
                            stage_two_gm_masked_output_gradient,
                            stage_two_gm_masked_key,
                            stage_two_gm_masked_v_new,
                            stage_two_gm_d_v_new_output,
                            padded_layout,
                            task_count,
                            window=(task, top, bottom, batch_heads, do_reverse_pool),
                        )
                        _flash_gdn_grad._COMPACT_SYNC.reset(compact_token)
                    onchip_rewind(reset_sync_id=True)
                half = _flash_gdn_grad.CHUNK_SIZE // 2
                # Packed dR frees the dR slot for dAqk. Keep its FIXP identity separate from dW.
                # Preserve H and v_new in L1 for the WY products after the rewind.
                resident_do_tile = None
                if const_expr(windowed):
                    do_pool = _window_output_l1()
                    read_index = local_slot // block_num
                    resident_do_tile = tile_slice(
                        do_pool,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.VALUE_DIM),
                        (0, read_index),
                    )
                resident_h = RingBuffer(
                    MemLoc.L1,
                    dtypes.bfloat16,
                    make_layout((_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.KEY_DIM)),
                    depth=1,
                ).next_write()
                resident_vnew = RingBuffer(
                    MemLoc.L1,
                    dtypes.bfloat16,
                    make_layout(
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.VALUE_DIM)
                    ),
                    depth=1,
                ).next_write()
                gate_projection = Buffer(
                    MemLoc.UB, dtypes.float32, make_layout((1, _flash_gdn_grad.D_HALF))
                )
                resident_dkg = Buffer(
                    MemLoc.UB,
                    dtypes.float32,
                    make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF)),
                )
                resident_dqg = Buffer(
                    MemLoc.UB,
                    dtypes.float32,
                    make_layout((half, _flash_gdn_grad.KEY_DIM)),
                )
                resident_dr = Buffer(
                    MemLoc.UB,
                    dtypes.float32,
                    make_layout((half, _flash_gdn_grad.KEY_DIM)),
                )
                resident_dw = Buffer(
                    MemLoc.UB,
                    dtypes.float32,
                    make_layout((half, _flash_gdn_grad.KEY_DIM)),
                )
                row_path = 0
                if const_expr(
                    not recomputed
                    and stage_one_gm_g_cumsum.shape[-1] == 1
                    and stage_one_gm_g_cumsum.dtype == dtypes.float32
                ):
                    if (
                        stage_one_heads_per_key_head == 2
                        and stage_one_fused_gate
                        and stage_one_softplus
                    ):
                        if (chunk + 1) * _flash_gdn_grad.CHUNK_SIZE <= seq_len:
                            row_path = _flash_gdn_grad.ROW_PAIR
                _finish_staged_track_chunk(
                    stage_two_gm_v_new,
                    stage_two_gm_chunk_states,
                    stage_two_gm_output_gradient,
                    stage_two_gm_task_metadata,
                    stage_two_gm_sequence_lengths,
                    stage_two_gm_d_v_new,
                    stage_two_gm_d_Aqk,
                    stage_two_gm_d_qg,
                    stage_two_gm_d_kg,
                    stage_two_gm_d_w,
                    gate_projection,
                    stage_two_gm_state_gradients,
                    stage_two_gm_masked_v_new,
                    stage_two_gm_masked_output_gradient,
                    stage_two_gm_d_v_new_scratch,
                    stage_two_gm_d_v_new_low,
                    stage_two_gm_d_kg_scratch,
                    stage_two_gm_d_qg_scratch,
                    stage_two_gm_d_w_scratch,
                    stage_two_gm_state_high,
                    stage_two_gm_saved_state_high,
                    stage_two_scale,
                    padded_layout,
                    task,
                    chunk,
                    staged=True,
                    resident_dr=resident_dr,
                    resident_dw=resident_dw,
                    resident_dqg=from_tensor(
                        resident_dqg,
                        layout=make_layout(
                            (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF)
                        ),
                    ),
                    resident_dkg=resident_dkg,
                    resident_h=resident_h,
                    resident_vnew=resident_vnew,
                    inverse_gm=stage_one_gm_Akk,
                    do_l1=resident_do_tile,
                    row_path=row_path,
                    local_slot=local_slot,
                )
                onchip_rewind(reset_sync_id=True)
                if const_expr(windowed):
                    # rewind 会重置分配游标，阶段 1 的临时张量需避开尚未消费的 dO。
                    _window_output_l1()
                resident_h = RingBuffer(
                    MemLoc.L1,
                    dtypes.bfloat16,
                    make_layout((_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.KEY_DIM)),
                    depth=1,
                ).next_write()
                resident_vnew = RingBuffer(
                    MemLoc.L1,
                    dtypes.bfloat16,
                    make_layout(
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.VALUE_DIM)
                    ),
                    depth=1,
                ).next_write()
                gate_projection = Buffer(
                    MemLoc.UB, dtypes.float32, make_layout((1, _flash_gdn_grad.D_HALF))
                )
                resident_dkg = Buffer(
                    MemLoc.UB,
                    dtypes.float32,
                    make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF)),
                )
                with _flash_gdn_grad._StageOneScratchScope(
                    resident_dr=resident_dr,
                    resident_dw=resident_dw,
                    resident_dqg=resident_dqg,
                    staged_saved=True,
                ) as stage_one_scratch:
                    _finish_staged_stage_one_chunk(
                        stage_one_gm_effective_query,
                        stage_one_gm_effective_key,
                        stage_one_gm_value,
                        stage_one_gm_activated_beta,
                        stage_one_gm_Akk,
                        resident_vnew,
                        stage_one_gm_g_cumsum,
                        stage_two_gm_d_v_new,
                        stage_one_gm_stage_two_d_w,
                        stage_one_gm_stage_two_d_qg,
                        stage_one_gm_stage_two_d_kg,
                        stage_one_gm_stage_two_d_Aqk,
                        gate_projection,
                        stage_one_gm_task_metadata,
                        stage_two_gm_sequence_lengths,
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
                        stage_one_gm_values,
                        stage_one_gm_keys,
                        stage_one_gm_gamma,
                        stage_one_gm_beta,
                        stage_one_gm_d_v_new_low,
                        stage_one_gm_d_w_low,
                        stage_one_gm_weighted_v,
                        stage_one_gm_weighted_k,
                        stage_one_gm_d_beta_v,
                        stage_one_gm_d_beta_k,
                        stage_one_gm_d_beta_wy,
                        stage_one_gm_d_lower_unmasked,
                        stage_one_gm_d_qg,
                        stage_one_gm_d_kg,
                        stage_one_gm_d_gate_last,
                        stage_one_gm_d_query_base,
                        stage_one_gm_d_key_base,
                        stage_one_gm_d_gate_base,
                        stage_one_gm_query,
                        stage_one_gm_d_Aqk,
                        stage_one_gm_d_beta_matrix,
                        stage_one_gm_d_query_pair,
                        stage_one_gm_d_key_pair,
                        stage_one_gm_d_gate_pair,
                        stage_one_gm_d_beta_pair,
                        stage_one_gm_d_value,
                        stage_one_gm_d_beta,
                        resident_h,
                        stage_two_gm_state_gradients,
                        stage_two_gm_output_gradient,
                        stage_one_scale,
                        stage_one_fused_beta,
                        stage_one_inverse_factor,
                        stage_one_heads_per_key_head,
                        stage_one_fused_gate,
                        stage_one_has_bias,
                        stage_one_use_l2norm,
                        stage_one_softplus,
                        stage_one_lower_bound,
                        padded_layout,
                        False,
                        task,
                        chunk,
                        staged=True,
                        ready_dr=stage_two_gm_d_v_new_low,
                        resident_dr=stage_one_scratch.resident_dr,
                        resident_dw=stage_one_scratch.resident_dw,
                        resident_dqg=from_tensor(
                            stage_one_scratch.resident_dqg,
                            layout=make_layout(
                                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF)
                            ),
                        ),
                        resident_dkg=resident_dkg,
                        row_path=row_path,
                        local_slot=local_slot,
                    )
    _flash_gdn_grad._sync_cube_vector_handoff(3, reset_sync_id=True)
