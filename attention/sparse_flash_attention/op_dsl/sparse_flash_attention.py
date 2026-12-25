# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from dataclasses import dataclass
from typing import Any
from types import SimpleNamespace
import cannbotdsl
import torch

from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl import dtypes
from cannbotdsl import Dim, ProfileSpec, TensorSpec, host, aot
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.cube import set_mmad_direction
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl import MemLoc, PIPE, Tensor, is_aic, CArray, datastruct, make_layout
from cannbotdsl.tensor import (
    tile_slice,
)
from cannbotdsl import from_tensor

from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.sync import (
    cube_sync_block_arrive,
    cube_sync_intra_wait,
    global_sync_all,
    dci,
    vec_sync_block_wait,
    vec_sync_all,
    vec_sync_intra_arrive,
)
from cannbotdsl.ops.sync import onchip_rewind
from cannbotdsl.ops import reg as rr

from .sparse_flash_attention_checks import _validate_inputs
from .sparse_flash_attention_compile_env import (
    _PA_INPUT_ELEMS,
    _addr_tab_w,
    _addr_vec_mode,
    _compilation_environment,
    _pa_configuration,
    _pa_narrow_enabled,
    _q_storage_dtype,
)

# Query hardware directly; the attention entry does not require a metadata kernel.
AIC_CORE_MAX_NUM = 36


def _get_cube_core_num(device=None):
    try:
        limits = torch.npu.get_stream_limit(torch.npu.current_stream(device))
    except (AttributeError, RuntimeError):
        limits = {}
    props = torch.npu.get_device_properties(device)
    cubes = limits.get("cube_core_num", 0) or props.cube_core_num
    vectors = limits.get("vector_core_num", 0) or props.vector_core_num
    return min(cubes, vectors // 2, AIC_CORE_MAX_NUM)


_PA_OUTPUT_ELEMS = 5760
_NZ_ROW = 16

# Compile-time shape contract.
D = 512  # V/output dimension.
D_QK = 576
TILE_N = 128  # KV tokens per S2 task.
CUBE_HEAD_TILE = 64
VECTOR_HEAD_TILE = CUBE_HEAD_TILE // 2

# Compile-time layout values, passed explicitly through Constexpr to SfaKernel.
KV_LAYOUT_PA_BSND = 0
KV_LAYOUT_BSND = 1
KV_LAYOUT_TND = 2
_KV_LAYOUT_CODES = {
    "PA_BSND": KV_LAYOUT_PA_BSND,
    "BSND": KV_LAYOUT_BSND,
    "TND": KV_LAYOUT_TND,
}

# L2 policy was calibrated on the 512-channel payload. DMA includes RoPE.
_KV_PAYLOAD_BYTES = D * 2
_KV_ROW_BYTES = D_QK * 2
_KV_HALF_ROWS = TILE_N // 2
_KV_ROWS_PER_AIV = _KV_HALF_ROWS // 2
_V0_ROWS = 16
_V0_FRAGMENTS = _KV_ROWS_PER_AIV // _V0_ROWS
_GATHER_ROWS = 4
_DELAY_SLOTS = 8
_DELAY_FIELDS = 8
_DELAY_CAPACITY = _DELAY_SLOTS * _DELAY_FIELDS
# Empirical midpoint for the selected-KV payload upper bound, not hardware L2
# capacity or a measured transition point.
_KV_NOALLOC_THRESHOLD_BYTES = 256 * 1024 * 1024

# Preserve the existing GM bytes per Cube: its size encodes the launch grid.
# This allocation is not used for split-query partial results.
_LAUNCH_BYTES_PER_CORE = 263168

# BF16/FP16 KV is laid out in UB then written directly to the shared L1 ring.

# Sentinel beyond every valid query index; prevents reads past the final cu_q span.
_ADDR_M_INF = 1 << 40


TILE = 64

# L1 per AIC: KV 432 KiB + Q/reserved tail 72 KiB + bank gap 4 KiB = 508 KiB.
# KV remains live through QK/PV; P aliases the KV rope area after QK.
_KV_RING = 3  # KV slots shared by QK and PV.

# UB/GM paired-copy source stride is encoded in an unsigned 39-bit field.
_DMA_SOURCE_STRIDE_MAX_BYTES = (1 << 39) - 1


def _pa_input_view(slot, begin, count):
    return from_tensor(slot, layout=make_layout((1, _PA_INPUT_ELEMS)))[
        0:1, begin : begin + count
    ]


def _i64(gm, *idx):
    raw = gm[idx] if len(idx) > 1 else gm[idx[0]]
    # Extend int32 GM indices to int64 before physical-address multiplication.
    return dtypes.int64(raw)


class Kvcache:
    """Resolve PA_BSND block-table indices to physical pages and row offsets.

    Block-table values are global physical page indices; batch selects the table.
    Runtime page sizes need not be powers of two.
    """

    @jit
    def pa_blk_off(self, block_table_gm, logical_kv_index, batch_index, page_size):
        # Common page size avoids runtime division; all other sizes remain valid.
        logical_page = dtypes.int64(0)
        page_offset = dtypes.int64(0)
        if page_size == 128:
            logical_page = logical_kv_index // 128
            page_offset = logical_kv_index % 128
        else:
            logical_page = logical_kv_index // page_size
            page_offset = logical_kv_index % page_size
        return _i64(block_table_gm, batch_index, logical_page), page_offset


def _rope_p_alias_ring(kv_ring, heads):
    """Give P a producer/consumer identity over ordinary allocated KV rope.

    No storage is allocated and no on-chip-space/manual placement is used.
    The source allocation remains owned by the KV ring, including rewind.
    The independent resource prevents auto-sync from merging QK and PV reads.
    """
    from cannbotdsl._mlir import ir
    from cannbotdsl._mlir.dialects import cannbotir
    from cannbotdsl.core.ir_transport import unwrap_operand

    slots = tuple(
        from_tensor(
            Tensor._from_ir(value),
            layout=make_layout((heads, 64)),
            offset=64 * 512 * 2,
            data_format="nz",
        )
        for value in kv_ring._slot_storage_values
    )
    alias = object.__new__(RingBuffer)
    alias._depth, alias._mem_loc = len(slots), MemLoc.L1
    alias._size_bytes, alias._alignment = ((heads + 15) // 16 * 16) * 64 * 2, 512
    alias._logical_layout_value = unwrap_operand(slots[0].layout)
    alias._physical_layout_value = unwrap_operand(slots[0].physical_layout)
    alias._layout_ir_value = unwrap_operand(slots[0])
    alias._resource = cannbotir.RingBufferResourceOp.build_generic(
        results=[ir.NoneType.get()], operands=[]
    ).results[0]
    bound = []
    for index, slot in enumerate(slots):
        marker = cannbotir.RingBufferSlotOp.build_generic(
            results=[unwrap_operand(slot).type],
            operands=[unwrap_operand(slot), alias._resource],
            attributes={
                "slot": ir.IntegerAttr.get(ir.IntegerType.get_signless(64), index)
            },
        )
        bound.append(unwrap_operand(marker.results[0]))
    alias._root_ir_value = alias._ir_value = cannbotir.MakeRingBufferOp.build_generic(
        operands=bound
    ).results[0]
    return alias


def _head_c_view(tensor, rows, cols):
    return from_tensor(
        tensor, layout=make_layout((rows, cols)), data_format=tensor.data_format
    )


def _head_nz_view(tensor, rows, cols):
    return from_tensor(tensor, layout=make_layout((rows, cols)), data_format="nz")


def _qk_tail_b_operand(tensor, rows, aligned_rows, row_start):
    # Pack each D16 plane to the aligned live N pitch used by MMAD.
    return from_tensor(
        tensor,
        layout=make_layout((rows, 64)),
        offset=row_start * 16 * 2,
        physical_layout=make_layout(
            (4, (rows + 15) // 16, 16, 16),
            stride=(aligned_rows * 16, 256, 16, 1),
        ),
    )


def _compute_nz_view(tensor, rows, cols):
    # Use a compact active NZ view inside a larger owned allocation.
    # Rebuild the physical pitch from active rows, never inherit the capacity pitch.
    return from_tensor(
        tensor,
        layout=make_layout((rows, cols)),
        data_format="nz",
        physical_layout=make_layout(
            (cols // 16, (rows + 15) // 16, 16, 16),
            stride=(((rows + 15) // 16) * 256, 256, 16, 1),
        ),
    )


class Matmul:
    """Load Q/KV into L1, compute QK and PV, and send results through FIXPIPE.

    Q uses two head halves for M64, or D384/D192 segments for M48.
    Lower/upper KV each use three [64,576] slots, with P aliasing the rope area.
    C1/C2 share four L0A and four L0B slots. QK has one [64,128]
    accumulator; PV has eight independent [64,64] accumulators.
    """

    def __init__(self, tile_cube_m, tile_vec_m, tile_n):
        self.tile_cube_m = tile_cube_m
        self.tile_vec_m = tile_vec_m
        self.tile_n = tile_n

        self.q_lower_storage = Buffer(
            MemLoc.L1,
            _q_storage_dtype(),
            make_layout((tile_vec_m, D_QK)),
            data_format="nz",
        )
        self.kv_channels = [
            RingBuffer(
                MemLoc.L1,
                _q_storage_dtype(),
                make_layout((tile_n // 2 * D_QK,)),
                data_format="nd",
                depth=_KV_RING,
            )
        ]
        # Ordinary allocation preserves rewind management and the 4 KiB bank gap.
        self._l1_bank_padding = Buffer(
            MemLoc.L1, dtypes.uint8, make_layout((4096,)), data_format="nd"
        )
        self.kv_channels.append(
            RingBuffer(
                MemLoc.L1,
                _q_storage_dtype(),
                make_layout((tile_n // 2 * D_QK,)),
                data_format="nd",
                depth=_KV_RING,
            )
        )
        self.q_upper_storage = Buffer(
            MemLoc.L1,
            _q_storage_dtype(),
            make_layout((tile_vec_m, D_QK)),
            data_format="nz",
        )
        self.p_channels = [
            _rope_p_alias_ring(channel, tile_cube_m) for channel in self.kv_channels
        ]
        self.l0a = RingBuffer(
            MemLoc.L0A,
            _q_storage_dtype(),
            make_layout((tile_cube_m, 128)),
            depth=4,
            data_format="nz",
            physical_layout=make_layout(
                (8, (tile_cube_m + 15) // 16, 16, 16),
                stride=(((tile_cube_m + 15) // 16 * 16) * 16, 256, 16, 1),
            ),
        )
        self.l0b = [
            Buffer(
                MemLoc.L0B,
                dtype=_q_storage_dtype(),
                data_format="nz",
                layout=make_layout((tile_n, 64)),
                physical_layout=make_layout(
                    (4, tile_n // 16, 16, 16), stride=(tile_n * 16, 256, 16, 1)
                ),
            )
            for _ in range(4)
        ]
        self.l0c_pv = [
            Buffer(MemLoc.L0C, dtypes.float32, make_layout((tile_cube_m, TILE)))
            for _ in range(8)
        ]
        self.l0c_qk = Buffer(
            MemLoc.L0C, dtypes.float32, make_layout((tile_cube_m, tile_n))
        )

    @jit
    def load_q(self, q_tile_gm):
        if self.valid_heads == 48:
            lower = _compute_nz_view(self.q_lower_storage, 48, 384)
            upper = _compute_nz_view(self.q_upper_storage, 48, 192)
            mem_copy(lower, q_tile_gm[0:48, 0:384], copy_options(l2_cache_ctl=4))
            mem_copy(upper, q_tile_gm[0:48, 384:D_QK], copy_options(l2_cache_ctl=4))
        else:
            for half in range_constexpr(2):
                target = self.q_lower_storage if half == 0 else self.q_upper_storage
                lo = half * self.tile_vec_m
                hi = lo + self.tile_vec_m
                mem_copy(target, q_tile_gm[lo:hi, 0:D_QK], copy_options(l2_cache_ctl=4))

    @jit
    def bmm1_fanout_q(self, kv_lower_rows_l1, kv_upper_rows_l1, valid_kv_rows):
        set_mmad_direction("m")
        half_rows = self.tile_n // 2
        aligned_rows = (valid_kv_rows + 15) // 16 * 16
        lower_rows = min(aligned_rows, half_rows)
        upper_rows = max(aligned_rows - half_rows, 0)
        # Read a dummy upper face to consume the AIV's ring transaction.
        upper_copy_rows = upper_rows if upper_rows > 0 else 16
        upper_row_start = half_rows if upper_rows > 0 else aligned_rows * 4
        score = _head_c_view(self.l0c_qk, self.valid_heads, valid_kv_rows)
        for col in range_constexpr(9):
            a_raw = self.l0a.next_write()
            # The DSL infers the compact L0 pitch from the active M. An
            # explicitly calculated dynamic pitch cannot be proven by 0.8.5.
            a_slot = _head_nz_view(a_raw, self.valid_heads, 64)
            if self.valid_heads == 48:
                target = _compute_nz_view(a_raw, 48, 64)
                if const_expr(col < 6):
                    source = _compute_nz_view(self.q_lower_storage, 48, 384)
                    mem_copy(target, tile_slice(source, (48, 64), (0, col)))
                else:
                    source = _compute_nz_view(self.q_upper_storage, 48, 192)
                    mem_copy(target, tile_slice(source, (48, 64), (0, col - 6)))
            else:
                target = _compute_nz_view(a_raw, self.tile_cube_m, 64)
                mem_copy(
                    tile_slice(target, (self.tile_vec_m, 64), (0, 0)),
                    tile_slice(self.q_lower_storage, (self.tile_vec_m, 64), (0, col)),
                )
                mem_copy(
                    tile_slice(target, (self.tile_vec_m, 64), (1, 0)),
                    tile_slice(self.q_upper_storage, (self.tile_vec_m, 64), (0, col)),
                )
            b_raw = self.l0b[col % 4]
            kv_lower_tile = tile_slice(
                _head_nz_view(kv_lower_rows_l1, half_rows, D_QK),
                (half_rows, 64),
                (0, col),
            )
            kv_upper_tile = tile_slice(
                _head_nz_view(kv_upper_rows_l1, half_rows, D_QK),
                (half_rows, 64),
                (0, col),
            )
            mem_copy(
                _qk_tail_b_operand(b_raw, lower_rows, aligned_rows, 0),
                kv_lower_tile[0:lower_rows, 0:64],
            )
            mem_copy(
                _qk_tail_b_operand(
                    b_raw, upper_copy_rows, aligned_rows, upper_row_start
                ),
                kv_upper_tile[0:upper_copy_rows, 0:64],
            )
            score = matmul(
                score,
                a_slot,
                _head_nz_view(b_raw, valid_kv_rows, 64),
                init=(col == 0),
                unit_flag=3 if col == 8 else 2,
            )

    @jit
    def store_s(self, buf_score, valid_kv_rows):
        score = _head_c_view(self.l0c_qk, self.valid_heads, valid_kv_rows)
        mem_copy(
            buf_score[0 : self.valid_heads // 2, 0:valid_kv_rows],
            score.partition(dim=0),
            options=copy_options(unit_flag=3),
        )

    @jit
    def compute_pv_fanout(
        self, p_l1, results, kv_lower_rows_l1, kv_upper_rows_l1, is_first, valid_kv_rows,
    ):  # fmt: skip
        set_mmad_direction("n")
        actual_heads = self.valid_heads
        vec_heads = actual_heads // 2
        a_slot = _head_nz_view(self.l0a.next_write(), actual_heads, self.tile_n)
        half_rows = self.tile_n // 2
        aligned_rows = (valid_kv_rows + 15) // 16 * 16
        lower_rows = min(aligned_rows, half_rows)
        upper_rows = max(aligned_rows - half_rows, 0)
        upper_copy_rows = upper_rows if upper_rows > 0 else 16
        for col in range_constexpr(8):
            b_raw = self.l0b[col % 4]
            kv_lower_tile = tile_slice(
                _head_nz_view(kv_lower_rows_l1, half_rows, D_QK),
                (half_rows, 64),
                (0, col),
            )
            kv_upper_tile = tile_slice(
                _head_nz_view(kv_upper_rows_l1, half_rows, D_QK),
                (half_rows, 64),
                (0, col),
            )
            mem_copy(
                _head_nz_view(b_raw, 64, lower_rows),
                kv_lower_tile[0:lower_rows, 0:64].permute(1, 0),
            )
            # Both L1 rings still publish a slot for the tail.
            mem_copy(
                from_tensor(
                    b_raw,
                    layout=make_layout((64, upper_copy_rows)),
                    offset=64 * half_rows * 2,
                    data_format="nz",
                ),
                kv_upper_tile[0:upper_copy_rows, 0:64].permute(1, 0),
            )
            if const_expr(col == 0):
                lo = _head_nz_view(p_l1[0], actual_heads, half_rows)
                hi = _head_nz_view(p_l1[1], actual_heads, half_rows)
                mem_copy(
                    a_slot[0:actual_heads, 0:lower_rows],
                    lo[0:actual_heads, 0:lower_rows],
                )
                mem_copy(
                    a_slot[0:actual_heads, half_rows : half_rows + upper_copy_rows],
                    hi[0:actual_heads, 0:upper_copy_rows],
                )
            pv = matmul(
                _head_c_view(self.l0c_pv[col], actual_heads, 64),
                _head_nz_view(a_slot, actual_heads, aligned_rows),
                _head_nz_view(b_raw, 64, aligned_rows),
                init=True,
                unit_flag=0,
            )
            result_channel = results[col // 4]
            row = (1 - is_first) * vec_heads
            col_start = (col % 4) * 64
            target = result_channel[row : row + vec_heads, col_start : col_start + 64]
            mem_copy(
                target,
                pv.partition(dim=0),
                options=copy_options(unit_flag=0),
            )


class Vector:
    """Compute online softmax and output accumulation for this AIV head tile.

    For old state (m,l,o) and scaled scores s:
      m_new = max(m, max(s)); alpha = exp(m-m_new); p = exp(s-m_new).
      l_new = alpha*l + sum(p); o_new = alpha*o + Q_T(p) @ KV.
    Only valid columns contribute to max, exponent/P and denominator.
    Sinks seed (m=sink,l=1,o=0) without a value contribution. Final output is
    Q_T(o/l), with max/sum statistics. A zero sink still contributes exp(0)=1.
    Double-buffer max/sum by nonempty query and alpha by tick. The two output
    halves serve consecutive queries, with copy completion before reuse.
    """

    def __init__(self, tile_vec_m, tile_d):
        self.tile_vec_m = tile_vec_m
        self.tile_d = tile_d

        # Double-buffer max/sum by query and exp by task tick.
        self.sm_max_tb = [
            Buffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((tile_vec_m, 2)),
            )
            for _ in range(2)
        ]
        self.sm_sum_tb = [
            Buffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((tile_vec_m, 2)),
            )
            for _ in range(2)
        ]
        self.sm_exp_tb = [
            Buffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((tile_vec_m, 2)),
            )
            for _ in range(2)
        ]

        self.lse_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((tile_vec_m, 1)))
        # Main-loop output views are bound independently for each 256-column half.

        self.sinks_ub = Buffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((1, tile_vec_m)),
        )

    def bind_result(self, results):
        self.result_views = results
        self.out_halves = [
            from_tensor(
                results[half * 2 + 1],
                _q_storage_dtype(),
                layout=make_layout((self.tile_vec_m, 256), stride=(512, 1)),
            )
            for half in range(2)
        ]

    @jit
    def softmax_rest_full(
        self, sum_slot, tick, scale, first, all_valid, buf_score, buf_p, valid_kv_rows, has_sink,
    ):  # fmt: skip
        sm_max = self.sm_max_tb[sum_slot % 2]
        sm_sum = self.sm_sum_tb[sum_slot % 2]
        sm_exp = self.sm_exp_tb[tick % 2]
        # VF softmax: reduce QK scores, update online state and pack Q_T P in NZ order.
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            mask16 = rr.full_mask(elem_bits=16)
            live_heads = dtypes.int32(self.valid_heads)
            state_mask, _ = rr.update_mask(2 * live_heads, elem_bits=32)
            heads_mask, _ = rr.update_mask(live_heads, elem_bits=32)
            # Keep two FP32 copies per head for the interleaved online softmax state.
            two_lanes, _ = rr.update_mask(2, elem_bits=32)
            softmax_state_offset = 0
            if const_expr(first and has_sink):
                sink = rr.vload(self.sinks_ub)
                neg_inf = rr.veqs(
                    rr.vreinterpret(sink, dtypes.uint32), 0xFF800000, mask=heads_mask
                )
                pos_inf = rr.veqs(
                    rr.vreinterpret(sink, dtypes.uint32), 0x7F800000, mask=heads_mask
                )
                unscaled_sink_reg = rr.vmuls(sink, 1.0 / scale, mask=heads_mask)
                unscaled_sink_reg = rr.vdups(
                    (-3.4028234663852886e38),
                    dtypes.float32,
                    mask=neg_inf,
                    mode="merging",
                    merge=unscaled_sink_reg,
                )
                unscaled_sink_reg = rr.vdups(
                    -(-3.4028234663852886e38),
                    dtypes.float32,
                    mask=pos_inf,
                    mode="merging",
                    merge=unscaled_sink_reg,
                )
                replicated, _ = rr.vinterleave(unscaled_sink_reg, unscaled_sink_reg)
                rr.vstore(sm_max, softmax_state_offset, replicated, state_mask)
                initial_sum = rr.vdups(1.0, dtypes.float32)
                initial_sum = rr.vdups(
                    0.0, dtypes.float32, mask=neg_inf, mode="merging", merge=initial_sum
                )
                replicated, _ = rr.vinterleave(initial_sum, initial_sum)
                rr.vstore(sm_sum, softmax_state_offset, replicated, state_mask)
                # Order these state stores before the following state loads.
                rr.vmem_bar("vst_vld")
            if const_expr(not first or has_sink):
                old_max = rr.vload(sm_max, softmax_state_offset)
                rr.vmem_bar("vld_vst")
                old_sum = rr.vload(sm_sum, softmax_state_offset)
                old_max = rr.vmuls(old_max, scale, mask=state_mask)

            neg_inf_reg = rr.vreinterpret(
                rr.vdups(0xFF800000, dtypes.uint32), dtypes.float32
            )
            if const_expr(not all_valid):
                even_index_reg = rr.vmuls(rr.varange(0, dtypes.int32), 2, mask=mask)
                odd_index_reg = rr.vadds(even_index_reg, 1, mask=mask)
                invalid_even = rr.vges(
                    even_index_reg, dtypes.int32(valid_kv_rows), mask=mask
                )
                invalid_odd = rr.vges(
                    odd_index_reg, dtypes.int32(valid_kv_rows), mask=mask
                )
            max_cursor = rr.vsqueeze_and_storeunalign_init(sm_max)
            # Explicit int32 loop values select the VF scalar ABI.
            for query_head_row in cannbotdsl.range(
                dtypes.int32(0),
                live_heads,
                dtypes.int32(1),
                unroll=1,
            ):
                score_even_reg, score_odd_reg = rr.vload_deinterleave(
                    buf_score, query_head_row * TILE_N
                )
                if const_expr(not all_valid):
                    score_even_reg = rr.vselect(
                        neg_inf_reg, score_even_reg, cond_mask=invalid_even
                    )
                    score_odd_reg = rr.vselect(
                        neg_inf_reg, score_odd_reg, cond_mask=invalid_odd
                    )
                row_max_reg = rr.vmax(
                    rr.vreduce_max(score_even_reg, mask=mask),
                    rr.vreduce_max(score_odd_reg, mask=mask),
                    mask=mask,
                )
                row_max_reg = rr.vdup(row_max_reg, mask=mask)
                if const_expr(first and not has_sink):
                    prior_max_reg = rr.vdups((-3.4028234663852886e38), dtypes.float32)
                else:
                    prior_max_reg = rr.vload_broadcast(
                        sm_max, softmax_state_offset + 2 * query_head_row
                    )
                row_max_reg = rr.vmax(row_max_reg, prior_max_reg, mask=mask)
                rr.vsqueeze_and_storeunalign(
                    sm_max,
                    softmax_state_offset,
                    row_max_reg,
                    max_cursor,
                    mask=two_lanes,
                )
            rr.vsqueeze_and_storeunalign_finalize(
                sm_max, softmax_state_offset, max_cursor
            )
            rr.vmem_bar("vst_vld")
            if const_expr(not first or has_sink):
                row_max_reg = rr.vmuls(
                    rr.vload(sm_max, softmax_state_offset),
                    scale,
                    mask=state_mask,
                )
                rescale_factor_reg = rr.vexp_sub(old_max, row_max_reg, mask=state_mask)
                rr.vstore(
                    sm_exp,
                    0,
                    rescale_factor_reg,
                    state_mask,
                )
            sum_cursor = rr.vsqueeze_and_storeunalign_init(sm_sum)
            for query_head_row in cannbotdsl.range(
                dtypes.int32(0),
                live_heads,
                dtypes.int32(1),
                unroll=1,
            ):
                score_even_reg, score_odd_reg = rr.vload_deinterleave(
                    buf_score, query_head_row * TILE_N
                )
                if const_expr(not all_valid):
                    score_even_reg = rr.vselect(
                        neg_inf_reg, score_even_reg, cond_mask=invalid_even
                    )
                    score_odd_reg = rr.vselect(
                        neg_inf_reg, score_odd_reg, cond_mask=invalid_odd
                    )
                row_max_reg = rr.vmuls(
                    rr.vload_broadcast(
                        sm_max, softmax_state_offset + 2 * query_head_row
                    ),
                    scale,
                    mask=mask,
                )
                exp_even_reg = rr.vexp_sub(
                    rr.vmuls(score_even_reg, scale, mask=mask), row_max_reg, mask=mask
                )
                exp_odd_reg = rr.vexp_sub(
                    rr.vmuls(score_odd_reg, scale, mask=mask), row_max_reg, mask=mask
                )
                row_sum_reg = rr.vadd(
                    rr.vreduce_sum(exp_even_reg, mask=mask),
                    rr.vreduce_sum(exp_odd_reg, mask=mask),
                    mask=mask,
                )
                row_sum_reg = rr.vdup(row_sum_reg, mask=mask)
                rr.vsqueeze_and_storeunalign(
                    sm_sum,
                    softmax_state_offset,
                    row_sum_reg,
                    sum_cursor,
                    mask=two_lanes,
                )
                p_even_reg = rr.vcast(
                    exp_even_reg,
                    _q_storage_dtype(),
                    mask=mask,
                    rounding="rn",
                    reg_layout=rr.RegLayout.ZERO,
                )
                p_odd_reg = rr.vcast(
                    exp_odd_reg,
                    _q_storage_dtype(),
                    mask=mask,
                    rounding="rn",
                    reg_layout=rr.RegLayout.ONE,
                )
                packed_p_reg = rr.vadd(p_even_reg, p_odd_reg, mask=mask16)
                rr.vstore_strided(
                    buf_p,
                    query_head_row * _NZ_ROW,
                    packed_p_reg,
                    mask16,
                    block_stride=live_heads + 1,
                    repeat_stride=0,
                )
            rr.vsqueeze_and_storeunalign_finalize(
                sm_sum, softmax_state_offset, sum_cursor
            )
            if const_expr(not first or has_sink):
                rr.vmem_bar("vst_vld")
                row_sum_reg = rr.vmadd(
                    old_sum,
                    rescale_factor_reg,
                    rr.vload(sm_sum, softmax_state_offset),
                    mask=state_mask,
                )
                rr.vstore(sm_sum, softmax_state_offset, row_sum_reg, state_mask)

    @jit
    def finalize_softmax_state(self, sum_slot: int, scale):
        # Compact duplicated head state; retain scaled max/sum for statistics.
        sm_max = self.sm_max_tb[sum_slot]
        sm_sum = self.sm_sum_tb[sum_slot]
        with vf(mode="simd"):
            mask, _ = rr.update_mask(self.valid_heads, elem_bits=32)
            maximum = rr.vload(sm_max, 0)
            total = rr.vload(sm_sum, 0)
            maximum, _ = rr.vdeinterleave(maximum, maximum)
            total, _ = rr.vdeinterleave(total, total)
            rr.vstore(sm_max, 0, rr.vmuls(maximum, scale, mask=mask), mask)
            rr.vstore(sm_sum, 0, total, mask)
            rr.vmem_bar("vst_vld")

    @jit
    def update_o(
        self, half, first, last, exp_idx: int, sum_slot: int, pack_output=False,
    ):  # fmt: skip
        sm_exp = self.sm_exp_tb[exp_idx]
        sm_sum = self.sm_sum_tb[sum_slot]
        accumulator = self.result_views[half * 2]
        partial = self.result_views[half * 2 + 1]
        out = self.out_halves[half]
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            for row in range(self.valid_heads):
                alpha = rr.vdups(1.0, dtypes.float32)
                denorm = rr.vdups(1.0, dtypes.float32)
                if const_expr(not first):
                    alpha = rr.vload_broadcast(sm_exp, row * 2)
                if const_expr(last):
                    denorm = rr.vdiv(
                        rr.vdups(1.0, dtypes.float32),
                        rr.vload_broadcast(sm_sum, row),
                        mask=mask,
                    )
                for col in range_constexpr(4):
                    offset = row * 256 + col * 64
                    if const_expr(first):
                        value = rr.vload(accumulator, offset)
                    else:
                        value = rr.vload(partial, offset)
                        old = rr.vmul(rr.vload(accumulator, offset), alpha, mask=mask)
                        value = rr.vadd(old, value, mask=mask)
                    if const_expr(last):
                        value = rr.vmul(value, denorm, mask=mask)
                    if const_expr(pack_output):
                        packed = rr.vcast(
                            value, _q_storage_dtype(), mask=mask, rounding="rn"
                        )
                        rr.vstore_pack(
                            out,
                            row * 512 + col * 64,
                            packed,
                            mask,
                            pack_mode=rr.PackMode.B32_TO_B16,
                        )
                    else:
                        rr.vstore(accumulator, offset, value, mask)

    @jit
    def finalize_o(self, out_gm, start, half, sum_slot, lse_gm, enable_lse):
        # This output alias remains protected by the result ring.
        if const_expr(half == 0):
            if enable_lse != 0:
                self.finalize_statistics(lse_gm, start, sum_slot)
        mem_copy(
            out_gm[start : start + self.valid_heads, half * 256 : (half + 1) * 256],
            self.out_halves[half][0 : self.valid_heads, 0:256],
            options=copy_options(l2_cache_ctl=4),
        )

    @jit
    def finalize_empty(
        self, out_gm, start, lse_gm, enable_lse, has_sink, visible,
    ):  # fmt: skip
        # ASC SFA empty-row statistics follow query visibility and optional sinks.
        empty_out = Buffer(MemLoc.UB, _q_storage_dtype(), make_layout((1, self.tile_d)))
        with vf(mode="simd"):
            full, _ = rr.update_mask(128, elem_bits=16)
            zero = rr.vdups(0.0, _q_storage_dtype(), mask=full)
            for col in range(0, self.tile_d, 128):
                rr.vstore(empty_out, col, zero, full)
        for row in range(self.valid_heads):
            mem_copy(out_gm[start + row : start + row + 1, 0 : self.tile_d], empty_out)
        if enable_lse != 0:
            for statistic in range_constexpr(2):
                with vf(mode="simd"):
                    mask, _ = rr.update_mask(self.valid_heads, elem_bits=32)
                    value = rr.vdups(0.0, dtypes.float32)
                    if const_expr(has_sink):
                        if visible:
                            value = (
                                rr.vload(self.sinks_ub)
                                if const_expr(statistic == 0)
                                else rr.vdups(1.0, dtypes.float32)
                            )
                    rr.vstore(self.lse_ub, 0, value, mask)
                self.store_statistic(lse_gm, start, statistic)

    @jit
    def finalize_statistics(self, lse_gm, start, sum_slot):
        for statistic in range_constexpr(2):
            source = (
                self.sm_max_tb[sum_slot]
                if const_expr(statistic == 0)
                else self.sm_sum_tb[sum_slot]
            )
            with vf(mode="simd"):
                mask, _ = rr.update_mask(self.valid_heads, elem_bits=32)
                rr.vstore(self.lse_ub, 0, rr.vload(source, 0), mask)
            self.store_statistic(lse_gm, start, statistic)

    @jit
    def store_statistic(self, lse_gm, start, statistic):
        base = start + statistic * (lse_gm.shape[0] // 2)
        mem_copy(
            lse_gm[base : base + self.valid_heads],
            from_tensor(self.lse_ub, layout=make_layout((self.tile_vec_m,)))[
                0 : self.valid_heads
            ],
        )


@datastruct
class PipelineRingState:
    clock: CArray[dtypes.int64, 1]
    metadata: CArray[dtypes.int64, _DELAY_CAPACITY]


class SlotMajorDelayLineGroup:
    def __init__(self):
        self.state = PipelineRingState(clock=[0], metadata=[0] * _DELAY_CAPACITY)
        self.fields = (
            "local_query_row",
            "kv_tile_index",
            "tick",
            "is_last",
            "is_first",
            "sum_slot",
            "valid_kv_rows",
        )

    def push(self, **kwargs):
        metadata_slot_offset = self.state.clock[0] % _DELAY_SLOTS * _DELAY_FIELDS
        for i, field in enumerate(self.fields):
            self.state.metadata[metadata_slot_offset + i] = dtypes.int64(kwargs[field])

    def tap(self, lag):
        metadata_slot_offset = (
            (self.state.clock[0] + _DELAY_SLOTS - lag) % _DELAY_SLOTS * _DELAY_FIELDS
        )
        return SimpleNamespace(
            **{
                field: self.state.metadata[metadata_slot_offset + i]
                for i, field in enumerate(self.fields)
            }
        )

    def advance(self):
        self.state.clock[0] = (self.state.clock[0] + 1) % _DELAY_SLOTS


@kernel(profile=ProfileSpec(name="sparse_flash_attention"))
class SfaKernel:
    """Device attention pipeline with one fixed head tile per Cube group."""

    def __init__(self, tile_cube_m, tile_vec_m, tile_n, kv_layout, query_is_bsnd):
        self.tile_cube_m = tile_cube_m
        self.tile_vec_m = tile_vec_m
        self.tile_n = tile_n
        self.tile_d = D
        self.query_is_bsnd = query_is_bsnd
        self.kv_layout = kv_layout
        # Cross-core chains: QK (AIC to AIV, depth 1), P (AIV to AIC, depth 1),
        # and PV (AIC to AIV, depth 1). UB shapes cover one AIV; P covers both halves.

        self.block_idx = get_block_idx()
        self.subblock_idx = get_subblock_id()

        self.matmul = Matmul(tile_cube_m, tile_vec_m, tile_n)
        self.kvcache = Kvcache()

    def __call__(
        self, out_gm: Tensor, query_gm: Tensor, sinks_gm: Tensor, key_gm: Tensor = None,
        block_table_gm: Tensor = None, sparse_indices_gm: Tensor = None,
        actual_query_lengths_gm: Tensor = None, lse_gm: Tensor = None,
        actual_kv_lengths_gm: Tensor = None, scale: dtypes.float32 = 1.0,
        batch_consistency: dtypes.int32 = 0, sparse_mode: dtypes.int32 = 0,
        query_s1: dtypes.int32 = 0, dynamic_flags: dtypes.int32 = 0,
        pa_address_workspace_gm: Tensor = None, pa_rows: dtypes.int32 = 1,
        pa_window: dtypes.int32 = 128, batch_size: dtypes.int32 = 1, kv_s2: dtypes.int32 = 0,
        num_query_heads: dtypes.int32 = CUBE_HEAD_TILE,
    ):  # fmt: skip
        # Scalar GM reads are cached. Reused allocations may contain old input
        # lines from earlier launches; invalidate before reading this invocation.
        dci()
        self._batch_size = batch_size
        self._kv_s2 = kv_s2
        self._scale = scale
        self._batch_consistency = batch_consistency
        if const_expr(self.kv_layout == KV_LAYOUT_PA_BSND):
            self._page_size = key_gm.shape[1]
        else:
            self._page_size = dtypes.int32(0)
        self.num_query_heads = num_query_heads
        self.head_groups = (
            dtypes.int32(1) if num_query_heads <= self.tile_cube_m else dtypes.int32(2)
        )
        self._head_group = self.block_idx % self.head_groups
        self.valid_cube_heads = dtypes.int64(num_query_heads) // dtypes.int64(
            self.head_groups
        )
        self.head_start = self._head_group * self.valid_cube_heads
        # Even group sizes give 24 or 32 live rows to each vector subblock.
        self.valid_vec_heads = self.valid_cube_heads // 2
        self.vec_head_start = self.head_start + self.subblock_idx * self.valid_vec_heads
        self.matmul.valid_heads = self.valid_cube_heads
        self._q = query_gm
        self._sinks = sinks_gm
        self._out = out_gm
        self._lse = lse_gm

        self._actual_query_lengths = actual_query_lengths_gm
        self._query_s1 = query_s1
        self._dynamic_flags = dynamic_flags
        self._actual_kv_lengths = actual_kv_lengths_gm
        self._sparse_mode = sparse_mode

        self._key, self._block_table = key_gm, block_table_gm
        self._sparse_indices = sparse_indices_gm
        if const_expr(_addr_vec_mode() != "off"):
            self.pa_rows = pa_rows
            self.pa_window = pa_window
            self.pa_narrow = _pa_narrow_enabled()
            self.pa_cols = _addr_tab_w(self._sparse_indices.shape[1])
            self.pa_bt_width = max(64, ((self._block_table.shape[1] + 7) // 8) * 8)
            self.pa_index_offset = self.pa_bt_width
            self.pa_length_offset = (
                self.pa_index_offset + ((pa_rows * pa_window + 7) // 8) * 8
            )
            self.pa_input_ring = RingBuffer(
                MemLoc.UB, dtypes.int32, make_layout((1, _PA_INPUT_ELEMS)), depth=2
            )
            self.pa_output_ring = RingBuffer(
                MemLoc.UB, dtypes.int64, make_layout((1, _PA_OUTPUT_ELEMS)), depth=2
            )
            self._addr_tab = pa_address_workspace_gm.view(
                dtypes.uint32 if const_expr(self.pa_narrow) else dtypes.int64
            ).view(self._sparse_indices.shape[0], self.pa_cols)

        # ASC arch35 InitCalcParamsEach: each query is one basic task (S2 is
        # not a scheduling weight). Split-G pairs share the same query interval.
        # Fixed ceil-sized chunks differ from metadata's quotient/remainder plan.
        total_query_rows = dtypes.int64(0)
        if const_expr(self.query_is_bsnd):
            total_query_rows = dtypes.int64(self._sparse_indices.shape[0])
        else:
            total_query_rows = _i64(self._actual_query_lengths, 0, self._batch_size - 1)
        logical_cores = get_block_num() // self.head_groups
        query_rows_per_core = (total_query_rows + logical_cores - 1) // logical_cores
        logical_core = self.block_idx // self.head_groups
        self._query_row_start = min(
            logical_core * query_rows_per_core, total_query_rows
        )
        query_row_end = min(
            self._query_row_start + query_rows_per_core, total_query_rows
        )
        num_query_rows = query_row_end - self._query_row_start
        if const_expr(_addr_vec_mode() != "off"):
            if not is_aic():
                self.pa_precompute(num_query_rows)
            if self.head_groups == 2:
                global_sync_all(flag_ids=(10, 11, 12))
            else:
                if is_aic():
                    cube_sync_intra_wait(PIPE.MTE1, 15)
                    cube_sync_intra_wait(PIPE.MTE1, 31)
                    cube_sync_block_arrive(PIPE.MTE1, 9, mode=2)
            onchip_rewind(reset_sync_id=False)

        self._setup_main_ub()

        if is_aic():
            self.pipeline_cube(num_query_rows)
        else:
            self.pipeline_vector(num_query_rows)

        # Empty queries never enter the delay line. Write their outputs after
        # draining so the shared output buffer cannot disturb pending PVs.
        for local_query_row in range(0, num_query_rows):
            query_row = self._global_query_row(local_query_row)
            if self._num_kv_tiles(query_row) == 0:
                start = query_row * self.num_query_heads + self.vec_head_start
                self.vector.finalize_empty(
                    self._out,
                    start,
                    self._lse,
                    (self._dynamic_flags // 2) % 2,
                    self._sinks is not None,
                    self._query_visible(query_row) > 0,
                )

    @jit
    def _setup_main_ub(self):
        # Allocate only after address-prepass storage is dead. L1/L0 and their
        # cross-core protocols remain live across rewind; do not reset IDs.
        hint = dtypes.int32(0)
        if self.num_query_heads != 96:
            hint = self.kv_l2_hints()
        self._ori_l2_hint = hint
        tile_vec_m, tile_n = self.tile_vec_m, self.tile_n
        # 两个 256 列半区分别交接，每个 channel 的前/后 32 行为累加区/部分结果。
        self.result_channels = [
            RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((2 * tile_vec_m, 256)),
                depth=1,
                data_format="nd",
            )
            for _ in range(2)
        ]
        self.qk_ub = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((tile_vec_m, tile_n)),
            depth=1,
            data_format="nd",
        )
        self.p_out = Buffer(
            MemLoc.UB, _q_storage_dtype(), make_layout(((tile_vec_m + 1) * tile_n,))
        )
        self.vector = Vector(tile_vec_m, self.tile_d)

        self.vector.valid_heads = self.valid_vec_heads
        if const_expr(self._sinks is not None):
            start = self.vec_head_start
            live = self.valid_vec_heads
            mem_copy(
                self.vector.sinks_ub[0:1, 0:live],
                self._sinks[0:1, start : start + live],
            )

        # Two 16-row fragments per AIV and half, with three slots for pipelining.
        self.raw_kv_ring = RingBuffer(
            MemLoc.UB,
            _q_storage_dtype(),
            make_layout((_V0_ROWS, D_QK)),
            depth=3,
        )
        # DMA and VF share one typed 576-column RingBuffer.
        # Do not create a second typed RingBuffer for the same slot.
        self._v0_out = RingBuffer(
            MemLoc.UB,
            _q_storage_dtype(),
            make_layout((D_QK // 16, _V0_ROWS + 1, 16)),
            depth=2,
        )

        if const_expr(self.kv_layout != KV_LAYOUT_PA_BSND):
            # Both 32-index runs of one KV block share one 64-element buffer.
            self.index_ub_ring = RingBuffer(
                MemLoc.UB,
                dtypes.int32,
                make_layout((2 * _KV_ROWS_PER_AIV,)),
                depth=2,
            )

    @jit
    def _kv_begin_and_length(self, batch_index):
        if const_expr(self.kv_layout == KV_LAYOUT_PA_BSND):
            return dtypes.int64(0), _i64(self._actual_kv_lengths, batch_index)
        elif const_expr(self.kv_layout == KV_LAYOUT_BSND):
            length = dtypes.int64(self._kv_s2)
            if const_expr(self._actual_kv_lengths is not None):
                length = _i64(self._actual_kv_lengths, batch_index)
            return dtypes.int64(batch_index) * dtypes.int64(self._kv_s2), length
        else:
            begin = dtypes.int64(0)
            if batch_index > 0:
                begin = _i64(self._actual_kv_lengths, batch_index - 1)
            return begin, _i64(self._actual_kv_lengths, batch_index) - begin

    @jit
    def _kv_partition(self, half, valid_kv_rows):
        # AIV0 takes the leading ceil(rows / 2) indices, AIV1 the remainder.
        rows = max(0, min(_KV_HALF_ROWS, valid_kv_rows - half * _KV_HALF_ROWS))
        aiv0_rows = (rows + 1) // 2
        aiv1_rows = rows // 2
        start = self.subblock_idx * aiv0_rows
        count = aiv0_rows if self.subblock_idx == 0 else aiv1_rows
        return start, count, aiv1_rows

    @jit
    def copyindex(self, local_query_row, kv_tile_index, valid_kv_rows):
        # Writer/reader positions advance by KV task, including AIV-empty tails.
        target = self.index_ub_ring.next_write()
        query_row = self._global_query_row(local_query_row)
        for half in range_constexpr(2):
            offset, count, _ = self._kv_partition(half, valid_kv_rows)
            if count > 0:
                start = kv_tile_index * self.tile_n + half * _KV_HALF_ROWS + offset
                mem_copy(
                    target[half * _KV_ROWS_PER_AIV : half * _KV_ROWS_PER_AIV + count],
                    self._sparse_indices[
                        query_row : query_row + 1, start : start + count
                    ].view(count),
                )

    # Local query rows are relative to this core. Tick increases across queries.
    # Gather and softmax use the same valid sparse prefix.
    # A KV tile starts at a sparse-index column offset.

    def _global_query_row(self, local_query_row: int):
        # Map the local query index using the kernel-computed query start.
        return self._query_row_start + local_query_row

    @jit
    def _bsnd_query_length(self, batch_index: int):
        # None actualQ uses storage S1; the placeholder values are never read.
        length = dtypes.int64(self._query_s1)
        if const_expr(self._actual_query_lengths is not None):
            length = _i64(self._actual_query_lengths, 0, batch_index)
        return length

    @jit
    def _batch_of(self, query_row: int):
        result = dtypes.int64(0)
        if const_expr(self.query_is_bsnd):
            result = query_row // dtypes.int64(self._query_s1)
        else:
            lo, hi = dtypes.int64(0), dtypes.int64(self._batch_size)
            while lo < hi:
                mid = (lo + hi) // 2
                take = _i64(self._actual_query_lengths, 0, mid) <= query_row
                lo = mid + 1 if take else lo
                hi = hi if take else mid
            result = lo
        return result

    @jit
    def _bound_after(self, batch_index: int, b_last: int):
        bound = dtypes.int64(_ADDR_M_INF)
        if batch_index < b_last:
            if const_expr(self.query_is_bsnd):
                bound = (batch_index + 1) * dtypes.int64(self._query_s1)
            else:
                bound = _i64(self._actual_query_lengths, 0, batch_index)
        return bound

    @jit
    def _valid_sparse_count(self, query_row: int):
        return self._valid_sparse_count_for_batch(query_row, self._batch_of(query_row))

    @jit
    def _valid_sparse_count_for_batch(self, query_row: int, batch_index: int):
        # Move the former AICPU length normalization into the attention kernel.
        # Queries with an empty causal window still own a scheduling task and
        # are zeroed after the original pipeline drains.
        limit = dtypes.int64(self._sparse_indices.shape[1])
        _, visible = self._kv_begin_and_length(batch_index)
        if const_expr(self.query_is_bsnd):
            query_position = query_row - batch_index * dtypes.int64(self._query_s1)
            query_length = self._bsnd_query_length(batch_index)
            if self._sparse_mode == 3:
                visible = visible - query_length + query_position + 1
            # Keep all storage tasks; actualQ padding and mask-empty rows drain to zero.
            if query_position >= query_length:
                visible = dtypes.int64(0)
        elif self._sparse_mode == 3:
            query_begin = dtypes.int64(0)
            if batch_index > 0:
                query_begin = _i64(self._actual_query_lengths, 0, batch_index - 1)
            query_end = _i64(self._actual_query_lengths, 0, batch_index)
            visible = (
                visible - (query_end - query_begin) + (query_row - query_begin) + 1
            )
        limit = min(limit, visible)
        limit = max(limit, dtypes.int64(0))
        if limit > 0:
            if _i64(self._sparse_indices, query_row, limit - 1) < 0:
                lo, hi = dtypes.int64(0), limit
                while lo < hi:
                    mid = (lo + hi) // 2
                    missing = _i64(self._sparse_indices, query_row, mid) < 0
                    hi = mid if missing else hi
                    lo = lo if missing else mid + 1
                limit = lo
        return limit

    def _num_kv_tiles(self, query_row: int):
        valid_sparse_count = self._valid_sparse_count(query_row)
        return (valid_sparse_count + self.tile_n - 1) // self.tile_n

    @jit
    def _kv_nd_to_nz_vf(self, raw, out, valid_subtile_rows):
        with vf(mode="simd"):
            full, _ = rr.update_mask(128, elem_bits=16)
            tail, _ = rr.update_mask(64, elem_bits=16)
            for row in cannbotdsl.range(
                dtypes.int32(0),
                dtypes.int32(valid_subtile_rows),
                dtypes.int32(1),
                unroll=1,
            ):
                for col in range_constexpr(4):
                    value = rr.vload_strided(
                        raw,
                        row * D_QK + col * 128,
                        full,
                        block_stride=1,
                        repeat_stride=0,
                    )
                    self._v0_store(out, row, col * 128, value, full)
                value = rr.vload_strided(
                    raw, row * D_QK + D, tail, block_stride=1, repeat_stride=0
                )
                self._v0_store(out, row, D, value, tail)
            padded_rows = (
                (dtypes.int32(valid_subtile_rows) + _V0_ROWS - 1) // _V0_ROWS * _V0_ROWS
            )
            # PV consumes complete 16-token groups. Clear their inactive rows.
            zero = rr.vdups(0.0, _q_storage_dtype(), mask=full)
            for row in cannbotdsl.range(
                dtypes.int32(valid_subtile_rows), padded_rows, dtypes.int32(1), unroll=1
            ):
                for col in range_constexpr(4):
                    self._v0_store(out, row, col * 128, zero, full)
                self._v0_store(out, row, D, zero, tail)

    def _v0_store(self, out, i, col, val, mask):
        # Offsets are in Q dtype elements. Pad each NZ face by one row for bank skew.
        rr.vstore_strided(
            out,
            (col // 16) * ((_V0_ROWS + 1) * _NZ_ROW) + i * _NZ_ROW,
            val,
            mask,
            block_stride=_V0_ROWS + 1,
            repeat_stride=0,
        )

    @jit
    def kv_l2_hints(self):
        ori_hint = dtypes.int32(0)
        # Bound selected KV bytes from existing shapes; promote before multiplying.
        capacity = dtypes.int64(self._key.shape[0])
        if const_expr(self.kv_layout == KV_LAYOUT_PA_BSND):
            capacity = capacity * dtypes.int64(self._key.shape[1])
        selected_kv_upperbound_bytes = min(
            dtypes.int64(self._sparse_indices.shape[0])
            * dtypes.int64(self._sparse_indices.shape[1]),
            capacity,
        ) * dtypes.int64(_KV_PAYLOAD_BYTES)
        if selected_kv_upperbound_bytes >= dtypes.int64(_KV_NOALLOC_THRESHOLD_BYTES):
            # For a large upper bound, require at most one query in every batch.
            if self._sparse_indices.shape[0] <= 1:
                ori_hint = dtypes.int32(4)
            elif dtypes.int64(self._sparse_indices.shape[0]) <= dtypes.int64(
                self._batch_size
            ):
                max_query_length = dtypes.int64(0)
                for batch_index in range(self._batch_size):
                    query_length = dtypes.int64(0)
                    if const_expr(self.query_is_bsnd):
                        query_length = self._bsnd_query_length(batch_index)
                    else:
                        query_begin = dtypes.int64(0)
                        if batch_index > 0:
                            query_begin = _i64(
                                self._actual_query_lengths, 0, batch_index - 1
                            )
                        query_length = (
                            _i64(self._actual_query_lengths, 0, batch_index)
                            - query_begin
                        )
                    max_query_length = max(max_query_length, query_length)
                if max_query_length <= 1:
                    ori_hint = dtypes.int32(4)
        return ori_hint

    @jit
    def gather_batch(
        self, raw_half, half, key_gm, block_table_gm, page_size, kv_half_start: int,
        valid_fragment_rows, sparse_indices_gm=None, query_row=None, batch_index=None,
        chunk_start=0, sparse_indices_ub=None,
    ):  # fmt: skip
        raw_bytes = from_tensor(
            raw_half, dtype=dtypes.uint8, layout=make_layout((_V0_ROWS, _KV_ROW_BYTES))
        )
        if const_expr(self.kv_layout == KV_LAYOUT_PA_BSND):
            key_bytes = key_gm.view(
                (key_gm.shape[0] - 1) * key_gm.stride[0] + page_size * _KV_ROW_BYTES
            )
        else:
            key_bytes = key_gm.view(key_gm.shape[0] * _KV_ROW_BYTES)
        kv_begin = dtypes.int64(0)
        if const_expr(self.kv_layout != KV_LAYOUT_PA_BSND):
            kv_begin, _ = self._kv_begin_and_length(batch_index)
        full_chunks = valid_fragment_rows // _GATHER_ROWS
        fragment_start = kv_half_start + chunk_start * _V0_ROWS
        for chunk in range(full_chunks):
            key_addrs = []
            pair_key_lo = []
            pair_key_hi = []
            all_pairs_ok = dtypes.int32(1)
            for pair in range_constexpr(_GATHER_ROWS // 2):
                c0 = fragment_start + chunk * _GATHER_ROWS + pair * 2
                c1 = c0 + 1
                a0, a1 = dtypes.int64(0), dtypes.int64(0)
                if const_expr(self.kv_layout != KV_LAYOUT_PA_BSND):
                    local = (
                        half * _KV_ROWS_PER_AIV
                        + chunk_start * _V0_ROWS
                        + chunk * _GATHER_ROWS
                        + pair * 2
                    )
                    i0, i1 = (
                        _i64(sparse_indices_ub, local),
                        _i64(sparse_indices_ub, local + 1),
                    )
                    a0 = (kv_begin + i0) * dtypes.int64(_KV_ROW_BYTES)
                    a1 = (kv_begin + i1) * dtypes.int64(_KV_ROW_BYTES)
                elif const_expr(_addr_vec_mode() != "off"):
                    a0, a1 = self.pa_load_pair(query_row, c0, c1)
                else:
                    i0, i1 = (
                        _i64(sparse_indices_gm, query_row, c0),
                        _i64(sparse_indices_gm, query_row, c1),
                    )
                    p0, o0 = self.kvcache.pa_blk_off(
                        block_table_gm, i0, batch_index, page_size
                    )
                    p1, o1 = self.kvcache.pa_blk_off(
                        block_table_gm, i1, batch_index, page_size
                    )
                    a0, a1 = (
                        p0 * key_gm.stride[0] + o0 * _KV_ROW_BYTES,
                        p1 * key_gm.stride[0] + o1 * _KV_ROW_BYTES,
                    )
                # Both sides must use one token permutation.
                ka, kb = min(a0, a1), max(a0, a1)
                kgap = kb - ka - _KV_ROW_BYTES
                key_addrs.append(a0)
                key_addrs.append(a1)
                pair_key_lo.append(ka)
                pair_key_hi.append(kb)
                all_pairs_ok = (
                    all_pairs_ok
                    if kgap >= 0 and kgap <= _DMA_SOURCE_STRIDE_MAX_BYTES
                    else dtypes.int32(0)
                )
            all_pairs_ok = (
                dtypes.int32(0) if self._batch_consistency != 0 else all_pairs_ok
            )
            if all_pairs_ok != 0:
                for pair in range_constexpr(_GATHER_ROWS // 2):
                    row = chunk * _GATHER_ROWS + pair * 2
                    ka, kb = pair_key_lo[pair], pair_key_hi[pair]
                    mem_copy(
                        raw_bytes[row : row + 2, 0:_KV_ROW_BYTES],
                        (
                            key_bytes[ka : ka + _KV_ROW_BYTES,].view(1, _KV_ROW_BYTES),
                            key_bytes[kb : kb + _KV_ROW_BYTES,].view(1, _KV_ROW_BYTES),
                        ),
                        copy_options(l2_cache_ctl=self._ori_l2_hint),
                    )
            else:
                for lane in range_constexpr(_GATHER_ROWS):
                    row = chunk * _GATHER_ROWS + lane
                    ka = key_addrs[lane]
                    mem_copy(
                        raw_bytes[row : row + 1, 0:_KV_ROW_BYTES],
                        key_bytes[ka : ka + _KV_ROW_BYTES,].view(1, _KV_ROW_BYTES),
                        copy_options(l2_cache_ctl=self._ori_l2_hint),
                    )

        # Fewer than four rows remain. These copies use only live indices.
        for row in range(full_chunks * _GATHER_ROWS, valid_fragment_rows):
            col = fragment_start + row
            ka = dtypes.int64(0)
            if const_expr(self.kv_layout != KV_LAYOUT_PA_BSND):
                local = half * _KV_ROWS_PER_AIV + chunk_start * _V0_ROWS + row
                ka = (kv_begin + _i64(sparse_indices_ub, local)) * dtypes.int64(
                    _KV_ROW_BYTES
                )
            elif const_expr(_addr_vec_mode() != "off"):
                ka = dtypes.int64(self._addr_tab[query_row, col])
            else:
                index = _i64(sparse_indices_gm, query_row, col)
                page, off = self.kvcache.pa_blk_off(
                    block_table_gm, index, batch_index, page_size
                )
                ka = page * key_gm.stride[0] + off * _KV_ROW_BYTES
            mem_copy(
                raw_bytes[row : row + 1, 0:_KV_ROW_BYTES],
                key_bytes[ka : ka + _KV_ROW_BYTES,].view(1, _KV_ROW_BYTES),
                copy_options(l2_cache_ctl=self._ori_l2_hint),
            )

    @jit
    def copy_kv_nz_batch(
        self, raw_half, half, kv_lower_rows_l1, kv_upper_rows_l1, offset, aiv1_rows,
        valid_fragment_rows, chunk_start=0,
    ):  # fmt: skip
        # Consume the raw slot; chunk_start positions a V0 fragment in L1.
        v0_out = self._v0_out.next_write()
        self._kv_nd_to_nz_vf(raw_half, v0_out, valid_fragment_rows)

        # NZ faces become one regular strided UB-to-L1 copy.
        src = from_tensor(
            v0_out,
            layout=make_layout(
                (D_QK // 16, _V0_ROWS * _NZ_ROW),
                stride=((_V0_ROWS + 1) * _NZ_ROW, 1),
            ),
        )
        chunk_row = chunk_start * _V0_ROWS
        if half == 0:
            self._copy_kv_nz_fragment(
                kv_lower_rows_l1,
                src,
                offset,
                chunk_row,
                valid_fragment_rows,
                aiv1_rows,
            )
        else:
            self._copy_kv_nz_fragment(
                kv_upper_rows_l1,
                src,
                offset,
                chunk_row,
                valid_fragment_rows,
                aiv1_rows,
            )

    @jit
    def _copy_kv_nz_fragment(self, kv_l1, src, offset, chunk_row, rows, aiv1_rows):
        dst = from_tensor(
            kv_l1,
            layout=make_layout((D_QK // 16, self.tile_n // 2 * 16)),
            data_format="nd",
        )
        start = (offset + chunk_row) * _NZ_ROW
        width = _V0_ROWS * _NZ_ROW
        if rows == 0:
            # Keep the ring transaction outside the live range, even for a 1/0 split.
            dummy = (
                _KV_HALF_ROWS
                - 1
                - self.subblock_idx * _V0_FRAGMENTS
                - chunk_row // _V0_ROWS
            ) * _NZ_ROW
            mem_copy(dst[None, dummy : dummy + _NZ_ROW], src[None, 0:_NZ_ROW])
        elif self.subblock_idx == 0 and rows < _V0_ROWS:
            # AIV1 starts immediately after AIV0's live rows. Move AIV0's
            # zero padding past AIV1's last NZ fragment to avoid overwriting it.
            live = rows * _NZ_ROW
            aiv1_chunks = (aiv1_rows + _V0_ROWS - 1) // _V0_ROWS
            pad = (chunk_row + aiv1_chunks * _V0_ROWS) * _NZ_ROW
            mem_copy(dst[None, start : start + live], src[None, 0:live])
            mem_copy(dst[None, pad + live : pad + width], src[None, live:width])
        else:
            mem_copy(dst[None, start : start + width], src)

    @jit
    def _query_visible(self, query_row):
        batch_index = self._batch_of(query_row)
        # An actual mode-0 query may normalize over the sink with zero KV.
        _, kv_length = self._kv_begin_and_length(batch_index)
        visible = max(kv_length, dtypes.int64(self._sparse_mode == 0))
        if const_expr(self.query_is_bsnd):
            query_position = query_row - batch_index * dtypes.int64(self._query_s1)
            query_length = self._bsnd_query_length(batch_index)
            if self._sparse_mode == 3:
                visible = visible - query_length + query_position + 1
            if query_position >= query_length:
                visible = dtypes.int64(0)
        elif self._sparse_mode == 3:
            query_begin = dtypes.int64(0)
            if batch_index > 0:
                query_begin = _i64(self._actual_query_lengths, 0, batch_index - 1)
            query_end = _i64(self._actual_query_lengths, 0, batch_index)
            visible = (
                visible - (query_end - query_begin) + (query_row - query_begin) + 1
            )
        return visible

    @jit
    def pa_load_group(
        self, first_query_row, num_query_rows, batch_index, first_sparse_column,
    ):  # fmt: skip
        slot = self.pa_input_ring.next_write()
        block_table_ub = _pa_input_view(slot, 0, self._block_table.shape[1])
        mem_copy(
            block_table_ub,
            self._block_table[
                batch_index : batch_index + 1, 0 : self._block_table.shape[1]
            ],
        )
        top_k = self._sparse_indices.shape[1]
        if self.pa_window == top_k:
            indices_ub = _pa_input_view(
                slot, self.pa_index_offset, num_query_rows * top_k
            )
            mem_copy(
                indices_ub,
                self._sparse_indices[
                    first_query_row : first_query_row + num_query_rows, 0:top_k
                ].view(1, num_query_rows * top_k),
            )
        window_lengths_ub = _pa_input_view(slot, self.pa_length_offset, 24)
        for row in range(num_query_rows):
            valid_sparse_count = self._valid_sparse_count_for_batch(
                first_query_row + row, batch_index
            )
            valid_window_count = max(
                dtypes.int64(0),
                min(
                    dtypes.int64(self.pa_window),
                    valid_sparse_count - first_sparse_column,
                ),
            )
            window_lengths_ub[0, row] = dtypes.int32(valid_window_count)
            if self.pa_window != top_k:
                copy_cols = min(
                    dtypes.int64(self.pa_window), top_k - first_sparse_column
                )
                if valid_window_count > 0:
                    indices_ub = _pa_input_view(
                        slot, self.pa_index_offset + row * self.pa_window, copy_cols
                    )
                    mem_copy(
                        indices_ub,
                        self._sparse_indices[
                            first_query_row + row : first_query_row + row + 1,
                            first_sparse_column : first_sparse_column + copy_cols,
                        ],
                    )

    def pa_store_byte_offsets(
        self, out, offset, page, in_page, stride_low, stride_high, row_bytes, mask,
    ):  # fmt: skip
        page = rr.vreinterpret(page, dtypes.uint32)
        row_offset = rr.vmuls(in_page, row_bytes, mask=mask)
        if const_expr(self.pa_narrow):
            value = rr.vadd(rr.vmul(page, stride_low, mask=mask), row_offset, mask=mask)
            rr.vstore(out, offset, value, mask)
        else:
            low, high = rr.vmull(page, stride_low, dtypes.uint32, mask=mask)
            carry, low = rr.vaddco(low, row_offset, mask=mask)
            _, high = rr.vaddc(
                high, rr.vmul(page, stride_high, mask=mask), carry, mask=mask
            )
            rr.vstore_interleave(out, offset * 2, low, high)

    @jit
    def pa_compute_store_group(
        self, first_query_row, num_query_rows, first_sparse_column,
    ):  # fmt: skip
        slot = self.pa_input_ring.next_read()
        out = self.pa_output_ring.next_write()
        words = from_tensor(
            out, dtype=dtypes.uint32, layout=make_layout((1, _PA_OUTPUT_ELEMS * 2))
        )
        indices_ub = _pa_input_view(
            slot, self.pa_index_offset, self.pa_rows * self.pa_window
        )
        window_lengths_ub = _pa_input_view(slot, self.pa_length_offset, 24)
        block_table_ub = _pa_input_view(slot, 0, self.pa_bt_width)
        window_size = dtypes.int32(self.pa_window)
        window_cols = (window_size + 127) // 128 * 128
        page_size = dtypes.uint32(self._page_size)
        reciprocal = dtypes.uint32(
            (dtypes.int64(4294967296) + self._page_size - 1) // self._page_size
        )
        page_stride_bytes = dtypes.int64(self._key.stride[0])
        klo, khi = (
            dtypes.uint32(page_stride_bytes),
            dtypes.uint32(page_stride_bytes // 4294967296),
        )
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            lane = rr.varange(0, dtypes.uint32)
            kl = rr.vdups(klo, dtypes.uint32)
            kh = rr.vdups(khi, dtypes.uint32)
            for row in cannbotdsl.range(
                dtypes.int32(0), dtypes.int32(num_query_rows), dtypes.int32(1), unroll=1
            ):
                length = rr.vload_broadcast(window_lengths_ub, row)
                active = rr.vgts(length, 0, mask=mask)
                last = rr.vreinterpret(
                    rr.vadds(rr.vmaxs(length, 1, mask=mask), -1, mask=mask),
                    dtypes.uint32,
                )
                for chunk in cannbotdsl.range(
                    dtypes.int32(0), window_cols // 64, dtypes.int32(1), unroll=1
                ):
                    column = rr.vmin(
                        rr.vadds(lane, chunk * 64, mask=mask), last, mask=mask
                    )
                    source = rr.vadds(column, row * window_size, mask=mask)
                    raw = rr.vgather(indices_ub, source, mask=active)
                    logical = rr.vreinterpret(
                        rr.vmaxs(raw, 0, mask=mask), dtypes.uint32
                    )
                    logical = rr.vselect(
                        logical, rr.vdups(0, dtypes.uint32), cond_mask=active
                    )
                    page = logical
                    in_page = rr.vdups(0, dtypes.uint32)
                    if page_size != dtypes.uint32(1):
                        _, page = rr.vmull(
                            logical,
                            rr.vdups(reciprocal, dtypes.uint32),
                            dtypes.uint32,
                            mask=mask,
                        )
                        product = rr.vmuls(page, page_size, mask=mask)
                        page = rr.vselect(
                            rr.vsub(page, rr.vdups(1, dtypes.uint32), mask=mask),
                            page,
                            cond_mask=rr.vgt(product, logical, mask=mask),
                        )
                        in_page = rr.vsub(
                            logical, rr.vmuls(page, page_size, mask=mask), mask=mask
                        )
                    physical = rr.vgather(block_table_ub, page, mask=active)
                    physical = rr.vselect(
                        rr.vreinterpret(physical, dtypes.uint32),
                        rr.vdups(0, dtypes.uint32),
                        cond_mask=active,
                    )
                    self.pa_store_byte_offsets(
                        words,
                        row * window_cols + chunk * 64,
                        physical,
                        in_page,
                        kl,
                        kh,
                        _KV_ROW_BYTES,
                        mask,
                    )
        ready = self.pa_output_ring.next_read()
        source = from_tensor(
            ready,
            dtype=dtypes.uint32 if const_expr(self.pa_narrow) else dtypes.int64,
            layout=make_layout((num_query_rows, window_cols)),
        )
        if self.pa_window == self._sparse_indices.shape[1]:
            mem_copy(
                self._addr_tab[
                    first_query_row : first_query_row + num_query_rows, 0 : self.pa_cols
                ],
                source,
            )
        else:
            count = min(dtypes.int64(window_cols), self.pa_cols - first_sparse_column)
            mem_copy(
                self._addr_tab[
                    first_query_row : first_query_row + num_query_rows,
                    first_sparse_column : first_sparse_column + count,
                ],
                source[0:num_query_rows, 0:count],
            )

    @jit
    def pa_precompute(self, num_query_rows):
        worker = dtypes.int64(self._head_group * 2 + self.subblock_idx)
        workers = 2 * self.head_groups
        per, tail = num_query_rows // workers, num_query_rows % workers
        current = per * worker + min(worker, tail)
        end = current + per + (dtypes.int64(1) if worker < tail else dtypes.int64(0))
        while current < end:
            first_query_row = self._global_query_row(current)
            batch_index = self._batch_of(first_query_row)
            bound = self._bound_after(batch_index, dtypes.int64(self._batch_size))
            num_group_query_rows = min(
                dtypes.int64(self.pa_rows), min(end - current, bound - first_query_row)
            )
            first_sparse_column = dtypes.int64(0)
            while first_sparse_column < self._sparse_indices.shape[1]:
                self.pa_load_group(
                    first_query_row,
                    num_group_query_rows,
                    batch_index,
                    first_sparse_column,
                )
                self.pa_compute_store_group(
                    first_query_row, num_group_query_rows, first_sparse_column
                )
                first_sparse_column = first_sparse_column + self.pa_window
            current = current + num_group_query_rows
        if self.head_groups == 2:
            vec_sync_all()
        else:
            vec_sync_intra_arrive(PIPE.MTE3, 15)
            vec_sync_block_wait(PIPE.S, 9, mode=2)

    @jit
    def pa_load_pair(self, query_row, sparse_column0, sparse_column1):
        a0, a1 = dtypes.int64(0), dtypes.int64(0)
        if const_expr(self.pa_narrow):
            if sparse_column0 % 2 == 0 and sparse_column1 == sparse_column0 + 1:
                packed = self._addr_tab.view(dtypes.uint64).view(
                    self._sparse_indices.shape[0], self.pa_cols // 2
                )[query_row, (sparse_column0) // 2]
                a0 = dtypes.int64(dtypes.uint32(packed))
                a1 = dtypes.int64(packed // dtypes.uint64(4294967296))
            else:
                a0 = dtypes.int64(self._addr_tab[query_row, sparse_column0])
                a1 = dtypes.int64(self._addr_tab[query_row, sparse_column1])
        else:
            a0 = dtypes.int64(self._addr_tab[query_row, sparse_column0])
            a1 = dtypes.int64(self._addr_tab[query_row, sparse_column1])
        return a0, a1

    @jit
    def gather_stage16(
        self, local_query_row, kv_tile_index, half, valid_kv_rows, kv_lower_rows_l1,
        kv_upper_rows_l1, sparse_indices_ub=None,
    ):  # fmt: skip
        query_row = self._global_query_row(local_query_row)
        batch_index = None
        if const_expr(_addr_vec_mode() == "off"):
            batch_index = self._batch_of(query_row)
        offset, count, aiv1_rows = self._kv_partition(half, valid_kv_rows)
        kv_half_start = kv_tile_index * self.tile_n + half * _KV_HALF_ROWS + offset
        for chunk in range(_V0_FRAGMENTS):
            valid_fragment_rows = max(0, min(_V0_ROWS, count - chunk * _V0_ROWS))
            raw = self.raw_kv_ring.next_write()
            self.gather_batch(
                raw,
                half,
                self._key,
                self._block_table,
                self._page_size,
                kv_half_start,
                valid_fragment_rows,
                sparse_indices_gm=self._sparse_indices,
                query_row=query_row,
                batch_index=batch_index,
                chunk_start=chunk,
                sparse_indices_ub=sparse_indices_ub,
            )
        for chunk in range(_V0_FRAGMENTS):
            valid_fragment_rows = max(0, min(_V0_ROWS, count - chunk * _V0_ROWS))
            ready = self.raw_kv_ring.next_read()
            self.copy_kv_nz_batch(
                ready,
                half,
                kv_lower_rows_l1,
                kv_upper_rows_l1,
                offset,
                aiv1_rows,
                valid_fragment_rows,
                chunk_start=chunk,
            )

    @jit
    def stage_softmax(
        self, tick: int, is_first: int, sum_slot: int, is_last: int, score, p_l1_write,
        valid_kv_rows,
    ):  # fmt: skip
        if valid_kv_rows == self.tile_n:
            if is_first == 1:
                self.vector.softmax_rest_full(
                    sum_slot,
                    tick,
                    self._scale,
                    True,
                    True,
                    score,
                    self.p_out,
                    valid_kv_rows,
                    self._sinks is not None,
                )
            else:
                self.vector.softmax_rest_full(
                    sum_slot,
                    tick,
                    self._scale,
                    False,
                    True,
                    score,
                    self.p_out,
                    valid_kv_rows,
                    True,
                )
        else:
            if is_first == 1:
                self.vector.softmax_rest_full(
                    sum_slot,
                    tick,
                    self._scale,
                    True,
                    False,
                    score,
                    self.p_out,
                    valid_kv_rows,
                    self._sinks is not None,
                )
            else:
                self.vector.softmax_rest_full(
                    sum_slot,
                    tick,
                    self._scale,
                    False,
                    False,
                    score,
                    self.p_out,
                    valid_kv_rows,
                    True,
                )
        # UB->L1 strided DMA uses static pitches. Both choices write the
        # same P ring slots and keep their original 1206 transfer layouts.
        if self.valid_cube_heads == 48:
            self.copy_probability(p_l1_write, valid_kv_rows, 24)
        else:
            self.copy_probability(p_l1_write, valid_kv_rows, 32)
        if is_last == 1:
            self.vector.finalize_softmax_state(sum_slot, self._scale)

    @jit
    def copy_probability(self, p_l1_write, valid_kv_rows, vec_heads):
        p_groups = (valid_kv_rows + 15) // 16
        live_columns = vec_heads * 16
        source = from_tensor(
            self.p_out,
            layout=make_layout((self.tile_n // 16, live_columns + 16)),
        )
        for p_half in range_constexpr(2):
            src = source[p_half * 4 : p_half * 4 + 4, 0:live_columns]
            dst = tile_slice(
                from_tensor(
                    p_l1_write[p_half],
                    layout=make_layout((4, 2 * live_columns)),
                    data_format="nd",
                ),
                (4, live_columns),
                (0, self.subblock_idx),
            )
            groups = max(1, min(4, p_groups - p_half * 4))
            mem_copy(dst[0:groups, None], src[0:groups, None])

    def next_p(self, write):
        slots = (
            (
                self.matmul.p_channels[0].next_write(),
                self.matmul.p_channels[1].next_write(),
            )
            if write
            else (
                self.matmul.p_channels[0].next_read(),
                self.matmul.p_channels[1].next_read(),
            )
        )
        return slots

    def next_kv(self, write):
        return (
            (
                self.matmul.kv_channels[0].next_write(),
                self.matmul.kv_channels[1].next_write(),
            )
            if write
            else (
                self.matmul.kv_channels[0].next_read(),
                self.matmul.kv_channels[1].next_read(),
            )
        )

    def next_result_storage(self, write):
        lo = (
            self.result_channels[0].next_write()
            if write
            else self.result_channels[0].next_read()
        )
        hi = (
            self.result_channels[1].next_write()
            if write
            else self.result_channels[1].next_read()
        )
        return lo, hi

    def next_result(self, write):
        lo, hi = self.next_result_storage(write)
        vec_heads = self.valid_vec_heads
        return (
            lo[0:vec_heads, 0:256],
            lo[vec_heads : 2 * vec_heads, 0:256],
            hi[0:vec_heads, 0:256],
            hi[vec_heads : 2 * vec_heads, 0:256],
        )

    @jit
    def matmul_qk(self, kv_lower_rows_l1, kv_upper_rows_l1, valid_kv_rows):
        self.matmul.bmm1_fanout_q(kv_lower_rows_l1, kv_upper_rows_l1, valid_kv_rows)
        self.matmul.store_s(self.qk_ub.next_write(), valid_kv_rows)

    @jit
    def cube_pv(self, kv_lower_rows_l1, kv_upper_rows_l1, is_first: int, valid_kv_rows):
        self.matmul.compute_pv_fanout(
            self.next_p(False),
            self.next_result_storage(True),
            kv_lower_rows_l1,
            kv_upper_rows_l1,
            is_first,
            valid_kv_rows,
        )

    @jit
    def next_query(self, local_query_row, num_query_rows):
        valid_sparse_count = dtypes.int64(0)
        while local_query_row < num_query_rows and valid_sparse_count == 0:
            valid_sparse_count = self._valid_sparse_count(
                self._global_query_row(local_query_row)
            )
            local_query_row = (
                local_query_row if valid_sparse_count > 0 else local_query_row + 1
            )
        return local_query_row, valid_sparse_count

    def query_view(self, local_query_row):
        start = (
            self._global_query_row(local_query_row) * self.num_query_heads
            + self.head_start
        )
        return self._q[start : start + self.valid_cube_heads, 0:D_QK]

    @jit
    def pipeline_cube(self, num_query_rows):
        local_query_row, valid_sparse_count = self.next_query(
            dtypes.int64(0), num_query_rows
        )
        if local_query_row < num_query_rows:
            self.matmul.load_q(self.query_view(local_query_row))
            kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
            self.matmul_qk(
                kv_lower_rows_l1, kv_upper_rows_l1, min(self.tile_n, valid_sparse_count)
            )
            active_rows = dtypes.int64(0)
            for row in range(num_query_rows):
                active_rows += (
                    1
                    if self._valid_sparse_count(self._global_query_row(row)) > 0
                    else 0
                )
            for _ in range(active_rows):
                next_local_query_row, next_valid_sparse_count = self.next_query(
                    local_query_row + 1, num_query_rows
                )
                num_kv_tiles = (valid_sparse_count + self.tile_n - 1) // self.tile_n
                for kv_tile_index in range(num_kv_tiles - 1):
                    previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (
                        kv_lower_rows_l1,
                        kv_upper_rows_l1,
                    )
                    kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
                    valid_kv_rows = min(
                        self.tile_n,
                        valid_sparse_count - (kv_tile_index + 1) * self.tile_n,
                    )
                    self.matmul_qk(kv_lower_rows_l1, kv_upper_rows_l1, valid_kv_rows)
                    self.cube_pv(
                        previous_kv_lower_rows_l1,
                        previous_kv_upper_rows_l1,
                        1 if kv_tile_index == 0 else 0,
                        self.tile_n,
                    )
                previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (
                    kv_lower_rows_l1,
                    kv_upper_rows_l1,
                )
                if next_local_query_row < num_query_rows:
                    self.matmul.load_q(self.query_view(next_local_query_row))
                    kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
                    self.matmul_qk(
                        kv_lower_rows_l1,
                        kv_upper_rows_l1,
                        min(self.tile_n, next_valid_sparse_count),
                    )
                self.cube_pv(
                    previous_kv_lower_rows_l1,
                    previous_kv_upper_rows_l1,
                    1 if num_kv_tiles == 1 else 0,
                    valid_sparse_count - (num_kv_tiles - 1) * self.tile_n,
                )
                local_query_row, valid_sparse_count = (
                    next_local_query_row,
                    next_valid_sparse_count,
                )

    @jit
    def run_vector_pipeline_step(
        self, delay, tick, draining, kv_lower_rows_l1, kv_upper_rows_l1, sparse_indices_ub,
    ):  # fmt: skip
        # Delay taps: index prefetch 0, KV 1, softmax 3, output 4.
        prefetch = delay.tap(0)
        if const_expr(self.kv_layout != KV_LAYOUT_PA_BSND):
            if not draining and prefetch.kv_tile_index >= 0:
                self.copyindex(
                    prefetch.local_query_row,
                    prefetch.kv_tile_index,
                    prefetch.valid_kv_rows,
                )
        score = self.qk_ub.next_read()
        results = self.next_result(False)
        kv_stage = delay.tap(1)
        softmax = delay.tap(3)
        update = delay.tap(4)
        if tick >= 1 and kv_stage.kv_tile_index >= 0:
            self.gather_stage16(
                kv_stage.local_query_row,
                kv_stage.kv_tile_index,
                0,
                kv_stage.valid_kv_rows,
                kv_lower_rows_l1,
                kv_upper_rows_l1,
                sparse_indices_ub,
            )
        if tick >= 3 and softmax.kv_tile_index >= 0:
            p_l1_write = self.next_p(True)
            self.stage_softmax(
                softmax.tick,
                softmax.is_first,
                softmax.sum_slot,
                softmax.is_last,
                score,
                p_l1_write,
                softmax.valid_kv_rows,
            )
        if tick >= 1 and kv_stage.kv_tile_index >= 0:
            self.gather_stage16(
                kv_stage.local_query_row,
                kv_stage.kv_tile_index,
                1,
                kv_stage.valid_kv_rows,
                kv_lower_rows_l1,
                kv_upper_rows_l1,
                sparse_indices_ub,
            )
            if const_expr(self.kv_layout != KV_LAYOUT_PA_BSND):
                # Select the next read buffer only after both 32-index runs.
                sparse_indices_ub = self.index_ub_ring.next_read()
            kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(True)
        if tick >= 4 and update.kv_tile_index >= 0:
            self.vector.bind_result(results)
            if update.is_first == 1:
                for half in range_constexpr(2):
                    with vf(mode="simd"):
                        mask, _ = rr.update_mask(1, elem_bits=32)
                        value = rr.vload(results[half * 2], 0)
                        rr.vstore(results[half * 2], 0, value, mask)
            for half in range_constexpr(2):
                self.stage_update(
                    update.tick,
                    update.local_query_row,
                    update.is_last,
                    update.is_first,
                    update.sum_slot,
                    half,
                )
        delay.advance()
        return kv_lower_rows_l1, kv_upper_rows_l1, sparse_indices_ub

    @jit
    def pipeline_vector(self, num_query_rows):
        delay = SlotMajorDelayLineGroup()
        tick = dtypes.int64(0)
        nonempty_query_count = dtypes.int64(0)
        kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(True)
        # PA never reads this value; use an existing Tensor rather than None,
        # which the DSL cannot carry through a dynamic loop. No storage is added.
        sparse_indices_ub = self._sparse_indices
        if const_expr(self.kv_layout != KV_LAYOUT_PA_BSND):
            sparse_indices_ub = self.index_ub_ring.next_read()
        for local_query_row in range(num_query_rows):
            valid_sparse_count = self._valid_sparse_count(
                self._global_query_row(local_query_row)
            )
            num_kv_tiles = (valid_sparse_count + self.tile_n - 1) // self.tile_n
            for kv_tile_index in range(num_kv_tiles):
                valid_kv_rows = min(
                    self.tile_n, valid_sparse_count - kv_tile_index * self.tile_n
                )
                delay.push(
                    local_query_row=local_query_row,
                    kv_tile_index=kv_tile_index,
                    tick=tick,
                    is_last=1 if kv_tile_index == num_kv_tiles - 1 else 0,
                    is_first=1 if kv_tile_index == 0 else 0,
                    sum_slot=nonempty_query_count % 2,
                    valid_kv_rows=valid_kv_rows,
                )
                kv_lower_rows_l1, kv_upper_rows_l1, sparse_indices_ub = (
                    self.run_vector_pipeline_step(
                        delay,
                        tick,
                        False,
                        kv_lower_rows_l1,
                        kv_upper_rows_l1,
                        sparse_indices_ub,
                    )
                )
                tick = tick + 1
            nonempty_query_count = nonempty_query_count + (1 if num_kv_tiles > 0 else 0)
        for _ in range(4):
            delay.push(
                local_query_row=0,
                kv_tile_index=-1,
                tick=tick,
                is_last=0,
                is_first=0,
                sum_slot=0,
                valid_kv_rows=0,
            )
            kv_lower_rows_l1, kv_upper_rows_l1, sparse_indices_ub = (
                self.run_vector_pipeline_step(
                    delay,
                    tick,
                    True,
                    kv_lower_rows_l1,
                    kv_upper_rows_l1,
                    sparse_indices_ub,
                )
            )
            tick = tick + 1

    @jit
    def stage_update(
        self, tick: int, local_query_row: int, is_last: int, is_first: int, sum_slot: int, half,
    ):  # fmt: skip
        # At the final tile, normalize O and write the complete query output.
        # Empty rows bypass the pipeline and are finalized after draining.
        exp_idx = tick % 2
        if is_last == 1:
            if is_first == 1:
                self.vector.update_o(half, True, True, exp_idx, sum_slot, True)
            else:
                self.vector.update_o(half, False, True, exp_idx, sum_slot, True)
            start = (
                self._global_query_row(local_query_row) * self.num_query_heads
                + self.vec_head_start
            )
            self.vector.finalize_o(
                self._out,
                start,
                half,
                sum_slot,
                self._lse,
                (self._dynamic_flags // 2) % 2,
            )
        elif is_first == 0:
            self.vector.update_o(half, False, False, exp_idx, sum_slot, False)


def _batch_consistency_enabled():
    """Enable batch consistency at torch_npu deterministic level 3.

    This selects per-row sparse KV copies instead of paired-row DMA.
    """
    try:
        import torch_npu

        return int(torch_npu.npu._get_deterministic_level()) == 3
    except (AttributeError, ImportError):
        return False


def construct_workspace(device_tensor, addr_bytes=0):
    # Preserve the launch-grid encoding in the per-Cube workspace allocation.
    blocks = _get_cube_core_num(device_tensor.device)
    groups = 1 if device_tensor.shape[-2] <= CUBE_HEAD_TILE else 2
    if not groups <= blocks <= AIC_CORE_MAX_NUM:
        raise ValueError(
            f"N1={device_tensor.shape[-2]} requires {groups}..{AIC_CORE_MAX_NUM} Cube blocks, got {blocks}"
        )
    ws_bytes = blocks * _LAUNCH_BYTES_PER_CORE
    # Allocation only: avoid a zeros device op during ACLGraph capture.
    # Append the prepass row-index table to the same device allocation.
    # The kernel writes and reads the table without host staging or H2D copies.
    return torch.empty(
        ws_bytes + addr_bytes, dtype=torch.uint8, device=device_tensor.device
    )


@host
def _run_sfa(
    query_gm: Tensor, key_gm: Tensor, sparse_indices_gm: Tensor, block_table_gm: Tensor,
    out_gm: Tensor, sinks_gm: Tensor, actual_query_lengths_gm: Tensor,
    actual_kv_lengths_gm: Tensor, workspace_gm: Tensor, lse_gm: Tensor, scale: dtypes.float32,
    batch_consistency: dtypes.int32, sparse_mode: dtypes.int32, query_s1: dtypes.int32,
    dynamic_flags: dtypes.int32, pa_rows: dtypes.int32, pa_window: dtypes.int32,
    pa_address_workspace_gm: Tensor = None, batch_size: dtypes.int32 = 1,
    kv_s2: dtypes.int32 = 0, num_query_heads: dtypes.int32 = CUBE_HEAD_TILE,
    kv_layout: cannbotdsl.Constexpr[int] = KV_LAYOUT_PA_BSND,
    query_is_bsnd: cannbotdsl.Constexpr[bool] = False,
):  # fmt: skip
    sinks = (
        sinks_gm.view(1, sinks_gm.shape[0])
        if const_expr(sinks_gm is not None)
        else None
    )
    op = SfaKernel(CUBE_HEAD_TILE, VECTOR_HEAD_TILE, TILE_N, kv_layout, query_is_bsnd)
    blocks = workspace_gm.shape[0] // _LAUNCH_BYTES_PER_CORE
    actual_query_lengths_view = (
        actual_query_lengths_gm.view(1, actual_query_lengths_gm.shape[0])
        if const_expr(actual_query_lengths_gm is not None)
        else None
    )
    op[blocks](
        out_gm,
        query_gm,
        sinks,
        key_gm,
        block_table_gm,
        sparse_indices_gm.view(sparse_indices_gm.shape[0], sparse_indices_gm.shape[2]),
        actual_query_lengths_view,
        lse_gm.view(2 * lse_gm.shape[1]),
        actual_kv_lengths_gm,
        scale,
        batch_consistency,
        sparse_mode,
        query_s1,
        dynamic_flags,
        pa_address_workspace_gm,
        pa_rows,
        pa_window,
        batch_size,
        kv_s2,
        num_query_heads,
    )


@host
def _run_sfa_tnd_pa(
    query_gm: Tensor, key_gm: Tensor, sparse_indices_gm: Tensor, block_table_gm: Tensor,
    out_gm: Tensor, sinks_gm: Tensor, actual_query_lengths_gm: Tensor,
    actual_kv_lengths_gm: Tensor, workspace_gm: Tensor, lse_gm: Tensor, scale: dtypes.float32,
    batch_consistency: dtypes.int32, sparse_mode: dtypes.int32, query_s1: dtypes.int32,
    dynamic_flags: dtypes.int32, pa_rows: dtypes.int32, pa_window: dtypes.int32,
    pa_address_workspace_gm: Tensor = None, batch_size: dtypes.int32 = 1,
    kv_s2: dtypes.int32 = 0, num_query_heads: dtypes.int32 = CUBE_HEAD_TILE,
    kv_layout: cannbotdsl.Constexpr[int] = KV_LAYOUT_PA_BSND,
    query_is_bsnd: cannbotdsl.Constexpr[bool] = False,
):  # fmt: skip
    sinks = (
        sinks_gm.view(1, sinks_gm.shape[0])
        if const_expr(sinks_gm is not None)
        else None
    )
    op = SfaKernel(CUBE_HEAD_TILE, VECTOR_HEAD_TILE, TILE_N, kv_layout, query_is_bsnd)
    blocks = workspace_gm.shape[0] // _LAUNCH_BYTES_PER_CORE
    actual_query_lengths_view = (
        actual_query_lengths_gm.view(1, actual_query_lengths_gm.shape[0])
        if const_expr(actual_query_lengths_gm is not None)
        else None
    )
    op[blocks](
        out_gm,
        query_gm,
        sinks,
        key_gm,
        block_table_gm,
        sparse_indices_gm.view(sparse_indices_gm.shape[0], sparse_indices_gm.shape[2]),
        actual_query_lengths_view,
        lse_gm.view(2 * lse_gm.shape[1]),
        actual_kv_lengths_gm,
        scale,
        batch_consistency,
        sparse_mode,
        query_s1,
        dynamic_flags,
        pa_address_workspace_gm,
        pa_rows,
        pa_window,
        batch_size,
        kv_s2,
        num_query_heads,
    )


@host
def _run_sfa_bsnd_pa_narrow(
    query_gm: Tensor, key_gm: Tensor, sparse_indices_gm: Tensor, block_table_gm: Tensor,
    out_gm: Tensor, sinks_gm: Tensor, actual_query_lengths_gm: Tensor,
    actual_kv_lengths_gm: Tensor, workspace_gm: Tensor, lse_gm: Tensor, scale: dtypes.float32,
    batch_consistency: dtypes.int32, sparse_mode: dtypes.int32, query_s1: dtypes.int32,
    dynamic_flags: dtypes.int32, pa_rows: dtypes.int32, pa_window: dtypes.int32,
    pa_address_workspace_gm: Tensor = None, batch_size: dtypes.int32 = 1,
    kv_s2: dtypes.int32 = 0, num_query_heads: dtypes.int32 = CUBE_HEAD_TILE,
    kv_layout: cannbotdsl.Constexpr[int] = KV_LAYOUT_PA_BSND,
    query_is_bsnd: cannbotdsl.Constexpr[bool] = False,
):  # fmt: skip
    sinks = (
        sinks_gm.view(1, sinks_gm.shape[0])
        if const_expr(sinks_gm is not None)
        else None
    )
    op = SfaKernel(CUBE_HEAD_TILE, VECTOR_HEAD_TILE, TILE_N, kv_layout, query_is_bsnd)
    blocks = workspace_gm.shape[0] // _LAUNCH_BYTES_PER_CORE
    actual_query_lengths_view = (
        actual_query_lengths_gm.view(1, actual_query_lengths_gm.shape[0])
        if const_expr(actual_query_lengths_gm is not None)
        else None
    )
    op[blocks](
        out_gm,
        query_gm,
        sinks,
        key_gm,
        block_table_gm,
        sparse_indices_gm.view(sparse_indices_gm.shape[0], sparse_indices_gm.shape[2]),
        actual_query_lengths_view,
        lse_gm.view(2 * lse_gm.shape[1]),
        actual_kv_lengths_gm,
        scale,
        batch_consistency,
        sparse_mode,
        query_s1,
        dynamic_flags,
        pa_address_workspace_gm,
        pa_rows,
        pa_window,
        batch_size,
        kv_s2,
        num_query_heads,
    )


@host
def _run_sfa_tnd_pa_narrow(
    query_gm: Tensor, key_gm: Tensor, sparse_indices_gm: Tensor, block_table_gm: Tensor,
    out_gm: Tensor, sinks_gm: Tensor, actual_query_lengths_gm: Tensor,
    actual_kv_lengths_gm: Tensor, workspace_gm: Tensor, lse_gm: Tensor, scale: dtypes.float32,
    batch_consistency: dtypes.int32, sparse_mode: dtypes.int32, query_s1: dtypes.int32,
    dynamic_flags: dtypes.int32, pa_rows: dtypes.int32, pa_window: dtypes.int32,
    pa_address_workspace_gm: Tensor = None, batch_size: dtypes.int32 = 1,
    kv_s2: dtypes.int32 = 0, num_query_heads: dtypes.int32 = CUBE_HEAD_TILE,
    kv_layout: cannbotdsl.Constexpr[int] = KV_LAYOUT_PA_BSND,
    query_is_bsnd: cannbotdsl.Constexpr[bool] = False,
):  # fmt: skip
    sinks = (
        sinks_gm.view(1, sinks_gm.shape[0])
        if const_expr(sinks_gm is not None)
        else None
    )
    op = SfaKernel(CUBE_HEAD_TILE, VECTOR_HEAD_TILE, TILE_N, kv_layout, query_is_bsnd)
    blocks = workspace_gm.shape[0] // _LAUNCH_BYTES_PER_CORE
    actual_query_lengths_view = (
        actual_query_lengths_gm.view(1, actual_query_lengths_gm.shape[0])
        if const_expr(actual_query_lengths_gm is not None)
        else None
    )
    op[blocks](
        out_gm,
        query_gm,
        sinks,
        key_gm,
        block_table_gm,
        sparse_indices_gm.view(sparse_indices_gm.shape[0], sparse_indices_gm.shape[2]),
        actual_query_lengths_view,
        lse_gm.view(2 * lse_gm.shape[1]),
        actual_kv_lengths_gm,
        scale,
        batch_consistency,
        sparse_mode,
        query_s1,
        dynamic_flags,
        pa_address_workspace_gm,
        pa_rows,
        pa_window,
        batch_size,
        kv_s2,
        num_query_heads,
    )


@host
def _run_sfa_bsnd_kv_bsnd(
    query_gm: Tensor, key_gm: Tensor, sparse_indices_gm: Tensor, block_table_gm: Tensor,
    out_gm: Tensor, sinks_gm: Tensor, actual_query_lengths_gm: Tensor,
    actual_kv_lengths_gm: Tensor, workspace_gm: Tensor, lse_gm: Tensor, scale: dtypes.float32,
    batch_consistency: dtypes.int32, sparse_mode: dtypes.int32, query_s1: dtypes.int32,
    dynamic_flags: dtypes.int32, pa_rows: dtypes.int32, pa_window: dtypes.int32,
    pa_address_workspace_gm: Tensor = None, batch_size: dtypes.int32 = 1,
    kv_s2: dtypes.int32 = 0, num_query_heads: dtypes.int32 = CUBE_HEAD_TILE,
    kv_layout: cannbotdsl.Constexpr[int] = KV_LAYOUT_PA_BSND,
    query_is_bsnd: cannbotdsl.Constexpr[bool] = False,
):  # fmt: skip
    sinks = (
        sinks_gm.view(1, sinks_gm.shape[0])
        if const_expr(sinks_gm is not None)
        else None
    )
    op = SfaKernel(CUBE_HEAD_TILE, VECTOR_HEAD_TILE, TILE_N, kv_layout, query_is_bsnd)
    blocks = workspace_gm.shape[0] // _LAUNCH_BYTES_PER_CORE
    actual_query_lengths_view = (
        actual_query_lengths_gm.view(1, actual_query_lengths_gm.shape[0])
        if const_expr(actual_query_lengths_gm is not None)
        else None
    )
    op[blocks](
        out_gm,
        query_gm,
        sinks,
        key_gm,
        block_table_gm,
        sparse_indices_gm.view(sparse_indices_gm.shape[0], sparse_indices_gm.shape[2]),
        actual_query_lengths_view,
        lse_gm.view(2 * lse_gm.shape[1]),
        actual_kv_lengths_gm,
        scale,
        batch_consistency,
        sparse_mode,
        query_s1,
        dynamic_flags,
        pa_address_workspace_gm,
        pa_rows,
        pa_window,
        batch_size,
        kv_s2,
        num_query_heads,
    )


@host
def _run_sfa_tnd_kv_tnd(
    query_gm: Tensor, key_gm: Tensor, sparse_indices_gm: Tensor, block_table_gm: Tensor,
    out_gm: Tensor, sinks_gm: Tensor, actual_query_lengths_gm: Tensor,
    actual_kv_lengths_gm: Tensor, workspace_gm: Tensor, lse_gm: Tensor, scale: dtypes.float32,
    batch_consistency: dtypes.int32, sparse_mode: dtypes.int32, query_s1: dtypes.int32,
    dynamic_flags: dtypes.int32, pa_rows: dtypes.int32, pa_window: dtypes.int32,
    pa_address_workspace_gm: Tensor = None, batch_size: dtypes.int32 = 1,
    kv_s2: dtypes.int32 = 0, num_query_heads: dtypes.int32 = CUBE_HEAD_TILE,
    kv_layout: cannbotdsl.Constexpr[int] = KV_LAYOUT_PA_BSND,
    query_is_bsnd: cannbotdsl.Constexpr[bool] = False,
):  # fmt: skip
    sinks = (
        sinks_gm.view(1, sinks_gm.shape[0])
        if const_expr(sinks_gm is not None)
        else None
    )
    op = SfaKernel(CUBE_HEAD_TILE, VECTOR_HEAD_TILE, TILE_N, kv_layout, query_is_bsnd)
    blocks = workspace_gm.shape[0] // _LAUNCH_BYTES_PER_CORE
    actual_query_lengths_view = (
        actual_query_lengths_gm.view(1, actual_query_lengths_gm.shape[0])
        if const_expr(actual_query_lengths_gm is not None)
        else None
    )
    op[blocks](
        out_gm,
        query_gm,
        sinks,
        key_gm,
        block_table_gm,
        sparse_indices_gm.view(sparse_indices_gm.shape[0], sparse_indices_gm.shape[2]),
        actual_query_lengths_view,
        lse_gm.view(2 * lse_gm.shape[1]),
        actual_kv_lengths_gm,
        scale,
        batch_consistency,
        sparse_mode,
        query_s1,
        dynamic_flags,
        pa_address_workspace_gm,
        pa_rows,
        pa_window,
        batch_size,
        kv_s2,
        num_query_heads,
    )


def _host_for_sfa_variant(layout_query, layout_kv, pa_narrow):
    """Select a source-defined host entry for each static DSL contract."""
    if layout_kv == "PA_BSND":
        if pa_narrow:
            return (
                _run_sfa_tnd_pa_narrow
                if layout_query == "TND"
                else _run_sfa_bsnd_pa_narrow
            )
        return _run_sfa_tnd_pa if layout_query == "TND" else _run_sfa
    if layout_query == layout_kv == "BSND":
        return _run_sfa_bsnd_kv_bsnd
    if layout_query == layout_kv == "TND":
        return _run_sfa_tnd_kv_tnd
    raise ValueError(
        f"continuous KV requires matching layouts, got {layout_query}, {layout_kv}"
    )


def _compile_sfa(
    has_sink, address_mode, pa_narrow, layout_kv, has_actual_q, has_actual_kv, layout_query,
):  # fmt: skip
    qtype = _q_storage_dtype()
    num_query_rows, batch_size = Dim("T", min=1), Dim("B", min=1)
    head_rows = Dim("HEAD_ROWS", min=1)
    bs, pages = Dim("BS", min=1, max=1024), Dim("PAGES", min=1)
    top_k, block_table_width = Dim("K", min=1), Dim("BT", min=1)
    ks = Dim("KS", min=1)
    ws = Dim("WS", min=_LAUNCH_BYTES_PER_CORE, multiple_of=_LAUNCH_BYTES_PER_CORE)
    is_pa = layout_kv == "PA_BSND"
    key_spec = (
        TensorSpec(
            (pages, bs, 1, _KV_ROW_BYTES),
            dtypes.uint8,
            stride=(ks, _KV_ROW_BYTES, _KV_ROW_BYTES, 1),
        )
        if is_pa
        else TensorSpec((Dim("KV_ROWS", min=1), _KV_ROW_BYTES), dtypes.uint8)
    )
    specs = [
        TensorSpec((head_rows, D_QK), qtype),
        key_spec,
        TensorSpec((num_query_rows, 1, top_k), dtypes.int32),
        TensorSpec((batch_size, block_table_width), dtypes.int32) if is_pa else None,
        TensorSpec((head_rows, D), qtype),
        TensorSpec((Dim("SINK_HEADS", min=CUBE_HEAD_TILE),), dtypes.float32)
        if has_sink
        else None,
        TensorSpec((batch_size,), dtypes.int32) if has_actual_q else None,
        TensorSpec((batch_size,), dtypes.int32) if has_actual_kv else None,
        TensorSpec((ws,), dtypes.uint8),
        TensorSpec((2, Dim("STATS_ELEMS", min=CUBE_HEAD_TILE)), dtypes.float32),
        dtypes.float32,
        *([dtypes.int32] * 6),
        TensorSpec((Dim("ADDR", min=1),), dtypes.uint8)
        if address_mode != "off"
        else None,
        dtypes.int32,
        dtypes.int32,
        dtypes.int32,
    ]
    return cannbotdsl.compile(
        _host_for_sfa_variant(layout_query, layout_kv, pa_narrow),
        *specs,
        _KV_LAYOUT_CODES[layout_kv],
        layout_query == "BSND",
    )


@aot.compile_cache
def _get_compiled_sfa(
    dtype, has_sink, address_mode, pa_narrow, layout_kv="PA_BSND", has_actual_q=True,
    has_actual_kv=True, layout_query="TND",
):  # fmt: skip
    if layout_kv != "PA_BSND":
        address_mode, pa_narrow = "off", False
    with _compilation_environment(dtype, address_mode, pa_narrow):
        return _compile_sfa(
            has_sink,
            address_mode,
            pa_narrow if address_mode != "off" else False,
            layout_kv,
            has_actual_q,
            has_actual_kv,
            layout_query,
        )


@dataclass(frozen=True)
class SfaLaunchState:
    sparse_indices_view: Any
    block_table: Any
    address_mode: str
    pa_narrow: bool
    pa_rows: int
    pa_window: int
    workspace: Any
    pa_address_workspace: Any


def _prepare_sfa_launch(
    query, key, block_table, sparse_indices, is_pa, num_query_rows,
):  # fmt: skip
    sparse_indices_view = sparse_indices.contiguous().view(num_query_rows, 1, -1)
    address_mode, pa_narrow, pa_rows, pa_window = (
        _pa_configuration(key, block_table, sparse_indices_view)
        if is_pa
        else ("off", False, 1, 128)
    )
    pa_narrow = pa_narrow if address_mode != "off" else False
    address_bytes = 4 if pa_narrow else 8
    pa_address_bytes = (
        num_query_rows * _addr_tab_w(sparse_indices_view.shape[-1]) * address_bytes
        if address_mode != "off"
        else 0
    )
    workspace_allocation = construct_workspace(query, pa_address_bytes)
    workspace = (
        workspace_allocation[:-pa_address_bytes]
        if pa_address_bytes
        else workspace_allocation
    )
    pa_address_workspace = (
        workspace_allocation[-pa_address_bytes:] if pa_address_bytes else None
    )
    return SfaLaunchState(
        sparse_indices_view,
        block_table.contiguous() if block_table is not None else None,
        address_mode,
        pa_narrow,
        pa_rows,
        pa_window,
        workspace,
        pa_address_workspace,
    )


def _allocate_sfa_outputs(
    query, device, workspace, num_query_rows, num_query_heads, return_softmax_lse,
):  # fmt: skip
    out = torch.empty((*query.shape[:-1], D), device=device, dtype=query.dtype)
    if return_softmax_lse:
        stats = torch.empty(
            (2, num_query_rows, num_query_heads),
            device=device,
            dtype=torch.float32,
        )
    else:
        stats = (
            workspace[: 2 * num_query_heads * 4]
            .view(torch.float32)
            .view(2, 1, num_query_heads)
        )
    return out, stats


def _compiled_sfa_args(
    query, key, state, out, stats, sinks, actual_seq_lengths_query, actual_seq_lengths_kv,
    scale_value, sparse_mode, query_s1, batch_size, kv_s2, num_query_heads, return_softmax_lse,
):  # fmt: skip
    has_actual_q = actual_seq_lengths_query is not None
    has_actual_kv = actual_seq_lengths_kv is not None
    return [
        query.contiguous().view(-1, D_QK),
        key.view(torch.uint8)
        if state.address_mode != "off"
        else key.view(torch.uint8).view(-1, _KV_ROW_BYTES),
        state.sparse_indices_view,
        state.block_table,
        out.view(-1, D),
        sinks.contiguous() if sinks is not None else None,
        actual_seq_lengths_query.contiguous() if has_actual_q else None,
        actual_seq_lengths_kv.contiguous() if has_actual_kv else None,
        state.workspace,
        stats.view(2, -1),
        float(scale_value),
        int(_batch_consistency_enabled()),
        int(sparse_mode),
        query_s1,
        (1 if query.dim() == 4 else 0) | (2 if return_softmax_lse else 0),
        state.pa_rows,
        state.pa_window,
        state.pa_address_workspace,
        batch_size,
        kv_s2,
        num_query_heads,
    ]


def _sparse_flash_attention(
    query, key, value, sparse_indices, scale_value, *, get_compiled, block_table=None,
    actual_seq_lengths_query=None, actual_seq_lengths_kv=None, query_rope=None,
    key_rope=None, sinks=None, sparse_block_size=1, layout_query="BSND",
    layout_kv="BSND", sparse_mode=3, pre_tokens=(1 << 63) - 1, next_tokens=(1 << 63) - 1,
    attention_mode=0, return_softmax_lse=False,
):  # fmt: skip
    """Validate packed inputs and launch the selected SFA kernel."""
    input_info = _validate_inputs(
        query,
        key,
        value,
        sparse_indices,
        scale_value,
        block_table=block_table,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
        query_rope=query_rope,
        key_rope=key_rope,
        sinks=sinks,
        sparse_block_size=sparse_block_size,
        layout_query=layout_query,
        layout_kv=layout_kv,
        sparse_mode=sparse_mode,
        pre_tokens=pre_tokens,
        next_tokens=next_tokens,
        attention_mode=attention_mode,
    )
    is_pa = input_info.is_pa
    num_query_heads = input_info.num_query_heads
    device = input_info.device
    batch_size = input_info.batch_size
    query_s1 = input_info.query_s1
    kv_s2 = input_info.kv_s2
    num_query_rows = input_info.num_query_rows
    if device.type != "npu":
        raise RuntimeError("packed DSL requires an NPU tensor")
    state = _prepare_sfa_launch(
        query,
        key,
        block_table,
        sparse_indices,
        is_pa,
        num_query_rows,
    )
    out, stats = _allocate_sfa_outputs(
        query,
        device,
        state.workspace,
        num_query_rows,
        num_query_heads,
        return_softmax_lse,
    )
    dtype = "float16" if query.dtype == torch.float16 else "bfloat16"
    compiled = get_compiled(
        dtype,
        sinks is not None,
        state.address_mode,
        state.pa_narrow,
        layout_kv,
        actual_seq_lengths_query is not None,
        actual_seq_lengths_kv is not None,
        layout_query,
    )
    args = _compiled_sfa_args(
        query,
        key,
        state,
        out,
        stats,
        sinks,
        actual_seq_lengths_query,
        actual_seq_lengths_kv,
        scale_value,
        sparse_mode,
        query_s1,
        batch_size,
        kv_s2,
        num_query_heads,
        return_softmax_lse,
    )
    compiled(*(x for x in args if x is not None))
    if not return_softmax_lse:
        empty = torch.empty((0,), device=device, dtype=torch.float32)
        return out, empty, empty
    shape = (
        (batch_size, 1, query_s1, num_query_heads)
        if layout_query == "BSND"
        else (1, num_query_rows, num_query_heads)
    )
    return out, stats[0].view(shape), stats[1].view(shape)


def sparse_flash_attention(query, key, value, sparse_indices, scale_value, **kwargs):
    """Run packed SFA for BSND/TND Query and PA or matching continuous KV."""
    return _sparse_flash_attention(
        query,
        key,
        value,
        sparse_indices,
        scale_value,
        get_compiled=_get_compiled_sfa,
        **kwargs,
    )


def _variant_requires_lengths(layout_query, layout_kv, has_actual_q, has_actual_kv):
    return (layout_query == "TND" and not has_actual_q) or (
        layout_kv in ("PA_BSND", "TND") and not has_actual_kv
    )


def _variant_addresses(layout_kv):
    addresses = (("off", False),)
    if layout_kv == "PA_BSND":
        addresses = (("off", False), ("vector", False), ("vector", True))
    return addresses


def _variant_calls():
    """Enumerate compile keys. The query head count is a launch argument."""
    from itertools import product

    layouts = (
        ("BSND", "PA_BSND"),
        ("TND", "PA_BSND"),
        ("BSND", "BSND"),
        ("TND", "TND"),
    )
    for dtype, has_sink, (
        layout_query,
        layout_kv,
    ), has_actual_q, has_actual_kv in product(
        ("bfloat16", "float16"),
        (False, True),
        layouts,
        (False, True),
        (False, True),
    ):
        if _variant_requires_lengths(
            layout_query, layout_kv, has_actual_q, has_actual_kv
        ):
            continue
        addresses = _variant_addresses(layout_kv)
        for address_mode, pa_narrow in addresses:
            yield (
                dtype,
                has_sink,
                address_mode,
                pa_narrow,
                layout_kv,
                has_actual_q,
                has_actual_kv,
                layout_query,
            )


@aot.export("sparse_flash_attention_dsl")
def export_sfa():
    """Publish all supported packed-Q/K SFA executables."""
    for args in _variant_calls():
        _get_compiled_sfa(*args)
