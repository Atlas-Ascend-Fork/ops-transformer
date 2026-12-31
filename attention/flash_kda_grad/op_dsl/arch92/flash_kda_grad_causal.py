# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Causal operand construction, contractions and local gate-gradient contributions."""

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
from cannbotdsl.lang.control_flow import range as drange
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import (
    get_block_idx,
    get_block_num,
    get_subblock_dim,
    get_subblock_id,
)
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.scalar import load_bypass
from cannbotdsl.ops.sync import vec_sync_all
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    RegLayout,
    UnpackMode,
    create_mask,
    update_mask,
    vabs,
    vadd,
    vbitwise_and,
    vcast,
    vdeinterleave,
    vdups,
    vexp,
    vexp_sub,
    vges,
    vinterleave,
    vle,
    vles,
    vload,
    vload_broadcast,
    vload_unpack,
    vlts,
    vmadd,
    vmax,
    vmem_bar,
    vmul,
    vmula,
    vmuls,
    vneg,
    vnes,
    vpack,
    vreduce_min,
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
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import tile_slice

try:
    from cannbotdsl.ops.reg import vabs_sub
except ImportError:

    @jit
    def vabs_sub(lhs, rhs, mask):
        return vabs(vsub(lhs, rhs, mask=mask), mask=mask)


try:
    from cannbotdsl.ops.arch import is_aiv
except ImportError:
    is_aiv = None

# Older DSL builds retain the row-wise selection of the WY diagonal.
_GATHER_DIAG = hasattr(rr, "varange") and hasattr(rr, "vgather")

if __package__:
    from .flash_kda_grad_buffer import ChunkWorkspace
    from .flash_kda_grad_buffer import (
        BF16_ELEMENT_BYTES,
        CAUSAL_BATCH_ROWS,
        CHUNK_SIZE,
        D_HALF,
        FP32_ELEMENT_BYTES,
        SUPPORTED_HEAD_DIM,
        _cube_ring,
        _full_token_tile,
        _split_bf16_odd,
        _sync_causal_decision,
        _sync_cube_vector_handoff,
        _sync_completed_cube_epilogue,
    )
else:
    from flash_kda_grad_buffer import ChunkWorkspace
    from flash_kda_grad_buffer import (
        BF16_ELEMENT_BYTES,
        CAUSAL_BATCH_ROWS,
        CHUNK_SIZE,
        D_HALF,
        FP32_ELEMENT_BYTES,
        SUPPORTED_HEAD_DIM,
        _cube_ring,
        _full_token_tile,
        _split_bf16_odd,
        _sync_causal_decision,
        _sync_cube_vector_handoff,
        _sync_completed_cube_epilogue,
    )


class InverseMaskVector:
    """Apply the minus sign and strict lower triangle to the Cube product."""

    def __init__(self, shared: ChunkWorkspace | None = None):
        self.batch_rows = shared is not None and shared.batch_rows
        self.local_result = shared is not None and shared.causal_l1 is not None
        if self.batch_rows:
            self.block_source, self.block_result = shared.batch_fp32[:2]
            if self.local_result:
                # WY and base-gradient readers have finished with this tile.
                self.block_result = shared.batch_fp32[2]
        if shared is None:
            self.source = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1, CHUNK_SIZE)), depth=1
            )
            self.result = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1, CHUNK_SIZE)), depth=1
            )
        else:
            self.source, self.result = shared.fp32_rows[:2]

    @jit
    def run(self, gm_product, gm_lengths, gm_d_lower):
        for chunk in range(get_block_idx(), gm_lengths.shape[0], get_block_num()):
            self.process_chunk(gm_product, gm_d_lower, chunk, gm_lengths[chunk])

    @jit
    def process_chunk(self, gm_product, gm_d_lower, chunk, valid, row_half=None):
        if const_expr(row_half is None):
            row_half = 0
        if const_expr(self.batch_rows):
            half_rows = CHUNK_SIZE // 2
            row_tile = chunk * 2 + row_half
            source = from_tensor(
                self.block_source, layout=make_layout((half_rows, CHUNK_SIZE))
            )
            result = from_tensor(
                self.block_result, layout=make_layout((half_rows, CHUNK_SIZE))
            )
            mem_copy(
                source,
                tile_slice(gm_product, (half_rows, CHUNK_SIZE), (row_tile, 0)),
            )
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                zero = vdups(0.0, dtypes.float32, mask=full)
                for local_row in range(half_rows):
                    token = row_half * half_rows + local_row
                    value = zero
                    row_valid = vlts(
                        vdups(token, dtypes.int32, mask=full), valid, mask=full
                    )
                    row_valid_value = value
                    causal, _ = update_mask(token, elem_bits=32)
                    value = vselect(
                        vneg(vload(source, local_row * CHUNK_SIZE), mask=full),
                        zero,
                        cond_mask=causal,
                    )
                    value = vselect(value, row_valid_value, cond_mask=row_valid)
                    vstore(result, local_row * CHUNK_SIZE, value, full)
            if const_expr(not self.local_result):
                mem_copy(
                    tile_slice(gm_d_lower, (half_rows, CHUNK_SIZE), (row_tile, 0)),
                    from_tensor(
                        self.block_result, layout=make_layout((half_rows, CHUNK_SIZE))
                    ),
                )
        else:
            self.process_rows(gm_product, gm_d_lower, chunk, valid)

    @jit
    def process_rows(self, gm_product, gm_d_lower, chunk, valid):
        for row in range(get_subblock_id(), CHUNK_SIZE, get_subblock_dim()):
            index = chunk * CHUNK_SIZE + row
            mem_copy(
                tile_slice(self.source, (1, CHUNK_SIZE), (0, 0)),
                tile_slice(gm_product, (1, CHUNK_SIZE), (index, 0)),
            )
            self._mask(self.source, self.result, row, valid)
            mem_copy(
                tile_slice(gm_d_lower, (1, CHUNK_SIZE), (index, 0)),
                tile_slice(self.result, (1, CHUNK_SIZE), (0, 0)),
            )

    @jit
    def _mask(self, source, result, row, valid):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            value = zero
            row_valid = vlts(vdups(row, dtypes.int32, mask=full), valid, mask=full)
            row_valid_value = value
            causal, _ = update_mask(row, elem_bits=32)
            value = vselect(vneg(vload(source, 0), mask=full), zero, cond_mask=causal)
            value = vselect(value, row_valid_value, cond_mask=row_valid)
            vstore(result, 0, value, full)


class CausalOperandVector:
    """Build row-scaled BF16 operands for the causal Cube products."""

    def __init__(self, fp32: bool, shared: ChunkWorkspace | None = None):
        input_dtype = dtypes.float32 if fp32 else dtypes.bfloat16
        self.cached_inputs = (
            shared is not None and not fp32 and shared.cache_causal_inputs
        )
        self.resident_inverse = shared is not None and shared.causal_l1 is not None
        self.operand_batch_rows = 32 if self.resident_inverse else CAUSAL_BATCH_ROWS
        self.inverse_mask = shared.batch_fp32[2] if self.resident_inverse else None
        self.causal_l1 = shared.causal_l1 if self.resident_inverse else None

        if self.cached_inputs:
            self.cached_query, self.cached_key = shared.batch_bf16
            self.cached_gamma = shared.wy_diagonal_residual[0]
            self.cached_forward = shared.wy_diagonal_residual[1]
        self.batch_operands = (not fp32) and (shared is not None)
        if self.batch_operands:
            self.batch_float = shared.value_gradient
            self.batch_low = shared.value_output
        # Existing shared beta_tile is no longer modified after this block's
        # operands are published. The AIV refreshes all 64 entries.
        self.beta_cache = (
            Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE,)))
            if shared is None
            else shared.beta_tile
        )
        if shared is None:
            self.query = RingBuffer(
                MemLoc.UB, input_dtype, make_layout((1, SUPPORTED_HEAD_DIM)), depth=1
            )
            self.key = RingBuffer(
                MemLoc.UB, input_dtype, make_layout((1, SUPPORTED_HEAD_DIM)), depth=1
            )
            self.gamma = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM)), depth=1
            )
            self.reference = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM)), depth=1
            )
            self.beta = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE,)), depth=1
            )
            self.d_Aqk = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1, CHUNK_SIZE)), depth=1
            )
            self.d_lower = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1, CHUNK_SIZE)), depth=1
            )
            self.query_exp = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((1, SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.key_exp = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((1, SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.key_inverse_exp = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((1, SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.d_output_matrix = RingBuffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((1, CHUNK_SIZE)), depth=1
            )
            self.d_inverse_matrix = RingBuffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((1, CHUNK_SIZE)), depth=1
            )
            self.d_inverse_unweighted = RingBuffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((1, CHUNK_SIZE)), depth=1
            )
        else:
            if fp32:
                self.query, self.key = shared.fp32_rows[4:6]
            else:
                self.query, self.key = shared.bf16_rows[:2]
            self.gamma, self.reference, self.d_Aqk, self.d_lower = shared.fp32_rows[:4]
            self.beta = shared.beta_values
            (
                self.query_exp,
                self.key_exp,
                self.key_inverse_exp,
                self.d_output_matrix,
                self.d_inverse_matrix,
                self.d_inverse_unweighted,
            ) = shared.bf16_rows[2:8]

    @jit
    def run(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_beta,
        gm_d_Aqk,
        gm_d_lower,
        gm_lengths,
        gm_query_exp,
        gm_key_exp,
        gm_key_inverse_exp,
        gm_d_output_matrix,
        gm_d_inverse_matrix,
        gm_d_inverse_unweighted,
        scale: dtypes.float32,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
    ):
        for chunk in range(get_block_idx(), gm_lengths.shape[0], get_block_num()):
            self.process_chunk(
                gm_query,
                gm_key,
                gm_gamma,
                gm_beta,
                gm_d_Aqk,
                gm_d_lower,
                gm_query_exp,
                gm_key_exp,
                gm_key_inverse_exp,
                gm_d_output_matrix,
                gm_d_inverse_matrix,
                gm_d_inverse_unweighted,
                scale,
                chunk,
                gm_lengths[chunk],
                block_start,
                block_end,
            )

    @jit
    def process_chunk(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_beta,
        gm_d_Aqk,
        gm_d_lower,
        gm_query_exp,
        gm_key_exp,
        gm_key_inverse_exp,
        gm_d_output_matrix,
        gm_d_inverse_matrix,
        gm_d_inverse_unweighted,
        scale: dtypes.float32,
        chunk,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        residual_features: Constexpr[bool] = False,
    ):
        mem_copy(self.beta.next_write(), tile_slice(gm_beta, (CHUNK_SIZE,), (chunk,)))
        beta = self.beta.next_read()
        mem_copy(self.beta_cache, beta)
        mem_copy(
            self.reference,
            tile_slice(
                gm_gamma, (1, SUPPORTED_HEAD_DIM), (chunk * CHUNK_SIZE + block_start, 0)
            ),
        )
        reference = self.reference
        if const_expr(self.batch_operands):
            self._process_chunk_batch(
                gm_query,
                gm_key,
                gm_gamma,
                gm_d_Aqk,
                gm_d_lower,
                gm_query_exp,
                gm_key_exp,
                gm_key_inverse_exp,
                gm_d_output_matrix,
                gm_d_inverse_matrix,
                gm_d_inverse_unweighted,
                beta,
                reference,
                scale,
                chunk,
                valid,
                block_start,
                block_end,
                residual_features,
            )
        else:
            self._process_chunk_rows(
                gm_query,
                gm_key,
                gm_gamma,
                gm_d_Aqk,
                gm_d_lower,
                gm_query_exp,
                gm_key_exp,
                gm_key_inverse_exp,
                gm_d_output_matrix,
                gm_d_inverse_matrix,
                gm_d_inverse_unweighted,
                beta,
                reference,
                scale,
                chunk,
                valid,
                block_start,
                block_end,
                residual_features,
            )

    @jit
    def process_chunk_pair(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_beta,
        gm_d_Aqk,
        gm_d_lower,
        gm_query_exp,
        gm_key_exp,
        gm_key_inverse_exp,
        gm_query_exp_low,
        gm_key_exp_low,
        gm_key_inverse_exp_low,
        gm_d_output_matrix,
        gm_d_inverse_matrix,
        gm_d_inverse_unweighted,
        scale: dtypes.float32,
        chunk,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        midpoint: dtypes.int64 = 0,
        row_half=None,
    ):
        reference_row = block_start
        if midpoint != 0:
            reference_row = block_start + (block_end - block_start) // 2
        if const_expr(self.batch_operands):
            mem_copy(
                self.beta.next_write(), tile_slice(gm_beta, (CHUNK_SIZE,), (chunk,))
            )
            beta = self.beta.next_read()
            mem_copy(self.beta_cache, beta)
            mem_copy(
                self.reference,
                tile_slice(
                    gm_gamma,
                    (1, SUPPORTED_HEAD_DIM),
                    (chunk * CHUNK_SIZE + reference_row, 0),
                ),
            )
            reference = self.reference
            self._process_chunk_batch_pair(
                gm_query,
                gm_key,
                gm_gamma,
                gm_d_Aqk,
                gm_d_lower,
                gm_query_exp,
                gm_key_exp,
                gm_key_inverse_exp,
                gm_query_exp_low,
                gm_key_exp_low,
                gm_key_inverse_exp_low,
                gm_d_output_matrix,
                gm_d_inverse_matrix,
                gm_d_inverse_unweighted,
                beta,
                reference,
                scale,
                chunk,
                valid,
                block_start,
                block_end,
                row_half,
            )
        else:
            self.process_chunk(
                gm_query,
                gm_key,
                gm_gamma,
                gm_beta,
                gm_d_Aqk,
                gm_d_lower,
                gm_query_exp,
                gm_key_exp,
                gm_key_inverse_exp,
                gm_d_output_matrix,
                gm_d_inverse_matrix,
                gm_d_inverse_unweighted,
                scale,
                chunk,
                valid,
                block_start,
                block_end,
            )
            self.process_chunk(
                gm_query,
                gm_key,
                gm_gamma,
                gm_beta,
                gm_d_Aqk,
                gm_d_lower,
                gm_query_exp_low,
                gm_key_exp_low,
                gm_key_inverse_exp_low,
                gm_d_output_matrix,
                gm_d_inverse_matrix,
                gm_d_inverse_unweighted,
                scale,
                chunk,
                valid,
                block_start,
                block_end,
                True,
            )

    @jit
    def _process_chunk_rows(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_d_Aqk,
        gm_d_lower,
        gm_query_exp,
        gm_key_exp,
        gm_key_inverse_exp,
        gm_d_output_matrix,
        gm_d_inverse_matrix,
        gm_d_inverse_unweighted,
        beta,
        reference,
        scale: dtypes.float32,
        chunk,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        residual_features: Constexpr[bool],
    ):
        for token in range(get_subblock_id(), CHUNK_SIZE, get_subblock_dim()):
            row = chunk * CHUNK_SIZE + token
            mem_copy(
                self.query,
                tile_slice(gm_query, (1, SUPPORTED_HEAD_DIM), (row, 0)),
            )
            mem_copy(
                self.key,
                tile_slice(gm_key, (1, SUPPORTED_HEAD_DIM), (row, 0)),
            )
            mem_copy(
                self.gamma,
                tile_slice(gm_gamma, (1, SUPPORTED_HEAD_DIM), (row, 0)),
            )
            self._gate_rows(
                self.query,
                self.key,
                self.gamma,
                reference,
                beta,
                token,
                valid,
                block_start,
                block_end,
                self.query_exp,
                self.key_exp,
                self.key_inverse_exp,
                residual_features,
            )
            mem_copy(
                tile_slice(gm_query_exp, (1, SUPPORTED_HEAD_DIM), (row, 0)),
                self.query_exp,
            )
            mem_copy(
                tile_slice(gm_key_exp, (1, SUPPORTED_HEAD_DIM), (row, 0)),
                self.key_exp,
            )
            mem_copy(
                tile_slice(gm_key_inverse_exp, (1, SUPPORTED_HEAD_DIM), (row, 0)),
                self.key_inverse_exp,
            )
            mem_copy(
                tile_slice(self.d_Aqk, (1, CHUNK_SIZE), (0, 0)),
                tile_slice(gm_d_Aqk, (1, CHUNK_SIZE), (row, 0)),
            )
            mem_copy(
                tile_slice(self.d_lower, (1, CHUNK_SIZE), (0, 0)),
                tile_slice(gm_d_lower, (1, CHUNK_SIZE), (row, 0)),
            )
            self._mask_matrices(
                self.d_Aqk,
                self.d_lower,
                beta,
                token,
                valid,
                block_start,
                block_end,
                self.d_output_matrix,
                self.d_inverse_matrix,
                self.d_inverse_unweighted,
                scale,
            )
            mem_copy(
                tile_slice(gm_d_output_matrix, (1, CHUNK_SIZE), (row, 0)),
                tile_slice(self.d_output_matrix, (1, CHUNK_SIZE), (0, 0)),
            )
            mem_copy(
                tile_slice(gm_d_inverse_unweighted, (1, CHUNK_SIZE), (row, 0)),
                tile_slice(self.d_inverse_unweighted, (1, CHUNK_SIZE), (0, 0)),
            )

    @jit
    def _process_chunk_batch_pair(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_d_Aqk,
        gm_d_lower,
        gm_query_exp,
        gm_key_exp,
        gm_key_inverse_exp,
        gm_query_exp_low,
        gm_key_exp_low,
        gm_key_inverse_exp_low,
        gm_d_output_matrix,
        gm_d_inverse_matrix,
        gm_d_inverse_unweighted,
        beta,
        reference,
        scale: dtypes.float32,
        chunk,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        row_half=None,
    ):
        if const_expr(self.resident_inverse):
            if const_expr(row_half is None):
                row_half = 0
            # Full chunks use cached Q/K/G. Compact 32-row NZ output planes
            # occupy exactly the existing 32 KiB float and low slots.
            token_start = row_half * (CHUNK_SIZE // 2)
            feature_shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
            matrix_shape = (CHUNK_SIZE // 2, CHUNK_SIZE)
            fp_write = self.batch_float.next_write()
            mem_copy(
                from_tensor(fp_write, layout=make_layout(matrix_shape)),
                tile_slice(gm_d_Aqk, matrix_shape, (chunk * 2 + row_half, 0)),
            )
            low_write = self.batch_low.next_write()
            fp_read = self.batch_float.next_read()
            low_read = self.batch_low.next_read()
            d_aqk = from_tensor(fp_read, layout=make_layout(matrix_shape))
            d_lower = from_tensor(self.inverse_mask, layout=make_layout(matrix_shape))
            query_exp = from_tensor(
                low_read, offset=0, data_format="nz", layout=make_layout(feature_shape)
            )
            key_exp = from_tensor(
                low_read,
                offset=8192,
                data_format="nz",
                layout=make_layout(feature_shape),
            )
            key_inverse = from_tensor(
                low_read,
                offset=16384,
                data_format="nz",
                layout=make_layout(feature_shape),
            )
            d_output = from_tensor(
                low_read,
                offset=24576,
                data_format="nz",
                layout=make_layout(matrix_shape),
            )
            d_unweighted = from_tensor(
                low_read,
                offset=28672,
                data_format="nz",
                layout=make_layout(matrix_shape),
            )
            query_low = from_tensor(
                fp_read,
                dtype=dtypes.bfloat16,
                offset=8192,
                data_format="nz",
                layout=make_layout(feature_shape),
            )
            key_low = from_tensor(
                fp_read,
                dtype=dtypes.bfloat16,
                offset=16384,
                data_format="nz",
                layout=make_layout(feature_shape),
            )
            inverse_low = from_tensor(
                fp_read,
                dtype=dtypes.bfloat16,
                offset=24576,
                data_format="nz",
                layout=make_layout(feature_shape),
            )
            self._gate_rows_pair_batch(
                self.cached_query,
                self.cached_key,
                self.cached_gamma,
                reference,
                beta,
                token_start,
                valid,
                block_start,
                block_end,
                query_exp,
                key_exp,
                key_inverse,
                query_low,
                key_low,
                inverse_low,
                1,
            )
            self._mask_matrices_batch(
                d_aqk,
                d_lower,
                beta,
                token_start,
                valid,
                block_start,
                block_end,
                d_output,
                d_unweighted,
                d_unweighted,
                scale,
                1,
            )
            mem_copy(
                tile_slice(self.causal_l1[0], feature_shape, (row_half, 0)),
                query_exp,
            )
            mem_copy(
                tile_slice(self.causal_l1[1], feature_shape, (row_half, 0)),
                key_exp,
            )
            mem_copy(
                tile_slice(self.causal_l1[2], feature_shape, (row_half, 0)),
                key_inverse,
            )
            mem_copy(
                tile_slice(self.causal_l1[3], feature_shape, (row_half, 0)),
                query_low,
            )
            mem_copy(
                tile_slice(self.causal_l1[4], feature_shape, (row_half, 0)),
                key_low,
            )
            mem_copy(
                tile_slice(self.causal_l1[5], feature_shape, (row_half, 0)),
                inverse_low,
            )
            mem_copy(
                tile_slice(self.causal_l1[6], matrix_shape, (row_half, 0)),
                d_output,
            )
            mem_copy(
                tile_slice(self.causal_l1[7], matrix_shape, (row_half, 0)),
                d_unweighted,
            )
        else:
            # The input prefix occupies 8 KiB of the shared 48 KiB FP32 channel.
            # Place three BF16 residual planes in its unused tail; no new UB allocation.
            # Reference, beta and coefficient matrices are shared by both feature planes.
            # At eight rows: gamma[8,128] + dA[8,64] + dL[8,64] = 8 KiB.
            # BF16 Q/K + three feature outputs + three matrix outputs use 13 KiB.
            # All views retain the existing Channel's produce/consume ownership.
            for group in range(CHUNK_SIZE // (2 * self.operand_batch_rows)):
                token_start = group * self.operand_batch_rows
                row_tile = (
                    chunk * (CHUNK_SIZE // self.operand_batch_rows)
                    + token_start // self.operand_batch_rows
                )
                feature_shape = (self.operand_batch_rows, SUPPORTED_HEAD_DIM)
                matrix_shape = (self.operand_batch_rows, CHUNK_SIZE)
                low_write = self.batch_low.next_write()
                if const_expr(not self.cached_inputs):
                    mem_copy(
                        tile_slice(low_write, feature_shape, (0, 0)),
                        tile_slice(gm_query, feature_shape, (row_tile, 0)),
                    )
                if const_expr(not self.cached_inputs):
                    mem_copy(
                        tile_slice(low_write, feature_shape, (1, 0)),
                        tile_slice(gm_key, feature_shape, (row_tile, 0)),
                    )
                fp_write = self.batch_float.next_write()
                if const_expr(not self.cached_inputs):
                    mem_copy(
                        tile_slice(fp_write, feature_shape, (0, 0)),
                        tile_slice(gm_gamma, feature_shape, (row_tile, 0)),
                    )
                mem_copy(
                    from_tensor(
                        fp_write,
                        offset=self.operand_batch_rows
                        * SUPPORTED_HEAD_DIM
                        * FP32_ELEMENT_BYTES,
                        layout=make_layout(matrix_shape),
                    ),
                    tile_slice(gm_d_Aqk, matrix_shape, (row_tile, 0)),
                )
                if const_expr(not self.resident_inverse):
                    mem_copy(
                        from_tensor(
                            fp_write,
                            offset=(
                                self.operand_batch_rows * SUPPORTED_HEAD_DIM
                                + self.operand_batch_rows * CHUNK_SIZE
                            )
                            * FP32_ELEMENT_BYTES,
                            layout=make_layout(matrix_shape),
                        ),
                        tile_slice(gm_d_lower, matrix_shape, (row_tile, 0)),
                    )

                low_read = self.batch_low.next_read()
                fp_read = self.batch_float.next_read()
                if const_expr(self.cached_inputs):
                    query = tile_slice(self.cached_query, feature_shape, (group, 0))
                    key = tile_slice(self.cached_key, feature_shape, (group, 0))
                    gamma = tile_slice(self.cached_gamma, feature_shape, (group, 0))
                else:
                    query = tile_slice(low_read, feature_shape, (0, 0))
                    key = tile_slice(low_read, feature_shape, (1, 0))
                    gamma = tile_slice(fp_read, feature_shape, (0, 0))
                d_aqk = from_tensor(
                    fp_read,
                    offset=self.operand_batch_rows
                    * SUPPORTED_HEAD_DIM
                    * FP32_ELEMENT_BYTES,
                    layout=make_layout(matrix_shape),
                )
                d_lower = from_tensor(
                    fp_read,
                    offset=(
                        self.operand_batch_rows * SUPPORTED_HEAD_DIM
                        + self.operand_batch_rows * CHUNK_SIZE
                    )
                    * FP32_ELEMENT_BYTES,
                    layout=make_layout(matrix_shape),
                )
                if const_expr(self.resident_inverse):
                    d_lower = tile_slice(
                        from_tensor(
                            self.inverse_mask,
                            layout=make_layout((CHUNK_SIZE // 2, CHUNK_SIZE)),
                        ),
                        matrix_shape,
                        (group, 0),
                    )
                query_exp = tile_slice(low_read, feature_shape, (2, 0))
                key_exp = tile_slice(low_read, feature_shape, (3, 0))
                key_inverse = tile_slice(low_read, feature_shape, (4, 0))
                # Matrix outputs are compact batch-by-64 views, not 128-stride slices.
                d_output = from_tensor(
                    low_read,
                    offset=5
                    * self.operand_batch_rows
                    * SUPPORTED_HEAD_DIM
                    * BF16_ELEMENT_BYTES,
                    layout=make_layout(matrix_shape),
                )
                d_inverse = from_tensor(
                    low_read,
                    offset=(
                        5 * self.operand_batch_rows * SUPPORTED_HEAD_DIM
                        + self.operand_batch_rows * CHUNK_SIZE
                    )
                    * BF16_ELEMENT_BYTES,
                    layout=make_layout(matrix_shape),
                )
                d_unweighted = from_tensor(
                    low_read,
                    offset=(
                        5 * self.operand_batch_rows * SUPPORTED_HEAD_DIM
                        + 2 * self.operand_batch_rows * CHUNK_SIZE
                    )
                    * BF16_ELEMENT_BYTES,
                    layout=make_layout(matrix_shape),
                )
                residual = from_tensor(
                    fp_read,
                    dtype=dtypes.bfloat16,
                    offset=(
                        self.operand_batch_rows * SUPPORTED_HEAD_DIM
                        + 2 * self.operand_batch_rows * CHUNK_SIZE
                    )
                    * FP32_ELEMENT_BYTES,
                    layout=make_layout(
                        (3 * self.operand_batch_rows, SUPPORTED_HEAD_DIM)
                    ),
                )
                query_low = tile_slice(residual, feature_shape, (0, 0))
                key_low = tile_slice(residual, feature_shape, (1, 0))
                inverse_low = tile_slice(residual, feature_shape, (2, 0))
                if const_expr(self.resident_inverse):
                    query_exp = from_tensor(
                        query_exp, data_format="nz", layout=make_layout(feature_shape)
                    )
                    key_exp = from_tensor(
                        key_exp, data_format="nz", layout=make_layout(feature_shape)
                    )
                    key_inverse = from_tensor(
                        key_inverse, data_format="nz", layout=make_layout(feature_shape)
                    )
                    query_low = from_tensor(
                        query_low, data_format="nz", layout=make_layout(feature_shape)
                    )
                    key_low = from_tensor(
                        key_low, data_format="nz", layout=make_layout(feature_shape)
                    )
                    inverse_low = from_tensor(
                        inverse_low, data_format="nz", layout=make_layout(feature_shape)
                    )
                    d_output = from_tensor(
                        d_output, data_format="nz", layout=make_layout(matrix_shape)
                    )
                    d_unweighted = from_tensor(
                        d_unweighted, data_format="nz", layout=make_layout(matrix_shape)
                    )
                if (
                    token_start >= block_start
                    and token_start + self.operand_batch_rows <= block_end
                    and token_start + self.operand_batch_rows <= valid
                ):
                    self._gate_rows_pair_batch(
                        query,
                        key,
                        gamma,
                        reference,
                        beta,
                        token_start,
                        valid,
                        block_start,
                        block_end,
                        query_exp,
                        key_exp,
                        key_inverse,
                        query_low,
                        key_low,
                        inverse_low,
                        1,
                    )
                    self._mask_matrices_batch(
                        d_aqk,
                        d_lower,
                        beta,
                        token_start,
                        valid,
                        block_start,
                        block_end,
                        d_output,
                        d_inverse,
                        d_unweighted,
                        scale,
                        1,
                    )
                elif (
                    token_start + self.operand_batch_rows <= block_start
                    and token_start + self.operand_batch_rows <= valid
                ):
                    self._gate_rows_pair_batch(
                        query,
                        key,
                        gamma,
                        reference,
                        beta,
                        token_start,
                        valid,
                        block_start,
                        block_end,
                        query_exp,
                        key_exp,
                        key_inverse,
                        query_low,
                        key_low,
                        inverse_low,
                        2,
                    )
                    self._mask_matrices_batch(
                        d_aqk,
                        d_lower,
                        beta,
                        token_start,
                        valid,
                        block_start,
                        block_end,
                        d_output,
                        d_inverse,
                        d_unweighted,
                        scale,
                        2,
                    )
                elif token_start >= block_end or token_start >= valid:
                    self._gate_rows_pair_batch(
                        query,
                        key,
                        gamma,
                        reference,
                        beta,
                        token_start,
                        valid,
                        block_start,
                        block_end,
                        query_exp,
                        key_exp,
                        key_inverse,
                        query_low,
                        key_low,
                        inverse_low,
                        3,
                    )
                    self._mask_matrices_batch(
                        d_aqk,
                        d_lower,
                        beta,
                        token_start,
                        valid,
                        block_start,
                        block_end,
                        d_output,
                        d_inverse,
                        d_unweighted,
                        scale,
                        3,
                    )
                else:
                    self._gate_rows_pair_batch(
                        query,
                        key,
                        gamma,
                        reference,
                        beta,
                        token_start,
                        valid,
                        block_start,
                        block_end,
                        query_exp,
                        key_exp,
                        key_inverse,
                        query_low,
                        key_low,
                        inverse_low,
                        0,
                    )
                    self._mask_matrices_batch(
                        d_aqk,
                        d_lower,
                        beta,
                        token_start,
                        valid,
                        block_start,
                        block_end,
                        d_output,
                        d_inverse,
                        d_unweighted,
                        scale,
                        0,
                    )
                if const_expr(self.resident_inverse):
                    mem_copy(
                        tile_slice(
                            self.causal_l1[0],
                            feature_shape,
                            (token_start // self.operand_batch_rows, 0),
                        ),
                        query_exp,
                    )
                    mem_copy(
                        tile_slice(
                            self.causal_l1[1],
                            feature_shape,
                            (token_start // self.operand_batch_rows, 0),
                        ),
                        key_exp,
                    )
                    mem_copy(
                        tile_slice(
                            self.causal_l1[2],
                            feature_shape,
                            (token_start // self.operand_batch_rows, 0),
                        ),
                        key_inverse,
                    )
                    mem_copy(
                        tile_slice(
                            self.causal_l1[3],
                            feature_shape,
                            (token_start // self.operand_batch_rows, 0),
                        ),
                        query_low,
                    )
                    mem_copy(
                        tile_slice(
                            self.causal_l1[4],
                            feature_shape,
                            (token_start // self.operand_batch_rows, 0),
                        ),
                        key_low,
                    )
                    mem_copy(
                        tile_slice(
                            self.causal_l1[5],
                            feature_shape,
                            (token_start // self.operand_batch_rows, 0),
                        ),
                        inverse_low,
                    )
                    mem_copy(
                        tile_slice(
                            self.causal_l1[6],
                            matrix_shape,
                            (token_start // self.operand_batch_rows, 0),
                        ),
                        d_output,
                    )
                    mem_copy(
                        tile_slice(
                            self.causal_l1[7],
                            matrix_shape,
                            (token_start // self.operand_batch_rows, 0),
                        ),
                        d_unweighted,
                    )
                else:
                    mem_copy(
                        tile_slice(gm_query_exp, feature_shape, (row_tile, 0)),
                        tile_slice(low_read, feature_shape, (2, 0)),
                    )
                    mem_copy(
                        tile_slice(gm_key_exp, feature_shape, (row_tile, 0)),
                        tile_slice(low_read, feature_shape, (3, 0)),
                    )
                    mem_copy(
                        tile_slice(gm_key_inverse_exp, feature_shape, (row_tile, 0)),
                        tile_slice(low_read, feature_shape, (4, 0)),
                    )
                    mem_copy(
                        tile_slice(gm_query_exp_low, feature_shape, (row_tile, 0)),
                        query_low,
                    )
                    mem_copy(
                        tile_slice(gm_key_exp_low, feature_shape, (row_tile, 0)),
                        key_low,
                    )
                    mem_copy(
                        tile_slice(
                            gm_key_inverse_exp_low, feature_shape, (row_tile, 0)
                        ),
                        inverse_low,
                    )
                    mem_copy(
                        tile_slice(gm_d_output_matrix, matrix_shape, (row_tile, 0)),
                        from_tensor(
                            low_read,
                            offset=5
                            * self.operand_batch_rows
                            * SUPPORTED_HEAD_DIM
                            * BF16_ELEMENT_BYTES,
                            layout=make_layout(matrix_shape),
                        ),
                    )
                    mem_copy(
                        tile_slice(
                            gm_d_inverse_unweighted, matrix_shape, (row_tile, 0)
                        ),
                        from_tensor(
                            low_read,
                            offset=(
                                5 * self.operand_batch_rows * SUPPORTED_HEAD_DIM
                                + 2 * self.operand_batch_rows * CHUNK_SIZE
                            )
                            * BF16_ELEMENT_BYTES,
                            layout=make_layout(matrix_shape),
                        ),
                    )

    @jit
    def _process_chunk_batch(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_d_Aqk,
        gm_d_lower,
        gm_query_exp,
        gm_key_exp,
        gm_key_inverse_exp,
        gm_d_output_matrix,
        gm_d_inverse_matrix,
        gm_d_inverse_unweighted,
        beta,
        reference,
        scale: dtypes.float32,
        chunk,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        residual_features: Constexpr[bool],
    ):
        # Reference and the full beta vector are loaded once by process_chunk.
        # At eight rows: gamma[8,128] + dA[8,64] + dL[8,64] = 8 KiB.
        # BF16 Q/K + three feature outputs + three matrix outputs use 13 KiB.
        # All views retain the existing Channel's produce/consume ownership.
        for group in range(CHUNK_SIZE // (2 * self.operand_batch_rows)):
            token_start = group * self.operand_batch_rows
            row_tile = (
                chunk * (CHUNK_SIZE // self.operand_batch_rows)
                + token_start // self.operand_batch_rows
            )
            feature_shape = (self.operand_batch_rows, SUPPORTED_HEAD_DIM)
            matrix_shape = (self.operand_batch_rows, CHUNK_SIZE)
            low_write = self.batch_low.next_write()
            mem_copy(
                tile_slice(low_write, feature_shape, (0, 0)),
                tile_slice(gm_query, feature_shape, (row_tile, 0)),
            )
            mem_copy(
                tile_slice(low_write, feature_shape, (1, 0)),
                tile_slice(gm_key, feature_shape, (row_tile, 0)),
            )
            fp_write = self.batch_float.next_write()
            mem_copy(
                tile_slice(fp_write, feature_shape, (0, 0)),
                tile_slice(gm_gamma, feature_shape, (row_tile, 0)),
            )
            mem_copy(
                from_tensor(
                    fp_write,
                    offset=self.operand_batch_rows
                    * SUPPORTED_HEAD_DIM
                    * FP32_ELEMENT_BYTES,
                    layout=make_layout(matrix_shape),
                ),
                tile_slice(gm_d_Aqk, matrix_shape, (row_tile, 0)),
            )
            mem_copy(
                from_tensor(
                    fp_write,
                    offset=(
                        self.operand_batch_rows * SUPPORTED_HEAD_DIM
                        + self.operand_batch_rows * CHUNK_SIZE
                    )
                    * FP32_ELEMENT_BYTES,
                    layout=make_layout(matrix_shape),
                ),
                tile_slice(gm_d_lower, matrix_shape, (row_tile, 0)),
            )

            low_read = self.batch_low.next_read()
            fp_read = self.batch_float.next_read()
            query = tile_slice(low_read, feature_shape, (0, 0))
            key = tile_slice(low_read, feature_shape, (1, 0))
            gamma = tile_slice(fp_read, feature_shape, (0, 0))
            d_aqk = from_tensor(
                fp_read,
                offset=self.operand_batch_rows
                * SUPPORTED_HEAD_DIM
                * FP32_ELEMENT_BYTES,
                layout=make_layout(matrix_shape),
            )
            d_lower = from_tensor(
                fp_read,
                offset=(
                    self.operand_batch_rows * SUPPORTED_HEAD_DIM
                    + self.operand_batch_rows * CHUNK_SIZE
                )
                * FP32_ELEMENT_BYTES,
                layout=make_layout(matrix_shape),
            )
            query_exp = tile_slice(low_read, feature_shape, (2, 0))
            key_exp = tile_slice(low_read, feature_shape, (3, 0))
            key_inverse = tile_slice(low_read, feature_shape, (4, 0))
            # Matrix outputs are compact batch-by-64 views, not 128-stride slices.
            d_output = from_tensor(
                low_read,
                offset=5
                * self.operand_batch_rows
                * SUPPORTED_HEAD_DIM
                * BF16_ELEMENT_BYTES,
                layout=make_layout(matrix_shape),
            )
            d_inverse = from_tensor(
                low_read,
                offset=(
                    5 * self.operand_batch_rows * SUPPORTED_HEAD_DIM
                    + self.operand_batch_rows * CHUNK_SIZE
                )
                * BF16_ELEMENT_BYTES,
                layout=make_layout(matrix_shape),
            )
            d_unweighted = from_tensor(
                low_read,
                offset=(
                    5 * self.operand_batch_rows * SUPPORTED_HEAD_DIM
                    + 2 * self.operand_batch_rows * CHUNK_SIZE
                )
                * BF16_ELEMENT_BYTES,
                layout=make_layout(matrix_shape),
            )
            for row in range(self.operand_batch_rows):
                token = token_start + row
                self._gate_rows(
                    tile_slice(query, (1, SUPPORTED_HEAD_DIM), (row, 0)),
                    tile_slice(key, (1, SUPPORTED_HEAD_DIM), (row, 0)),
                    tile_slice(gamma, (1, SUPPORTED_HEAD_DIM), (row, 0)),
                    reference,
                    beta,
                    token,
                    valid,
                    block_start,
                    block_end,
                    tile_slice(query_exp, (1, SUPPORTED_HEAD_DIM), (row, 0)),
                    tile_slice(key_exp, (1, SUPPORTED_HEAD_DIM), (row, 0)),
                    tile_slice(key_inverse, (1, SUPPORTED_HEAD_DIM), (row, 0)),
                    residual_features,
                )
                self._mask_matrices(
                    tile_slice(d_aqk, (1, CHUNK_SIZE), (row, 0)),
                    tile_slice(d_lower, (1, CHUNK_SIZE), (row, 0)),
                    beta,
                    token,
                    valid,
                    block_start,
                    block_end,
                    tile_slice(d_output, (1, CHUNK_SIZE), (row, 0)),
                    tile_slice(d_inverse, (1, CHUNK_SIZE), (row, 0)),
                    tile_slice(d_unweighted, (1, CHUNK_SIZE), (row, 0)),
                    scale,
                )
            mem_copy(
                tile_slice(gm_query_exp, feature_shape, (row_tile, 0)),
                tile_slice(low_read, feature_shape, (2, 0)),
            )
            mem_copy(
                tile_slice(gm_key_exp, feature_shape, (row_tile, 0)),
                tile_slice(low_read, feature_shape, (3, 0)),
            )
            mem_copy(
                tile_slice(gm_key_inverse_exp, feature_shape, (row_tile, 0)),
                tile_slice(low_read, feature_shape, (4, 0)),
            )
            mem_copy(
                tile_slice(gm_d_output_matrix, matrix_shape, (row_tile, 0)),
                from_tensor(
                    low_read,
                    offset=5
                    * self.operand_batch_rows
                    * SUPPORTED_HEAD_DIM
                    * BF16_ELEMENT_BYTES,
                    layout=make_layout(matrix_shape),
                ),
            )
            mem_copy(
                tile_slice(gm_d_inverse_unweighted, matrix_shape, (row_tile, 0)),
                from_tensor(
                    low_read,
                    offset=(
                        5 * self.operand_batch_rows * SUPPORTED_HEAD_DIM
                        + 2 * self.operand_batch_rows * CHUNK_SIZE
                    )
                    * BF16_ELEMENT_BYTES,
                    layout=make_layout(matrix_shape),
                ),
            )

    @jit
    def _gate_rows_pair_batch(
        self,
        query,
        key,
        gamma,
        reference,
        beta,
        token_start,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        query_exp,
        key_exp,
        key_inverse_exp,
        query_exp_low,
        key_exp_low,
        key_inverse_exp_low,
        row_kind: Constexpr[int] = 0,
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for row in range(self.operand_batch_rows):
                token = token_start + row
                for half in range(2):
                    offset = row * SUPPORTED_HEAD_DIM + half * D_HALF
                    q_out = zero
                    k_out = zero
                    ki_out = zero
                    if const_expr(row_kind == 1 or row_kind == 2):
                        if const_expr(query.dtype == dtypes.float32):
                            q = vload(query, offset)
                            k = vload(key, offset)
                        else:
                            q = vcast(
                                vload_unpack(
                                    query, offset, unpack_mode=UnpackMode.B16_TO_B32
                                ),
                                dtypes.float32,
                                mask=full,
                            )
                            k = vcast(
                                vload_unpack(
                                    key, offset, unpack_mode=UnpackMode.B16_TO_B32
                                ),
                                dtypes.float32,
                                mask=full,
                            )
                        g = vload(gamma, offset)
                        reference_g = vload(reference, half * D_HALF)
                        inverse = vexp(vsub(reference_g, g, mask=full), mask=full)
                        if const_expr(self.cached_inputs):
                            vstore(
                                self.cached_gamma,
                                (token % (CHUNK_SIZE // 2)) * SUPPORTED_HEAD_DIM
                                + half * D_HALF,
                                inverse,
                                full,
                            )
                        ki_out = vmul(k, inverse, mask=full)
                        if const_expr(row_kind == 1):
                            forward = vexp(vsub(g, reference_g, mask=full), mask=full)
                            if const_expr(self.cached_inputs):
                                vstore(
                                    self.cached_forward,
                                    (token % (CHUNK_SIZE // 2)) * SUPPORTED_HEAD_DIM
                                    + half * D_HALF,
                                    forward,
                                    full,
                                )
                            q_out = vmul(q, forward, mask=full)
                            k_out = vmul(k, forward, mask=full)
                            k_out = vmul(k_out, vload_broadcast(beta, token), mask=full)
                    elif const_expr(row_kind == 0):
                        column_valid = vlts(
                            vdups(block_start, dtypes.int32, mask=full),
                            valid,
                            mask=full,
                        )
                        column_valid = vlts(
                            vdups(token, dtypes.int32, mask=full),
                            valid,
                            mask=column_valid,
                        )
                        column_valid = vlts(
                            vdups(token, dtypes.int32, mask=full),
                            block_end,
                            mask=column_valid,
                        )
                        column_valid_q_out = q_out
                        column_valid_k_out = k_out
                        column_valid_ki_out = ki_out
                        if const_expr(query.dtype == dtypes.float32):
                            q = vload(query, offset)
                            k = vload(key, offset)
                        else:
                            q = vcast(
                                vload_unpack(
                                    query, offset, unpack_mode=UnpackMode.B16_TO_B32
                                ),
                                dtypes.float32,
                                mask=full,
                            )
                            k = vcast(
                                vload_unpack(
                                    key, offset, unpack_mode=UnpackMode.B16_TO_B32
                                ),
                                dtypes.float32,
                                mask=full,
                            )
                        g = vload(gamma, offset)
                        reference_g = vload(reference, half * D_HALF)
                        inverse = vexp(vsub(reference_g, g, mask=full), mask=full)
                        if const_expr(self.cached_inputs):
                            vstore(
                                self.cached_gamma,
                                (token % (CHUNK_SIZE // 2)) * SUPPORTED_HEAD_DIM
                                + half * D_HALF,
                                inverse,
                                column_valid,
                            )
                        ki_out = vmul(k, inverse, mask=full)
                        row_valid = vges(
                            vdups(token, dtypes.int32, mask=full),
                            block_start,
                            mask=column_valid,
                        )
                        row_valid_q_out = q_out
                        row_valid_k_out = k_out
                        forward = vexp(vsub(g, reference_g, mask=full), mask=full)
                        if const_expr(self.cached_inputs):
                            vstore(
                                self.cached_forward,
                                (token % (CHUNK_SIZE // 2)) * SUPPORTED_HEAD_DIM
                                + half * D_HALF,
                                forward,
                                row_valid,
                            )
                        q_out = vmul(q, forward, mask=full)
                        k_out = vmul(k, forward, mask=full)
                        k_out = vmul(k_out, vload_broadcast(beta, token), mask=full)
                        q_out = vselect(q_out, row_valid_q_out, cond_mask=row_valid)
                        k_out = vselect(k_out, row_valid_k_out, cond_mask=row_valid)
                        q_out = vselect(
                            q_out, column_valid_q_out, cond_mask=column_valid
                        )
                        k_out = vselect(
                            k_out, column_valid_k_out, cond_mask=column_valid
                        )
                        ki_out = vselect(
                            ki_out, column_valid_ki_out, cond_mask=column_valid
                        )
                    q_high = vcast(
                        q_out, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                    )
                    q_low = vcast(
                        vsub(
                            q_out, vcast(q_high, dtypes.float32, mask=full), mask=full
                        ),
                        dtypes.bfloat16,
                        mask=full,
                        rounding=RoundingMode.RN,
                    )
                    if const_expr(self.resident_inverse):
                        packed_mask, _ = update_mask(D_HALF, elem_bits=16)
                        packed_value = vreinterpret(
                            vpack(
                                vreinterpret_lanes(q_high, dtypes.uint32), dtypes.uint16
                            ),
                            dtypes.bfloat16,
                        )
                        vstore_strided(
                            query_exp,
                            row * 16 + half * 4 * query_exp.physical_layout.stride[0],
                            packed_value,
                            packed_mask,
                            block_stride=query_exp.physical_layout.stride[0] // 16,
                            repeat_stride=0,
                        )
                    else:
                        vstore_pack(
                            query_exp,
                            offset,
                            q_high,
                            full,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                    if const_expr(self.resident_inverse):
                        packed_mask, _ = update_mask(D_HALF, elem_bits=16)
                        packed_value = vreinterpret(
                            vpack(
                                vreinterpret_lanes(q_low, dtypes.uint32), dtypes.uint16
                            ),
                            dtypes.bfloat16,
                        )
                        vstore_strided(
                            query_exp_low,
                            row * 16
                            + half * 4 * query_exp_low.physical_layout.stride[0],
                            packed_value,
                            packed_mask,
                            block_stride=query_exp_low.physical_layout.stride[0] // 16,
                            repeat_stride=0,
                        )
                    else:
                        vstore_pack(
                            query_exp_low,
                            offset,
                            q_low,
                            full,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                    k_high = vcast(
                        k_out, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                    )
                    k_low = vcast(
                        vsub(
                            k_out, vcast(k_high, dtypes.float32, mask=full), mask=full
                        ),
                        dtypes.bfloat16,
                        mask=full,
                        rounding=RoundingMode.RN,
                    )
                    if const_expr(self.resident_inverse):
                        packed_mask, _ = update_mask(D_HALF, elem_bits=16)
                        packed_value = vreinterpret(
                            vpack(
                                vreinterpret_lanes(k_high, dtypes.uint32), dtypes.uint16
                            ),
                            dtypes.bfloat16,
                        )
                        vstore_strided(
                            key_exp,
                            row * 16 + half * 4 * key_exp.physical_layout.stride[0],
                            packed_value,
                            packed_mask,
                            block_stride=key_exp.physical_layout.stride[0] // 16,
                            repeat_stride=0,
                        )
                    else:
                        vstore_pack(
                            key_exp, offset, k_high, full, pack_mode=PackMode.B32_TO_B16
                        )
                    if const_expr(self.resident_inverse):
                        packed_mask, _ = update_mask(D_HALF, elem_bits=16)
                        packed_value = vreinterpret(
                            vpack(
                                vreinterpret_lanes(k_low, dtypes.uint32), dtypes.uint16
                            ),
                            dtypes.bfloat16,
                        )
                        vstore_strided(
                            key_exp_low,
                            row * 16 + half * 4 * key_exp_low.physical_layout.stride[0],
                            packed_value,
                            packed_mask,
                            block_stride=key_exp_low.physical_layout.stride[0] // 16,
                            repeat_stride=0,
                        )
                    else:
                        vstore_pack(
                            key_exp_low,
                            offset,
                            k_low,
                            full,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                    ki_high = vcast(
                        ki_out, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                    )
                    ki_low = vcast(
                        vsub(
                            ki_out, vcast(ki_high, dtypes.float32, mask=full), mask=full
                        ),
                        dtypes.bfloat16,
                        mask=full,
                        rounding=RoundingMode.RN,
                    )
                    if const_expr(self.resident_inverse):
                        packed_mask, _ = update_mask(D_HALF, elem_bits=16)
                        packed_value = vreinterpret(
                            vpack(
                                vreinterpret_lanes(ki_high, dtypes.uint32),
                                dtypes.uint16,
                            ),
                            dtypes.bfloat16,
                        )
                        vstore_strided(
                            key_inverse_exp,
                            row * 16
                            + half * 4 * key_inverse_exp.physical_layout.stride[0],
                            packed_value,
                            packed_mask,
                            block_stride=key_inverse_exp.physical_layout.stride[0]
                            // 16,
                            repeat_stride=0,
                        )
                    else:
                        vstore_pack(
                            key_inverse_exp,
                            offset,
                            ki_high,
                            full,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                    if const_expr(self.resident_inverse):
                        packed_mask, _ = update_mask(D_HALF, elem_bits=16)
                        packed_value = vreinterpret(
                            vpack(
                                vreinterpret_lanes(ki_low, dtypes.uint32), dtypes.uint16
                            ),
                            dtypes.bfloat16,
                        )
                        vstore_strided(
                            key_inverse_exp_low,
                            row * 16
                            + half * 4 * key_inverse_exp_low.physical_layout.stride[0],
                            packed_value,
                            packed_mask,
                            block_stride=key_inverse_exp_low.physical_layout.stride[0]
                            // 16,
                            repeat_stride=0,
                        )
                    else:
                        vstore_pack(
                            key_inverse_exp_low,
                            offset,
                            ki_low,
                            full,
                            pack_mode=PackMode.B32_TO_B16,
                        )

            if const_expr(self.cached_inputs):
                vmem_bar("vst_vld")

    @jit
    def _gate_rows(
        self,
        query,
        key,
        gamma,
        reference,
        beta,
        token,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        query_exp,
        key_exp,
        key_inverse_exp,
        residual_features: Constexpr[bool],
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for half in range(2):
                offset = half * D_HALF
                q_out = zero
                k_out = zero
                ki_out = zero
                column_valid = vlts(
                    vdups(block_start, dtypes.int32, mask=full), valid, mask=full
                )
                column_valid = vlts(
                    vdups(token, dtypes.int32, mask=full), valid, mask=column_valid
                )
                column_valid = vlts(
                    vdups(token, dtypes.int32, mask=full), block_end, mask=column_valid
                )
                column_valid_q_out = q_out
                column_valid_k_out = k_out
                column_valid_ki_out = ki_out
                if const_expr(query.dtype == dtypes.float32):
                    q = vload(query, offset)
                    k = vload(key, offset)
                else:
                    q = vcast(
                        vload_unpack(query, offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                    k = vcast(
                        vload_unpack(key, offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                g = vload(gamma, offset)
                reference_g = vload(reference, offset)
                inverse = vexp(vsub(reference_g, g, mask=full), mask=full)
                ki_out = vmul(k, inverse, mask=full)
                row_valid = vges(
                    vdups(token, dtypes.int32, mask=full),
                    block_start,
                    mask=column_valid,
                )
                row_valid_q_out = q_out
                row_valid_k_out = k_out
                forward = vexp(vsub(g, reference_g, mask=full), mask=full)
                q_out = vmul(q, forward, mask=full)
                k_out = vmul(k, forward, mask=full)
                k_out = vmul(k_out, vload_broadcast(beta, token), mask=full)
                q_out = vselect(q_out, row_valid_q_out, cond_mask=row_valid)
                k_out = vselect(k_out, row_valid_k_out, cond_mask=row_valid)
                q_out = vselect(q_out, column_valid_q_out, cond_mask=column_valid)
                k_out = vselect(k_out, column_valid_k_out, cond_mask=column_valid)
                ki_out = vselect(ki_out, column_valid_ki_out, cond_mask=column_valid)
                if const_expr(residual_features):
                    # The high pass uses the same RN casts. The second pass
                    # keeps the discarded exp-scaled feature bits; all three
                    # BF16 row Channels are reused after their first DMA.
                    q_high = vcast(
                        q_out, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                    )
                    k_high = vcast(
                        k_out, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                    )
                    ki_high = vcast(
                        ki_out, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                    )
                    q_out = vsub(
                        q_out, vcast(q_high, dtypes.float32, mask=full), mask=full
                    )
                    k_out = vsub(
                        k_out, vcast(k_high, dtypes.float32, mask=full), mask=full
                    )
                    ki_out = vsub(
                        ki_out, vcast(ki_high, dtypes.float32, mask=full), mask=full
                    )
                vstore_pack(
                    query_exp,
                    offset,
                    vcast(q_out, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN),
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )
                vstore_pack(
                    key_exp,
                    offset,
                    vcast(k_out, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN),
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )
                vstore_pack(
                    key_inverse_exp,
                    offset,
                    vcast(ki_out, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN),
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )

    @jit
    def _mask_matrices_batch(
        self,
        d_Aqk,
        d_lower,
        beta,
        token_start,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        d_output_matrix,
        d_inverse_matrix,
        d_inverse_unweighted,
        scale: dtypes.float32,
        row_kind: Constexpr[int] = 0,
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for row in range(self.operand_batch_rows):
                token = token_start + row
                output = zero
                inverse = zero
                if const_expr(row_kind == 1):
                    output_mask, _ = update_mask(token + 1, elem_bits=32)
                    inverse_mask, _ = update_mask(token, elem_bits=32)
                    output = vselect(
                        vmuls(vload(d_Aqk, row * CHUNK_SIZE), scale, mask=full),
                        zero,
                        cond_mask=output_mask,
                    )
                    inverse = vselect(
                        vload(d_lower, row * CHUNK_SIZE), zero, cond_mask=inverse_mask
                    )
                elif const_expr(row_kind == 0):
                    row_valid = vlts(
                        vdups(token, dtypes.int32, mask=full), valid, mask=full
                    )
                    row_valid = vges(
                        vdups(token, dtypes.int32, mask=full),
                        block_start,
                        mask=row_valid,
                    )
                    row_valid = vlts(
                        vdups(token, dtypes.int32, mask=full), block_end, mask=row_valid
                    )
                    row_valid_output = output
                    row_valid_inverse = inverse
                    output_mask, _ = update_mask(token + 1, elem_bits=32)
                    inverse_mask, _ = update_mask(token, elem_bits=32)
                    output = vselect(
                        vmuls(vload(d_Aqk, row * CHUNK_SIZE), scale, mask=full),
                        zero,
                        cond_mask=output_mask,
                    )
                    inverse = vselect(
                        vload(d_lower, row * CHUNK_SIZE), zero, cond_mask=inverse_mask
                    )
                    output = vselect(output, row_valid_output, cond_mask=row_valid)
                    inverse = vselect(inverse, row_valid_inverse, cond_mask=row_valid)
                if const_expr(self.resident_inverse):
                    packed_mask, _ = update_mask(D_HALF, elem_bits=16)
                    packed_value = vreinterpret(
                        vpack(
                            vreinterpret_lanes(
                                vcast(output, dtypes.bfloat16, mask=full), dtypes.uint32
                            ),
                            dtypes.uint16,
                        ),
                        dtypes.bfloat16,
                    )
                    vstore_strided(
                        d_output_matrix,
                        row * 16,
                        packed_value,
                        packed_mask,
                        block_stride=d_output_matrix.physical_layout.stride[0] // 16,
                        repeat_stride=0,
                    )
                else:
                    vstore_pack(
                        d_output_matrix,
                        row * CHUNK_SIZE,
                        vcast(output, dtypes.bfloat16, mask=full),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                if const_expr(self.resident_inverse):
                    packed_mask, _ = update_mask(D_HALF, elem_bits=16)
                    packed_value = vreinterpret(
                        vpack(
                            vreinterpret_lanes(
                                vcast(inverse, dtypes.bfloat16, mask=full),
                                dtypes.uint32,
                            ),
                            dtypes.uint16,
                        ),
                        dtypes.bfloat16,
                    )
                    vstore_strided(
                        d_inverse_unweighted,
                        row * 16,
                        packed_value,
                        packed_mask,
                        block_stride=d_inverse_unweighted.physical_layout.stride[0]
                        // 16,
                        repeat_stride=0,
                    )
                else:
                    vstore_pack(
                        d_inverse_unweighted,
                        row * CHUNK_SIZE,
                        vcast(inverse, dtypes.bfloat16, mask=full),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )

    @jit
    def _mask_matrices(
        self,
        d_Aqk,
        d_lower,
        beta,
        token,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        d_output_matrix,
        d_inverse_matrix,
        d_inverse_unweighted,
        scale: dtypes.float32,
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            output = zero
            inverse = zero
            row_valid = vlts(vdups(token, dtypes.int32, mask=full), valid, mask=full)
            row_valid = vges(
                vdups(token, dtypes.int32, mask=full), block_start, mask=row_valid
            )
            row_valid = vlts(
                vdups(token, dtypes.int32, mask=full), block_end, mask=row_valid
            )
            row_valid_output = output
            row_valid_inverse = inverse
            output_mask, _ = update_mask(token + 1, elem_bits=32)
            inverse_mask, _ = update_mask(token, elem_bits=32)
            output = vselect(
                vmuls(vload(d_Aqk, 0), scale, mask=full),
                zero,
                cond_mask=output_mask,
            )
            inverse = vselect(vload(d_lower, 0), zero, cond_mask=inverse_mask)
            output = vselect(output, row_valid_output, cond_mask=row_valid)
            inverse = vselect(inverse, row_valid_inverse, cond_mask=row_valid)
            vstore_pack(
                d_output_matrix,
                0,
                vcast(output, dtypes.bfloat16, mask=full),
                full,
                pack_mode=PackMode.B32_TO_B16,
            )
            vstore_pack(
                d_inverse_unweighted,
                0,
                vcast(inverse, dtypes.bfloat16, mask=full),
                full,
                pack_mode=PackMode.B32_TO_B16,
            )


class CausalResultVector:
    """Accumulate stable block Q/K/G/beta derivatives from Cube products."""

    def __init__(self, fp32: bool, shared: ChunkWorkspace | None = None):
        self.fuse_base = shared is not None and shared.fuse_base
        input_dtype = dtypes.float32 if fp32 else dtypes.bfloat16
        self.cached_inputs = (
            shared is not None and not fp32 and shared.cache_causal_inputs
        )
        self.result_batch_rows = (
            CHUNK_SIZE // 2
            if shared is not None and shared.causal_l1 is not None
            else CAUSAL_BATCH_ROWS
        )
        if self.cached_inputs:
            self.cached_query, self.cached_key = shared.batch_bf16
            self.cached_gamma = shared.wy_diagonal_residual[0]
            self.cached_forward = shared.wy_diagonal_residual[1]
        self.batch_result = (not fp32) and (shared is not None)
        if self.batch_result:
            # The existing value-epilogue Channels are idle until this phase
            # finishes. At eight rows, 11 FP32 [8,128] planes reserve 44 KiB;
            # the shared pool is 48 KiB. BF16 Q/K use 4 KiB of 16 KiB.
            self.batch_float = shared.value_gradient
            self.batch_low = shared.value_output
        self.resident_gradients = self.batch_result and shared.batch_rows
        if self.resident_gradients:
            # WY reduction has finished before the causal rounds. Retain its
            # three private 32-row tiles until the last causal round publishes.
            self.resident_q, self.resident_k, self.resident_g = shared.batch_fp32
            self.resident_beta = shared.batch_scalar
        if shared is not None and shared.causal_l1 is not None:
            self.cube_gamma = shared.wy_diagonal_residual[0]
            self.cube_reference = shared.fp32_rows[0]
        self.beta_cache = (
            Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE,)))
            if shared is None
            else shared.beta_tile
        )
        if shared is None:
            self.query = RingBuffer(
                MemLoc.UB, input_dtype, make_layout((1, SUPPORTED_HEAD_DIM)), depth=1
            )
            self.key = RingBuffer(
                MemLoc.UB, input_dtype, make_layout((1, SUPPORTED_HEAD_DIM)), depth=1
            )
            self.gamma = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM)), depth=1
            )
            self.reference = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM)), depth=1
            )
            self.d_query_exp = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM)), depth=1
            )
            self.d_key_row_exp = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM)), depth=1
            )
            self.d_key_col_output = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM)), depth=1
            )
            self.d_key_col_inverse = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM)), depth=1
            )
            self.d_beta_matrix = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM)), depth=1
            )
            self.d_query = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM)), depth=1
            )
            self.d_key = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM)), depth=1
            )
            self.d_gate = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM)), depth=1
            )
            self.d_beta = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1,)), depth=1
            )
            self.prior_d_query = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM)), depth=1
            )
            self.prior_d_key = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM)), depth=1
            )
            self.prior_d_gate = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM)), depth=1
            )
            self.prior_d_beta = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1,)), depth=1
            )
        else:
            if fp32:
                self.query, self.key = shared.fp32_rows[13:15]
            else:
                self.query, self.key = shared.bf16_rows[:2]
            (
                self.gamma,
                self.reference,
                self.d_query_exp,
                self.d_key_row_exp,
                self.d_key_col_output,
                self.d_key_col_inverse,
                self.d_beta_matrix,
                self.prior_d_query,
                self.prior_d_key,
                self.prior_d_gate,
                self.d_query,
                self.d_key,
                self.d_gate,
            ) = shared.fp32_rows[:13]
            self.prior_d_beta, self.d_beta = shared.fp32_scalars

    @jit
    def run(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_beta,
        gm_d_query_exp,
        gm_d_key_row_exp,
        gm_d_key_col_output,
        gm_d_key_col_inverse,
        gm_d_beta_matrix,
        gm_lengths,
        gm_d_query,
        gm_d_key,
        gm_d_gate,
        gm_d_beta,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
    ):
        for row in range(get_block_idx(), gm_query.shape[0], get_block_num()):
            mem_copy(
                self.beta_cache,
                tile_slice(gm_beta, (CHUNK_SIZE,), (row // CHUNK_SIZE,)),
            )
            self.process_row(
                gm_query,
                gm_key,
                gm_gamma,
                gm_d_query_exp,
                gm_d_key_row_exp,
                gm_d_key_col_output,
                gm_d_key_col_inverse,
                gm_d_beta_matrix,
                gm_d_query,
                gm_d_key,
                gm_d_gate,
                gm_d_beta,
                row,
                gm_lengths[row // CHUNK_SIZE],
                block_start,
                block_end,
            )

    @jit
    def _batch_plane(self, slot, plane: Constexpr[int]):
        return tile_slice(
            slot, (self.result_batch_rows, SUPPORTED_HEAD_DIM), (plane, 0)
        )

    @jit
    def publish_cube_half(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_beta,
        gm_d_query_exp,
        gm_d_key_col,
        gm_d_beta_matrix,
        gm_d_query,
        gm_d_key,
        gm_d_gate,
        gm_d_beta,
        chunk,
        valid,
        row_half,
    ):
        """Convert one half of the Cube results to causal gradients in GM."""
        rows = CHUNK_SIZE // 2
        shape = (rows, SUPPORTED_HEAD_DIM)
        half_tile = chunk * 2 + row_half
        fp32 = self.batch_float.next_write()
        for plane, source in enumerate(
            (gm_d_query_exp, gm_d_key_col, gm_d_beta_matrix)
        ):
            mem_copy(
                self._batch_plane(fp32, plane),
                tile_slice(source, shape, (half_tile, 0)),
            )
        bf16 = self.batch_low.next_write()
        mem_copy(
            self._batch_plane(bf16, 0), tile_slice(gm_query, shape, (half_tile, 0))
        )
        mem_copy(self._batch_plane(bf16, 1), tile_slice(gm_key, shape, (half_tile, 0)))
        # Recompute the reference-dependent gate factors for this half.
        gamma = self.cube_gamma
        reference = self.cube_reference
        mem_copy(gamma, tile_slice(gm_gamma, shape, (half_tile, 0)))
        mem_copy(
            reference,
            tile_slice(gm_gamma, (1, SUPPORTED_HEAD_DIM), (chunk * CHUNK_SIZE, 0)),
        )
        mem_copy(self.beta_cache, tile_slice(gm_beta, (CHUNK_SIZE,), (chunk,)))
        self._zero_resident()
        fp32 = self.batch_float.next_read()
        bf16 = self.batch_low.next_read()
        dq_exp = self._batch_plane(fp32, 0)
        dk_col = self._batch_plane(fp32, 1)
        db = self._batch_plane(fp32, 2)
        self._combine_batch(
            self._batch_plane(bf16, 0),
            self._batch_plane(bf16, 1),
            gamma,
            reference,
            dq_exp,
            db,
            dk_col,
            dk_col,
            db,
            self.resident_q,
            self.resident_k,
            self.resident_g,
            self.resident_beta,
            self.resident_q,
            self.resident_k,
            self.resident_g,
            self.resident_beta,
            row_half * rows,
            valid,
            0,
            CHUNK_SIZE,
            1,
        )
        mem_copy(tile_slice(gm_d_query, shape, (half_tile, 0)), self.resident_q)
        mem_copy(tile_slice(gm_d_key, shape, (half_tile, 0)), self.resident_k)
        mem_copy(tile_slice(gm_d_gate, shape, (half_tile, 0)), self.resident_g)
        mem_copy(tile_slice(gm_d_beta, (rows,), (half_tile,)), self.resident_beta)

    @jit
    def _process_chunk_resident(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_d_query_exp,
        gm_d_key_row_exp,
        gm_d_key_col_output,
        gm_d_key_col_inverse,
        gm_d_beta_matrix,
        gm_d_query,
        gm_d_key,
        gm_d_gate,
        gm_d_beta,
        chunk,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        midpoint: dtypes.int64 = 0,
        retain_head: Constexpr[bool] = False,
    ):
        reference_row = block_start
        if midpoint != 0:
            reference_row = block_start + (block_end - block_start) // 2
        if block_start == 0:
            self._zero_resident()
        # Process one contiguous 32-row interval. Eight FP32 beta
        # stores form one aligned 32-B block with exactly one owner.
        for group in range(CHUNK_SIZE // (2 * self.result_batch_rows)):
            token_start = group * self.result_batch_rows
            row_tile = (
                chunk * (CHUNK_SIZE // self.result_batch_rows)
                + token_start // self.result_batch_rows
            )
            shape = (self.result_batch_rows, SUPPORTED_HEAD_DIM)
            if token_start < block_end:
                low_write = self.batch_low.next_write()
                if const_expr(not self.cached_inputs):
                    mem_copy(
                        self._batch_plane(low_write, 0),
                        tile_slice(gm_query, shape, (row_tile, 0)),
                    )
                if const_expr(not self.cached_inputs):
                    mem_copy(
                        self._batch_plane(low_write, 1),
                        tile_slice(gm_key, shape, (row_tile, 0)),
                    )
                fp_write = self.batch_float.next_write()
                if const_expr(not self.cached_inputs):
                    mem_copy(
                        self._batch_plane(fp_write, 0),
                        tile_slice(gm_gamma, shape, (row_tile, 0)),
                    )
                mem_copy(
                    tile_slice(
                        self._batch_plane(fp_write, 1),
                        (1, SUPPORTED_HEAD_DIM),
                        (0, 0),
                    ),
                    tile_slice(
                        gm_gamma,
                        (1, SUPPORTED_HEAD_DIM),
                        (chunk * CHUNK_SIZE + reference_row, 0),
                    ),
                )
                mem_copy(
                    self._batch_plane(fp_write, 2),
                    tile_slice(gm_d_query_exp, shape, (row_tile, 0)),
                )
                mem_copy(
                    self._batch_plane(fp_write, 4),
                    tile_slice(gm_d_key_col_output, shape, (row_tile, 0)),
                )
                mem_copy(
                    self._batch_plane(fp_write, 6),
                    tile_slice(gm_d_beta_matrix, shape, (row_tile, 0)),
                )

                low_read = self.batch_low.next_read()
                fp_read = self.batch_float.next_read()
                if const_expr(self.cached_inputs):
                    q = tile_slice(self.cached_query, shape, (group, 0))
                    k = tile_slice(self.cached_key, shape, (group, 0))
                    gamma = tile_slice(self.cached_gamma, shape, (group, 0))
                else:
                    q = self._batch_plane(low_read, 0)
                    k = self._batch_plane(low_read, 1)
                    gamma = self._batch_plane(fp_read, 0)
                reference = tile_slice(
                    self._batch_plane(fp_read, 1), (1, SUPPORTED_HEAD_DIM), (0, 0)
                )
                dq_exp = self._batch_plane(fp_read, 2)
                dk_row = self._batch_plane(fp_read, 6)
                dk_col = self._batch_plane(fp_read, 4)
                dk_inverse = dk_col  # unused by the compiled combine branch
                db_matrix = self._batch_plane(fp_read, 6)
                prior_q = tile_slice(self.resident_q, shape, (group, 0))
                prior_k = tile_slice(self.resident_k, shape, (group, 0))
                prior_g = tile_slice(self.resident_g, shape, (group, 0))
                prior_beta = tile_slice(
                    self.resident_beta, (self.result_batch_rows,), (group,)
                )
                # Each row keeps its original two-half beta reduction.
                # Initialization and accumulation share one VF for all rows.
                if (
                    token_start >= block_start
                    and token_start + self.result_batch_rows <= block_end
                    and token_start + self.result_batch_rows <= valid
                ):
                    self._combine_batch(
                        q,
                        k,
                        gamma,
                        reference,
                        dq_exp,
                        dk_row,
                        dk_col,
                        dk_inverse,
                        db_matrix,
                        prior_q,
                        prior_k,
                        prior_g,
                        prior_beta,
                        prior_q,
                        prior_k,
                        prior_g,
                        prior_beta,
                        token_start,
                        valid,
                        block_start,
                        block_end,
                        1,
                    )
                elif (
                    token_start + self.result_batch_rows <= block_start
                    and token_start + self.result_batch_rows <= valid
                ):
                    self._combine_batch(
                        q,
                        k,
                        gamma,
                        reference,
                        dq_exp,
                        dk_row,
                        dk_col,
                        dk_inverse,
                        db_matrix,
                        prior_q,
                        prior_k,
                        prior_g,
                        prior_beta,
                        prior_q,
                        prior_k,
                        prior_g,
                        prior_beta,
                        token_start,
                        valid,
                        block_start,
                        block_end,
                        2,
                    )
                else:
                    self._combine_batch(
                        q,
                        k,
                        gamma,
                        reference,
                        dq_exp,
                        dk_row,
                        dk_col,
                        dk_inverse,
                        db_matrix,
                        prior_q,
                        prior_k,
                        prior_g,
                        prior_beta,
                        prior_q,
                        prior_k,
                        prior_g,
                        prior_beta,
                        token_start,
                        valid,
                        block_start,
                        block_end,
                        0,
                    )
        if block_end == valid:
            half_shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
            half_tile = chunk * 2
            if const_expr(not retain_head):
                mem_copy(
                    tile_slice(gm_d_query, half_shape, (half_tile, 0)), self.resident_q
                )
            if const_expr(not retain_head):
                mem_copy(
                    tile_slice(gm_d_key, half_shape, (half_tile, 0)), self.resident_k
                )
            if const_expr(not self.fuse_base):
                mem_copy(
                    tile_slice(gm_d_gate, half_shape, (half_tile, 0)), self.resident_g
                )
            mem_copy(
                tile_slice(gm_d_beta, (CHUNK_SIZE // 2,), (half_tile,)),
                self.resident_beta,
            )

    @jit
    def _zero_resident(self):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for offset in range(0, (CHUNK_SIZE // 2) * SUPPORTED_HEAD_DIM, D_HALF):
                vstore(self.resident_q, offset, zero, full)
                vstore(self.resident_k, offset, zero, full)
                vstore(self.resident_g, offset, zero, full)
            mask, _ = update_mask(CHUNK_SIZE // 2, elem_bits=32)
            vstore(self.resident_beta, 0, zero, mask)
            vmem_bar("vst_vld")

    @jit
    def process_chunk(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_d_query_exp,
        gm_d_key_row_exp,
        gm_d_key_col_output,
        gm_d_key_col_inverse,
        gm_d_beta_matrix,
        gm_d_query,
        gm_d_key,
        gm_d_gate,
        gm_d_beta,
        chunk,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        midpoint: dtypes.int64 = 0,
        retain_head: Constexpr[bool] = False,
    ):
        reference_row = block_start
        if midpoint != 0:
            reference_row = block_start + (block_end - block_start) // 2
        if const_expr(self.resident_gradients):
            self._process_chunk_resident(
                gm_query,
                gm_key,
                gm_gamma,
                gm_d_query_exp,
                gm_d_key_row_exp,
                gm_d_key_col_output,
                gm_d_key_col_inverse,
                gm_d_beta_matrix,
                gm_d_query,
                gm_d_key,
                gm_d_gate,
                gm_d_beta,
                chunk,
                valid,
                block_start,
                block_end,
                midpoint,
                retain_head,
            )
        elif const_expr(self.batch_result):
            # Process one contiguous 32-row interval. Eight FP32 beta
            # stores form one aligned 32-B block with exactly one owner.
            for group in range(CHUNK_SIZE // (2 * self.result_batch_rows)):
                token_start = group * self.result_batch_rows
                row_tile = (
                    chunk * (CHUNK_SIZE // self.result_batch_rows)
                    + token_start // self.result_batch_rows
                )
                full_row = chunk * CHUNK_SIZE + token_start
                shape = (self.result_batch_rows, SUPPORTED_HEAD_DIM)
                if token_start < block_end:
                    low_write = self.batch_low.next_write()
                    mem_copy(
                        self._batch_plane(low_write, 0),
                        tile_slice(gm_query, shape, (row_tile, 0)),
                    )
                    mem_copy(
                        self._batch_plane(low_write, 1),
                        tile_slice(gm_key, shape, (row_tile, 0)),
                    )
                    fp_write = self.batch_float.next_write()
                    mem_copy(
                        self._batch_plane(fp_write, 0),
                        tile_slice(gm_gamma, shape, (row_tile, 0)),
                    )
                    mem_copy(
                        tile_slice(
                            self._batch_plane(fp_write, 1),
                            (1, SUPPORTED_HEAD_DIM),
                            (0, 0),
                        ),
                        tile_slice(
                            gm_gamma,
                            (1, SUPPORTED_HEAD_DIM),
                            (chunk * CHUNK_SIZE + reference_row, 0),
                        ),
                    )
                    mem_copy(
                        self._batch_plane(fp_write, 2),
                        tile_slice(gm_d_query_exp, shape, (row_tile, 0)),
                    )
                    mem_copy(
                        self._batch_plane(fp_write, 4),
                        tile_slice(gm_d_key_col_output, shape, (row_tile, 0)),
                    )
                    mem_copy(
                        self._batch_plane(fp_write, 6),
                        tile_slice(gm_d_beta_matrix, shape, (row_tile, 0)),
                    )
                    if block_start != 0:
                        mem_copy(
                            self._batch_plane(fp_write, 7),
                            tile_slice(gm_d_query, shape, (row_tile, 0)),
                        )
                        mem_copy(
                            self._batch_plane(fp_write, 8),
                            tile_slice(gm_d_key, shape, (row_tile, 0)),
                        )
                        mem_copy(
                            self._batch_plane(fp_write, 9),
                            tile_slice(gm_d_gate, shape, (row_tile, 0)),
                        )
                        mem_copy(
                            from_tensor(
                                fp_write,
                                offset=10
                                * self.result_batch_rows
                                * SUPPORTED_HEAD_DIM
                                * FP32_ELEMENT_BYTES,
                                layout=make_layout((self.result_batch_rows,)),
                            ),
                            tile_slice(
                                gm_d_beta,
                                (self.result_batch_rows,),
                                (full_row // self.result_batch_rows,),
                            ),
                        )

                    low_read = self.batch_low.next_read()
                    fp_read = self.batch_float.next_read()
                    q = self._batch_plane(low_read, 0)
                    k = self._batch_plane(low_read, 1)
                    gamma = self._batch_plane(fp_read, 0)
                    reference = tile_slice(
                        self._batch_plane(fp_read, 1), (1, SUPPORTED_HEAD_DIM), (0, 0)
                    )
                    dq_exp = self._batch_plane(fp_read, 2)
                    dk_row = self._batch_plane(fp_read, 6)
                    dk_col = self._batch_plane(fp_read, 4)
                    dk_inverse = dk_col  # unused by the compiled combine branch
                    db_matrix = self._batch_plane(fp_read, 6)
                    prior_q = self._batch_plane(fp_read, 7)
                    prior_k = self._batch_plane(fp_read, 8)
                    prior_g = self._batch_plane(fp_read, 9)
                    prior_beta = from_tensor(
                        fp_read,
                        offset=10
                        * self.result_batch_rows
                        * SUPPORTED_HEAD_DIM
                        * FP32_ELEMENT_BYTES,
                        layout=make_layout((self.result_batch_rows,)),
                    )
                    # Each row keeps its original two-half beta reduction.
                    # Initialization and accumulation share one VF for all rows.
                    if (
                        token_start >= block_start
                        and token_start + self.result_batch_rows <= block_end
                        and token_start + self.result_batch_rows <= valid
                    ):
                        self._combine_batch(
                            q,
                            k,
                            gamma,
                            reference,
                            dq_exp,
                            dk_row,
                            dk_col,
                            dk_inverse,
                            db_matrix,
                            prior_q,
                            prior_k,
                            prior_g,
                            prior_beta,
                            prior_q,
                            prior_k,
                            prior_g,
                            prior_beta,
                            token_start,
                            valid,
                            block_start,
                            block_end,
                            1,
                        )
                    elif (
                        token_start + self.result_batch_rows <= block_start
                        and token_start + self.result_batch_rows <= valid
                    ):
                        self._combine_batch(
                            q,
                            k,
                            gamma,
                            reference,
                            dq_exp,
                            dk_row,
                            dk_col,
                            dk_inverse,
                            db_matrix,
                            prior_q,
                            prior_k,
                            prior_g,
                            prior_beta,
                            prior_q,
                            prior_k,
                            prior_g,
                            prior_beta,
                            token_start,
                            valid,
                            block_start,
                            block_end,
                            2,
                        )
                    else:
                        self._combine_batch(
                            q,
                            k,
                            gamma,
                            reference,
                            dq_exp,
                            dk_row,
                            dk_col,
                            dk_inverse,
                            db_matrix,
                            prior_q,
                            prior_k,
                            prior_g,
                            prior_beta,
                            prior_q,
                            prior_k,
                            prior_g,
                            prior_beta,
                            token_start,
                            valid,
                            block_start,
                            block_end,
                            0,
                        )
                    mem_copy(
                        tile_slice(gm_d_query, shape, (row_tile, 0)),
                        self._batch_plane(fp_read, 7),
                    )
                    mem_copy(
                        tile_slice(gm_d_key, shape, (row_tile, 0)),
                        self._batch_plane(fp_read, 8),
                    )
                    mem_copy(
                        tile_slice(gm_d_gate, shape, (row_tile, 0)),
                        self._batch_plane(fp_read, 9),
                    )
                    mem_copy(
                        tile_slice(
                            gm_d_beta,
                            (self.result_batch_rows,),
                            (full_row // self.result_batch_rows,),
                        ),
                        from_tensor(
                            fp_read,
                            offset=10
                            * self.result_batch_rows
                            * SUPPORTED_HEAD_DIM
                            * FP32_ELEMENT_BYTES,
                            layout=make_layout((self.result_batch_rows,)),
                        ),
                    )
                elif block_start == 0:
                    # Future rows have no contribution in this causal block.
                    # Initialize their scratch once; later blocks preserve it
                    # until their prefix becomes active. No stale slot reads.
                    fp_write = self.batch_float.next_write()
                    prior_q = self._batch_plane(fp_write, 7)
                    prior_k = self._batch_plane(fp_write, 8)
                    prior_g = self._batch_plane(fp_write, 9)
                    prior_beta = from_tensor(
                        fp_write,
                        offset=10
                        * self.result_batch_rows
                        * SUPPORTED_HEAD_DIM
                        * FP32_ELEMENT_BYTES,
                        layout=make_layout((self.result_batch_rows,)),
                    )
                    for row in range(self.result_batch_rows):
                        self._zero_prior(
                            tile_slice(prior_q, (1, SUPPORTED_HEAD_DIM), (row, 0)),
                            tile_slice(prior_k, (1, SUPPORTED_HEAD_DIM), (row, 0)),
                            tile_slice(prior_g, (1, SUPPORTED_HEAD_DIM), (row, 0)),
                            tile_slice(prior_beta, (1,), (row,)),
                        )
                    fp_read = self.batch_float.next_read()
                    mem_copy(
                        tile_slice(gm_d_query, shape, (row_tile, 0)),
                        self._batch_plane(fp_read, 7),
                    )
                    mem_copy(
                        tile_slice(gm_d_key, shape, (row_tile, 0)),
                        self._batch_plane(fp_read, 8),
                    )
                    mem_copy(
                        tile_slice(gm_d_gate, shape, (row_tile, 0)),
                        self._batch_plane(fp_read, 9),
                    )
                    mem_copy(
                        tile_slice(
                            gm_d_beta,
                            (self.result_batch_rows,),
                            (full_row // self.result_batch_rows,),
                        ),
                        from_tensor(
                            fp_read,
                            offset=10
                            * self.result_batch_rows
                            * SUPPORTED_HEAD_DIM
                            * FP32_ELEMENT_BYTES,
                            layout=make_layout((self.result_batch_rows,)),
                        ),
                    )
        else:
            for token in range(get_subblock_id(), CHUNK_SIZE, get_subblock_dim()):
                self.process_row(
                    gm_query,
                    gm_key,
                    gm_gamma,
                    gm_d_query_exp,
                    gm_d_key_row_exp,
                    gm_d_key_col_output,
                    gm_d_key_col_inverse,
                    gm_d_beta_matrix,
                    gm_d_query,
                    gm_d_key,
                    gm_d_gate,
                    gm_d_beta,
                    chunk * CHUNK_SIZE + token,
                    valid,
                    block_start,
                    block_end,
                )

    @jit
    def process_row(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_d_query_exp,
        gm_d_key_row_exp,
        gm_d_key_col_output,
        gm_d_key_col_inverse,
        gm_d_beta_matrix,
        gm_d_query,
        gm_d_key,
        gm_d_gate,
        gm_d_beta,
        row,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
    ):
        shape = (1, SUPPORTED_HEAD_DIM)
        token = row % CHUNK_SIZE
        mem_copy(self.query, tile_slice(gm_query, shape, (row, 0)))
        mem_copy(self.key, tile_slice(gm_key, shape, (row, 0)))
        mem_copy(self.gamma, tile_slice(gm_gamma, shape, (row, 0)))
        mem_copy(
            self.reference,
            tile_slice(
                gm_gamma, shape, ((row // CHUNK_SIZE) * CHUNK_SIZE + block_start, 0)
            ),
        )
        mem_copy(self.d_query_exp, tile_slice(gm_d_query_exp, shape, (row, 0)))
        mem_copy(
            self.d_key_col_output,
            tile_slice(gm_d_key_col_output, shape, (row, 0)),
        )
        mem_copy(self.d_beta_matrix, tile_slice(gm_d_beta_matrix, shape, (row, 0)))
        if block_start == 0:
            self._zero_prior(
                self.prior_d_query,
                self.prior_d_key,
                self.prior_d_gate,
                self.prior_d_beta.next_write(),
            )
        else:
            mem_copy(self.prior_d_query, tile_slice(gm_d_query, shape, (row, 0)))
            mem_copy(self.prior_d_key, tile_slice(gm_d_key, shape, (row, 0)))
            mem_copy(self.prior_d_gate, tile_slice(gm_d_gate, shape, (row, 0)))
            mem_copy(
                self.prior_d_beta.next_write(), tile_slice(gm_d_beta, (1,), (row,))
            )
        beta_matrix = self.d_beta_matrix
        row_key_matrix = beta_matrix
        column_output = self.d_key_col_output
        column_inverse = column_output  # unused in the compiled branch
        self._combine(
            self.query,
            self.key,
            self.gamma,
            self.reference,
            self.d_query_exp,
            row_key_matrix,
            column_output,
            column_inverse,
            beta_matrix,
            self.prior_d_query,
            self.prior_d_key,
            self.prior_d_gate,
            self.prior_d_beta.next_read(),
            self.d_query,
            self.d_key,
            self.d_gate,
            self.d_beta.next_write(),
            token,
            valid,
            block_start,
            block_end,
        )
        mem_copy(tile_slice(gm_d_query, shape, (row, 0)), self.d_query)
        mem_copy(tile_slice(gm_d_key, shape, (row, 0)), self.d_key)
        mem_copy(tile_slice(gm_d_gate, shape, (row, 0)), self.d_gate)
        mem_copy(tile_slice(gm_d_beta, (1,), (row,)), self.d_beta.next_read())

    @jit
    def _zero_prior(self, d_query, d_key, d_gate, d_beta):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=mask)
            for half in range(2):
                offset = half * D_HALF
                vstore(d_query, offset, zero, mask)
                vstore(d_key, offset, zero, mask)
                vstore(d_gate, offset, zero, mask)
            vstore_first(d_beta, 0, zero)
            if const_expr(self.batch_result):
                vmem_bar("vst_vld")

    @jit
    def _combine_batch(
        self,
        query,
        key,
        gamma,
        reference,
        d_query_exp,
        d_key_row_exp,
        d_key_col_output,
        d_key_col_inverse,
        d_beta_matrix,
        prior_d_query,
        prior_d_key,
        prior_d_gate,
        prior_d_beta,
        d_query,
        d_key,
        d_gate,
        d_beta,
        token_start,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        row_kind: Constexpr[int] = 0,
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            one, _ = update_mask(1, elem_bits=32)
            for row in range(self.result_batch_rows):
                token = token_start + row
                beta_total = vdups(0.0, dtypes.float32, mask=one)
                for half in range(2):
                    offset = row * SUPPORTED_HEAD_DIM + half * D_HALF
                    if const_expr(query.dtype == dtypes.float32):
                        q = vload(query, offset)
                        k = vload(key, offset)
                    else:
                        q = vcast(
                            vload_unpack(
                                query, offset, unpack_mode=UnpackMode.B16_TO_B32
                            ),
                            dtypes.float32,
                            mask=full,
                        )
                        k = vcast(
                            vload_unpack(
                                key, offset, unpack_mode=UnpackMode.B16_TO_B32
                            ),
                            dtypes.float32,
                            mask=full,
                        )
                    g = vload(gamma, offset)
                    reference_g = vload(reference, half * D_HALF)
                    q_grad = vdups(0.0, dtypes.float32, mask=full)
                    k_row_grad = vdups(0.0, dtypes.float32, mask=full)
                    beta_term = vdups(0.0, dtypes.float32, mask=full)
                    if const_expr(row_kind == 1):
                        if const_expr(self.cached_inputs):
                            forward = vload(
                                self.cached_forward,
                                (token % (CHUNK_SIZE // 2)) * SUPPORTED_HEAD_DIM
                                + half * D_HALF,
                            )
                        else:
                            forward = vexp(vsub(g, reference_g, mask=full), mask=full)
                        q_grad = vmul(forward, vload(d_query_exp, offset), mask=full)
                        k_row_grad = vmul(
                            forward, vload(d_key_row_exp, offset), mask=full
                        )
                        k_row_grad = vmul(
                            k_row_grad,
                            vload_broadcast(self.beta_cache, token),
                            mask=full,
                        )
                        beta_term = vmul(
                            vmul(forward, k, mask=full),
                            vload(d_beta_matrix, offset),
                            mask=full,
                        )
                    elif const_expr(row_kind == 0):
                        row_valid = vlts(
                            vdups(block_start, dtypes.int32, mask=full),
                            valid,
                            mask=full,
                        )
                        row_valid = vges(
                            vdups(token, dtypes.int32, mask=full),
                            block_start,
                            mask=row_valid,
                        )
                        row_valid = vlts(
                            vdups(token, dtypes.int32, mask=full),
                            block_end,
                            mask=row_valid,
                        )
                        row_valid = vlts(
                            vdups(token, dtypes.int32, mask=full), valid, mask=row_valid
                        )
                        row_valid_q_grad = q_grad
                        row_valid_k_row_grad = k_row_grad
                        row_valid_beta_term = beta_term
                        if const_expr(self.cached_inputs):
                            forward = vload(
                                self.cached_forward,
                                (token % (CHUNK_SIZE // 2)) * SUPPORTED_HEAD_DIM
                                + half * D_HALF,
                            )
                        else:
                            forward = vexp(vsub(g, reference_g, mask=full), mask=full)
                        q_grad = vmul(forward, vload(d_query_exp, offset), mask=full)
                        k_row_grad = vmul(
                            forward, vload(d_key_row_exp, offset), mask=full
                        )
                        k_row_grad = vmul(
                            k_row_grad,
                            vload_broadcast(self.beta_cache, token),
                            mask=full,
                        )
                        beta_term = vmul(
                            vmul(forward, k, mask=full),
                            vload(d_beta_matrix, offset),
                            mask=full,
                        )
                        q_grad = vselect(q_grad, row_valid_q_grad, cond_mask=row_valid)
                        k_row_grad = vselect(
                            k_row_grad, row_valid_k_row_grad, cond_mask=row_valid
                        )
                        beta_term = vselect(
                            beta_term, row_valid_beta_term, cond_mask=row_valid
                        )
                    k_col_grad = vdups(0.0, dtypes.float32, mask=full)
                    if const_expr(row_kind != 0):
                        if const_expr(self.cached_inputs):
                            inverse = g
                        else:
                            inverse = vexp(vsub(reference_g, g, mask=full), mask=full)
                        column_sum = vload(d_key_col_output, offset)
                        k_col_grad = vmul(inverse, column_sum, mask=full)
                    else:
                        column_valid = vlts(
                            vdups(block_start, dtypes.int32, mask=full),
                            valid,
                            mask=full,
                        )
                        column_valid = vlts(
                            vdups(token, dtypes.int32, mask=full),
                            block_end,
                            mask=column_valid,
                        )
                        column_valid = vlts(
                            vdups(token, dtypes.int32, mask=full),
                            valid,
                            mask=column_valid,
                        )
                        column_valid_k_col_grad = k_col_grad
                        if const_expr(self.cached_inputs):
                            inverse = g
                        else:
                            inverse = vexp(vsub(reference_g, g, mask=full), mask=full)
                        column_sum = vload(d_key_col_output, offset)
                        k_col_grad = vmul(inverse, column_sum, mask=full)
                        k_col_grad = vselect(
                            k_col_grad, column_valid_k_col_grad, cond_mask=column_valid
                        )
                    k_grad = vadd(k_row_grad, k_col_grad, mask=full)
                    g_grad = vsub(
                        vadd(
                            vmul(q, q_grad, mask=full),
                            vmul(k, k_row_grad, mask=full),
                            mask=full,
                        ),
                        vmul(k, k_col_grad, mask=full),
                        mask=full,
                    )
                    beta_total = vadd(
                        beta_total, vreduce_sum(beta_term, mask=full), mask=one
                    )
                    prior_q = vdups(0.0, dtypes.float32, mask=full)
                    prior_k = prior_q
                    prior_g = prior_q
                    has_prior = vnes(
                        vdups(block_start, dtypes.int32, mask=full), 0, mask=full
                    )
                    has_prior_prior_q = prior_q
                    has_prior_prior_k = prior_k
                    has_prior_prior_g = prior_g
                    prior_q = vload(prior_d_query, offset)
                    prior_k = vload(prior_d_key, offset)
                    prior_g = vload(prior_d_gate, offset)
                    prior_q = vselect(prior_q, has_prior_prior_q, cond_mask=has_prior)
                    prior_k = vselect(prior_k, has_prior_prior_k, cond_mask=has_prior)
                    prior_g = vselect(prior_g, has_prior_prior_g, cond_mask=has_prior)
                    vstore(
                        d_query,
                        offset,
                        vadd(prior_q, q_grad, mask=full),
                        full,
                    )
                    vstore(
                        d_key,
                        offset,
                        vadd(prior_k, k_grad, mask=full),
                        full,
                    )
                    vstore(
                        d_gate,
                        offset,
                        vadd(prior_g, g_grad, mask=full),
                        full,
                    )
                prior_beta = vdups(0.0, dtypes.float32, mask=one)
                has_prior_beta = vnes(
                    vdups(block_start, dtypes.int32, mask=one), 0, mask=one
                )
                has_prior_beta_prior_beta = prior_beta
                prior_beta = vload_broadcast(prior_d_beta, row)
                prior_beta = vselect(
                    prior_beta, has_prior_beta_prior_beta, cond_mask=has_prior_beta
                )
                vstore_first(d_beta, row, vadd(prior_beta, beta_total, mask=one))
            vmem_bar("vst_vld")

    @jit
    def _combine(
        self,
        query,
        key,
        gamma,
        reference,
        d_query_exp,
        d_key_row_exp,
        d_key_col_output,
        d_key_col_inverse,
        d_beta_matrix,
        prior_d_query,
        prior_d_key,
        prior_d_gate,
        prior_d_beta,
        d_query,
        d_key,
        d_gate,
        d_beta,
        token,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            one, _ = update_mask(1, elem_bits=32)
            beta_total = vdups(0.0, dtypes.float32, mask=one)
            for half in range(2):
                offset = half * D_HALF
                if const_expr(query.dtype == dtypes.float32):
                    q = vload(query, offset)
                    k = vload(key, offset)
                else:
                    q = vcast(
                        vload_unpack(query, offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                    k = vcast(
                        vload_unpack(key, offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                g = vload(gamma, offset)
                reference_g = vload(reference, offset)
                q_grad = vdups(0.0, dtypes.float32, mask=full)
                k_row_grad = vdups(0.0, dtypes.float32, mask=full)
                beta_term = vdups(0.0, dtypes.float32, mask=full)
                row_valid = vlts(
                    vdups(block_start, dtypes.int32, mask=full), valid, mask=full
                )
                row_valid = vges(
                    vdups(token, dtypes.int32, mask=full), block_start, mask=row_valid
                )
                row_valid = vlts(
                    vdups(token, dtypes.int32, mask=full), block_end, mask=row_valid
                )
                row_valid = vlts(
                    vdups(token, dtypes.int32, mask=full), valid, mask=row_valid
                )
                row_valid_q_grad = q_grad
                row_valid_k_row_grad = k_row_grad
                row_valid_beta_term = beta_term
                forward = vexp(vsub(g, reference_g, mask=full), mask=full)
                q_grad = vmul(forward, vload(d_query_exp, offset), mask=full)
                k_row_grad = vmul(forward, vload(d_key_row_exp, offset), mask=full)
                k_row_grad = vmul(
                    k_row_grad,
                    vload_broadcast(self.beta_cache, token),
                    mask=full,
                )
                beta_term = vmul(
                    vmul(forward, k, mask=full),
                    vload(d_beta_matrix, offset),
                    mask=full,
                )
                q_grad = vselect(q_grad, row_valid_q_grad, cond_mask=row_valid)
                k_row_grad = vselect(
                    k_row_grad, row_valid_k_row_grad, cond_mask=row_valid
                )
                beta_term = vselect(beta_term, row_valid_beta_term, cond_mask=row_valid)
                k_col_grad = vdups(0.0, dtypes.float32, mask=full)
                column_valid = vlts(
                    vdups(block_start, dtypes.int32, mask=full), valid, mask=full
                )
                column_valid = vlts(
                    vdups(token, dtypes.int32, mask=full), block_end, mask=column_valid
                )
                column_valid = vlts(
                    vdups(token, dtypes.int32, mask=full), valid, mask=column_valid
                )
                column_valid_k_col_grad = k_col_grad
                inverse = vexp(vsub(reference_g, g, mask=full), mask=full)
                column_sum = vload(d_key_col_output, offset)
                k_col_grad = vmul(inverse, column_sum, mask=full)
                k_col_grad = vselect(
                    k_col_grad, column_valid_k_col_grad, cond_mask=column_valid
                )
                k_grad = vadd(k_row_grad, k_col_grad, mask=full)
                g_grad = vsub(
                    vadd(
                        vmul(q, q_grad, mask=full),
                        vmul(k, k_row_grad, mask=full),
                        mask=full,
                    ),
                    vmul(k, k_col_grad, mask=full),
                    mask=full,
                )
                beta_total = vadd(
                    beta_total, vreduce_sum(beta_term, mask=full), mask=one
                )
                vstore(
                    d_query,
                    offset,
                    vadd(vload(prior_d_query, offset), q_grad, mask=full),
                    full,
                )
                vstore(
                    d_key,
                    offset,
                    vadd(vload(prior_d_key, offset), k_grad, mask=full),
                    full,
                )
                vstore(
                    d_gate,
                    offset,
                    vadd(vload(prior_d_gate, offset), g_grad, mask=full),
                    full,
                )
            vstore_first(
                d_beta, 0, vadd(vload_broadcast(prior_d_beta, 0), beta_total, mask=one)
            )
            if const_expr(self.batch_result):
                vmem_bar("vst_vld")


class DirectCausalDeltaVector:
    """Relative-gate contractions; each AIV owns 64 feature lanes."""

    def __init__(
        self,
        shared,
        adjacent_decay=False,
        bounded_decay=0,
        prefetch_qk=False,
        pipeline_centered=False,
        panel_scratch=None,
        keep_key=False,
        staged=False,
    ):
        self.shared = shared
        self.panel_scratch = panel_scratch
        self.prefetch_qk = prefetch_qk
        self.adjacent_decay = adjacent_decay
        self.bounded_decay = bounded_decay
        self.query = shared.batch_fp32[0]
        self.key = shared.batch_fp32[1]
        self.gamma = shared.batch_fp32[2]
        self.dq = shared.wy_diagonal_residual[0]
        self.normalized_key = None
        if keep_key:
            # In the paired path the lower triangle has its own plane.
            # Fallback dQ can share the first half of work, followed by dG.
            # The retired WY tile then retains K through both causal panels.
            self.normalized_key = from_tensor(
                self.dq,
                dtype=dtypes.bfloat16,
                layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            )
            self.dq = from_tensor(
                shared.value_gradient.next_write(),
                layout=make_layout((CHUNK_SIZE, D_HALF)),
            )
        self.dk = shared.wy_diagonal_residual[1]
        self.beta = shared.beta_tile
        self.partial_beta = shared.partial_beta
        self.panel = CenteredCausalMatmul(shared, pipeline_centered, staged=staged)

    @jit
    def process_chunk(
        self,
        gm_q,
        gm_k,
        gm_g,
        gm_b,
        gm_a,
        gm_l,
        gm_dq,
        gm_dk,
        gm_dg,
        gm_db,
        gm_partial,
        scale,
        chunk,
        valid,
        panels=None,
        cached_key=None,
        fused_gate: dtypes.int64 = 0,
        retain_qk_pair: dtypes.int64 = 0,
        retained_query=None,
        retained_key=None,
        raw_input=None,
        beta_diagonal=None,
        cube_beta: dtypes.int64 = 0,
        prescaled_a: Constexpr[bool] = False,
    ):
        raw_ready = dtypes.int64(0)
        resident_tail = dtypes.int64(0)
        if const_expr(raw_input is not None):
            resident_tail = raw_input[3]
        prefetch_qk = (
            self.prefetch_qk
            and self.panel is not None
            and gm_q.dtype == dtypes.bfloat16
            and gm_k.dtype == dtypes.bfloat16
        )
        # beta_tile is read-only for both panels, including range fallback.
        if const_expr(gm_b is not None):
            self._load_beta(gm_b, chunk)
        overlap = (
            prefetch_qk and cached_key is not None and self.panel_scratch is not None
        )
        # The pipelined panel uses BF16 Q directly and overwrites the FP32
        # Q slot with its forward scale. Only the direct path needs FP32 Q.
        defer_query = overlap and retained_query is not None and self.panel.pipeline
        # Only the resident pair keeps the two range flags alive until both
        # panels finish. The GM beta path can overwrite the flag block.
        share_coeff = defer_query and panels is not None
        shape = (CHUNK_SIZE, D_HALF)
        keys = None
        queries = None
        if const_expr(overlap):
            # K takes the retired dQg slot. Only after K and gamma have
            # moved to their own panels may Q overwrite the WY gamma cache.
            pair = make_layout((2 * CHUNK_SIZE, D_HALF))
            keys = from_tensor(self.panel_scratch, layout=pair)
            queries = from_tensor(self.shared.wy_gamma, layout=pair)
            early_q = retained_key is not None and retained_query is not None
            if const_expr(early_q):
                self._load_query(gm_q, chunk, retained_query, valid)
            # Both matrices are already in UB. Read the inverse result
            # directly from FIXPIPE before the first panel reuses it.
            if const_expr(retained_query is not None):
                # StateOutputVector masked and scaled dAqk in resident_aux.
                # Retire its last read before rebinding these bytes to K.
                shape_a = (CHUNK_SIZE, CHUNK_SIZE)
                self._prepare_coefficients(
                    self.shared.causal_coeff,
                    from_tensor(self.query, layout=make_layout(shape_a)),
                    scale,
                    valid,
                    tile_slice(gm_a, shape_a, (chunk, 0)),
                    tile_slice(gm_l, shape_a, (chunk, 0)),
                    beta_diagonal=beta_diagonal,
                    gather_diag=_GATHER_DIAG,
                    masked_a=True,
                    prescaled_a=prescaled_a,
                    half_panel=share_coeff and self.panel.coeff_beta,
                )
            else:
                # dAqk and Q each occupy 16 KiB. Copy dAqk to the shared
                # coefficient plane before the Q load reuses its source slot.
                mem_copy(
                    self.shared.causal_coeff,
                    tile_slice(gm_a, (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0)),
                )
            # The K slot, when allocated, is private after WY. Keep a
            # single load and range-check sequence for direct and GM outputs.
            self._load_resident_panels(
                gm_q,
                chunk,
                cached_key,
                queries,
                keys,
                valid,
                retained_query,
                retained_key if early_q else self.normalized_key,
                defer_query=defer_query,
                share_coeff=share_coeff,
                early_q=early_q,
            )
        decision_bits = dtypes.int32(0)
        if const_expr(share_coeff):
            if valid >= 16:
                if const_expr(self.panel.local_decision):
                    # Bit pattern of 3.0 means both panels, no coefficient
                    # reuse. AIC always issues both products. Only AIV needs
                    # to select the operands and the direct fallback.
                    decision_bits = dtypes.int32(1077936128)
                    vec_sync_all()
                    if is_aiv():
                        local_flags = from_tensor(
                            self.panel.flag,
                            dtype=dtypes.int32,
                            layout=make_layout((SUPPORTED_HEAD_DIM,)),
                        )
                        decision_bits = dtypes.int32(local_flags[3])
                else:
                    flag_block = (1, 8)
                    mem_copy(
                        tile_slice(gm_partial, flag_block, (chunk * CHUNK_SIZE, 0)),
                        tile_slice(self.panel.flag, flag_block, (0, 0)),
                    )
                    _sync_causal_decision()
                    flag_bits = from_tensor(
                        gm_partial,
                        dtype=dtypes.int32,
                        layout=make_layout(gm_partial.shape),
                    )
                    decision_bits = load_bypass(flag_bits.ptr((chunk * CHUNK_SIZE, 3)))
        qk_ready = dtypes.int32(0)
        for feature in range(get_subblock_id(), 2, get_subblock_dim()):
            next_qk = None
            next_panel = None
            if const_expr(overlap):
                q = tile_slice(queries, shape, (feature, 0))
                k = tile_slice(keys, shape, (feature, 0))
                g = tile_slice(self.shared.causal_gates, shape, (feature, 0))
                next_panel = (
                    tile_slice(queries, shape, (1, 0)),
                    tile_slice(keys, shape, (1, 0)),
                    tile_slice(self.shared.causal_gates, shape, (1, 0)),
                )
            else:
                q = from_tensor(self.query, layout=make_layout(shape))
                k = from_tensor(self.key, layout=make_layout(shape))
                g = from_tensor(self.gamma, layout=make_layout(shape))
                if const_expr(gm_q.dtype == dtypes.float32):
                    mem_copy(q, tile_slice(gm_q, shape, (chunk, feature)))
                    mem_copy(k, tile_slice(gm_k, shape, (chunk, feature)))
                else:
                    raw_q = from_tensor(
                        self.shared.batch_bf16[0],
                        dtype=dtypes.bfloat16,
                        layout=make_layout(shape),
                    )
                    raw_k = from_tensor(
                        self.shared.batch_bf16[1],
                        dtype=dtypes.bfloat16,
                        layout=make_layout(shape),
                    )
                    if not qk_ready:
                        mem_copy(raw_q, tile_slice(gm_q, shape, (chunk, feature)))
                    if const_expr(cached_key is not None) and valid == CHUNK_SIZE:
                        key_panel = tile_slice(cached_key, shape, (0, feature))
                        self.panel._convert_qk(raw_q, key_panel, q, k)
                    else:
                        if not qk_ready:
                            mem_copy(raw_k, tile_slice(gm_k, shape, (chunk, feature)))
                        self.panel._convert_qk(raw_q, raw_k, q, k)
                    if const_expr(prefetch_qk):
                        if const_expr(cached_key is not None):
                            next_qk = (raw_q, None, gm_q, None)
                        else:
                            next_qk = (raw_q, raw_k, gm_q, gm_k)
                mem_copy(g, tile_slice(gm_g, shape, (chunk, feature)))
            partial = self.partial_beta
            if const_expr(panels is not None):
                partial = tile_slice(panels, (1, CHUNK_SIZE), (0, feature))
            work = from_tensor(
                self.shared.value_gradient.next_write(),
                layout=make_layout((2 * CHUNK_SIZE, D_HALF)),
            )
            if const_expr(overlap):
                # The two matrices are independent of all the live panels.
                lower = from_tensor(
                    self.query, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE))
                )
                coefficients = self.shared.causal_coeff
            else:
                lower = tile_slice(work, (CHUNK_SIZE, D_HALF), (0, 0))
                coefficients = from_tensor(
                    self.shared.value_output.next_write(),
                    dtype=dtypes.float32,
                    layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)),
                )
            dg = tile_slice(work, (CHUNK_SIZE, D_HALF), (1, 0))
            # Under overlap, both masked matrices are disjoint from the
            # two feature panels, NZ workspace and fallback accumulators.
            # Keep them even on a short or rejected first panel: the raw
            # inverse product shares the causal result slot by this point.
            if const_expr(not overlap):
                mem_copy(
                    coefficients, tile_slice(gm_a, (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0))
                )
            if const_expr(not overlap or retained_query is None):
                if const_expr(not overlap) or feature == 0:
                    mem_copy(
                        lower, tile_slice(gm_l, (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0))
                    )
                    self._prepare_coefficients(
                        coefficients, lower, scale, valid, prescaled_a=prescaled_a
                    )
            panel_ready = dtypes.int32(0)
            if const_expr(self.panel is not None):
                if valid >= 16:
                    panel_ready = self.panel.run(
                        q,
                        k,
                        g,
                        coefficients,
                        lower,
                        dg,
                        partial,
                        gm_partial,
                        chunk,
                        feature,
                        valid,
                        next_qk=next_qk,
                        next_panel=next_panel,
                        raw_input=raw_input,
                        raw_query=retained_query,
                        share_coeff=share_coeff,
                        decision_bits=decision_bits,
                        cube_beta=cube_beta,
                    )
                    if const_expr(
                        raw_input is not None and self.panel.pipeline and overlap
                    ):
                        if (
                            feature == 1
                            and (valid == CHUNK_SIZE or resident_tail)
                            and raw_input[2]
                        ):
                            raw_ready = panel_ready
            if const_expr(prefetch_qk):
                qk_ready = dtypes.int32(
                    panel_ready and feature == 0 and valid == CHUNK_SIZE
                )
            if panel_ready == 0:
                if const_expr(defer_query):
                    self._restore_query_panel(retained_query, q, feature, valid)
                if self.bounded_decay:
                    # Staged/GQA/tail paths have a runtime gate mode. The
                    # recurrence only visits valid rows and uses no inverse
                    # decay, so a short bounded-gate block is safe as well.
                    self._compute(
                        q,
                        k,
                        g,
                        coefficients,
                        lower,
                        dg,
                        partial,
                        valid,
                        True,
                        pair_rows=self.prefetch_qk,
                    )
                else:
                    self._compute(
                        q,
                        k,
                        g,
                        coefficients,
                        lower,
                        dg,
                        partial,
                        valid,
                        self.adjacent_decay,
                    )
            query_pair = from_tensor(self.dq, layout=make_layout((CHUNK_SIZE, D_HALF)))
            key_pair = from_tensor(self.dk, layout=make_layout((CHUNK_SIZE, D_HALF)))
            gate_pair = tile_slice(
                from_tensor(
                    self.shared.value_gradient.next_read(),
                    layout=make_layout((2 * CHUNK_SIZE, D_HALF)),
                ),
                (CHUNK_SIZE, D_HALF),
                (1, 0),
            )
            if const_expr(overlap):
                # A rejected panel still needs gamma until the last history
                # row. Move only its finished result, including padded zeros.
                if panel_ready == 0:
                    mem_copy(g, gate_pair)
                    mem_copy(q, query_pair)
                    mem_copy(k, key_pair)
                gate_pair = g
                query_pair = q
                key_pair = k
            if const_expr(not overlap) or not retain_qk_pair:
                mem_copy(
                    tile_slice(gm_dq, (CHUNK_SIZE, D_HALF), (chunk, feature)),
                    query_pair,
                )
                mem_copy(
                    tile_slice(gm_dk, (CHUNK_SIZE, D_HALF), (chunk, feature)),
                    key_pair,
                )
            if (
                const_expr(not overlap)
                or not fused_gate
                or (valid != CHUNK_SIZE and not resident_tail)
            ):
                mem_copy(
                    tile_slice(gm_dg, (CHUNK_SIZE, D_HALF), (chunk, feature)),
                    gate_pair,
                )
            if const_expr(panels is None):
                mem_copy(
                    tile_slice(
                        gm_partial, (1, CHUNK_SIZE), (chunk * CHUNK_SIZE, feature)
                    ),
                    partial,
                )
        # Fixed local decisions leave both beta partials in AIV-owned UB.
        # The beta VF needs no GM input and drains all stores at its exit.
        # Preserve the earlier join if either a flag or a partial used GM.
        if const_expr(not share_coeff or not self.panel.local_decision):
            _sync_completed_cube_epilogue(1, reset_sync_id=True)
        if const_expr(panels is None):
            mem_copy(
                self.shared.fp32_rows[0],
                tile_slice(
                    gm_partial, (1, SUPPORTED_HEAD_DIM), (chunk * CHUNK_SIZE, 0)
                ),
            )
            self._sum_beta(
                self.shared.fp32_rows[0], self.shared.beta_gradient.next_write()
            )
            mem_copy(
                tile_slice(gm_db, (CHUNK_SIZE,), (chunk,)),
                self.shared.beta_gradient.next_read(),
            )
        return raw_ready

    @jit
    def _load_query(self, gm_q, chunk, raw_q, valid):
        shape = (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
        if valid < CHUNK_SIZE:
            with vf(mode="simd"):
                active, _ = update_mask(SUPPORTED_HEAD_DIM, elem_bits=16)
                pad = vdups(0.0, dtypes.bfloat16, mask=active)
                for row in range(valid, CHUNK_SIZE):
                    vstore(raw_q, row * SUPPORTED_HEAD_DIM, pad, active)
                vmem_bar("vst_vld")
        mem_copy(raw_q[:valid, None], tile_slice(gm_q, shape, (chunk, 0))[:valid, None])

    @jit
    def _load_resident_panels(
        self,
        gm_q,
        chunk,
        cached_key,
        queries,
        keys,
        valid,
        retained_query=None,
        retained_key=None,
        defer_query: Constexpr[bool] = False,
        share_coeff: Constexpr[bool] = False,
        early_q: Constexpr[bool] = False,
    ):
        shape = (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
        raw_q = retained_query
        if const_expr(retained_query is None):
            raw_q = from_tensor(
                self.shared.value_gradient.next_write(),
                dtype=dtypes.bfloat16,
                layout=make_layout(shape),
            )
            mem_copy(raw_q, tile_slice(gm_q, shape, (chunk, 0)))
        elif const_expr(not early_q):
            self._load_query(gm_q, chunk, raw_q, valid)
        # WY fills both cache halves, including the zero padding of a short
        # tile. Base reads K and gamma without modifying either cache.
        gamma = self.shared.wy_gamma
        checked = retained_query is not None
        joint = share_coeff and defer_query and checked
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            # The masked coefficient pass left a shared 64-lane predicate.
            # From here each feature panel can accept or reject independently.
            if const_expr(joint):
                # Deferred Q does not need promotion. Fold both BF16 range
                # checks into the same per-lane maximum while unpacking K.
                safe0, safe1 = self._unpack_panels(
                    cached_key, keys, valid, checked, retained_key, peer=raw_q
                )
            else:
                safe0, safe1 = self._unpack_panels(
                    cached_key, keys, valid, checked, retained_key
                )
            # The gate pair now owns the bytes that held BF16 V and K.
            vmem_bar("vld_vst")
            zero = vdups(0.0, dtypes.float32, mask=full)
            previous0 = zero
            previous1 = zero
            left_next = vload(gamma, 0)
            anchor0_next = zero
            peak = zero
            if const_expr(checked):
                if const_expr(joint and _GATHER_DIAG):
                    # Both anchors are columns of the same dense FP32 WY tile.
                    # Materialize each center plane once, without 64 scalar stores.
                    live, _ = update_mask(valid, elem_bits=32)
                    offsets = vmuls(
                        rr.varange(0, dtypes.int32), SUPPORTED_HEAD_DIM, mask=full
                    )
                    second = rr.vadds(offsets, D_HALF, mask=full)
                    first_col = rr.vgather(
                        gamma, vreinterpret(offsets, dtypes.uint32), mask=live
                    )
                    other_col = rr.vgather(
                        gamma, vreinterpret(second, dtypes.uint32), mask=live
                    )
                    vstore(
                        self.panel.centers,
                        0,
                        vselect(first_col, zero, cond_mask=live),
                        full,
                    )
                    vstore(
                        self.panel.centers,
                        D_HALF,
                        vselect(other_col, zero, cond_mask=live),
                        full,
                    )
                else:
                    vstore(self.panel.centers, 0, zero, full)
                    vstore(self.panel.centers, D_HALF, zero, full)
                anchor0_next = vload_broadcast(gamma, 0)
                previous0 = left_next
                previous1 = vload(gamma, D_HALF)
            # Keep predicates local to one statically expanded group. Only
            # the FP32 rows and flags cross runtime loop boundaries.
            groups = valid // 4
            for group in drange(0, groups, 1, unroll=1):
                accept0 = full
                accept1 = full
                for lane in range_constexpr(0, 4):
                    index = group * 4 + lane
                    pos = index * SUPPORTED_HEAD_DIM
                    left = left_next
                    lookahead = ((index + 1) % CHUNK_SIZE) * SUPPORTED_HEAD_DIM
                    left_next = vload(gamma, lookahead)
                    right = vload(gamma, pos + D_HALF)
                    if const_expr(checked):
                        anchor0 = anchor0_next
                        anchor0_next = vload_broadcast(gamma, lookahead)
                        anchor1 = vload_broadcast(gamma, pos + D_HALF)
                        if const_expr(not joint or not _GATHER_DIAG):
                            vstore_first(self.panel.centers, index, anchor0)
                            vstore_first(self.panel.centers, D_HALF + index, anchor1)
                        # A comparison clears inactive or unordered lanes.
                        # A rejected lane cannot recover on a later row.
                        bounded0 = vles(
                            vabs_sub(left, anchor0, mask=full), 8.0, mask=accept0
                        )
                        bounded1 = vles(
                            vabs_sub(right, anchor1, mask=full), 8.0, mask=accept1
                        )
                        accept0 = vle(left, previous0, mask=bounded0)
                        accept1 = vle(right, previous1, mask=bounded1)
                        if const_expr(share_coeff):
                            distance = vabs_sub(right, anchor0, mask=full)
                            peak = vmax(distance, peak, mask=full)
                        previous0, previous1 = left, right
                    vstore(self.shared.causal_gates, index * D_HALF, left, full)
                    vstore(
                        self.shared.causal_gates,
                        (index + CHUNK_SIZE) * D_HALF,
                        right,
                        full,
                    )
                if const_expr(checked):
                    safe0 = vselect(safe0, zero, cond_mask=accept0)
                    safe1 = vselect(safe1, zero, cond_mask=accept1)
            # Keep the original checks for at most three residual rows.
            for row in range(groups * 4, valid):
                offset = row * SUPPORTED_HEAD_DIM
                g0 = vload(gamma, offset)
                g1 = vload(gamma, offset + D_HALF)
                if const_expr(checked):
                    center0 = vload_broadcast(gamma, offset)
                    safe0 = self.panel._check_gate(
                        g0, center0, row, previous0, safe0, full, zero
                    )
                    safe1 = self.panel._check_gate(
                        g1,
                        vload_broadcast(gamma, offset + D_HALF),
                        D_HALF + row,
                        previous1,
                        safe1,
                        full,
                        zero,
                    )
                    if const_expr(share_coeff):
                        # Preserve the independent decisions. Replicate the
                        # spread bound with panel 0's center for reuse only.
                        spread = vabs_sub(g1, center0, mask=full)
                        peak = vmax(spread, peak, mask=full)
                    previous0, previous1 = g0, g1
                vstore(self.shared.causal_gates, row * D_HALF, g0, full)
                vstore(self.shared.causal_gates, (row + CHUNK_SIZE) * D_HALF, g1, full)
            if const_expr(joint):
                # Q and K have already been checked. Retire the three
                # predicates in registers before writing the flag block.
                pass0 = vreduce_min(safe0, mask=full)
                pass1 = vreduce_min(safe1, mask=full)
                # Both private checks must pass before the shared spread
                # matters. They already reject non-finite gates, including
                # NaN lanes that a floating-point maximum might drop.
                same = vselect(
                    vmul(safe0, safe1, mask=full),
                    zero,
                    cond_mask=vles(peak, 8.0, mask=full),
                )
                reuse = vreduce_min(same, mask=full)
                # Encode neither, right, left, both, or both with common center.
                one, _ = update_mask(1, elem_bits=32)
                pair = vadd(vmuls(pass0, 2.0, mask=one), pass1, mask=one)
                vstore_first(self.panel.flag, 0, pass0)
                vstore_first(self.panel.flag, 1, pass1)
                vstore_first(self.panel.flag, 2, reuse)
                vstore_first(self.panel.flag, 3, vadd(pair, reuse, mask=one))
            elif const_expr(checked):
                vstore(self.panel.flag, 0, safe0, full)
                vstore(self.panel.flag, D_HALF, safe1, full)
            vmem_bar("vst_vld")
        if const_expr(not joint):
            with vf(mode="simd"):
                q0, q1 = self._unpack_panels(
                    raw_q, queries, valid, checked, store_panels=not defer_query
                )
                if const_expr(checked):
                    mask = create_mask(pattern="all")
                    pass0 = vreduce_min(q0, mask=mask)
                    pass1 = vreduce_min(q1, mask=mask)
                    vstore_first(self.panel.flag, 0, pass0)
                    vstore_first(self.panel.flag, 1, pass1)
                vmem_bar("vst_vld")

    @jit
    def _restore_query_panel(self, raw_q, query, feature, valid):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for row in range(valid):
                packed = vload_unpack(
                    raw_q,
                    row * SUPPORTED_HEAD_DIM + feature * D_HALF,
                    unpack_mode=UnpackMode.B16_TO_B32,
                )
                vstore(
                    query, row * D_HALF, vcast(packed, dtypes.float32, mask=full), full
                )
            vmem_bar("vst_vld")

    @jit
    def _unpack_panel_row(
        self,
        raw,
        panels,
        row,
        packed,
        retained,
        peer,
        maximum,
        peer_max,
        magnitude,
        full,
        row_mask,
        zeros,
        checked: Constexpr[bool],
        store_panels: Constexpr[bool],
    ):
        offset = row * SUPPORTED_HEAD_DIM
        ahead = vload(raw, ((row + 1) % CHUNK_SIZE) * SUPPORTED_HEAD_DIM)
        bits = vreinterpret(packed, dtypes.uint16)
        if const_expr(retained is not None):
            vstore(retained, offset, packed, row_mask)
        if const_expr(checked):
            # BF16 signless bits are unsigned ordered. Infinity and every
            # NaN exceed finite inputs, so a later valid row cannot hide one.
            absolute = vbitwise_and(bits, magnitude, mask=row_mask)
            maximum = vmax(maximum, absolute, mask=row_mask)
            if const_expr(peer is not None):
                qbits = vreinterpret(vload(peer, offset), dtypes.uint16)
                peer_max = vmax(
                    peer_max,
                    vbitwise_and(qbits, magnitude, mask=row_mask),
                    mask=row_mask,
                )
        if const_expr(store_panels):
            # BF16 occupies the upper halfword of FP32. Interleave the
            # zero low halfwords before each contiguous half of the row.
            left, right = vinterleave(zeros, bits)
            x = vreinterpret(vreinterpret_lanes(left, dtypes.uint32), dtypes.float32)
            y = vreinterpret(vreinterpret_lanes(right, dtypes.uint32), dtypes.float32)
            vstore(panels, row * D_HALF, x, full)
            vstore(panels, (row + CHUNK_SIZE) * D_HALF, y, full)
        packed = ahead
        return packed, maximum, peer_max

    @jit
    def _unpack_panels(
        self,
        raw,
        panels,
        valid,
        checked: Constexpr[bool],
        retained=None,
        store_panels: Constexpr[bool] = True,
        peer=None,
    ):
        full = create_mask(pattern="all")
        row_mask, _ = update_mask(SUPPORTED_HEAD_DIM, elem_bits=16)
        zero = vdups(0.0, dtypes.float32, mask=full)
        zeros = vdups(0, dtypes.uint16, mask=row_mask)
        magnitude = vdups(0x7FFF, dtypes.uint16, mask=row_mask)
        maximum = zeros
        peer_max = zeros
        safe0 = zero
        safe1 = zero
        # Raw Q/K occupy complete private tiles. Overlap the next 128
        # BF16 lanes with this row's maximum and promotion. The final
        # lookahead stays in the tile and never contributes to the check.
        packed = vload(raw, 0)
        # Issue adjacent BF16 loads in one VF iteration. Keep the lookahead local.
        groups = valid // 4
        for group in range(groups):
            for lane in range_constexpr(0, 4):
                row = group * 4 + lane
                packed, maximum, peer_max = self._unpack_panel_row(
                    raw,
                    panels,
                    row,
                    packed,
                    retained,
                    peer,
                    maximum,
                    peer_max,
                    magnitude,
                    full,
                    row_mask,
                    zeros,
                    checked,
                    store_panels,
                )
        for row in range(groups * 4, valid):
            packed, maximum, peer_max = self._unpack_panel_row(
                raw,
                panels,
                row,
                packed,
                retained,
                peer,
                maximum,
                peer_max,
                magnitude,
                full,
                row_mask,
                zeros,
                checked,
                store_panels,
            )
        if const_expr(checked):
            if const_expr(peer is not None):
                maximum = vmax(maximum, peer_max, mask=row_mask)
            low, high = vinterleave(zeros, maximum)
            x_max = vreinterpret(vreinterpret_lanes(low, dtypes.uint32), dtypes.float32)
            y_max = vreinterpret(
                vreinterpret_lanes(high, dtypes.uint32), dtypes.float32
            )
            # abs(beta * K * exp(shift)) <= 2 * 8 * exp(8) < 65504.
            limit = 8.0 if peer is not None and self.panel.coeff_beta else 64.0
            safe0 = vselect(
                vload(self.panel.flag, 0), zero, cond_mask=vles(x_max, limit, mask=full)
            )
            safe1 = vselect(
                vload(self.panel.flag, D_HALF),
                zero,
                cond_mask=vles(y_max, limit, mask=full),
            )
        return safe0, safe1

    @jit
    def _load_beta(self, gm_b, chunk):
        if const_expr(gm_b.dtype == dtypes.float32):
            mem_copy(self.beta, tile_slice(gm_b, (CHUNK_SIZE,), (chunk,)))
        else:
            mem_copy(
                self.shared.bf16_scalars.next_write(),
                tile_slice(gm_b, (CHUNK_SIZE,), (chunk,)),
            )
            self._convert_beta(self.shared.bf16_scalars.next_read())

    @jit
    def _convert_beta(self, source):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            value = vcast(
                vload_unpack(source, 0, unpack_mode=UnpackMode.B16_TO_B32),
                dtypes.float32,
                mask=full,
            )
            vstore(self.beta, 0, value, full)
            vmem_bar("vst_vld")

    @jit
    def _merge_peak(self, first, second, bound, row, full):
        # Track each 32-row half independently, including partial chunks.
        upper, _ = update_mask((row // (CHUNK_SIZE // 2)) * D_HALF, elem_bits=32)
        first = vselect(first, vmax(first, bound, mask=full), cond_mask=upper)
        second = vselect(vmax(second, bound, mask=full), second, cond_mask=upper)
        return first, second

    @jit
    def _peak_safe(self, bound, safe, zero, full):
        # Exact zero needs no relative precision. Avoid quantizing a whole
        # nonzero coefficient block close to the FP16 underflow range.
        peak = rr.vdup(rr.vreduce_max(bound, mask=full), mask=full)
        ok = vselect(safe, zero, cond_mask=vges(peak, 0.000244140625, mask=full))
        return vselect(safe, ok, cond_mask=rr.veqs(peak, 0.0, mask=full))

    @jit
    def _prepare_coefficients(
        self,
        coefficients,
        lower,
        scale: dtypes.float32,
        valid,
        raw_a=None,
        raw_l=None,
        beta_diagonal=None,
        masked_a: Constexpr[bool] = False,
        prescaled_a: Constexpr[bool] = False,
        gather_diag: Constexpr[bool] = False,
        half_panel: Constexpr[bool] = False,
    ):
        limit = 16.0 if half_panel else 1.0e12
        source_a = coefficients if raw_a is None else raw_a
        source_l = lower if raw_l is None else raw_l
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            # DSL dataflow needs a defined loop input even for the in-place
            # path. Only the checked path may read beta or publish flags.
            safe = zero
            diagonal = zero
            if const_expr(beta_diagonal is not None and gather_diag):
                # Read the unnegated Cube product before taking its strict
                # lower triangle. The resident UB tile is dense FP32, so the
                # 64 diagonal elements have offsets 0, 65, ..., 4095.
                active, _ = update_mask(valid, elem_bits=32)
                offsets = vmuls(
                    rr.varange(0, dtypes.int32), CHUNK_SIZE + 1, mask=active
                )
                diagonal = rr.vgather(
                    source_l, vreinterpret(offsets, dtypes.uint32), mask=active
                )
            if const_expr(raw_a is not None):
                safe = self.panel._check_beta(valid, full, zero)
            first_tail = 0
            first_peak = zero
            second_peak = zero
            if const_expr(
                raw_a is not None and masked_a and prescaled_a and gather_diag
            ):
                # The state producer has already scaled and masked A. Group
                # eight rows before merging their predicate into the beta
                # check. A rejected or unordered lane stays masked throughout.
                groups = valid // 8
                for group in drange(0, groups, 1, unroll=1):
                    passed = full
                    bound = zero
                    for lane in range_constexpr(0, 8):
                        index = group * 8 + lane
                        offset = index * CHUNK_SIZE
                        value_a = vload(source_a, offset)
                        raw_l_row = vload(source_l, offset)
                        lower_mask, _ = update_mask(index, elem_bits=32)
                        value_l = vmuls(raw_l_row, -1.0, mask=lower_mask)
                        abs_a = vabs(value_a, mask=full)
                        abs_l = vabs(value_l, mask=full)
                        ok = vles(abs_a, limit, mask=passed)
                        passed = vles(abs_l, limit, mask=ok)
                        if const_expr(half_panel):
                            bound = vmax(
                                bound, vmax(abs_a, abs_l, mask=full), mask=full
                            )
                        vstore(coefficients, offset, value_a, full)
                        vstore(lower, offset, value_l, full)
                    safe = vselect(safe, zero, cond_mask=passed)
                    if const_expr(half_panel):
                        first_peak, second_peak = self._merge_peak(
                            first_peak, second_peak, bound, group * 8, full
                        )
                first_tail = groups * 8
            for row in drange(first_tail, valid, 1, unroll=4):
                # Only the direct resident producer can supply a scaled triangle.
                a = vload(source_a, row * CHUNK_SIZE)
                if const_expr(not prescaled_a):
                    a = vmuls(a, scale, mask=full)
                raw_row = vload(source_l, row * CHUNK_SIZE)
                causal, _ = update_mask(row, elem_bits=32)
                if const_expr(beta_diagonal is not None and not gather_diag):
                    # The strict lower mask keeps all completed diagonal lanes.
                    # Lane row takes its last update from the unnegated product.
                    diagonal = vselect(diagonal, raw_row, cond_mask=causal)
                if const_expr(masked_a):
                    # The masked multiply zeros the diagonal and upper lanes.
                    lower_value = vmuls(raw_row, -1.0, mask=causal)
                else:
                    lower_value = vselect(
                        vneg(raw_row, mask=full), zero, cond_mask=causal
                    )
                if const_expr(raw_a is not None):
                    if const_expr(masked_a):
                        # Masked compares clear inactive lanes, so a failed
                        # coefficient cannot recover on the second compare.
                        abs_a = vabs(a, mask=full)
                        abs_l = vabs(lower_value, mask=full)
                        a_ok = vles(abs_a, limit, mask=full)
                        both = vles(abs_l, limit, mask=a_ok)
                        if const_expr(half_panel):
                            first_peak, second_peak = self._merge_peak(
                                first_peak,
                                second_peak,
                                vmax(abs_a, abs_l, mask=full),
                                row,
                                full,
                            )
                        safe = vselect(safe, zero, cond_mask=both)
                    else:
                        safe = self.panel._check_coefficients(
                            a, lower_value, row, safe, full, zero
                        )
                vstore(coefficients, row * CHUNK_SIZE, a, full)
                vstore(lower, row * CHUNK_SIZE, lower_value, full)
            if const_expr(beta_diagonal is not None):
                live, _ = update_mask(valid, elem_bits=32)
                vstore(beta_diagonal, 0, diagonal, live)
            if const_expr(raw_a is not None):
                if const_expr(half_panel):
                    safe = self._peak_safe(first_peak, safe, zero, full)
                    safe = self._peak_safe(second_peak, safe, zero, full)
                # Two independent 64-lane vectors fit in the existing flag row.
                vstore(self.panel.flag, 0, safe, full)
                vstore(self.panel.flag, D_HALF, safe, full)
            vmem_bar("vst_vld")

    @jit
    def _compute(
        self,
        query,
        key,
        gamma,
        coeff,
        lower,
        dgate,
        dbeta,
        valid,
        adjacent_decay: Constexpr[bool],
        pair_rows: Constexpr[bool] = False,
    ):
        # Keep history accumulation and diagonal finalization in separate VFs.
        # Their UB handoff bounds vector-register lifetimes on A6; a single
        # nested-loop VF is not qualified for this target's runtime yet.
        if valid < CHUNK_SIZE:
            self._direct_clear_tail(dgate, dbeta, valid)
        if const_expr(adjacent_decay):
            self._direct_prepare_decay(gamma, valid)
        # Start at row zero. Its history is empty and the diagonal uses
        # the same FP32 arithmetic as every other row. A full tile then
        # needs exactly 16 groups, with no leading or trailing singles.
        first_single = 0
        if const_expr(pair_rows and adjacent_decay):
            groups = valid // 4
            for group in range(groups):
                row = 4 * group
                self._direct_history_group(
                    query, key, gamma, coeff, lower, dgate, row, True
                )
                self._direct_finish_group(
                    query, key, coeff, dgate, dbeta, row, True, gamma
                )
            first_single = 4 * groups
            if first_single + 1 < valid:
                self._direct_history_group(
                    query, key, gamma, coeff, lower, dgate, first_single, False
                )
                self._direct_finish_group(
                    query, key, coeff, dgate, dbeta, first_single, False, gamma
                )
                first_single = first_single + 2
        for row in range(first_single, valid):
            self._direct_history_row(
                query, key, gamma, coeff, lower, dgate, row, adjacent_decay
            )
            self._direct_finish_row(query, key, coeff, dgate, dbeta, row)
        self._direct_finish_gate(key, dgate, valid)

    @jit
    def _direct_clear_tail(self, dgate, dbeta, valid):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for row in range(valid, CHUNK_SIZE):
                vstore(self.dq, row * D_HALF, zero, full)
                vstore(self.dk, row * D_HALF, zero, full)
                vstore(dgate, row * D_HALF, zero, full)
                vstore_first(dbeta, row, zero)
            vmem_bar("vst_vld")

    @jit
    def _direct_prepare_decay(self, gamma, valid):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            # Private gamma storage expires here. Descending conversion
            # reads each original adjacent pair before either is reused.
            for index in range(1, valid):
                row = valid - index
                step = vexp(
                    vsub(
                        vload(gamma, row * D_HALF),
                        vload(gamma, (row - 1) * D_HALF),
                        mask=full,
                    ),
                    mask=full,
                )
                vstore(gamma, row * D_HALF, step, full)
            vmem_bar("vst_vld")

    @jit
    def _direct_history_row(
        self,
        query,
        key,
        gamma,
        coeff,
        lower,
        dgate,
        row,
        adjacent_decay: Constexpr[bool],
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            qi = vload(query, row * D_HALF)
            ki = vload(key, row * D_HALF)
            gi = zero
            if const_expr(not adjacent_decay):
                gi = vload(gamma, row * D_HALF)
            bi = vload_broadcast(self.beta, row)
            bki = vmul(bi, ki, mask=full)
            dq = zero
            kr = zero
            weight = vdups(1.0, dtypes.float32, mask=full)
            for index in range(row):
                if const_expr(adjacent_decay):
                    col = row - 1 - index
                else:
                    col = index
                kj = vload(key, col * D_HALF)
                if const_expr(adjacent_decay):
                    # exp(G_i-G_j) = product(exp(G_t-G_(t-1)), t=j+1..i).
                    # Descending columns only multiply by bounded decays;
                    # no inverse exponential or gate-span split is needed.
                    weight = vmul(weight, vload(gamma, (col + 1) * D_HALF), mask=full)
                else:
                    weight = vexp(
                        vsub(gi, vload(gamma, col * D_HALF), mask=full), mask=full
                    )
                a = vload_broadcast(coeff, row * CHUNK_SIZE + col)
                lower_value = vload_broadcast(lower, row * CHUNK_SIZE + col)
                weighted_key = vmul(kj, weight, mask=full)
                column = vmula(vmul(lower_value, bki, mask=full), a, qi, mask=full)
                # The broadcast coefficients have no remaining readers.
                dq = vmadd(a, weighted_key, dq, mask=full)
                kr = vmadd(lower_value, weighted_key, kr, mask=full)
                kc = vmula(vload(self.dk, col * D_HALF), weight, column, mask=full)
                vstore(self.dk, col * D_HALF, kc, full)
            # Hand the two FP32 accumulators to the diagonal VF in this row's output slots.
            vstore(self.dq, row * D_HALF, dq, full)
            vstore(dgate, row * D_HALF, kr, full)
            vmem_bar("vst_vld")

    @jit
    def _direct_step(
        self, coeff, lower, row, col, q, bk, kj, step, weight, dq, kr, full, kc=None
    ):
        weight = vmul(weight, step, mask=full)
        a = vload_broadcast(coeff, row * CHUNK_SIZE + col)
        lval = vload_broadcast(lower, row * CHUNK_SIZE + col)
        wk = vmul(kj, weight, mask=full)
        # Accumulate into the dead column product. Both broadcasts
        # are still needed for the row updates below.
        column = vmula(vmul(lval, bk, mask=full), a, q, mask=full)
        # Within a group, the diagonal is still pending. Save those
        # columns without multiplying by their decay. The diagonal
        # will accumulate each with the same FP32 FMA as a single row.
        if const_expr(kc is None):
            term = column
        else:
            term = vmula(kc, weight, column, mask=full)
        # Match the FP32 multiply-add order used by a single row.
        dq = vmadd(a, wk, dq, mask=full)
        kr = vmadd(lval, wk, kr, mask=full)
        return weight, dq, kr, term

    @jit
    def _direct_history_group(
        self, query, key, gamma, coeff, lower, dgate, row, quad: Constexpr[bool]
    ):
        """Share each older K, decay and dk transaction across four rows or a final pair."""
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            one = vdups(1.0, dtypes.float32, mask=full)
            # Visit the strict triangle inside the group first, newest column first.
            # Delay six column updates until the diagonal. Adjacent
            # weights are already in gamma. The three longer products
            # fit in the unused upper halves of the saved column rows.
            q0 = vload(query, (row) * D_HALF)
            k0 = vload(key, (row) * D_HALF)
            bk0 = vmul(vload_broadcast(self.beta, row), k0, mask=full)
            w0 = one
            dq0 = zero
            kr0 = zero
            q1 = vload(query, (row + 1) * D_HALF)
            k1 = vload(key, (row + 1) * D_HALF)
            bk1 = vmul(vload_broadcast(self.beta, row + 1), k1, mask=full)
            w1, dq1, kr1, edge = self._direct_step(
                coeff,
                lower,
                row + 1,
                row,
                q1,
                bk1,
                k0,
                vload(gamma, (row + 1) * D_HALF),
                one,
                zero,
                zero,
                full,
            )
            vstore(self.dk, (row) * D_HALF, edge, full)
            w2 = one
            w3 = one
            dq2 = zero
            dq3 = zero
            kr2 = zero
            kr3 = zero
            q2 = zero
            q3 = zero
            bk2 = zero
            bk3 = zero
            if const_expr(quad):
                q2 = vload(query, (row + 2) * D_HALF)
                k2 = vload(key, (row + 2) * D_HALF)
                bk2 = vmul(vload_broadcast(self.beta, row + 2), k2, mask=full)
                w2, dq2, kr2, edge = self._direct_step(
                    coeff,
                    lower,
                    row + 2,
                    row + 1,
                    q2,
                    bk2,
                    k1,
                    vload(gamma, (row + 2) * D_HALF),
                    one,
                    zero,
                    zero,
                    full,
                )
                vstore(self.dk, (row + 1) * D_HALF, edge, full)
                w2, dq2, kr2, edge = self._direct_step(
                    coeff,
                    lower,
                    row + 2,
                    row,
                    q2,
                    bk2,
                    k0,
                    vload(gamma, (row + 1) * D_HALF),
                    w2,
                    dq2,
                    kr2,
                    full,
                )
                vstore(self.shared.fp32_rows[0], 0, edge, full)
                vstore(self.shared.fp32_rows[0], D_HALF, w2, full)
                q3 = vload(query, (row + 3) * D_HALF)
                k3 = vload(key, (row + 3) * D_HALF)
                bk3 = vmul(vload_broadcast(self.beta, row + 3), k3, mask=full)
                w3, dq3, kr3, edge = self._direct_step(
                    coeff,
                    lower,
                    row + 3,
                    row + 2,
                    q3,
                    bk3,
                    k2,
                    vload(gamma, (row + 3) * D_HALF),
                    one,
                    zero,
                    zero,
                    full,
                )
                vstore(self.dk, (row + 2) * D_HALF, edge, full)
                w3, dq3, kr3, edge = self._direct_step(
                    coeff,
                    lower,
                    row + 3,
                    row + 1,
                    q3,
                    bk3,
                    k1,
                    vload(gamma, (row + 2) * D_HALF),
                    w3,
                    dq3,
                    kr3,
                    full,
                )
                vstore(self.shared.fp32_rows[2], 0, edge, full)
                vstore(self.shared.fp32_rows[2], D_HALF, w3, full)
                w3, dq3, kr3, edge = self._direct_step(
                    coeff,
                    lower,
                    row + 3,
                    row,
                    q3,
                    bk3,
                    k0,
                    vload(gamma, (row + 1) * D_HALF),
                    w3,
                    dq3,
                    kr3,
                    full,
                )
                vstore(self.shared.fp32_rows[1], 0, edge, full)
                vstore(self.shared.fp32_rows[1], D_HALF, w3, full)
            for index in range(row):
                col = row - 1 - index
                kj = vload(key, col * D_HALF)
                step = vload(gamma, (col + 1) * D_HALF)
                kc = vload(self.dk, col * D_HALF)
                w0, dq0, kr0, kc = self._direct_step(
                    coeff, lower, row, col, q0, bk0, kj, step, w0, dq0, kr0, full, kc
                )
                w1, dq1, kr1, kc = self._direct_step(
                    coeff,
                    lower,
                    row + 1,
                    col,
                    q1,
                    bk1,
                    kj,
                    step,
                    w1,
                    dq1,
                    kr1,
                    full,
                    kc,
                )
                if const_expr(quad):
                    w2, dq2, kr2, kc = self._direct_step(
                        coeff,
                        lower,
                        row + 2,
                        col,
                        q2,
                        bk2,
                        kj,
                        step,
                        w2,
                        dq2,
                        kr2,
                        full,
                        kc,
                    )
                    w3, dq3, kr3, kc = self._direct_step(
                        coeff,
                        lower,
                        row + 3,
                        col,
                        q3,
                        bk3,
                        kj,
                        step,
                        w3,
                        dq3,
                        kr3,
                        full,
                        kc,
                    )
                vstore(self.dk, col * D_HALF, kc, full)
            vstore(self.dq, (row) * D_HALF, dq0, full)
            vstore(dgate, (row) * D_HALF, kr0, full)
            vstore(self.dq, (row + 1) * D_HALF, dq1, full)
            vstore(dgate, (row + 1) * D_HALF, kr1, full)
            if const_expr(quad):
                vstore(self.dq, (row + 2) * D_HALF, dq2, full)
                vstore(dgate, (row + 2) * D_HALF, kr2, full)
                vstore(self.dq, (row + 3) * D_HALF, dq3, full)
                vstore(dgate, (row + 3) * D_HALF, kr3, full)
            vmem_bar("vst_vld")

    @jit
    def _direct_finish_group(
        self, query, key, coeff, dgate, dbeta, row, quad: Constexpr[bool], gamma
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            # Each row consumes its own history and saved edges. No work
            # from a later row is read until the next history VF starts.
            if const_expr(quad):
                self._direct_diagonal(
                    query, key, coeff, dgate, dbeta, row, 3, full, gamma
                )
                self._direct_diagonal(
                    query, key, coeff, dgate, dbeta, row + 1, 2, full, gamma
                )
                self._direct_diagonal(
                    query, key, coeff, dgate, dbeta, row + 2, 1, full, gamma
                )
                self._direct_diagonal(query, key, coeff, dgate, dbeta, row + 3, 0, full)
            else:
                self._direct_diagonal(
                    query, key, coeff, dgate, dbeta, row, 1, full, gamma
                )
                self._direct_diagonal(query, key, coeff, dgate, dbeta, row + 1, 0, full)
            vmem_bar("vst_vld")

    @jit
    def _direct_finish_row(self, query, key, coeff, dgate, dbeta, row):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            self._direct_diagonal(query, key, coeff, dgate, dbeta, row, 0, full)
            vmem_bar("vst_vld")

    @jit
    def _direct_diagonal(
        self,
        query,
        key,
        coeff,
        dgate,
        dbeta,
        row,
        edges: Constexpr[int],
        full,
        gamma=None,
    ):
        qi = vload(query, row * D_HALF)
        ki = vload(key, row * D_HALF)
        bi = vload_broadcast(self.beta, row)
        dq = vload(self.dq, row * D_HALF)
        kr = vload(dgate, row * D_HALF)
        # Earlier rows cannot contribute to this diagonal key row.
        # Initialize it directly; the single end-of-row barrier also
        # publishes all earlier-column updates for the next row.
        diagonal = vload_broadcast(coeff, row * CHUNK_SIZE + row)
        dq = vadd(dq, vmul(diagonal, ki, mask=full), mask=full)
        diagonal_key = vmul(diagonal, qi, mask=full)
        db = vreduce_sum(vmul(ki, kr, mask=full), mask=full)
        krow = vmul(bi, kr, mask=full)
        dk = vadd(diagonal_key, krow, mask=full)
        if const_expr(edges > 0):
            dk = vmula(
                dk,
                vload(gamma, (row + 1) * D_HALF),
                vload(self.dk, row * D_HALF),
                mask=full,
            )
        if const_expr(edges == 3):
            dk = vmula(
                dk,
                vload(self.shared.fp32_rows[0], D_HALF),
                vload(self.shared.fp32_rows[0], 0),
                mask=full,
            )
            dk = vmula(
                dk,
                vload(self.shared.fp32_rows[1], D_HALF),
                vload(self.shared.fp32_rows[1], 0),
                mask=full,
            )
        if const_expr(edges == 2):
            dk = vmula(
                dk,
                vload(self.shared.fp32_rows[2], D_HALF),
                vload(self.shared.fp32_rows[2], 0),
                mask=full,
            )
        vstore(self.dq, row * D_HALF, dq, full)
        vstore(self.dk, row * D_HALF, dk, full)
        # Defer column gate contributions until all later rows arrive.
        dg = vadd(
            vmul(qi, dq, mask=full),
            vmuls(vmul(ki, krow, mask=full), 2.0, mask=full),
            mask=full,
        )
        vstore(dgate, row * D_HALF, dg, full)
        vstore_first(dbeta, row, db)

    @jit
    def _direct_finish_gate(self, key, dgate, valid):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for row in range(valid):
                if const_expr(key.dtype == dtypes.float32):
                    ki = vload(key, row * D_HALF)
                else:
                    ki = vcast(
                        vload_unpack(
                            key, row * D_HALF, unpack_mode=UnpackMode.B16_TO_B32
                        ),
                        dtypes.float32,
                        mask=full,
                    )
                dg = vsub(
                    vload(dgate, row * D_HALF),
                    vmul(ki, vload(self.dk, row * D_HALF), mask=full),
                    mask=full,
                )
                vstore(dgate, row * D_HALF, dg, full)
            vmem_bar("vst_vld")

    @jit
    def _sum_beta(self, partial, output):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            vstore(
                output,
                0,
                vadd(vload(partial, 0), vload(partial, CHUNK_SIZE), mask=full),
                full,
            )


class CenteredCausalMatmul:
    """Compute centered causal products with one FP16 or two BF16 planes."""

    def __init__(self, shared, pipeline=False, staged=False):
        self.pipeline = pipeline
        packed = pipeline and shared.causal_pack is not None
        # In the staged chunk epilogue a single FP16 product loses small
        # contributions to dA_log. Keep the compensated BF16 products and
        # their padded NZ storage, including on partially filled chunks.
        self.coeff_beta = packed and not staged
        # Staged scans reuse the WY result buffer for both causal panels.
        # Publish the decision through GM so Cube and Vector join before
        # the first row and again before the next chunk rebinds the buffer.
        self.local_decision = self.coeff_beta and is_aiv is not None
        self.shared = shared
        # One extra 32-byte block per NZ plane breaks the 4 KiB pitch of
        # the eight-block vector stores. High and pair must share a pitch.
        self.padded_pair = None
        self.padded_high = None
        if packed:
            self.padded_pair = self._padded_nz_view(shared.causal_pack, 2 * D_HALF)
            self.padded_high = self._padded_nz_view(shared.causal_pack, D_HALF)
        self.centers = shared.fp32_rows[13]
        # Keep the optional scalar AIV read off the beta DMA buffer.
        if self.local_decision:
            self.flag = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM))
            )
        else:
            self.flag = shared.fp32_rows[12]
        self.dq = shared.wy_diagonal_residual[0]
        self.dk = shared.wy_diagonal_residual[1]
        self.beta = shared.beta_tile
        # Duplicate high coefficients along K and stack Q/beta*K features.
        # The three high/low feature pairs share the same physical resource.
        # One physical resource also shares the automatic synchronization ID.
        # Each byte view below has compact NZ storage and a disjoint range.
        pool = Buffer(
            MemLoc.L1, dtypes.uint8, make_layout((96 * 1024,)), data_format="nd"
        )
        self.coeff_high = self._l1_view(pool, 2 * CHUNK_SIZE, 0, 2 * CHUNK_SIZE)
        self.coeff_first = self._l1_view(pool, 2 * CHUNK_SIZE, 0)
        self.coeff_low = self._l1_view(pool, 2 * CHUNK_SIZE, 32 * 1024)
        # The last two column blocks are the repeated high tile
        # and the low correction. Both originate from one NZ image.
        self.coeff_pair = self._l1_view(pool, 2 * CHUNK_SIZE, 16 * 1024, 2 * CHUNK_SIZE)
        # WY owns these 16 KiB until the inverse chain is drained. The dW
        # tile shares the coefficient channel with the two weighted operands.
        self.wy_dw = self._l1_view(pool, CHUNK_SIZE, 32 * 1024, SUPPORTED_HEAD_DIM)
        self.features = tuple(
            self._l1_view(pool, 2 * CHUNK_SIZE, (48 + 16 * i) * 1024) for i in range(3)
        )
        if self.coeff_beta:
            # Use the same parent buffers and publication channels as the
            # compensated path. Only the resident, range-checked pair uses FP16.
            self.half_pair = self._padded_nz_view(
                shared.causal_pack, D_HALF, dtypes.float16
            )
            # Rotate consecutive NZ planes by one 32-byte bank block.
            # Four 64-row FP16 planes and three pads fit the 16 KiB dK slot.
            self.half_key = self._padded_nz_view(
                self.dk, D_HALF, dtypes.float16, rows=CHUNK_SIZE
            )
            self.half_coeff = self._l1_view(
                pool, 2 * CHUNK_SIZE, 16 * 1024, dtype=dtypes.float16
            )
            self.row_key = self._l1_view(
                pool, CHUNK_SIZE, 48 * 1024, dtype=dtypes.float16
            )
            self.columns = self._l1_view(
                pool, 2 * CHUNK_SIZE, 64 * 1024, dtype=dtypes.float16
            )
        # Adjacent high and low NZ images have equal row strides.
        # Concatenating along N lets MTE3 publish both in one transfer.
        self.column_pair = self._l1_view(pool, 2 * CHUNK_SIZE, 64 * 1024, 2 * D_HALF)
        if self.local_decision:
            # Preserve [16,32) KiB on center reuse. Publish the unused copy
            # to [32,48) KiB after the WY chain has retired.
            self.pair_slots = self._l1_view(
                pool, 2 * CHUNK_SIZE, 16 * 1024, 2 * D_HALF, dtype=dtypes.float16
            )
        # Give FIXPIPE its own ownership channel. The shared chunk pool remains
        # AIV-owned when its many subviews are reused by the public epilogues.
        self.result = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((3 * CHUNK_SIZE, D_HALF))
        )

    def _l1_view(self, source, rows, offset, columns=D_HALF, dtype=dtypes.bfloat16):
        return from_tensor(
            source,
            dtype=dtype,
            data_format="nz",
            offset=offset,
            layout=make_layout((rows, columns)),
            physical_layout=make_layout((columns // 16, rows // 16, 16, 16)),
        )

    @jit
    def _convert_qk(self, raw_q, raw_k, q, k):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for row in range(CHUNK_SIZE):
                qr = vcast(
                    vload_unpack(
                        raw_q, row * D_HALF, unpack_mode=UnpackMode.B16_TO_B32
                    ),
                    dtypes.float32,
                    mask=full,
                )
                kr = vcast(
                    vload_unpack(
                        raw_k,
                        row * raw_k.physical_layout.stride[0],
                        unpack_mode=UnpackMode.B16_TO_B32,
                    ),
                    dtypes.float32,
                    mask=full,
                )
                vstore(q, row * D_HALF, qr, full)
                vstore(k, row * D_HALF, kr, full)
            vmem_bar("vst_vld")

    @jit
    def run(
        self,
        query,
        key,
        gamma,
        coeff,
        lower,
        dgate,
        dbeta,
        gm_flags,
        chunk,
        feature,
        valid,
        next_panel=None,
        next_qk=None,
        raw_input=None,
        raw_query=None,
        share_coeff: Constexpr[bool] = False,
        decision_bits: dtypes.int32 = 0,
        cube_beta: dtypes.int64 = 0,
    ):
        flag_row = feature
        flag_col = 0
        center_offset = 0
        if const_expr(next_panel is not None):
            # One AIV owns both 64-feature panels. One aligned transaction
            # publishes two independent predicates, even if panel 0 fails.
            flag_row = 0
            flag_col = feature
            center_offset = feature * D_HALF
        ready = dtypes.int32(0)
        if const_expr(share_coeff):
            # FP32 1, 2, 3, 4 have increasing positive signed bit patterns.
            if feature == 0:
                ready = dtypes.int32(decision_bits >= 1073741824)
            else:
                ready = dtypes.int32(
                    decision_bits == 1065353216 or decision_bits >= 1077936128
                )
        else:
            if const_expr(next_panel is None) or feature == 0:
                self._publish_range(
                    query,
                    key,
                    gamma,
                    coeff,
                    lower,
                    valid,
                    gm_flags,
                    chunk,
                    flag_row,
                    next_panel,
                    prepared=next_panel is not None and raw_query is not None,
                )
                _sync_cube_vector_handoff(0)
            # Bypass scalar caches when the per-core scratch is reused next chunk.
            flag_bits = from_tensor(
                gm_flags, dtype=dtypes.int32, layout=make_layout(gm_flags.shape)
            )
            if (
                load_bypass(flag_bits.ptr((chunk * CHUNK_SIZE + flag_row, flag_col)))
                == 1065353216
            ):
                ready = 1
        fixed = share_coeff and self.local_decision
        # Both panels have passed the same FP16 operand guards before selection.
        compact = share_coeff and self.coeff_beta
        prepacked = valid == CHUNK_SIZE and decision_bits == 1082130432
        if const_expr(compact):
            # 3.0 and 4.0 mean that both private checks passed.
            prepacked = decision_bits >= 1077936128
        if const_expr(fixed) or ready:
            # A rejected panel still owns one complete sequence of cross-core
            # transfers. Feed it zeros and preserve K/gamma for direct replay.
            work = from_tensor(
                self.shared.value_gradient.next_write(),
                layout=make_layout((2 * CHUNK_SIZE, D_HALF)),
            )
            if const_expr(fixed):
                slot = dtypes.int64(0)
                if feature == 1 and valid == CHUNK_SIZE and decision_bits == 1082130432:
                    center_offset = 0
                    slot = dtypes.int64(1)
                elif ready:
                    self._pack_checked_coefficients(
                        coeff, lower, valid, center_offset, cube_beta
                    )
                else:
                    self._zero_rejected_features(self.half_pair)
                # AIC always reads the first image. Slot selection is local
                # to the AIV and never changes the L1 publication count.
                mem_copy(
                    tile_slice(self.pair_slots, (2 * CHUNK_SIZE, D_HALF), (0, slot)),
                    self.half_pair,
                )
            elif (
                const_expr(not share_coeff)
                or feature == 0
                or valid != CHUNK_SIZE
                or decision_bits != 1082130432
            ):
                if const_expr(compact):
                    self._pack_checked_coefficients(
                        coeff, lower, valid, center_offset, cube_beta
                    )
                    mem_copy(self.half_coeff, self.half_pair)
                else:
                    self._publish_coefficients(
                        coeff, lower, work, valid, next_panel is not None, center_offset
                    )
            else:
                # The first center and coefficient image serve both panels.
                center_offset = 0
            # The last coefficient panel has retired the lower
            # triangle. Its 16 KiB can hold the raw gate through
            # the remaining row and column products.
            if const_expr(
                self.pipeline and next_panel is not None and raw_input is not None
            ):
                if (
                    ready
                    and feature == 1
                    and (valid == CHUNK_SIZE or raw_input[3])
                    and raw_input[2]
                ):
                    raw = from_tensor(
                        lower,
                        dtype=dtypes.bfloat16,
                        layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
                    )
                    source = _full_token_tile(
                        raw_input[0], raw_input[1], SUPPORTED_HEAD_DIM
                    )
                    mem_copy(raw[:valid, None], source[:valid, None])
            # Once range selection accepts this panel, the retained BF16
            # tile supplies Q exactly. The FP32 query slot can keep exp(+s).
            panel_q = None
            if const_expr(
                self.pipeline and next_panel is not None and raw_query is not None
            ):
                panel_q = tile_slice(raw_query, (CHUNK_SIZE, D_HALF), (0, feature))
                if const_expr(share_coeff):
                    forward = query
                    inverse = gamma
                    # Both accepted FP16 panels share the key slot even
                    # if their coefficient images use independent centers.
                    if const_expr(fixed) and ready == 0:
                        self._zero_rejected_features(self.half_key, query)
                    elif feature == 0 or not prepacked:
                        if const_expr(compact):
                            self._pack_half_keys(
                                query, key, gamma, valid, center_offset
                            )
                        else:
                            self._publish_features(
                                query,
                                key,
                                gamma,
                                valid,
                                center_offset,
                                stream_key=True,
                                pack_only=True,
                            )
                    if const_expr(compact):
                        mem_copy(self.row_key, self.half_key)
                    else:
                        mem_copy(
                            self.features[0], self._nz_view(self.dk, 2 * CHUNK_SIZE)
                        )
                else:
                    forward, inverse = self._publish_features(
                        query, key, gamma, valid, center_offset, stream_key=True
                    )
            else:
                forward, inverse = self._publish_features(
                    query, key, gamma, valid, center_offset
                )
            # The pipelined path publishes both operands on one L1 channel.
            # Its release/receive events already precede the first row MMA.
            if const_expr(not self.pipeline):
                _sync_cube_vector_handoff(0)
            rows = _cube_ring(
                MemLoc.L0C,
                dtypes.float32,
                make_layout((2 * CHUNK_SIZE, D_HALF)),
                depth=1,
            )
            total = rows.next_write()
            if const_expr(compact):
                self._mma_compact_rows(total)
            else:
                # Whole K=128 operands fuse high*high and high*low. The low
                # coefficient correction remains a separate K=64 accumulation.
                self._mma_rows(total, self.coeff_high, self.features[0], True)
                key_high = tile_slice(self.features[0], (CHUNK_SIZE, D_HALF), (0, 0))
                self._mma_rows(total, self.coeff_low, key_high, False, slot=1)
            row_result = tile_slice(self.result, (2 * CHUNK_SIZE, D_HALF), (0, 0))
            column_result = tile_slice(self.result, (CHUNK_SIZE, D_HALF), (2, 0))
            mem_copy(row_result, rows.next_read())
            if const_expr(compact):
                # Keep both MTE3 publications outside the data-dependent
                # selection. A rejected local panel always sends zeros.
                if const_expr(fixed) and ready == 0:
                    self._zero_rejected_features(self.half_pair)
                elif cube_beta:
                    self._pack_half_columns(query, key, forward, valid, panel_q, True)
                else:
                    self._pack_half_columns(query, key, forward, valid, panel_q, False)
                mem_copy(self.columns, self.half_pair)
            elif const_expr(self.pipeline):
                self._publish_columns(query, key, forward, valid, panel_q)
            if const_expr(next_qk is not None):
                if feature == 0 and valid == CHUNK_SIZE:
                    q_slot, k_slot, gm_q, gm_k = next_qk
                    shape = (CHUNK_SIZE, D_HALF)
                    mem_copy(q_slot, tile_slice(gm_q, shape, (chunk, 1)))
                    if const_expr(k_slot is not None):
                        mem_copy(k_slot, tile_slice(gm_k, shape, (chunk, 1)))
            columns = _cube_ring(
                MemLoc.L0C,
                dtypes.float32,
                make_layout((CHUNK_SIZE, D_HALF)),
                depth=1,
                _slot=1,
            )
            total = columns.next_write()
            if const_expr(compact):
                self._mma_compact_columns(total)
            else:
                self._mma_columns(total)
            row_dk = self.dk
            if const_expr(share_coeff):
                # Keep dK and dGate separate from the inverse K slot used
                # to prepare the second feature panel.
                row_dk = tile_slice(work, (CHUNK_SIZE, D_HALF), (0, 0))
                if feature == 0 and prepacked:
                    if const_expr(compact):
                        # Retain the exact center used by the upcoming
                        # coefficient pass, including an independent tail.
                        next_center = dtypes.int64(D_HALF)
                        if valid == CHUNK_SIZE and decision_bits == 1082130432:
                            next_center = dtypes.int64(0)
                        self._pack_half_keys(
                            next_panel[0],
                            next_panel[1],
                            next_panel[2],
                            valid,
                            next_center,
                        )
                    else:
                        self._publish_features(
                            next_panel[0],
                            next_panel[1],
                            next_panel[2],
                            valid,
                            0,
                            stream_key=True,
                            pack_only=True,
                        )
            if const_expr(self.pipeline):
                # Only the row FIXPIPE and the forward pack feed this VF.
                # The column MMA does not consume the UB forward cache.
                if cube_beta:
                    self._combine(
                        query,
                        key,
                        gamma,
                        coeff,
                        row_result,
                        dgate,
                        None,
                        valid,
                        cached_forward=forward,
                        rows_only=True,
                        reuse_query=next_panel is not None,
                        panel_q=panel_q,
                        row_dk=row_dk,
                        folded=compact,
                        half_panel=compact,
                    )
                else:
                    self._combine(
                        query,
                        key,
                        gamma,
                        coeff,
                        row_result,
                        dgate,
                        dbeta,
                        valid,
                        cached_forward=forward,
                        rows_only=True,
                        reuse_query=next_panel is not None,
                        panel_q=panel_q,
                        row_dk=row_dk,
                        half_panel=compact,
                    )
            mem_copy(column_result, columns.next_read())
            # The pipelined epilogue only needs the FIXPIPE events.
            if const_expr(not self.pipeline):
                _sync_cube_vector_handoff(0)
            if const_expr(self.pipeline):
                self._finish_columns(
                    key,
                    inverse,
                    column_result,
                    dgate,
                    valid,
                    reuse_panel=next_panel is not None,
                    write_result=ready if fixed else None,
                    row_dk=row_dk,
                    half_panel=compact,
                )
            else:
                self._combine(
                    query,
                    key,
                    gamma,
                    coeff,
                    row_result,
                    dgate,
                    dbeta,
                    valid,
                    column_result=column_result,
                    cached_forward=forward,
                    cached_inverse=inverse,
                )
        return ready

    @jit
    def _publish_range(
        self,
        query,
        key,
        gamma,
        coeff,
        lower,
        valid,
        gm_flags,
        chunk,
        feature,
        next_panel=None,
        prepared: Constexpr[bool] = False,
    ):
        # The retained path checked each operand in the VF that produced it.
        # Keep a single aligned publication and the original Cube rendezvous.
        if const_expr(not prepared):
            self._check_range(query, key, gamma, coeff, lower, valid, next_panel)
        flag_block = (1, 8)
        mem_copy(
            tile_slice(gm_flags, flag_block, (chunk * CHUNK_SIZE + feature, 0)),
            tile_slice(self.flag, flag_block, (0, 0)),
        )

    @jit
    def _check_gate(self, g, center, index, previous, safe, full, zero):
        vstore_first(self.centers, index, center)
        spread = vles(vabs_sub(g, center, mask=full), 8.0, mask=full)
        # A masked-off or unordered comparison writes a false predicate.
        both = vle(g, previous, mask=spread)
        return vselect(safe, zero, cond_mask=both)

    @jit
    def _check_beta(self, valid, full, zero):
        live, _ = update_mask(valid, elem_bits=32)
        beta = vselect(vload(self.beta, 0), zero, cond_mask=live)
        one = vdups(1.0, dtypes.float32, mask=full)
        return vselect(one, zero, cond_mask=vles(vabs(beta, mask=full), 2.0, mask=full))

    @jit
    def _check_coefficients(self, a, lower, row, safe, full, zero):
        causal, _ = update_mask(row + 1, elem_bits=32)
        active = vselect(a, zero, cond_mask=causal)
        safe = vselect(
            safe, zero, cond_mask=vles(vabs(active, mask=full), 1.0e12, mask=full)
        )
        return vselect(
            safe, zero, cond_mask=vles(vabs(lower, mask=full), 1.0e12, mask=full)
        )

    @jit
    def _check_feature_row(
        self, query, key, gamma, row, previous, safe, full, zero, panel: Constexpr[int]
    ):
        offset = row * D_HALF
        g = vload(gamma, offset)
        safe = self._check_gate(
            g,
            vload_broadcast(gamma, offset),
            panel * D_HALF + row,
            previous,
            safe,
            full,
            zero,
        )
        for source in (query, key):
            safe = vselect(
                safe,
                zero,
                cond_mask=vles(vabs(vload(source, offset), mask=full), 64.0, mask=full),
            )
        return g, safe

    @jit
    def _check_range(self, query, key, gamma, coeff, lower, valid, next_panel=None):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            safe = vdups(1.0, dtypes.float32, mask=full)
            safe0 = safe
            vstore(self.centers, 0, zero, full)
            previous = vload(gamma, 0)
            safe1 = safe
            previous1 = previous
            q1, k1, g1 = query, key, gamma
            if const_expr(next_panel is not None):
                q1, k1, g1 = next_panel
                previous1 = vload(g1, 0)
                vstore(self.centers, D_HALF, zero, full)
            # Every active beta participates in both panels. Their final
            # reductions need a single pass over the 64-element beta tile.
            safe = self._check_beta(valid, full, zero)
            for row in range(valid):
                previous, safe0 = self._check_feature_row(
                    query, key, gamma, row, previous, safe0, full, zero, 0
                )
                if const_expr(next_panel is not None):
                    previous1, safe1 = self._check_feature_row(
                        q1, k1, g1, row, previous1, safe1, full, zero, 1
                    )
                # Both panels use the same coefficients.
                offset = row * D_HALF
                safe = self._check_coefficients(
                    vload(coeff, offset), vload(lower, offset), row, safe, full, zero
                )
            vstore_first(
                self.flag, 0, vreduce_min(vmul(safe, safe0, mask=full), mask=full)
            )
            if const_expr(next_panel is not None):
                vstore_first(
                    self.flag, 1, vreduce_min(vmul(safe, safe1, mask=full), mask=full)
                )
            vmem_bar("vst_vld")

    @jit
    def _split_store(
        self,
        destination,
        row,
        value,
        packed_mask,
        stack_rows: Constexpr[bool] = False,
    ):
        full = create_mask(pattern="all")
        upper, diff = _split_bf16_odd(value, full, round_rn=True)
        self._store_residual(
            destination, row, upper, diff, full, packed_mask, stack_rows
        )

    @jit
    def _store_residual(
        self,
        destination,
        row,
        upper,
        diff,
        full,
        packed_mask,
        stack_rows: Constexpr[bool],
    ):
        residual = vcast(
            diff,
            dtypes.bfloat16,
            mask=full,
            rounding=RoundingMode.RN,
            reg_layout=RegLayout.ONE,
        )
        # Each pair of BF16 lanes holds an FP32 expansion in-place.
        # Both parts are now in odd lanes, including signed zero.
        if const_expr(stack_rows):
            # K is stacked along the reduction axis. Each 64-lane store
            # uses the lower half of the corresponding compressed register.
            high = self._pack_odd(upper, upper)
            low = self._pack_odd(residual, residual)
            self._store_bf16(destination, row, high, packed_mask)
            self._store_bf16(destination, row + CHUNK_SIZE, low, packed_mask)
        else:
            packed = self._pack_odd(upper, residual)
            self._store_bf16(destination, row, packed, packed_mask)

    @jit
    def _pack_odd(self, high, low):
        _, packed = vdeinterleave(
            vreinterpret(high, dtypes.uint16), vreinterpret(low, dtypes.uint16)
        )
        return vreinterpret(packed, dtypes.bfloat16)

    @jit
    def _store_bf16(self, destination, row, packed, packed_mask):
        vstore_strided(
            destination,
            row * 16,
            packed,
            packed_mask,
            block_stride=destination.physical_layout.stride[0] // 16,
            repeat_stride=0,
        )

    def _padded_nz_view(
        self, source, columns, dtype=dtypes.bfloat16, rows=2 * CHUNK_SIZE
    ):
        return from_tensor(
            source,
            dtype=dtype,
            data_format="nz",
            layout=make_layout((rows, columns)),
            physical_layout=make_layout(
                (columns // 16, rows // 16, 16, 16),
                stride=((rows + 1) * 16, 256, 16, 1),
            ),
        )

    def _nz_view(self, source, rows, columns=D_HALF, offset=0, dtype=dtypes.bfloat16):
        # Write NZ bytes explicitly into this dead reservation.
        return from_tensor(
            source,
            dtype=dtype,
            data_format="nz",
            offset=offset,
            layout=make_layout((rows, columns)),
            physical_layout=make_layout((columns // 16, rows // 16, 16, 16)),
        )

    @jit
    def _store_half(self, dest, row, value, full, packed_mask):
        # The RN cast writes even lanes. Compress them before storing
        # four 32-byte NZ blocks at the physical pitch of this view.
        half = vcast(value, dtypes.float16, mask=full, rounding=RoundingMode.RN)
        packed, _ = vdeinterleave(half, half)
        self._store_bf16(dest, row, packed, packed_mask)

    @jit
    def _round_half(self, value, full):
        half = vcast(value, dtypes.float16, mask=full, rounding=RoundingMode.RN)
        return vcast(half, dtypes.float32, mask=full)

    @jit
    def _pack_checked_coefficients(self, coeff, lower, valid, center_offset, cube_beta):
        if cube_beta:
            self._pack_half_coefficients(coeff, lower, valid, center_offset, True)
        else:
            self._pack_half_coefficients(coeff, lower, valid, center_offset, False)

    @jit
    def _pack_half_coefficients(
        self, coeff, lower, valid, center_offset, folded: Constexpr[bool]
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            packed_mask, _ = update_mask(D_HALF, elem_bits=16)
            centers = vload(self.centers, center_offset)
            for row in drange(0, valid, 1, unroll=4):
                a, b = self._weighted_pair(
                    coeff, lower, centers, center_offset, row, full, folded
                )
                self._store_half(self.half_pair, row, a, full, packed_mask)
                self._store_half(self.half_pair, CHUNK_SIZE + row, b, full, packed_mask)
            pad = vdups(0.0, dtypes.float16, mask=packed_mask)
            for row in range(valid, CHUNK_SIZE):
                self._pad_column_row(self.half_pair, row, pad, packed_mask)
            vmem_bar("vst_vld")

    @jit
    def _pack_half_keys(self, query, key, gamma, valid, center_offset):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            packed_mask, _ = update_mask(D_HALF, elem_bits=16)
            for row in drange(0, valid, 1, unroll=4):
                forward, inverse, raw = self._inverse_inputs(
                    key, gamma, row, center_offset, full
                )
                self._store_half(
                    self.half_key, row, vmul(raw, inverse, mask=full), full, packed_mask
                )
                vstore(query, row * D_HALF, forward, full)
                vstore(gamma, row * D_HALF, inverse, full)
            pad = vdups(0.0, dtypes.float16, mask=packed_mask)
            # Cube still reads the padded NZ tile. The FP32 scales feed
            # only the active rows of the vector epilogues.
            for row in range(valid, CHUNK_SIZE):
                self._store_bf16(self.half_key, row, pad, packed_mask)
            vmem_bar("vst_vld")

    @jit
    def _pack_half_columns(
        self, query, key, forward, valid, panel_q, folded: Constexpr[bool]
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            packed_mask, _ = update_mask(D_HALF, elem_bits=16)
            for row in drange(0, valid, 1, unroll=4):
                offset = row * D_HALF
                q, bk = self._column_values(
                    query,
                    vload(key, offset),
                    vload(forward, offset),
                    row,
                    panel_q,
                    folded,
                )
                self._store_half(self.half_pair, row, q, full, packed_mask)
                self._store_half(
                    self.half_pair, CHUNK_SIZE + row, bk, full, packed_mask
                )
            pad = vdups(0.0, dtypes.float16, mask=packed_mask)
            for row in range(valid, CHUNK_SIZE):
                self._pad_column_row(self.half_pair, row, pad, packed_mask)
            vmem_bar("vst_vld")

    @jit
    def _weighted_pair(
        self,
        coeff,
        lower,
        centers,
        center_offset,
        row,
        full,
        folded: Constexpr[bool],
    ):
        triangle, _ = update_mask(row, elem_bits=32)
        # Exclude the diagonal and the upper half before evaluating exp.
        center = vload_broadcast(self.centers, center_offset + row)
        # The diagonal is added separately in FP32 after the two MMADs.
        weight = vexp_sub(center, centers, mask=triangle)
        a = vmul(vload(coeff, row * CHUNK_SIZE), weight, mask=triangle)
        b = vmul(vload(lower, row * CHUNK_SIZE), weight, mask=triangle)
        if const_expr(folded):
            # The same centered L serves L @ K- and L.T @ K+. Replace
            # L by diag(beta) @ L before both compensated products. Keep
            # the strict triangle and the direct fallback source intact.
            b = vmul(b, vload_broadcast(self.beta, row), mask=full)
        return a, b

    @jit
    def _publish_coefficients(
        self,
        coeff,
        lower,
        work,
        valid,
        separate_lower: Constexpr[bool],
        center_offset=0,
        pack_only: Constexpr[bool] = False,
        folded: Constexpr[bool] = False,
    ):
        saved_lower = lower
        if const_expr(not separate_lower):
            # The high NZ image overwrites lower when it shares work.
            saved_lower = from_tensor(
                self.dq, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE))
            )
            mem_copy(saved_lower, lower)
        # Keep both planes in a single 32 KiB UB tile. The high
        # plane is consumed twice by the fused row product.
        high = self._nz_view(
            tile_slice(work, (CHUNK_SIZE, D_HALF), (0, 0)), 2 * CHUNK_SIZE
        )
        pair = self._nz_view(work, 2 * CHUNK_SIZE, 2 * D_HALF)
        if const_expr(self.padded_pair is not None):
            high = self.padded_high
            pair = self.padded_pair
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            centers = vload(self.centers, center_offset)
            packed_mask, _ = update_mask(2 * D_HALF, elem_bits=16)
            # Seed the staggered pair with strict row zero. A high cast
            # and its residual subtraction on row i-1 now overlap exp
            # for row i and the packed stores for row i-2.
            a_hi = vdups(0.0, dtypes.bfloat16, mask=packed_mask)
            b_hi = a_hi
            a_diff = zero
            b_diff = zero
            a1, b1 = self._weighted_pair(
                coeff, saved_lower, centers, center_offset, 1, full, folded
            )
            for row in drange(2, valid, 1, unroll=4):
                a_lo, b_lo = self._residual_pair(a_diff, b_diff, full)
                self._emit_pair(pair, row - 2, a_hi, b_hi, a_lo, b_lo, packed_mask)
                a_hi, a_diff = _split_bf16_odd(a1, full, round_rn=True)
                b_hi, b_diff = _split_bf16_odd(b1, full, round_rn=True)
                a1, b1 = self._weighted_pair(
                    coeff, saved_lower, centers, center_offset, row, full, folded
                )
            last_a, last_b = self._residual_pair(a_diff, b_diff, full)
            self._emit_pair(pair, valid - 2, a_hi, b_hi, last_a, last_b, packed_mask)
            self._split_store(pair, valid - 1, a1, packed_mask)
            self._split_store(pair, CHUNK_SIZE + valid - 1, b1, packed_mask)
            # Cube consumes complete NZ images. Do not touch uninitialized
            # FP32 rows or evaluate exp on any padding, even for a short tile.
            pad = vdups(0.0, dtypes.bfloat16, mask=packed_mask)
            for row in range(valid, CHUNK_SIZE):
                self._store_bf16(pair, row, pad, packed_mask)
                self._store_bf16(pair, CHUNK_SIZE + row, pad, packed_mask)
            vmem_bar("vst_vld")
        if const_expr(not pack_only):
            mem_copy(self.coeff_first, high)
            mem_copy(self.coeff_pair, pair)

    @jit
    def _zero_rejected_features(self, destination, forward=None):
        # Consume both FIXPIPE products even on rejection. Initialize only
        # dead scratch. The direct recurrence still needs the original K/G.
        with vf(mode="simd"):
            active, _ = update_mask(D_HALF, elem_bits=16)
            zero = vdups(0.0, dtypes.float16, mask=active)
            full = create_mask(pattern="all")
            one = vdups(1.0, dtypes.float32, mask=full)
            for row in drange(0, CHUNK_SIZE, 1, unroll=4):
                if const_expr(forward is not None):
                    self._store_bf16(destination, row, zero, active)
                    vstore(forward, row * D_HALF, one, full)
                else:
                    self._pad_column_row(destination, row, zero, active)
            vmem_bar("vst_vld")

    @jit
    def _inverse_inputs(self, key, gamma, row, center_offset, full):
        offset = row * D_HALF
        g = vload(gamma, offset)
        center = vload_broadcast(self.centers, center_offset + row)
        forward = vexp_sub(g, center, mask=full)
        inverse = vexp_sub(center, g, mask=full)
        return forward, inverse, vload(key, offset)

    @jit
    def _publish_features(
        self,
        query,
        key,
        gamma,
        valid,
        center_offset=0,
        stream_key: Constexpr[bool] = False,
        pack_only: Constexpr[bool] = False,
        compact: Constexpr[bool] = False,
    ):
        # In staged, publish only the row operand before the existing handoff.
        # Both exponentials stay live in UB for the column pack and epilogue.
        packed = from_tensor(
            self.shared.value_gradient.next_write(),
            dtype=dtypes.bfloat16,
            layout=make_layout((6 * CHUNK_SIZE, D_HALF)),
        )
        # Bind the loop inputs even when column packing is deferred.
        pair = None
        if const_expr(not self.pipeline):
            pair = self._nz_view(
                packed,
                2 * CHUNK_SIZE,
                2 * D_HALF,
                offset=2 * CHUNK_SIZE * D_HALF * BF16_ELEMENT_BYTES,
            )
        # Packing K in its own slot lets its VF overlap the coefficient
        # publish. MTE3 also releases the column scratch independently.
        if const_expr(compact):
            inverse_key = self._nz_view(self.dk, CHUNK_SIZE, 2 * D_HALF)
            forward_cache = query
        elif const_expr(stream_key):
            inverse_key = self._nz_view(self.dk, 2 * CHUNK_SIZE)
            forward_cache = query
        else:
            inverse_key = self._nz_view(
                tile_slice(packed, (2 * CHUNK_SIZE, D_HALF), (0, 0)), 2 * CHUNK_SIZE
            )
            forward_cache = from_tensor(
                self.dk, layout=make_layout((CHUNK_SIZE, D_HALF))
            )
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            width = 2 * D_HALF if compact else D_HALF
            packed_mask, _ = update_mask(width, elem_bits=16)
            pair_mask = packed_mask
            if const_expr(not self.pipeline):
                pair_mask, _ = update_mask(2 * D_HALF, elem_bits=16)
            # Cube only takes panels with at least 16 live rows. Stagger
            # exp on row i, K*inverse and RN on i-1 and the low cast and
            # NZ store on i-2. No exponential reads a retired gamma row.
            forward0, inverse0, raw0 = self._inverse_inputs(
                key, gamma, 0, center_offset, full
            )
            high, diff = _split_bf16_odd(
                vmul(raw0, inverse0, mask=full), full, round_rn=True
            )
            if const_expr(not self.pipeline):
                self._pack_column_row(query, raw0, forward0, pair, 0, pair_mask)
            vstore(forward_cache, 0, forward0, full)
            vstore(gamma, 0, inverse0, full)
            forward, inverse, raw_key = self._inverse_inputs(
                key, gamma, 1, center_offset, full
            )
            for row in drange(2, valid, 1, unroll=4):
                self._store_residual(
                    inverse_key, row - 2, high, diff, full, packed_mask, not compact
                )
                high, diff = _split_bf16_odd(
                    vmul(raw_key, inverse, mask=full), full, round_rn=True
                )
                if const_expr(not self.pipeline):
                    self._pack_column_row(
                        query, raw_key, forward, pair, row - 1, pair_mask
                    )
                vstore(forward_cache, (row - 1) * D_HALF, forward, full)
                vstore(gamma, (row - 1) * D_HALF, inverse, full)
                forward, inverse, raw_key = self._inverse_inputs(
                    key, gamma, row, center_offset, full
                )
            self._store_residual(
                inverse_key, valid - 2, high, diff, full, packed_mask, not compact
            )
            last = valid - 1
            final_k = vmul(raw_key, inverse, mask=full)
            self._split_store(
                inverse_key, last, final_k, packed_mask, stack_rows=not compact
            )
            if const_expr(not self.pipeline):
                self._pack_column_row(query, raw_key, forward, pair, last, pair_mask)
            vstore(forward_cache, last * D_HALF, forward, full)
            vstore(gamma, last * D_HALF, inverse, full)
            pad = vdups(0.0, dtypes.bfloat16, mask=packed_mask)
            pair_pad = pad
            if const_expr(not self.pipeline):
                pair_pad = vdups(0.0, dtypes.bfloat16, mask=pair_mask)
            one = vdups(1.0, dtypes.float32, mask=full)
            for row in range(valid, CHUNK_SIZE):
                self._store_bf16(inverse_key, row, pad, packed_mask)
                if const_expr(not compact):
                    self._store_bf16(inverse_key, CHUNK_SIZE + row, pad, packed_mask)
                if const_expr(not self.pipeline):
                    self._pad_column_row(pair, row, pair_pad, pair_mask)
                vstore(forward_cache, row * D_HALF, one, full)
                vstore(gamma, row * D_HALF, one, full)
            vmem_bar("vst_vld")
        if const_expr(not pack_only):
            mem_copy(self.features[0], inverse_key)
            if const_expr(not self.pipeline):
                mem_copy(self.column_pair, pair)
        return forward_cache, gamma

    @jit
    def _panel_query(self, query, row, panel_q=None):
        if const_expr(panel_q is not None):
            full = create_mask(pattern="all")
            packed = vload_unpack(
                panel_q,
                row * panel_q.physical_layout.stride[0],
                unpack_mode=UnpackMode.B16_TO_B32,
            )
            return vcast(packed, dtypes.float32, mask=full)
        return vload(query, row * D_HALF)

    @jit
    def _column_values(
        self,
        query,
        raw_key,
        forward,
        row,
        panel_q=None,
        folded: Constexpr[bool] = False,
    ):
        full = create_mask(pattern="all")
        q = vmul(self._panel_query(query, row, panel_q), forward, mask=full)
        weighted_key = raw_key
        if const_expr(not folded):
            weighted_key = vmul(raw_key, vload_broadcast(self.beta, row), mask=full)
        bk = vmul(weighted_key, forward, mask=full)
        return q, bk

    @jit
    def _pack_column_row(self, query, raw_key, forward, pair, row, packed_mask):
        q, bk = self._column_values(query, raw_key, forward, row)
        self._split_store(pair, row, q, packed_mask)
        self._split_store(pair, CHUNK_SIZE + row, bk, packed_mask)

    @jit
    def _pad_column_row(self, pair, row, pad, packed_mask):
        self._store_bf16(pair, row, pad, packed_mask)
        self._store_bf16(pair, CHUNK_SIZE + row, pad, packed_mask)

    @jit
    def _residual_pair(self, a, b, full):
        low_a = vcast(
            a,
            dtypes.bfloat16,
            mask=full,
            rounding=RoundingMode.RN,
            reg_layout=RegLayout.ONE,
        )
        low_b = vcast(
            b,
            dtypes.bfloat16,
            mask=full,
            rounding=RoundingMode.RN,
            reg_layout=RegLayout.ONE,
        )
        return low_a, low_b

    @jit
    def _emit_pair(self, pair, row, a, b, low_a, low_b, packed_mask):
        packed_a = self._pack_odd(a, low_a)
        packed_b = self._pack_odd(b, low_b)
        self._store_bf16(pair, row, packed_a, packed_mask)
        self._store_bf16(pair, row + CHUNK_SIZE, packed_b, packed_mask)

    @jit
    def _publish_columns(
        self,
        query,
        key,
        forward_cache,
        valid,
        panel_q=None,
        pack_only: Constexpr[bool] = False,
        folded: Constexpr[bool] = False,
    ):
        packed = from_tensor(
            self.shared.value_gradient.next_write(),
            dtype=dtypes.bfloat16,
            layout=make_layout((4 * CHUNK_SIZE, D_HALF)),
        )
        pair = self._nz_view(packed, 2 * CHUNK_SIZE, 2 * D_HALF)
        if const_expr(self.padded_pair is not None):
            pair = self.padded_pair
        with vf(mode="simd"):
            packed_mask, _ = update_mask(2 * D_HALF, elem_bits=16)
            # Delay the two low casts by one row and the NZ stores by
            # another. Only active rows enter this three-stage pipeline.
            # Cube panels have at least 16 rows, including the two seeds.
            q0, bk0 = self._column_values(
                query, vload(key, 0), vload(forward_cache, 0), 0, panel_q, folded
            )
            full = create_mask(pattern="all")
            q_hi, q_diff = _split_bf16_odd(q0, full, round_rn=True)
            k_hi, k_diff = _split_bf16_odd(bk0, full, round_rn=True)
            q_lo, k_lo = self._residual_pair(q_diff, k_diff, full)
            q1, bk1 = self._column_values(
                query,
                vload(key, D_HALF),
                vload(forward_cache, D_HALF),
                1,
                panel_q,
                folded,
            )
            q_next, q_diff = _split_bf16_odd(q1, full, round_rn=True)
            k_next, k_diff = _split_bf16_odd(bk1, full, round_rn=True)
            for row in drange(2, valid, 1, unroll=2):
                self._emit_pair(pair, row - 2, q_hi, k_hi, q_lo, k_lo, packed_mask)
                q_hi, k_hi = q_next, k_next
                q_lo, k_lo = self._residual_pair(q_diff, k_diff, full)
                offset = row * D_HALF
                q, bk = self._column_values(
                    query,
                    vload(key, offset),
                    vload(forward_cache, offset),
                    row,
                    panel_q,
                    folded,
                )
                q_next, q_diff = _split_bf16_odd(q, full, round_rn=True)
                k_next, k_diff = _split_bf16_odd(bk, full, round_rn=True)
            self._emit_pair(pair, valid - 2, q_hi, k_hi, q_lo, k_lo, packed_mask)
            last_q, last_k = self._residual_pair(q_diff, k_diff, full)
            self._emit_pair(
                pair, valid - 1, q_next, k_next, last_q, last_k, packed_mask
            )
            pad = vdups(0.0, dtypes.bfloat16, mask=packed_mask)
            for row in range(valid, CHUNK_SIZE):
                self._pad_column_row(pair, row, pad, packed_mask)
            vmem_bar("vst_vld")
        if const_expr(not pack_only):
            mem_copy(self.column_pair, pair)

    @jit
    def _mma_rows(
        self,
        destination,
        coefficients,
        features,
        init: Constexpr[bool],
        slot: Constexpr[int] = 0,
    ):
        rows = coefficients.shape[0]
        reduction = coefficients.shape[1]
        left = _cube_ring(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((rows, reduction)),
            depth=1,
            _slot=slot,
        )
        right = _cube_ring(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((D_HALF, reduction)),
            depth=1,
            _slot=slot,
        )
        mem_copy(left.next_write(), coefficients)
        mem_copy(right.next_write(), features.permute((1, 0)))
        matmul(destination, left.next_read(), right.next_read(), init=init)

    @jit
    def _mma_compact_rows(self, destination):
        # [A; beta*L] @ K- gives both 64x64 row products at K=64.
        left = _cube_ring(
            MemLoc.L0A,
            dtypes.float16,
            make_layout((2 * CHUNK_SIZE, CHUNK_SIZE)),
            depth=1,
        )
        right = _cube_ring(
            MemLoc.L0B, dtypes.float16, make_layout((D_HALF, CHUNK_SIZE)), depth=1
        )
        mem_copy(left.next_write(), self.half_coeff)
        mem_copy(right.next_write(), self.row_key.permute((1, 0)))
        matmul(destination, left.next_read(), right.next_read(), init=True)

    @jit
    def _mma_compact_columns(self, destination):
        # [A; beta*L].T @ [Q+; K+] accumulates into FP32 at K=128.
        left = _cube_ring(
            MemLoc.L0A,
            dtypes.float16,
            make_layout((CHUNK_SIZE, 2 * CHUNK_SIZE)),
            depth=1,
        )
        right = _cube_ring(
            MemLoc.L0B, dtypes.float16, make_layout((D_HALF, 2 * CHUNK_SIZE)), depth=1
        )
        mem_copy(left.next_write(), self.half_coeff.permute((1, 0)))
        mem_copy(right.next_write(), self.columns.permute((1, 0)))
        matmul(destination, left.next_read(), right.next_read(), init=True)

    @jit
    def _mma_columns(self, destination):
        # Keep the two high operands in slot 0 across HH + HL + LH. Each
        # correction replaces only the corresponding low operand in slot 1.
        left_layout = make_layout((CHUNK_SIZE, 2 * CHUNK_SIZE))
        right_layout = make_layout((D_HALF, 2 * CHUNK_SIZE))
        left = _cube_ring(MemLoc.L0A, dtypes.bfloat16, left_layout, depth=1)
        right = _cube_ring(MemLoc.L0B, dtypes.bfloat16, right_layout, depth=1)
        left_low = _cube_ring(
            MemLoc.L0A, dtypes.bfloat16, left_layout, depth=1, _slot=1
        )
        right_low = _cube_ring(
            MemLoc.L0B, dtypes.bfloat16, right_layout, depth=1, _slot=1
        )
        mem_copy(left.next_write(), self.coeff_first.permute((1, 0)))
        mem_copy(right.next_write(), self.features[1].permute((1, 0)))
        high_a = left.next_read()
        high_b = right.next_read()
        matmul(destination, high_a, high_b, init=True)
        mem_copy(right_low.next_write(), self.features[2].permute((1, 0)))
        matmul(destination, high_a, right_low.next_read(), init=False)
        mem_copy(left_low.next_write(), self.coeff_low.permute((1, 0)))
        matmul(destination, left_low.next_read(), high_b, init=False)

    @jit
    def _row_inputs(
        self,
        query,
        key,
        coeff,
        work,
        forward_cache,
        panel_q,
        row,
        full,
        folded: Constexpr[bool],
    ):
        offset = row * D_HALF
        forward = vload(forward_cache, offset)
        dq = vmul(forward, vload(work, offset), mask=full)
        kr = vmul(forward, vload(work, (CHUNK_SIZE + row) * D_HALF), mask=full)
        rk = kr
        if const_expr(not folded):
            rk = vmul(vload_broadcast(self.beta, row), kr, mask=full)
        qi = self._panel_query(query, row, panel_q)
        ki = vload(key, offset)
        diag = vload_broadcast(coeff, row * CHUNK_SIZE + row)
        return qi, ki, dq, rk, diag

    @jit
    def _store_row(self, query_out, dk_out, dgate, row, qi, ki, dq, rk, diag, full):
        dg = vmadd(qi, dq, vmul(ki, rk, mask=full), mask=full)
        dk = vmadd(diag, qi, rk, mask=full)
        dq_out = vmadd(diag, ki, dq, mask=full)
        vstore(query_out, row * D_HALF, dq_out, full)
        vstore(dk_out, row * D_HALF, dk, full)
        vstore(dgate, row * D_HALF, dg, full)

    @jit
    def _finish_half_row(
        self,
        query,
        key,
        coeff,
        work,
        cached_forward,
        panel_q,
        dbeta,
        dgate,
        query_out,
        dk_out,
        row,
        full,
        folded: Constexpr[bool],
    ):
        offset = row * D_HALF
        forward = vload(cached_forward, offset)
        qr = vload(work, offset)
        kr = vload(work, (CHUNK_SIZE + row) * D_HALF)
        qi = self._panel_query(query, row, panel_q)
        ki = vload(key, offset)
        dq = vmul(forward, qr, mask=full)
        dk = vmul(forward, kr, mask=full)
        if const_expr(dbeta is not None):
            db = vreduce_sum(vmul(ki, dk, mask=full), mask=full)
            vstore_first(dbeta, row, db)
        weighted_key = ki
        if const_expr(not folded):
            beta = vload_broadcast(self.beta, row)
            weighted_key = vmul(ki, beta, mask=full)
            dk = vmul(dk, beta, mask=full)
        qf = self._round_half(vmul(qi, forward, mask=full), full)
        kf = self._round_half(vmul(weighted_key, forward, mask=full), full)
        dg = vadd(vmul(qf, qr, mask=full), vmul(kf, kr, mask=full), mask=full)
        diag = vload_broadcast(coeff, row * CHUNK_SIZE + row)
        vstore(query_out, offset, vmadd(diag, ki, dq, mask=full), full)
        vstore(dk_out, offset, vmadd(diag, qi, dk, mask=full), full)
        vstore(dgate, offset, dg, full)

    @jit
    def _combine(
        self,
        query,
        key,
        gamma,
        coeff,
        work,
        dgate,
        dbeta,
        valid,
        column_result=None,
        cached_forward=None,
        cached_inverse=None,
        rows_only: Constexpr[bool] = False,
        reuse_query: Constexpr[bool] = False,
        panel_q=None,
        row_dk=None,
        folded: Constexpr[bool] = False,
        half_panel: Constexpr[bool] = False,
    ):
        # Column operands have already been packed into L1. Each row's
        # last read of Q precedes the final diagonal contribution below.
        dk_out = self.dk
        if const_expr(row_dk is not None):
            dk_out = row_dk
        query_out = self.dq
        if const_expr(reuse_query):
            query_out = query
        column_source = self.dq
        if const_expr(column_result is not None):
            column_source = column_result
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            # Pipeline the resident BF16 row product into the gate and
            # diagonal FMAs. A row's exp cache aliases its Q output, so
            # load once and retire that row after the final multiply.
            if const_expr(half_panel):
                # Contract dGate against exactly the same rounded operands
                # as the column MMA. Keep the diagonal out of both products.
                # Load independent row products before the diagonal and gate updates.
                groups = valid // 2
                for group in range(groups):
                    for lane in range_constexpr(0, 2):
                        row = group * 2 + lane
                        self._finish_half_row(
                            query,
                            key,
                            coeff,
                            work,
                            cached_forward,
                            panel_q,
                            dbeta,
                            dgate,
                            query_out,
                            dk_out,
                            row,
                            full,
                            folded,
                        )
                for row in range(groups * 2, valid):
                    self._finish_half_row(
                        query,
                        key,
                        coeff,
                        work,
                        cached_forward,
                        panel_q,
                        dbeta,
                        dgate,
                        query_out,
                        dk_out,
                        row,
                        full,
                        folded,
                    )
            elif const_expr(dbeta is None and rows_only and cached_forward is not None):
                q0, k0, dq0, rk0, diag0 = self._row_inputs(
                    query, key, coeff, work, cached_forward, panel_q, 0, full, folded
                )
                for row in drange(1, valid, 1, unroll=2):
                    self._store_row(
                        query_out, dk_out, dgate, row - 1, q0, k0, dq0, rk0, diag0, full
                    )
                    q0, k0, dq0, rk0, diag0 = self._row_inputs(
                        query,
                        key,
                        coeff,
                        work,
                        cached_forward,
                        panel_q,
                        row,
                        full,
                        folded,
                    )
                self._store_row(
                    query_out, dk_out, dgate, valid - 1, q0, k0, dq0, rk0, diag0, full
                )
            else:
                # The resident diagonal avoids a horizontal beta reduction.
                # Keep four independent row products in flight on that path.
                for row in drange(0, valid, 1, unroll=4 if dbeta is None else 2):
                    offset = row * D_HALF
                    if const_expr(cached_forward is None):
                        shift = vsub(
                            vload(gamma, offset),
                            vload_broadcast(self.centers, row),
                            mask=full,
                        )
                        forward = vexp(shift, mask=full)
                        inverse = vexp(vneg(shift, mask=full), mask=full)
                    else:
                        forward = vload(cached_forward, offset)
                        inverse = zero
                        if const_expr(not rows_only):
                            inverse = vload(cached_inverse, offset)
                    dq = vmul(forward, vload(work, offset), mask=full)
                    kr = vmul(
                        forward, vload(work, (CHUNK_SIZE + row) * D_HALF), mask=full
                    )
                    qi = self._panel_query(query, row, panel_q)
                    ki = vload(key, offset)
                    row_key = vmul(vload_broadcast(self.beta, row), kr, mask=full)
                    dg = vmadd(qi, dq, vmul(ki, row_key, mask=full), mask=full)
                    db = zero
                    if const_expr(dbeta is not None):
                        db = vreduce_sum(vmul(ki, kr, mask=full), mask=full)
                    diagonal = vload_broadcast(coeff, row * CHUNK_SIZE + row)
                    dk = vmadd(diagonal, qi, row_key, mask=full)
                    dq = vmadd(diagonal, ki, dq, mask=full)
                    if const_expr(not rows_only):
                        col = vmul(inverse, vload(column_source, offset), mask=full)
                        dg = vsub(dg, vmul(ki, col, mask=full), mask=full)
                        dk = vadd(dk, col, mask=full)
                    vstore(query_out, offset, dq, full)
                    vstore(dk_out, offset, dk, full)
                    vstore(dgate, offset, dg, full)
                    if const_expr(dbeta is not None):
                        vstore_first(dbeta, row, db)
            for row in range(valid, CHUNK_SIZE):
                vstore(query_out, row * D_HALF, zero, full)
                if const_expr(not half_panel):
                    # Compact row dK/dG are scratch. Only _finish_columns
                    # publishes their padded output planes.
                    vstore(dk_out, row * D_HALF, zero, full)
                    vstore(dgate, row * D_HALF, zero, full)
                if const_expr(dbeta is not None):
                    vstore_first(dbeta, row, zero)
            vmem_bar("vst_vld")

    @jit
    def _column_inputs(self, dk_source, key, inverse, columns, row, full):
        offset = row * D_HALF
        col = vmul(vload(inverse, offset), vload(columns, offset), mask=full)
        return col, vload(dk_source, offset), vload(key, offset)

    @jit
    def _finish_half_column(
        self,
        key,
        inverse,
        column_result,
        dk_source,
        dgate,
        row,
        full,
        store_mask,
    ):
        offset = row * D_HALF
        inv = vload(inverse, offset)
        col = vload(column_result, offset)
        km = self._round_half(vmul(vload(key, offset), inv, mask=full), full)
        dk = vadd(vload(dk_source, offset), vmul(inv, col, mask=full), mask=full)
        dg = vsub(vload(dgate, offset), vmul(km, col, mask=full), mask=full)
        vstore(key, offset, dk, store_mask)
        vstore(inverse, offset, dg, store_mask)

    @jit
    def _finish_columns(
        self,
        key,
        inverse,
        column_result,
        dgate,
        valid,
        reuse_panel: Constexpr[bool] = False,
        write_result=None,
        row_dk=None,
        half_panel: Constexpr[bool] = False,
    ):
        # Each inverse row dies on its final column product. Keep the two
        # results in disjoint planes above the next panel's 32 KiB NZ pack.
        dk_source = self.dk
        if const_expr(row_dk is not None):
            dk_source = row_dk
        gate_out = dgate
        key_out = self.dk
        if const_expr(reuse_panel):
            gate_out = inverse
            key_out = key
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            # Even a rejected panel must consume both FIXPIPE results.
            # Keep its original K and gamma for the direct recurrence.
            store_mask = full
            if const_expr(write_result is not None):
                store_mask, _ = update_mask(D_HALF * write_result, elem_bits=32)
            zero = vdups(0.0, dtypes.float32, mask=full)
            if const_expr(half_panel):
                # Match the rounded K- operand used by the row MMA.
                # Group independent rows while still suppressing both stores on rejection.
                groups = valid // 4
                for group in range(groups):
                    for lane in range_constexpr(0, 4):
                        row = group * 4 + lane
                        self._finish_half_column(
                            key,
                            inverse,
                            column_result,
                            dk_source,
                            dgate,
                            row,
                            full,
                            store_mask,
                        )
                for row in range(groups * 4, valid):
                    self._finish_half_column(
                        key,
                        inverse,
                        column_result,
                        dk_source,
                        dgate,
                        row,
                        full,
                        store_mask,
                    )
            elif const_expr(reuse_panel):
                # Cube uses at least 16 rows. Read the next column product
                # while retiring the previous row's independently rounded K*col.
                c0, k0, x0 = self._column_inputs(
                    dk_source, key, inverse, column_result, 0, full
                )
                p0 = vmul(x0, c0, mask=full)
                g0 = vload(dgate, 0)
                c1, k1, x1 = self._column_inputs(
                    dk_source, key, inverse, column_result, 1, full
                )
                for row in drange(2, valid, 1, unroll=1):
                    vstore(key, (row - 2) * D_HALF, vadd(k0, c0, mask=full), store_mask)
                    vstore(
                        inverse, (row - 2) * D_HALF, vsub(g0, p0, mask=full), store_mask
                    )
                    c0, k0 = c1, k1
                    p0 = vmul(x1, c1, mask=full)
                    g0 = vload(dgate, (row - 1) * D_HALF)
                    c1, k1, x1 = self._column_inputs(
                        dk_source, key, inverse, column_result, row, full
                    )
                vstore(key, (valid - 2) * D_HALF, vadd(k0, c0, mask=full), store_mask)
                vstore(
                    inverse, (valid - 2) * D_HALF, vsub(g0, p0, mask=full), store_mask
                )
                p1 = vmul(x1, c1, mask=full)
                g1 = vload(dgate, (valid - 1) * D_HALF)
                vstore(key, (valid - 1) * D_HALF, vadd(k1, c1, mask=full), store_mask)
                vstore(
                    inverse, (valid - 1) * D_HALF, vsub(g1, p1, mask=full), store_mask
                )
            else:
                for row in drange(0, valid, 1, unroll=4):
                    offset = row * D_HALF
                    col = vmul(
                        vload(inverse, offset), vload(column_result, offset), mask=full
                    )
                    dk = vadd(vload(dk_source, offset), col, mask=full)
                    dg = vsub(
                        vload(dgate, offset),
                        vmul(vload(key, offset), col, mask=full),
                        mask=full,
                    )
                    vstore(key_out, offset, dk, store_mask)
                    vstore(gate_out, offset, dg, store_mask)
            for row in range(valid, CHUNK_SIZE):
                vstore(key_out, row * D_HALF, zero, full)
                vstore(gate_out, row * D_HALF, zero, full)
            vmem_bar("vst_vld")
