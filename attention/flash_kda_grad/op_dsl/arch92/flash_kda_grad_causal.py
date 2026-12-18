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
)
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import (
    get_block_idx,
    get_block_num,
    get_subblock_dim,
    get_subblock_id,
)
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.scalar import load_bypass
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    UnpackMode,
    create_mask,
    update_mask,
    vabs,
    vadd,
    vcast,
    vdups,
    vexp,
    vges,
    vles,
    vload,
    vload_broadcast,
    vload_unpack,
    vlts,
    vmem_bar,
    vmul,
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
        self.panel = CenteredCausalMatmul(shared, pipeline_centered)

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
    ):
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
        shape = (CHUNK_SIZE, D_HALF)
        if const_expr(overlap):
            # K takes the retired dQg slot. Only after K and gamma have
            # moved to their own panels may Q overwrite the WY gamma cache.
            pair = make_layout((2 * CHUNK_SIZE, D_HALF))
            keys = from_tensor(self.panel_scratch, layout=pair)
            queries = from_tensor(self.shared.wy_gamma, layout=pair)
            # dAqk and Q each occupy 16 KiB. Copy dAqk to the shared
            # coefficient plane before the Q load reuses its source slot.
            mem_copy(
                self.shared.causal_coeff,
                tile_slice(gm_a, (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0)),
            )
            if const_expr(self.normalized_key is not None) and retain_qk_pair:
                self._load_resident_panels(
                    gm_q,
                    chunk,
                    cached_key,
                    queries,
                    keys,
                    retained_query,
                    self.normalized_key,
                )
            else:
                self._load_resident_panels(
                    gm_q, chunk, cached_key, queries, keys, retained_query
                )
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
            if const_expr(not overlap) or feature == 0:
                mem_copy(lower, tile_slice(gm_l, (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0)))
                self._prepare_coefficients(coefficients, lower, scale, valid)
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
                    )
            if const_expr(prefetch_qk):
                qk_ready = dtypes.int32(
                    panel_ready and feature == 0 and valid == CHUNK_SIZE
                )
            if panel_ready == 0:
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
            if const_expr(not overlap) or not fused_gate or valid != CHUNK_SIZE:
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
        # Each accepted panel has already joined FIXPIPE before _combine;
        # rejected/short panels have no outstanding Cube contraction.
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

    @jit
    def _load_resident_panels(
        self,
        gm_q,
        chunk,
        cached_key,
        queries,
        keys,
        retained_query=None,
        retained_key=None,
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
        # WY fills both cache halves, including the zero padding of a short
        # tile. Base reads K and gamma without modifying either cache.
        gamma = self.shared.wy_gamma
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            self._unpack_panels(cached_key, keys, retained_key)
            # The gate pair now owns the bytes that held BF16 V and K.
            vmem_bar("vld_vst")
            for row in range(CHUNK_SIZE):
                offset = row * SUPPORTED_HEAD_DIM
                vstore(
                    self.shared.causal_gates, row * D_HALF, vload(gamma, offset), full
                )
                vstore(
                    self.shared.causal_gates,
                    (row + CHUNK_SIZE) * D_HALF,
                    vload(gamma, offset + D_HALF),
                    full,
                )
            # Finish the interleaved gamma reads before writing planar Q.
            vmem_bar("vld_vst")
            self._unpack_panels(raw_q, queries)
            vmem_bar("vst_vld")

    @jit
    def _unpack_panels(self, raw, panels, retained=None):
        full = create_mask(pattern="all")
        for row in range(CHUNK_SIZE):
            offset = row * SUPPORTED_HEAD_DIM
            left = vload_unpack(raw, offset, unpack_mode=UnpackMode.B16_TO_B32)
            right = vload_unpack(
                raw, offset + D_HALF, unpack_mode=UnpackMode.B16_TO_B32
            )
            if const_expr(retained is not None):
                # Preserve the exact BF16 bit patterns already in the unpacked
                # lanes, before gamma takes ownership of the raw K slot.
                vstore_pack(retained, offset, left, full, pack_mode=PackMode.B32_TO_B16)
                vstore_pack(
                    retained,
                    offset + D_HALF,
                    right,
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )
            vstore(panels, row * D_HALF, vcast(left, dtypes.float32, mask=full), full)
            vstore(
                panels,
                (row + CHUNK_SIZE) * D_HALF,
                vcast(right, dtypes.float32, mask=full),
                full,
            )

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
    def _prepare_coefficients(self, coefficients, lower, scale: dtypes.float32, valid):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for row in range(valid):
                a = vmuls(vload(coefficients, row * CHUNK_SIZE), scale, mask=full)
                causal, _ = update_mask(row, elem_bits=32)
                lower_value = vselect(
                    vneg(vload(lower, row * CHUNK_SIZE), mask=full),
                    vdups(0.0, dtypes.float32, mask=full),
                    cond_mask=causal,
                )
                vstore(coefficients, row * CHUNK_SIZE, a, full)
                vstore(lower, row * CHUNK_SIZE, lower_value, full)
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
                self._direct_finish_group(query, key, coeff, dgate, dbeta, row, True)
            first_single = 4 * groups
            if first_single + 1 < valid:
                self._direct_history_group(
                    query, key, gamma, coeff, lower, dgate, first_single, False
                )
                self._direct_finish_group(
                    query, key, coeff, dgate, dbeta, first_single, False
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
                dq = vadd(dq, vmul(a, weighted_key, mask=full), mask=full)
                kr = vadd(kr, vmul(lower_value, weighted_key, mask=full), mask=full)
                column_term = vmul(
                    weight,
                    vadd(
                        vmul(a, qi, mask=full),
                        vmul(lower_value, bki, mask=full),
                        mask=full,
                    ),
                    mask=full,
                )
                kc = vadd(vload(self.dk, col * D_HALF), column_term, mask=full)
                vstore(self.dk, col * D_HALF, kc, full)
            # Hand the two FP32 accumulators to the diagonal VF in this row's output slots.
            vstore(self.dq, row * D_HALF, dq, full)
            vstore(dgate, row * D_HALF, kr, full)
            vmem_bar("vst_vld")

    @jit
    def _direct_step(
        self, coeff, lower, row, col, q, bk, kj, step, weight, dq, kr, full
    ):
        weight = vmul(weight, step, mask=full)
        a = vload_broadcast(coeff, row * CHUNK_SIZE + col)
        lval = vload_broadcast(lower, row * CHUNK_SIZE + col)
        wk = vmul(kj, weight, mask=full)
        dq = vadd(dq, vmul(a, wk, mask=full), mask=full)
        kr = vadd(kr, vmul(lval, wk, mask=full), mask=full)
        term = vmul(
            weight,
            vadd(vmul(a, q, mask=full), vmul(lval, bk, mask=full), mask=full),
            mask=full,
        )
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
            # Save its six edges separately so dk starts with its diagonal and
            # receives later rows in the original FP32 order.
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
            for index in range(row):
                col = row - 1 - index
                kj = vload(key, col * D_HALF)
                step = vload(gamma, (col + 1) * D_HALF)
                kc = vload(self.dk, col * D_HALF)
                w0, dq0, kr0, term = self._direct_step(
                    coeff, lower, row, col, q0, bk0, kj, step, w0, dq0, kr0, full
                )
                kc = vadd(kc, term, mask=full)
                w1, dq1, kr1, term = self._direct_step(
                    coeff, lower, row + 1, col, q1, bk1, kj, step, w1, dq1, kr1, full
                )
                kc = vadd(kc, term, mask=full)
                if const_expr(quad):
                    w2, dq2, kr2, term = self._direct_step(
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
                    )
                    kc = vadd(kc, term, mask=full)
                    w3, dq3, kr3, term = self._direct_step(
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
                    )
                    kc = vadd(kc, term, mask=full)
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
        self, query, key, coeff, dgate, dbeta, row, quad: Constexpr[bool]
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            # Each row consumes its own history and saved edges. No work
            # from a later row is read until the next history VF starts.
            if const_expr(quad):
                self._direct_diagonal(query, key, coeff, dgate, dbeta, row, 3, full)
                self._direct_diagonal(query, key, coeff, dgate, dbeta, row + 1, 2, full)
                self._direct_diagonal(query, key, coeff, dgate, dbeta, row + 2, 1, full)
                self._direct_diagonal(query, key, coeff, dgate, dbeta, row + 3, 0, full)
            else:
                self._direct_diagonal(query, key, coeff, dgate, dbeta, row, 1, full)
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
        self, query, key, coeff, dgate, dbeta, row, edges: Constexpr[int], full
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
            dk = vadd(dk, vload(self.dk, row * D_HALF), mask=full)
        if const_expr(edges == 3):
            dk = vadd(dk, vload(self.shared.fp32_rows[0], 0), mask=full)
            dk = vadd(dk, vload(self.shared.fp32_rows[1], 0), mask=full)
        if const_expr(edges == 2):
            dk = vadd(dk, vload(self.shared.fp32_rows[2], 0), mask=full)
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
    """Compute the centered A6 causal contraction with high/low operands."""

    def __init__(self, shared, pipeline=False):
        self.pipeline = pipeline
        self.shared = shared
        self.centers = shared.fp32_rows[13]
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
        self.coeff_low = self._l1_view(pool, 2 * CHUNK_SIZE, 32 * 1024)
        # WY owns these 16 KiB until the inverse chain is drained. The dW
        # tile shares the coefficient channel with the two weighted operands.
        self.wy_dw = self._l1_view(pool, CHUNK_SIZE, 32 * 1024, SUPPORTED_HEAD_DIM)
        self.features = tuple(
            self._l1_view(pool, 2 * CHUNK_SIZE, (48 + 16 * i) * 1024) for i in range(3)
        )
        # Give FIXPIPE its own ownership channel. The shared chunk pool remains
        # AIV-owned when its many subviews are reused by the public epilogues.
        self.result = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((3 * CHUNK_SIZE, D_HALF))
        )

    def _l1_view(self, source, rows, offset, columns=D_HALF):
        return from_tensor(
            source,
            dtype=dtypes.bfloat16,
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
            )
            _sync_cube_vector_handoff(0)
        ready = dtypes.int32(0)
        # Bypass scalar caches when the per-core scratch is reused next chunk.
        flag_bits = from_tensor(
            gm_flags, dtype=dtypes.int32, layout=make_layout(gm_flags.shape)
        )
        if (
            load_bypass(flag_bits.ptr((chunk * CHUNK_SIZE + flag_row, flag_col)))
            == 1065353216
        ):
            work = from_tensor(
                self.shared.value_gradient.next_write(),
                layout=make_layout((2 * CHUNK_SIZE, D_HALF)),
            )
            self._publish_coefficients(
                coeff, lower, work, valid, next_panel is not None, center_offset
            )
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
            # Whole K=128 operands fuse high*high and high*low. The low
            # coefficient correction remains a separate K=64 accumulation.
            self._mma(total, self.coeff_high, self.features[0], False, True)
            key_high = tile_slice(self.features[0], (CHUNK_SIZE, D_HALF), (0, 0))
            self._mma(total, self.coeff_low, key_high, False, False)
            row_result = tile_slice(self.result, (2 * CHUNK_SIZE, D_HALF), (0, 0))
            column_result = tile_slice(self.result, (CHUNK_SIZE, D_HALF), (2, 0))
            mem_copy(row_result, rows.next_read())
            if const_expr(self.pipeline):
                self._publish_columns(query, key, forward, valid)
            if const_expr(next_qk is not None):
                if feature == 0 and valid == CHUNK_SIZE:
                    q_slot, k_slot, gm_q, gm_k = next_qk
                    shape = (CHUNK_SIZE, D_HALF)
                    mem_copy(q_slot, tile_slice(gm_q, shape, (chunk, 1)))
                    if const_expr(k_slot is not None):
                        mem_copy(k_slot, tile_slice(gm_k, shape, (chunk, 1)))
            columns = _cube_ring(
                MemLoc.L0C, dtypes.float32, make_layout((CHUNK_SIZE, D_HALF)), depth=1
            )
            total = columns.next_write()
            # Stack Q and beta*K on K, consuming one high/low pair for
            # both column contributions without partial L0 writes.
            coefficients = tile_slice(
                self.coeff_high, (2 * CHUNK_SIZE, CHUNK_SIZE), (0, 0)
            )
            self._mma(total, coefficients, self.features[1], True, True)
            self._mma(total, coefficients, self.features[2], True, False)
            self._mma(total, self.coeff_low, self.features[1], True, False)
            if const_expr(self.pipeline):
                # Only the row FIXPIPE and the forward pack feed this VF.
                # The column MMA does not consume the UB forward cache.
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
            ready = 1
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
    ):
        self._check_range(query, key, gamma, coeff, lower, valid, next_panel)
        flag_block = (1, 8)
        mem_copy(
            tile_slice(gm_flags, flag_block, (chunk * CHUNK_SIZE + feature, 0)),
            tile_slice(self.flag, flag_block, (0, 0)),
        )

    @jit
    def _check_feature_row(
        self, query, key, gamma, row, previous, safe, full, zero, panel: Constexpr[int]
    ):
        offset = row * D_HALF
        g = vload(gamma, offset)
        center = vload_broadcast(gamma, offset)
        vstore_first(self.centers, panel * D_HALF + row, center)
        safe = vselect(
            safe,
            zero,
            cond_mask=vles(vabs(vsub(g, center, mask=full), mask=full), 8.0, mask=full),
        )
        safe = vselect(
            safe, zero, cond_mask=vles(vsub(g, previous, mask=full), 0.0, mask=full)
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
            if const_expr(next_panel is not None):
                q1, k1, g1 = next_panel
                previous1 = vload(g1, 0)
                vstore(self.centers, D_HALF, zero, full)
            # Every active beta participates in both panels. Their final
            # reductions need a single pass over the 64-element beta tile.
            live, _ = update_mask(valid, elem_bits=32)
            beta = vselect(vload(self.beta, 0), zero, cond_mask=live)
            safe = vselect(
                safe, zero, cond_mask=vles(vabs(beta, mask=full), 2.0, mask=full)
            )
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
                causal, _ = update_mask(row + 1, elem_bits=32)
                a = vselect(vload(coeff, offset), zero, cond_mask=causal)
                safe = vselect(
                    safe, zero, cond_mask=vles(vabs(a, mask=full), 1.0e12, mask=full)
                )
                safe = vselect(
                    safe,
                    zero,
                    cond_mask=vles(
                        vabs(vload(lower, offset), mask=full), 1.0e12, mask=full
                    ),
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
        high,
        low,
        row,
        value,
        packed_mask,
        duplicate: Constexpr[bool] = False,
        low_row_offset: Constexpr[int] = 0,
    ):
        full = create_mask(pattern="all")
        upper = vcast(value, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN)
        residual = vcast(
            vsub(value, vcast(upper, dtypes.float32, mask=full), mask=full),
            dtypes.bfloat16,
            mask=full,
            rounding=RoundingMode.RN,
        )
        # Duplicate the packed bits, not the packing operation.
        packed_high = self._pack_bf16(upper)
        self._store_bf16(high, row, packed_high, packed_mask)
        if const_expr(duplicate):
            self._store_bf16(high, row, packed_high, packed_mask, D_HALF)
        self._store_bf16(
            low, row + low_row_offset, self._pack_bf16(residual), packed_mask
        )

    @jit
    def _pack_bf16(self, value):
        return vreinterpret(
            vpack(vreinterpret_lanes(value, dtypes.uint32), dtypes.uint16),
            dtypes.bfloat16,
        )

    @jit
    def _store_bf16(
        self, destination, row, packed, packed_mask, column: Constexpr[int] = 0
    ):
        vstore_strided(
            destination,
            row * 16 + (column // 16) * destination.physical_layout.stride[0],
            packed,
            packed_mask,
            block_stride=destination.physical_layout.stride[0] // 16,
            repeat_stride=0,
        )

    def _nz_view(self, source, rows, columns=D_HALF):
        # Write NZ bytes explicitly into this dead reservation.
        return from_tensor(
            source,
            dtype=dtypes.bfloat16,
            data_format="nz",
            layout=make_layout((rows, columns)),
            physical_layout=make_layout((columns // 16, rows // 16, 16, 16)),
        )

    @jit
    def _publish_coefficients(
        self,
        coeff,
        lower,
        work,
        valid,
        separate_lower: Constexpr[bool],
        center_offset=0,
    ):
        saved_lower = lower
        if const_expr(not separate_lower):
            # The high NZ image overwrites lower when it shares work.
            saved_lower = from_tensor(
                self.dq, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE))
            )
            mem_copy(saved_lower, lower)
        high = self._nz_view(work, 2 * CHUNK_SIZE, 2 * CHUNK_SIZE)
        low = self._nz_view(self.dk, 2 * CHUNK_SIZE)
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            centers = vload(self.centers, center_offset)
            packed_mask, _ = update_mask(D_HALF, elem_bits=16)
            for row in range(valid):
                triangle, _ = update_mask(row, elem_bits=32)
                # Only the strict lower triangle goes through the approximate products.
                delta = vselect(
                    vsub(
                        vload_broadcast(self.centers, center_offset + row),
                        centers,
                        mask=full,
                    ),
                    zero,
                    cond_mask=triangle,
                )
                # Only the lower triangle is exponentiated: temporal centers
                # are nonincreasing, so long sequences cannot overflow exp.
                weight = vexp(delta, mask=full)
                a = vmul(vload(coeff, row * CHUNK_SIZE), weight, mask=full)
                a = vselect(a, zero, cond_mask=triangle)
                weighted_lower = vmul(
                    vload(saved_lower, row * CHUNK_SIZE), weight, mask=full
                )
                # _prepare_coefficients already zeroed every entry of
                # lower on and above the diagonal. Its masked weight is 1.
                self._split_store(high, low, row, a, packed_mask, True)
                self._split_store(
                    high, low, CHUNK_SIZE + row, weighted_lower, packed_mask, True
                )
            # Cube consumes complete NZ images. Do not touch uninitialized
            # FP32 rows or evaluate exp on any padding, even for a short tile.
            pad = vdups(0.0, dtypes.bfloat16, mask=packed_mask)
            for row in range(valid, CHUNK_SIZE):
                self._store_bf16(high, row, pad, packed_mask)
                self._store_bf16(high, row, pad, packed_mask, D_HALF)
                self._store_bf16(high, CHUNK_SIZE + row, pad, packed_mask)
                self._store_bf16(high, CHUNK_SIZE + row, pad, packed_mask, D_HALF)
                self._store_bf16(low, row, pad, packed_mask)
                self._store_bf16(low, CHUNK_SIZE + row, pad, packed_mask)
            vmem_bar("vst_vld")
        mem_copy(self.coeff_high, high)
        mem_copy(self.coeff_low, low)

    @jit
    def _publish_features(self, query, key, gamma, valid, center_offset=0):
        # In staged, publish only the row operand before the existing handoff.
        # Both exponentials stay live in UB for the column pack and epilogue.
        packed = from_tensor(
            self.shared.value_gradient.next_write(),
            dtype=dtypes.bfloat16,
            layout=make_layout((6 * CHUNK_SIZE, D_HALF)),
        )
        inverse_key = self._nz_view(
            tile_slice(packed, (2 * CHUNK_SIZE, D_HALF), (0, 0)), 2 * CHUNK_SIZE
        )
        high = self._nz_view(
            tile_slice(packed, (2 * CHUNK_SIZE, D_HALF), (1, 0)), 2 * CHUNK_SIZE
        )
        low = self._nz_view(
            tile_slice(packed, (2 * CHUNK_SIZE, D_HALF), (2, 0)), 2 * CHUNK_SIZE
        )
        # The low coefficient UB image is dead after its L1 copy. Keep exp(+s)
        # there until each row's final dK overwrites it. Gamma's original value
        # is dead on this accepted Cube path; its own slot can hold exp(-s).
        forward_cache = from_tensor(self.dk, layout=make_layout((CHUNK_SIZE, D_HALF)))
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            packed_mask, _ = update_mask(D_HALF, elem_bits=16)
            for row in range(valid):
                offset = row * D_HALF
                shift = vsub(
                    vload(gamma, offset),
                    vload_broadcast(self.centers, center_offset + row),
                    mask=full,
                )
                forward = vexp(shift, mask=full)
                inverse = vexp(vneg(shift, mask=full), mask=full)
                raw_key = vload(key, offset)
                k = vmul(raw_key, inverse, mask=full)
                self._split_store(
                    inverse_key, inverse_key, row, k, packed_mask, False, CHUNK_SIZE
                )
                if const_expr(not self.pipeline):
                    self._pack_column_row(
                        query, raw_key, forward, high, low, row, packed_mask
                    )
                vstore(forward_cache, offset, forward, full)
                vstore(gamma, offset, inverse, full)
            pad = vdups(0.0, dtypes.bfloat16, mask=packed_mask)
            one = vdups(1.0, dtypes.float32, mask=full)
            for row in range(valid, CHUNK_SIZE):
                self._store_bf16(inverse_key, row, pad, packed_mask)
                self._store_bf16(inverse_key, CHUNK_SIZE + row, pad, packed_mask)
                if const_expr(not self.pipeline):
                    self._pad_column_row(high, low, row, pad, packed_mask)
                vstore(forward_cache, row * D_HALF, one, full)
                vstore(gamma, row * D_HALF, one, full)
            vmem_bar("vst_vld")
        mem_copy(self.features[0], inverse_key)
        if const_expr(not self.pipeline):
            mem_copy(self.features[1], high)
            mem_copy(self.features[2], low)
        return forward_cache, gamma

    @jit
    def _pack_column_row(self, query, raw_key, forward, high, low, row, packed_mask):
        full = create_mask(pattern="all")
        offset = row * D_HALF
        q = vmul(vload(query, offset), forward, mask=full)
        bk = vmul(
            vmul(raw_key, vload_broadcast(self.beta, row), mask=full),
            forward,
            mask=full,
        )
        self._split_store(high, low, row, q, packed_mask)
        self._split_store(high, low, CHUNK_SIZE + row, bk, packed_mask)

    @jit
    def _pad_column_row(self, high, low, row, pad, packed_mask):
        self._store_bf16(high, row, pad, packed_mask)
        self._store_bf16(high, CHUNK_SIZE + row, pad, packed_mask)
        self._store_bf16(low, row, pad, packed_mask)
        self._store_bf16(low, CHUNK_SIZE + row, pad, packed_mask)

    @jit
    def _publish_columns(self, query, key, forward_cache, valid):
        packed = from_tensor(
            self.shared.value_gradient.next_write(),
            dtype=dtypes.bfloat16,
            layout=make_layout((4 * CHUNK_SIZE, D_HALF)),
        )
        high = self._nz_view(
            tile_slice(packed, (2 * CHUNK_SIZE, D_HALF), (0, 0)), 2 * CHUNK_SIZE
        )
        low = self._nz_view(
            tile_slice(packed, (2 * CHUNK_SIZE, D_HALF), (1, 0)), 2 * CHUNK_SIZE
        )
        with vf(mode="simd"):
            packed_mask, _ = update_mask(D_HALF, elem_bits=16)
            for row in range(valid):
                offset = row * D_HALF
                self._pack_column_row(
                    query,
                    vload(key, offset),
                    vload(forward_cache, offset),
                    high,
                    low,
                    row,
                    packed_mask,
                )
            pad = vdups(0.0, dtypes.bfloat16, mask=packed_mask)
            for row in range(valid, CHUNK_SIZE):
                self._pad_column_row(high, low, row, pad, packed_mask)
            vmem_bar("vst_vld")
        mem_copy(self.features[1], high)
        mem_copy(self.features[2], low)

    @jit
    def _mma(
        self,
        destination,
        coefficients,
        features,
        transpose: Constexpr[bool],
        init: Constexpr[bool],
    ):
        rows = coefficients.shape[1] if transpose else coefficients.shape[0]
        reduction = coefficients.shape[0] if transpose else coefficients.shape[1]
        left = _cube_ring(
            MemLoc.L0A, dtypes.bfloat16, make_layout((rows, reduction)), depth=1
        )
        right = _cube_ring(
            MemLoc.L0B, dtypes.bfloat16, make_layout((D_HALF, reduction)), depth=1
        )
        if const_expr(transpose):
            mem_copy(left.next_write(), coefficients.permute((1, 0)))
        else:
            mem_copy(left.next_write(), coefficients)
        mem_copy(right.next_write(), features.permute((1, 0)))
        matmul(destination, left.next_read(), right.next_read(), init=init)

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
    ):
        # Column operands have already been packed into L1. Each row's
        # last read of Q precedes the final diagonal contribution below.
        query_out = self.dq
        if const_expr(reuse_query):
            query_out = query
        column_source = self.dq
        if const_expr(column_result is not None):
            column_source = column_result
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for row in range(valid):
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
                kr = vmul(forward, vload(work, (CHUNK_SIZE + row) * D_HALF), mask=full)
                qi = vload(query, offset)
                ki = vload(key, offset)
                row_key = vmul(vload_broadcast(self.beta, row), kr, mask=full)
                dg = vadd(
                    vmul(qi, dq, mask=full),
                    vmul(ki, row_key, mask=full),
                    mask=full,
                )
                db = vreduce_sum(vmul(ki, kr, mask=full), mask=full)
                # Read the exact diagonal while the FP32 tile is live.
                diagonal = vload_broadcast(coeff, row * CHUNK_SIZE + row)
                dk = vadd(vmul(diagonal, qi, mask=full), row_key, mask=full)
                if const_expr(not rows_only):
                    col = vmul(inverse, vload(column_source, offset), mask=full)
                    dg = vsub(dg, vmul(ki, col, mask=full), mask=full)
                    dk = vadd(dk, col, mask=full)
                dq = vadd(dq, vmul(diagonal, ki, mask=full), mask=full)
                vstore(query_out, offset, dq, full)
                vstore(self.dk, offset, dk, full)
                vstore(dgate, offset, dg, full)
                vstore_first(dbeta, row, db)
            for row in range(valid, CHUNK_SIZE):
                vstore(query_out, row * D_HALF, zero, full)
                vstore(self.dk, row * D_HALF, zero, full)
                vstore(dgate, row * D_HALF, zero, full)
                vstore_first(dbeta, row, zero)
            vmem_bar("vst_vld")

    @jit
    def _finish_columns(
        self,
        key,
        inverse,
        column_result,
        dgate,
        valid,
        reuse_panel: Constexpr[bool] = False,
    ):
        # Each inverse row dies on its final column product. Keep the two
        # results in disjoint planes above the next panel's 32 KiB NZ pack.
        gate_out = dgate
        key_out = self.dk
        if const_expr(reuse_panel):
            gate_out = inverse
            key_out = key
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for row in range(valid):
                offset = row * D_HALF
                col = vmul(
                    vload(inverse, offset), vload(column_result, offset), mask=full
                )
                dk = vadd(vload(self.dk, offset), col, mask=full)
                dg = vsub(
                    vload(dgate, offset),
                    vmul(vload(key, offset), col, mask=full),
                    mask=full,
                )
                vstore(key_out, offset, dk, full)
                vstore(gate_out, offset, dg, full)
            for row in range(valid, CHUNK_SIZE):
                vstore(key_out, row * D_HALF, zero, full)
                vstore(gate_out, row * D_HALF, zero, full)
            vmem_bar("vst_vld")
