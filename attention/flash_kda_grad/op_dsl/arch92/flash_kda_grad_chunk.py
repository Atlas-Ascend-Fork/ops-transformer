# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Chunk-local backward orchestration and shared WY/inverse matrix contractions."""

from __future__ import annotations
from cannbotdsl import (
    Constexpr,
    MemLoc,
    const_expr,
    dtypes,
    from_tensor,
    make_layout,
    range_constexpr,
)
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_subblock_dim, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import mem_copy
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
    vreduce_sum,
    vstore_first,
    vstore_pack,
    vsub,
)
from cannbotdsl.ops.sync import vec_sync_all
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import tile_slice

if __package__:
    from .flash_kda_grad_causal import (
        CausalOperandVector,
        CausalResultVector,
        DirectCausalDeltaVector,
        InverseMaskVector,
    )
    from .flash_kda_grad_outputs import (
        BaseGradientVector,
        BetaCombineVector,
        ChunkGradientVector,
        ValueBetaEpilogueVector,
        _accumulate_staged_gate_bins,
    )
    from .flash_kda_grad_buffer import (
        ChunkWorkspace,
        _gradient_slot,
        CHUNK_SIZE,
        KEY_DIM,
        LANES,
        SUPPORTED_HEAD_DIM,
        VALUE_DIM,
        _MatrixSlotView,
        _cube_ring,
        _finish_aligned_chunk_handoff,
        _full_token_tile,
        _single_aiv,
        _sync_vector_partials,
        _rewind_grad_buffers,
        _sync_cube_vector_handoff,
        _sync_completed_cube_epilogue,
    )
    from . import flash_kda_grad_metadata as _metadata
else:
    from flash_kda_grad_causal import (
        CausalOperandVector,
        CausalResultVector,
        DirectCausalDeltaVector,
        InverseMaskVector,
    )
    from flash_kda_grad_outputs import (
        BaseGradientVector,
        BetaCombineVector,
        ChunkGradientVector,
        ValueBetaEpilogueVector,
        _accumulate_staged_gate_bins,
    )
    from flash_kda_grad_buffer import (
        ChunkWorkspace,
        _gradient_slot,
        CHUNK_SIZE,
        KEY_DIM,
        LANES,
        SUPPORTED_HEAD_DIM,
        VALUE_DIM,
        _MatrixSlotView,
        _cube_ring,
        _finish_aligned_chunk_handoff,
        _full_token_tile,
        _single_aiv,
        _sync_vector_partials,
        _rewind_grad_buffers,
        _sync_cube_vector_handoff,
        _sync_completed_cube_epilogue,
    )
    import flash_kda_grad_metadata as _metadata


class ChunkBackward:
    """Run the dependent WY inverse and local-gradient stages per chunk."""

    def __init__(
        self,
        fuse_base=False,
        resident_dr=None,
        resident_dw=None,
        adjacent_decay=False,
        cube_causal=False,
        round_raw_gate=False,
        bounded_decay=0,
        prefetch_base_inputs=False,
    ):
        self.vector = ChunkGradientVector(
            batch_rows=True,
            fuse_base=fuse_base,
            resident_dr=resident_dr,
            resident_dw=resident_dw,
            direct_results=cube_causal and not _single_aiv(),
            cube_operands=cube_causal,
            round_raw_gate=round_raw_gate,
        )
        self.cube_causal = cube_causal
        self.prefetch_base = fuse_base and not _single_aiv()
        self.matmul = ChunkGradientMatmul(
            self.vector.causal_results,
            self.vector.causal_l1,
            self.vector.stacked_matrix,
        )
        self.vector.cache_causal_inputs = cube_causal
        if cube_causal:
            self.inverse_mask = InverseMaskVector(self.vector)
            self.causal_operands = CausalOperandVector(False, self.vector)
            self.vector.cache_causal_inputs = not _single_aiv()
            self.causal_result = CausalResultVector(False, self.vector)
        self.wy_operands = WyOperandVector(self.vector)
        self.wy_result = WyResultVector(self.vector)
        self.base_gradient = BaseGradientVector(self.vector, prefetch_base_inputs)
        self.value_beta = ValueBetaEpilogueVector(self.vector)
        self.beta_combine = BetaCombineVector(self.vector)
        self.direct_delta = DirectCausalDeltaVector(
            self.vector, adjacent_decay, bounded_decay
        )

    @jit
    def _process_single_aiv_cube_causal(
        self,
        gm_query,
        gm_keys,
        gm_gamma,
        gm_beta,
        gm_d_Aqk,
        gm_d_lower_unmasked,
        gm_cube_q,
        gm_cube_k,
        gm_cube_beta,
        gm_d_query_pair,
        gm_d_key_pair,
        gm_d_gate_pair,
        gm_d_beta_pair,
        scale,
        chunk,
        valid_rows,
    ):
        for row_half in range_constexpr(0, 2):
            self.inverse_mask.process_chunk(
                gm_d_lower_unmasked, None, chunk, valid_rows, row_half
            )
            self.vector.load_causal_cache(gm_query, gm_keys, gm_gamma, chunk, row_half)
            self.causal_operands.process_chunk_pair(
                gm_query,
                gm_keys,
                gm_gamma,
                gm_beta,
                gm_d_Aqk,
                None,  # lower coefficients are already in UB
                None,
                None,
                None,  # high operands in L1
                None,
                None,
                None,  # low operands in L1
                None,
                None,
                None,  # coefficient matrices in L1
                scale,
                chunk,
                valid_rows,
                0,
                CHUNK_SIZE,
                row_half=row_half,
            )
            vec_sync_all()
        _sync_cube_vector_handoff(1, reset_sync_id=True)

        # The fused base epilogue leaves the base Q/K scratch unused. Stage
        # whole Cube products there and consume each half using the same UB.
        shape = (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
        self.matmul.compute_causal(
            None,
            None,
            None,
            None,
            None,
            None,
            tile_slice(gm_cube_q, shape, (chunk, 0)),
            None,
            tile_slice(gm_cube_k, shape, (chunk, 0)),
            None,
            tile_slice(gm_cube_beta, shape, (chunk, 0)),
            None,
            None,
            None,
        )
        _sync_cube_vector_handoff(2, reset_sync_id=True)

        for row_half in range_constexpr(0, 2):
            self.causal_result.publish_cube_half(
                gm_query,
                gm_keys,
                gm_gamma,
                gm_beta,
                gm_cube_q,
                gm_cube_k,
                gm_cube_beta,
                gm_d_query_pair,
                gm_d_key_pair,
                gm_d_gate_pair,
                gm_d_beta_pair,
                chunk,
                valid_rows,
                row_half,
            )
            vec_sync_all()

    @jit
    def process_chunk(
        self,
        gm_inverse,
        gm_values,
        gm_keys,
        gm_gamma,
        gm_beta,
        gm_d_v_new_low,
        gm_d_w_low,
        gm_weighted_v,
        gm_weighted_k,
        gm_d_beta_v,
        gm_d_beta_k,
        gm_d_beta_wy,
        gm_d_lower_unmasked,
        gm_qg,
        gm_kg,
        gm_d_qg,
        gm_d_kg,
        gm_d_gate_last,
        gm_d_query_base,
        gm_d_key_base,
        gm_d_gate_base,
        gm_query,
        gm_d_Aqk,
        gm_d_beta_matrix,
        gm_d_query_pair,
        gm_d_key_pair,
        gm_d_gate_pair,
        gm_d_beta_pair,
        gm_d_value,
        gm_d_beta,
        scale: dtypes.float32,
        fused_beta: dtypes.int64,
        inverse_factor: dtypes.float32,
        chunk,
        valid_rows,
        diagonal_ready,
        wy_d_v_new,
        wy_d_w,
        prepared_dr=None,
    ):
        # These two contractions consume only prepared StageTwo gradients
        # and Akk. They can execute while AIV constructs weighted V/K.
        inverse = tile_slice(gm_inverse, (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0))
        dr_operand = prepared_dr
        if const_expr(prepared_dr is None):
            dr_operand = tile_slice(
                gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)
            )
        cached_inverse, cached_dr = self.matmul.compute_weighted_beta_gradient(
            inverse,
            dr_operand,
            tile_slice(gm_d_beta_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)),
        )
        cached_inverse, cached_dw = self.matmul.compute_weighted_beta_gradient(
            inverse,
            tile_slice(gm_d_w_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)),
            tile_slice(gm_d_beta_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)),
            cached_inverse=cached_inverse if _single_aiv() else None,
            key_gradient=_single_aiv(),
        )
        self.wy_operands.process_chunk(
            gm_values, gm_keys, gm_gamma, gm_beta, gm_weighted_v, gm_weighted_k, chunk
        )
        _sync_cube_vector_handoff(0, reset_sync_id=True)
        self.matmul.compute_inverse_chain(
            inverse,
            dr_operand,
            tile_slice(gm_d_w_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)),
            tile_slice(gm_weighted_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)),
            tile_slice(gm_weighted_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)),
            tile_slice(gm_d_lower_unmasked, (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0)),
            cached_inverse=cached_inverse if _single_aiv() else None,
            cached_dr=cached_dr if _single_aiv() else None,
            cached_dw=cached_dw if _single_aiv() else None,
        )
        self.wy_result.process_chunk(
            gm_d_beta_v,
            gm_d_beta_k,
            gm_values,
            gm_keys,
            gm_gamma,
            gm_d_beta_wy,
            chunk,
            diagonal_ready,
            wy_d_v_new,
            wy_d_w,
        )
        if const_expr(not self.vector.fuse_base):
            self.base_gradient.process_chunk(
                gm_keys,
                gm_qg,
                gm_kg,
                gm_gamma,
                gm_beta,
                gm_d_beta_k,
                gm_d_qg,
                gm_d_kg,
                gm_d_gate_last,
                gm_d_query_base,
                gm_d_key_base,
                gm_d_gate_base,
                chunk,
                valid_rows,
            )
        _sync_cube_vector_handoff(1, reset_sync_id=True)
        if const_expr(self.cube_causal and _single_aiv()):
            self._process_single_aiv_cube_causal(
                gm_query,
                gm_keys,
                gm_gamma,
                gm_beta,
                gm_d_Aqk,
                gm_d_lower_unmasked,
                gm_d_query_base,
                gm_d_key_base,
                gm_d_beta_matrix,
                gm_d_query_pair,
                gm_d_key_pair,
                gm_d_gate_pair,
                gm_d_beta_pair,
                scale,
                chunk,
                valid_rows,
            )
            self.value_beta.process_chunk(
                gm_beta, gm_d_beta_v, gm_d_value, chunk, valid_rows
            )
            _sync_cube_vector_handoff(3, reset_sync_id=True)
        elif const_expr(self.cube_causal):
            # Preserve the validated full-chunk pipeline and resource ownership.
            # The legacy GM-only arguments are unused in the resident specialization.
            self.inverse_mask.process_chunk(
                gm_d_lower_unmasked, None, chunk, valid_rows
            )
            self.vector.load_causal_cache(gm_query, gm_keys, gm_gamma, chunk)
            _sync_cube_vector_handoff(3, reset_sync_id=True)
            self.causal_operands.process_chunk_pair(
                gm_query,  # gm_query
                gm_keys,  # gm_key
                gm_gamma,  # gm_gamma
                gm_beta,  # gm_beta
                gm_d_Aqk,  # gm_d_Aqk
                None,  # gm_d_lower
                None,  # gm_query_exp
                None,  # gm_key_exp
                None,  # gm_key_inverse_exp
                None,  # gm_query_exp_low
                None,  # gm_key_exp_low
                None,  # gm_key_inverse_exp_low
                None,  # gm_d_output_matrix
                None,  # gm_d_inverse_matrix
                None,  # gm_d_inverse_unweighted
                scale,  # scale
                chunk,  # chunk
                valid_rows,  # valid
                0,  # block_start
                CHUNK_SIZE,  # block_end
                0,  # midpoint
            )
            _sync_cube_vector_handoff(1, reset_sync_id=True)
            self.matmul.compute_causal(
                None,  # gm_output_matrix
                None,  # gm_inverse_matrix
                None,  # gm_inverse_unweighted
                None,  # gm_query_exp
                None,  # gm_key_exp
                None,  # gm_key_inverse_exp
                None,  # gm_d_query_exp
                None,  # gm_d_key_row_exp
                None,  # gm_d_key_col_output
                None,  # gm_d_key_col_inverse
                None,  # gm_d_beta_matrix
                None,  # gm_query_exp_low
                None,  # gm_key_exp_low
                None,  # gm_key_inverse_exp_low
            )
            # Retire FIXPIPE before shared channels are reused by the new schedule.
            _sync_cube_vector_handoff(2, reset_sync_id=True)
            self.value_beta.process_chunk(
                gm_beta, gm_d_beta_v, gm_d_value, chunk, valid_rows
            )
            if const_expr(self.prefetch_base):
                self.vector.prefetch_fused_base(
                    gm_qg, gm_kg, gm_gamma, gm_d_beta_k, gm_d_kg, gm_d_gate_last, chunk
                )
            self.causal_result.process_chunk(
                gm_query,  # gm_query
                gm_keys,  # gm_key
                gm_gamma,  # gm_gamma
                None,  # gm_d_query_exp
                None,  # gm_d_key_row_exp
                None,  # gm_d_key_col_output
                None,  # gm_d_key_col_inverse
                None,  # gm_d_beta_matrix
                gm_d_query_pair,  # gm_d_query
                gm_d_key_pair,  # gm_d_key
                gm_d_gate_pair,  # gm_d_gate
                gm_d_beta_pair,  # gm_d_beta
                chunk,  # chunk
                valid_rows,  # valid
                0,  # block_start
                CHUNK_SIZE,  # block_end
                0,  # midpoint
                True,  # retain_head
            )
            _sync_cube_vector_handoff(3, reset_sync_id=True)
        else:
            # Cube completion is already published. Mask and round coefficients
            # at their consumer instead of writing an intermediate through GM.
            self.direct_delta.process_chunk(
                gm_query,
                gm_keys,
                gm_gamma,
                gm_beta,
                gm_d_Aqk,
                gm_d_lower_unmasked,
                gm_d_query_pair,
                gm_d_key_pair,
                gm_d_gate_pair,
                gm_d_beta_pair,
                gm_d_beta_matrix,
                scale,
                chunk,
                valid_rows,
            )
            self.value_beta.process_chunk(
                gm_beta, gm_d_beta_v, gm_d_value, chunk, valid_rows
            )
            if const_expr(self.prefetch_base):
                self.vector.prefetch_fused_base(
                    gm_qg, gm_kg, gm_gamma, gm_d_beta_k, gm_d_kg, gm_d_gate_last, chunk
                )
            if const_expr(self.prefetch_base):
                # Direct's beta handoff already published both feature owners'
                # gradients and retired every Cube consumer. The full epilogue
                # only needs this AIV's local writes before its beta readback;
                # the final chunk handoff still protects shared-UB reuse.
                vec_sync_all()
                _rewind_grad_buffers(reset_sync_id=True)
            else:
                # DirectCausalDelta has retired Cube. Only this AIV's value
                # and beta writes precede the local beta-combine readback.
                _sync_completed_cube_epilogue(3, reset_sync_id=True)
        if get_subblock_id() == 0:
            # Both AIVs own disjoint token rows. Merge each row's WY and
            # causal terms once, then write in the requested gradient dtype.
            self.beta_combine.process_chunk_single_pair(
                gm_beta,
                gm_d_beta_wy,
                gm_d_beta_pair,
                gm_d_beta,
                chunk,
                valid_rows,
                fused_beta,
                inverse_factor,
            )
        if const_expr(not self.prefetch_base):
            if const_expr(not self.cube_causal):
                _sync_completed_cube_epilogue(0, reset_sync_id=True)
            else:
                _sync_cube_vector_handoff(0, reset_sync_id=True)


@jit
def _finish_full_track_chunk(
    gm_effective_query,
    gm_effective_key,
    gm_value,
    gm_activated_beta,
    gm_Akk,
    gm_saved_qg,
    gm_saved_kg,
    gm_g_cumsum,
    gm_stage_two_d_v_new,
    gm_stage_two_d_w,
    gm_stage_two_d_qg,
    gm_stage_two_d_kg,
    gm_stage_two_d_Aqk,
    gm_stage_two_d_gate_last,
    gm_task_metadata,
    gm_sequence_lengths,
    gm_public_d_value,
    gm_public_d_beta,
    gm_raw_gate,
    gm_A_log,
    gm_dt_bias,
    gm_q_rstd,
    gm_k_rstd,
    gm_public_d_query,
    gm_public_d_key,
    gm_public_d_gate,
    gm_public_dA,
    gm_public_dBias,
    gm_inverse,
    gm_values,
    gm_keys,
    gm_gamma,
    gm_beta,
    gm_d_v_new_low,
    gm_d_w_low,
    gm_weighted_v,
    gm_weighted_k,
    gm_d_beta_v,
    gm_d_beta_k,
    gm_d_beta_wy,
    gm_d_lower_unmasked,
    gm_qg,
    gm_kg,
    gm_d_qg,
    gm_d_kg,
    gm_d_gate_last,
    gm_d_query_base,
    gm_d_key_base,
    gm_d_gate_base,
    gm_query,
    gm_d_Aqk,
    gm_d_beta_matrix,
    gm_d_query_pair,
    gm_d_key_pair,
    gm_d_gate_pair,
    gm_d_beta_pair,
    gm_d_value,
    gm_d_beta,
    scale: dtypes.float32,
    fused_beta: dtypes.int64,
    inverse_factor: dtypes.float32,
    has_bias: dtypes.int64,
    use_l2norm: dtypes.int64,
    lower_bound: dtypes.float32,
    beta_fp32: Constexpr[bool],
    padded_layout: dtypes.int64,
    selected_task: dtypes.int64,
    selected_chunk: dtypes.int64,
    aligned_only: Constexpr[bool],
    cube_causal: Constexpr[bool],
    resident_dqg=None,
    resident_dr=None,
    resident_dw=None,
    round_raw_gate: Constexpr[bool] = False,
):
    gm_inverse = tile_slice(gm_inverse, (CHUNK_SIZE, CHUNK_SIZE), (get_block_idx(), 0))
    gm_values = tile_slice(
        gm_values, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_keys = tile_slice(
        gm_keys, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_gamma = tile_slice(
        gm_gamma, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_beta = tile_slice(gm_beta, (CHUNK_SIZE,), (get_block_idx(),))
    gm_d_v_new_low = tile_slice(
        gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_w_low = tile_slice(
        gm_d_w_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_weighted_v = tile_slice(
        gm_weighted_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_weighted_k = tile_slice(
        gm_weighted_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_beta_v = tile_slice(
        gm_d_beta_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_beta_k = tile_slice(
        gm_d_beta_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_beta_wy = tile_slice(gm_d_beta_wy, (CHUNK_SIZE,), (get_block_idx(),))
    gm_d_lower_unmasked = tile_slice(
        gm_d_lower_unmasked, (CHUNK_SIZE, CHUNK_SIZE), (get_block_idx(), 0)
    )
    gm_qg = tile_slice(gm_qg, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0))
    gm_kg = tile_slice(gm_kg, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0))
    gm_d_qg = tile_slice(
        gm_d_qg, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_kg = tile_slice(
        gm_d_kg, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_gate_last = tile_slice(
        gm_d_gate_last, (1, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_query_base = tile_slice(
        gm_d_query_base, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_key_base = tile_slice(
        gm_d_key_base, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_gate_base = tile_slice(
        gm_d_gate_base, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_query = tile_slice(
        gm_query, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_Aqk = tile_slice(gm_d_Aqk, (CHUNK_SIZE, CHUNK_SIZE), (get_block_idx(), 0))
    gm_d_beta_matrix = tile_slice(
        gm_d_beta_matrix, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_query_pair = tile_slice(
        gm_d_query_pair, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_key_pair = tile_slice(
        gm_d_key_pair, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_gate_pair = tile_slice(
        gm_d_gate_pair, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_beta_pair = tile_slice(gm_d_beta_pair, (CHUNK_SIZE,), (get_block_idx(),))
    gm_d_value = tile_slice(
        gm_d_value, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_beta = tile_slice(gm_d_beta, (CHUNK_SIZE,), (get_block_idx(),))
    # The fused epilogue is specialized for aligned-only inputs. Keep the
    # mixed kernel unchanged to avoid regressions on short tail workloads.
    single_aiv = _single_aiv()
    process = ChunkBackward(
        fuse_base=aligned_only or single_aiv,
        resident_dr=resident_dr,
        resident_dw=resident_dw,
        # Every call here has 64 valid rows and a built-in bounded gate.
        # A6 needs masked *state workspace* even for full rows; that does
        # not invalidate the relative-gate recurrence in this epilogue.
        adjacent_decay=aligned_only or single_aiv,
        cube_causal=cube_causal,
        round_raw_gate=round_raw_gate,
    )
    vector = process.vector
    task = selected_task
    (
        seq_idx,
        compact_token_start,
        first_chunk,
        task_chunks,
        seq_len,
        value_head,
        flat_chunk_start,
    ) = _metadata._task_info(gm_task_metadata, gm_sequence_lengths, task)
    raw_batch = 0
    raw_token_start = compact_token_start
    if padded_layout:
        raw_batch = seq_idx
        raw_token_start = 0
    qk_head = value_head
    query_source = gm_effective_query[raw_batch, qk_head, None, None]
    key_source = gm_effective_key[raw_batch, qk_head, None, None]
    value_source = gm_value[raw_batch, value_head, None, None]
    qg_source = gm_saved_qg[raw_batch, value_head, None, None]
    kg_source = gm_saved_kg[raw_batch, value_head, None, None]
    gamma_source = gm_g_cumsum[raw_batch, value_head, None, None]
    d_v_new_source = gm_stage_two_d_v_new[0, 0, None, None]
    d_w_source = gm_stage_two_d_w[0, 0, None, None]
    d_qg_source = gm_stage_two_d_qg[0, 0, None, None]
    d_kg_source = gm_stage_two_d_kg[0, 0, None, None]
    d_gate_last_source = gm_stage_two_d_gate_last[0, 0, None, None]
    beta_source = gm_activated_beta[raw_batch, value_head, None, None]
    value_destination = gm_public_d_value[raw_batch, value_head, None, None]
    beta_destination = gm_public_d_beta[raw_batch, value_head, None, 0]
    raw_gate_source = gm_raw_gate[raw_batch, value_head, None, None]
    gate_destination = gm_public_d_gate[raw_batch, value_head, None, None]
    vector.begin_gate_task()
    # All scratch tensors above are already sliced to this core's slot.
    chunk = selected_chunk
    scratch_chunk = dtypes.int64(0)
    # The caller selected a complete chunk; later or earlier chunks may be masked.
    valid_rows = CHUNK_SIZE
    raw_row_start = raw_token_start + chunk * CHUNK_SIZE
    compact_row_start = get_block_idx() * CHUNK_SIZE
    inverse_batch = dtypes.int64(raw_batch)
    inverse_row_start = raw_row_start
    inverse_source = gm_Akk[inverse_batch, value_head, None, None]
    d_Aqk_source = gm_stage_two_d_Aqk[get_block_idx(), 0, None, None]
    gm_query = _full_token_tile(query_source, raw_row_start, KEY_DIM)
    gm_keys = _full_token_tile(key_source, raw_row_start, KEY_DIM)
    gm_values = _full_token_tile(value_source, raw_row_start, VALUE_DIM)
    gm_gamma = _full_token_tile(gamma_source, raw_row_start, KEY_DIM)
    gm_d_qg = _full_token_tile(d_qg_source, compact_row_start, KEY_DIM)
    gm_d_kg = _full_token_tile(d_kg_source, compact_row_start, KEY_DIM)
    gm_d_Aqk = _full_token_tile(d_Aqk_source, 0, CHUNK_SIZE)
    # This track only ever receives a complete chunk, so the saved caches are
    # fully defined and the original-stride view stays valid here. Tails are
    # handled by _finish_masked_track_chunk, which masks undefined columns.
    gm_inverse = _full_token_tile(inverse_source, inverse_row_start, CHUNK_SIZE)
    gm_qg = _full_token_tile(qg_source, raw_row_start, KEY_DIM)
    gm_kg = _full_token_tile(kg_source, raw_row_start, KEY_DIM)
    gm_d_value = _full_token_tile(value_destination, raw_row_start, VALUE_DIM)
    if get_subblock_id() == 0:
        vector.load_fp32_row(
            d_gate_last_source,
            get_block_idx(),
            gm_d_gate_last,
            scratch_chunk,
            True,
            SUPPORTED_HEAD_DIM,
            6,
        )
    for row_half in range(get_subblock_id(), 2, get_subblock_dim()):
        half_start = row_half * (CHUNK_SIZE // 2)
        vector.load_full_chunk_rows(
            d_v_new_source,
            compact_row_start + half_start,
            gm_d_v_new_low,
            half_start,
            SUPPORTED_HEAD_DIM,
            True,
            resident=resident_dr,
        )
        vector.load_full_chunk_rows(
            d_w_source,
            compact_row_start + half_start,
            gm_d_w_low,
            half_start,
            SUPPORTED_HEAD_DIM,
            True,
            resident=resident_dw,
        )
    diagonal_ready = 1
    if get_subblock_id() == 0:
        if beta_source.physical_layout.stride[-2] == 1:
            vector.load_contiguous_beta_chunk(
                beta_source, raw_row_start, gm_beta, scratch_chunk
            )
        else:
            vector.load_strided_beta_chunk(
                beta_source, raw_row_start, gm_beta, scratch_chunk
            )
    _sync_cube_vector_handoff(0)
    process.process_chunk(
        gm_inverse,
        gm_values,
        gm_keys,
        gm_gamma,
        gm_beta,
        gm_d_v_new_low,
        gm_d_w_low,
        gm_weighted_v,
        gm_weighted_k,
        gm_d_beta_v,
        gm_d_beta_k,
        gm_d_beta_wy,
        gm_d_lower_unmasked,
        gm_qg,
        gm_kg,
        gm_d_qg,
        gm_d_kg,
        gm_d_gate_last,
        gm_d_query_base,
        gm_d_key_base,
        gm_d_gate_base,
        gm_query,
        gm_d_Aqk,
        gm_d_beta_matrix,
        gm_d_query_pair,
        gm_d_key_pair,
        gm_d_gate_pair,
        gm_d_beta_pair,
        gm_d_value,
        gm_d_beta,
        scale,
        fused_beta,
        inverse_factor,
        scratch_chunk,
        valid_rows,
        diagonal_ready,
        _full_token_tile(d_v_new_source, compact_row_start, SUPPORTED_HEAD_DIM),
        _full_token_tile(d_w_source, compact_row_start, SUPPORTED_HEAD_DIM),
    )
    if const_expr(single_aiv):
        # Keep one 32-row UB working set. Finish Q/K before reusing it for
        # the second half, and carry the gate terminal prefix across both.
        vector._reset_fused_terminal()
        row_shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
        for row_half in range_constexpr(0, 2):
            vector.prefetch_fused_base_half(
                gm_qg,
                gm_kg,
                gm_gamma,
                gm_d_beta_k,
                gm_d_kg,
                gm_d_gate_last,
                scratch_chunk,
                row_half,
                gm_dqg=gm_d_qg,
            )
            mem_copy(
                vector.batch_fp32[0],
                tile_slice(gm_d_query_pair, row_shape, (row_half, 0)),
            )
            mem_copy(
                vector.batch_fp32[1],
                tile_slice(gm_d_key_pair, row_shape, (row_half, 0)),
            )
            mem_copy(
                vector.batch_fp32[2],
                tile_slice(gm_d_gate_pair, row_shape, (row_half, 0)),
            )
            mem_copy(
                vector.batch_bf16[0], tile_slice(gm_query, row_shape, (row_half, 0))
            )
            mem_copy(
                vector.batch_bf16[1], tile_slice(gm_keys, row_shape, (row_half, 0))
            )
            vector.fuse_base_chunk(
                gm_keys,
                gm_qg,
                gm_kg,
                gm_gamma,
                gm_d_beta_k,
                gm_d_qg,
                gm_d_kg,
                gm_d_gate_last,
                gm_d_gate_pair,
                scratch_chunk,
                row_half=row_half,
            )
            vector.finish_single_head_chunk(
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
                scratch_chunk,
                raw_batch,
                qk_head,
                raw_row_start,
                raw_batch,
                raw_row_start,
                use_l2norm,
                resident_pair=True,
                selected_half=row_half,
            )
        vec_sync_all()
    elif const_expr(aligned_only):
        # Exchange feature-owned direct outputs into the row ownership used by
        # gate and normalization epilogues, then add base terms in the same UB.
        row_shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
        half_tile = scratch_chunk * 2 + get_subblock_id()
        if const_expr(not cube_causal):
            mem_copy(
                vector.batch_fp32[0],
                tile_slice(gm_d_query_pair, row_shape, (half_tile, 0)),
            )
            mem_copy(
                vector.batch_fp32[1],
                tile_slice(gm_d_key_pair, row_shape, (half_tile, 0)),
            )
            mem_copy(
                vector.batch_fp32[2],
                tile_slice(gm_d_gate_pair, row_shape, (half_tile, 0)),
            )
            mem_copy(
                vector.batch_bf16[0], tile_slice(gm_query, row_shape, (half_tile, 0))
            )
            mem_copy(
                vector.batch_bf16[1], tile_slice(gm_keys, row_shape, (half_tile, 0))
            )
        vector.fuse_base_chunk(
            gm_keys,
            gm_qg,
            gm_kg,
            gm_gamma,
            gm_d_beta_k,
            gm_d_qg,
            gm_d_kg,
            gm_d_gate_last,
            gm_d_gate_pair,
            scratch_chunk,
            resident_dqg,
        )
        if const_expr(cube_causal):
            _sync_cube_vector_handoff(0)
        else:
            # The gate epilogue consumes both AIVs' updated feature rows.
            # Cube has no work here; the final chunk handoff protects reuse.
            _sync_vector_partials(0)
            _rewind_grad_buffers(reset_sync_id=True)
    vector.begin_gate_chunk()
    alog = gm_A_log[value_head]
    first_half = get_subblock_id()
    half_stride = get_subblock_dim()
    for half in range(first_half, 2, half_stride):
        vector.begin_gate_half()
        vector.gate_full_chunk(
            gm_d_gate_base,
            gm_d_gate_pair,
            raw_gate_source,
            gm_dt_bias,
            gate_destination,
            scratch_chunk,
            raw_row_start,
            half,
            value_head,
            alog,
            has_bias,
            False,
            lower_bound,
        )
        vector.accumulate_gate_chunk(half)
    # ValueBetaEpilogue wrote the final dV tile directly.
    if get_subblock_id() == 0:
        beta_output_rows = valid_rows
        if (
            beta_output_rows == CHUNK_SIZE
            and beta_destination.physical_layout.stride[-2] == 1
        ):
            vector.store_contiguous_beta_chunk(
                gm_d_beta, scratch_chunk, beta_destination, raw_row_start
            )
            beta_output_rows = 0
        for row in range(beta_output_rows):
            scratch_row = scratch_chunk * CHUNK_SIZE + row
            raw_row = raw_row_start + row
            vector.store_beta_scalar(gm_d_beta, scratch_row, beta_destination, raw_row)
    # This value head is the only contributor to its Q/K head.
    # Consume the just-produced rows before the next chunk.
    if const_expr(not single_aiv):
        vector.finish_single_head_chunk(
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
            scratch_chunk,
            raw_batch,
            qk_head,
            raw_row_start,
            raw_batch,
            raw_row_start,
            use_l2norm,
            aligned_only or cube_causal,
        )

    vector.finish_gate_task_atomic(gm_public_dA, gm_public_dBias, value_head, has_bias)

    if padded_layout and selected_chunk == 0:
        vector.zero_task_padding(
            gm_public_d_value,
            gm_public_d_beta,
            gm_public_d_gate,
            gm_public_d_query,
            gm_public_d_key,
            seq_idx,
            value_head,
            1,
            seq_len,
        )
    if const_expr(aligned_only):
        # process_chunk has retired the Cube consumers. Notify Cube when the
        # vector epilogues finish, before it reuses the shared UB storage.
        _finish_aligned_chunk_handoff()
    else:
        _sync_cube_vector_handoff(1)


@jit
def _select_chunk_input(
    source, staged, source_row, chunk, width: Constexpr[int], direct
):
    """Select complete original GM rows or the existing padded staging tile."""
    selected = tile_slice(staged, (CHUNK_SIZE, width), (chunk, 0))
    if const_expr(source.dtype == staged.dtype):
        if direct:
            selected = _full_token_tile(source, source_row, width)
    return selected


@jit
def _finish_masked_track_chunk(
    gm_effective_query,
    gm_effective_key,
    gm_value,
    gm_activated_beta,
    gm_Akk,
    gm_saved_qg,
    gm_saved_kg,
    gm_g_cumsum,
    gm_stage_two_d_v_new,
    gm_stage_two_d_w,
    gm_stage_two_d_qg,
    gm_stage_two_d_kg,
    gm_stage_two_d_Aqk,
    gm_stage_two_d_gate_last,
    gm_task_metadata,
    gm_sequence_lengths,
    gm_public_d_value,
    gm_public_d_beta,
    gm_raw_gate,
    gm_A_log,
    gm_dt_bias,
    gm_q_rstd,
    gm_k_rstd,
    gm_public_d_query,
    gm_public_d_key,
    gm_public_d_gate,
    gm_public_dA,
    gm_public_dBias,
    gm_inverse,
    gm_values,
    gm_keys,
    gm_gamma,
    gm_beta,
    gm_d_v_new_low,
    gm_d_w_low,
    gm_weighted_v,
    gm_weighted_k,
    gm_d_beta_v,
    gm_d_beta_k,
    gm_d_beta_wy,
    gm_d_lower_unmasked,
    gm_qg,
    gm_kg,
    gm_d_qg,
    gm_d_kg,
    gm_d_gate_last,
    gm_d_query_base,
    gm_d_key_base,
    gm_d_gate_base,
    gm_query,
    gm_d_Aqk,
    gm_d_beta_matrix,
    gm_d_query_pair,
    gm_d_key_pair,
    gm_d_gate_pair,
    gm_d_beta_pair,
    gm_d_value,
    gm_d_beta,
    scale: dtypes.float32,
    fused_beta: dtypes.int64,
    inverse_factor: dtypes.float32,
    heads_per_key_head: dtypes.int64,
    fused_gate: dtypes.int64,
    has_bias: dtypes.int64,
    use_l2norm: dtypes.int64,
    softplus: dtypes.int64,
    lower_bound: dtypes.float32,
    beta_fp32: Constexpr[bool],
    padded_layout: dtypes.int64,
    selected_task: dtypes.int64,
    selected_chunk: dtypes.int64,
    staged: Constexpr[bool] = False,
    round_raw_gate: Constexpr[bool] = False,
    resident_dqg=None,
    resident_dr=None,
    resident_dw=None,
    task_context=None,
    cached_dr_low=None,
    staged_gate_bins=None,
    use_staged_gate_bins=0,
    publish_staged_gate_bins=0,
):
    process = ChunkBackward(
        round_raw_gate=round_raw_gate,
        bounded_decay=fused_gate * (1 - softplus),
        prefetch_base_inputs=staged and _single_aiv() and resident_dqg is not None,
    )
    vector = process.vector
    block_idx = get_block_idx()
    task = selected_task
    if const_expr(task_context is None):
        context = _metadata._task_info(gm_task_metadata, gm_sequence_lengths, task)
    else:
        context = task_context
    gradient_slot = get_block_idx()
    if const_expr(staged):
        gradient_slot = context[6] + task + selected_chunk
    (
        seq_idx,
        compact_token_start,
        first_chunk,
        chunks,
        seq_len,
        value_head,
        flat_chunk_start,
    ) = context
    raw_batch = 0
    raw_token_start = compact_token_start
    if padded_layout:
        raw_batch = seq_idx
        raw_token_start = 0
    qk_head = value_head // heads_per_key_head
    query_source = gm_effective_query[raw_batch, qk_head, None, None]
    key_source = gm_effective_key[raw_batch, qk_head, None, None]
    value_source = gm_value[raw_batch, value_head, None, None]
    qg_source = gm_saved_qg[raw_batch, value_head, None, None]
    kg_source = gm_saved_kg[raw_batch, value_head, None, None]
    gamma_source = gm_g_cumsum[raw_batch, value_head, None, None]
    if const_expr(resident_dr is not None):
        d_v_new_source = from_tensor(
            resident_dr, layout=make_layout((1, 1, CHUNK_SIZE, SUPPORTED_HEAD_DIM))
        )
    else:
        d_v_new_source = gm_stage_two_d_v_new[0, 0, None, None]
    if const_expr(resident_dw is not None):
        d_w_source = from_tensor(
            resident_dw, layout=make_layout((1, 1, CHUNK_SIZE, SUPPORTED_HEAD_DIM))
        )
    else:
        d_w_source = gm_stage_two_d_w[0, 0, None, None]
    if const_expr(resident_dqg is not None):
        d_qg_source = from_tensor(
            resident_dqg, layout=make_layout((1, 1, CHUNK_SIZE, SUPPORTED_HEAD_DIM))
        )
    else:
        d_qg_source = gm_stage_two_d_qg[0, 0, None, None]
    d_kg_source = gm_stage_two_d_kg[0, 0, None, None]
    d_gate_last_source = gm_stage_two_d_gate_last[0, 0, None, None]
    beta_source = gm_activated_beta[raw_batch, value_head, None, None]
    value_destination = gm_public_d_value[raw_batch, value_head, None, None]
    beta_destination = gm_public_d_beta[raw_batch, value_head, None, 0]
    raw_gate_source = gm_raw_gate[raw_batch, value_head, None, None]
    gate_destination = gm_public_d_gate[raw_batch, value_head, None, None]
    chunk = selected_chunk
    if fused_gate:
        if chunk < chunks:
            vector.begin_gate_task()
    if gm_inverse.shape[0] > 0:
        if chunk < chunks:
            # Preserve this head's contributions until the group is complete.
            scratch_chunk = (
                block_idx * heads_per_key_head + value_head % heads_per_key_head
            )
            valid_rows = seq_len - chunk * CHUNK_SIZE
            if valid_rows > CHUNK_SIZE:
                valid_rows = CHUNK_SIZE
            raw_row_start = raw_token_start + chunk * CHUNK_SIZE
            compact_row_start = gradient_slot * CHUNK_SIZE
            value_row = compact_row_start
            weight_row = compact_row_start
            query_row = compact_row_start
            if const_expr(resident_dr is not None):
                value_row = 0
            if const_expr(resident_dw is not None):
                weight_row = 0
            if const_expr(resident_dqg is not None):
                query_row = 0
            inverse_batch = dtypes.int64(raw_batch)
            inverse_row_start = raw_row_start
            inverse_source = gm_Akk[inverse_batch, value_head, None, None]
            d_Aqk_source = gm_stage_two_d_Aqk[gradient_slot, 0, None, None]
            single_aiv = _single_aiv()
            direct_inputs = 0
            if const_expr(
                single_aiv
                and query_source.dtype == gm_query.dtype
                and key_source.dtype == gm_keys.dtype
                and value_source.dtype == gm_values.dtype
                and inverse_source.dtype == gm_inverse.dtype
                and qg_source.dtype == gm_qg.dtype
                and kg_source.dtype == gm_kg.dtype
                and gamma_source.dtype == gm_gamma.dtype
            ):
                if (
                    valid_rows == CHUNK_SIZE
                    and query_source.physical_layout.stride[-1] == 1
                    and key_source.physical_layout.stride[-1] == 1
                    and value_source.physical_layout.stride[-1] == 1
                    and inverse_source.physical_layout.stride[-1] == 1
                    and qg_source.physical_layout.stride[-1] == 1
                    and kg_source.physical_layout.stride[-1] == 1
                    and gamma_source.physical_layout.stride[-1] == 1
                ):
                    direct_inputs = 1
            if get_subblock_id() == 0 and not single_aiv:
                vector.load_fp32_row(
                    d_gate_last_source,
                    gradient_slot,
                    gm_d_gate_last,
                    scratch_chunk,
                    True,
                    SUPPORTED_HEAD_DIM,
                    6,
                )
            if const_expr(single_aiv):
                if direct_inputs == 0:
                    vector.load_full_chunk_rows(
                        key_source,
                        raw_row_start,
                        gm_keys,
                        scratch_chunk * CHUNK_SIZE,
                        SUPPORTED_HEAD_DIM,
                        valid_rows=valid_rows,
                        rows=CHUNK_SIZE,
                        fixed_tail_rows=True,
                    )
                if direct_inputs == 0:
                    vector.load_full_chunk_rows(
                        value_source,
                        raw_row_start,
                        gm_values,
                        scratch_chunk * CHUNK_SIZE,
                        SUPPORTED_HEAD_DIM,
                        valid_rows=valid_rows,
                        rows=CHUNK_SIZE,
                        fixed_tail_rows=True,
                    )
            diagonal_ready = 0
            for row_half in range(get_subblock_id(), 2, get_subblock_dim()):
                half_start = row_half * (CHUNK_SIZE // 2)
                destination_row = scratch_chunk * CHUNK_SIZE + half_start
                if direct_inputs == 0:
                    vector.load_full_chunk_rows(
                        query_source,
                        raw_row_start + half_start,
                        gm_query,
                        destination_row,
                        SUPPORTED_HEAD_DIM,
                        valid_rows=max(
                            0, min(CHUNK_SIZE // 2, valid_rows - half_start)
                        ),
                    )
                if const_expr(not single_aiv):
                    if direct_inputs == 0:
                        vector.load_full_chunk_rows(
                            key_source,
                            raw_row_start + half_start,
                            gm_keys,
                            destination_row,
                            SUPPORTED_HEAD_DIM,
                            valid_rows=max(
                                0, min(CHUNK_SIZE // 2, valid_rows - half_start)
                            ),
                            fixed_tail_rows=True,
                        )
                    if direct_inputs == 0:
                        vector.load_full_chunk_rows(
                            value_source,
                            raw_row_start + half_start,
                            gm_values,
                            destination_row,
                            SUPPORTED_HEAD_DIM,
                            valid_rows=max(
                                0, min(CHUNK_SIZE // 2, valid_rows - half_start)
                            ),
                            fixed_tail_rows=True,
                        )
                if direct_inputs == 0:
                    vector.load_full_chunk_rows(
                        inverse_source,
                        inverse_row_start + half_start,
                        gm_inverse,
                        destination_row,
                        CHUNK_SIZE,
                        valid_rows=max(
                            0, min(CHUNK_SIZE // 2, valid_rows - half_start)
                        ),
                        column_limit=valid_rows,
                    )
                if direct_inputs == 0:
                    vector.load_full_chunk_rows(
                        qg_source,
                        raw_row_start + half_start,
                        gm_qg,
                        destination_row,
                        SUPPORTED_HEAD_DIM,
                        valid_rows=max(
                            0, min(CHUNK_SIZE // 2, valid_rows - half_start)
                        ),
                    )
                if direct_inputs == 0:
                    vector.load_full_chunk_rows(
                        kg_source,
                        raw_row_start + half_start,
                        gm_kg,
                        destination_row,
                        SUPPORTED_HEAD_DIM,
                        valid_rows=max(
                            0, min(CHUNK_SIZE // 2, valid_rows - half_start)
                        ),
                    )
                if direct_inputs == 0:
                    vector.load_full_chunk_rows(
                        gamma_source,
                        raw_row_start + half_start,
                        gm_gamma,
                        destination_row,
                        SUPPORTED_HEAD_DIM,
                        valid_rows=max(
                            0, min(CHUNK_SIZE // 2, valid_rows - half_start)
                        ),
                    )
                if const_expr(cached_dr_low is None):
                    vector.load_full_chunk_rows(
                        d_v_new_source,
                        value_row + half_start,
                        gm_d_v_new_low,
                        destination_row,
                        SUPPORTED_HEAD_DIM,
                        True,
                        valid_rows=max(
                            0, min(CHUNK_SIZE // 2, valid_rows - half_start)
                        ),
                    )
                vector.load_full_chunk_rows(
                    d_w_source,
                    weight_row + half_start,
                    gm_d_w_low,
                    destination_row,
                    SUPPORTED_HEAD_DIM,
                    True,
                    valid_rows=max(0, min(CHUNK_SIZE // 2, valid_rows - half_start)),
                )
                if const_expr(not single_aiv or resident_dqg is None):
                    vector.load_full_chunk_rows(
                        d_qg_source,
                        query_row + half_start,
                        gm_d_qg,
                        destination_row,
                        SUPPORTED_HEAD_DIM,
                        valid_rows=max(
                            0, min(CHUNK_SIZE // 2, valid_rows - half_start)
                        ),
                    )
                if direct_inputs == 0:
                    vector.load_full_chunk_rows(
                        d_kg_source,
                        compact_row_start + half_start,
                        gm_d_kg,
                        destination_row,
                        SUPPORTED_HEAD_DIM,
                        valid_rows=max(
                            0, min(CHUNK_SIZE // 2, valid_rows - half_start)
                        ),
                    )
                if direct_inputs == 0:
                    vector.load_full_chunk_rows(
                        d_Aqk_source,
                        half_start,
                        gm_d_Aqk,
                        destination_row,
                        CHUNK_SIZE,
                        valid_rows=max(
                            0, min(CHUNK_SIZE // 2, valid_rows - half_start)
                        ),
                    )
            if const_expr(vector.correct_wy_diagonal):
                if valid_rows == CHUNK_SIZE:
                    diagonal_ready = 1
            if get_subblock_id() == 0:
                if valid_rows == CHUNK_SIZE:
                    if beta_source.physical_layout.stride[-2] == 1:
                        vector.load_contiguous_beta_chunk(
                            beta_source, raw_row_start, gm_beta, scratch_chunk
                        )
                    else:
                        vector.load_strided_beta_chunk(
                            beta_source, raw_row_start, gm_beta, scratch_chunk
                        )
                else:
                    vector.load_beta_window(
                        beta_source, raw_row_start, gm_beta, scratch_chunk, valid_rows
                    )
            _sync_cube_vector_handoff(0, reset_sync_id=True)
            prepared_dr = None
            if const_expr(cached_dr_low is not None):
                # The state producer already rounded and padded this per-core
                # operand. WY residual correction still reads resident FP32 dR.
                prepared_dr = tile_slice(
                    cached_dr_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)
                )
            process_chunk = scratch_chunk
            process_gm_inverse = gm_inverse
            process_gm_values = gm_values
            process_gm_keys = gm_keys
            process_gm_gamma = gm_gamma
            process_gm_beta = gm_beta
            process_gm_d_v_new_low = gm_d_v_new_low
            process_gm_d_w_low = gm_d_w_low
            process_gm_weighted_v = gm_weighted_v
            process_gm_weighted_k = gm_weighted_k
            process_gm_d_beta_v = gm_d_beta_v
            process_gm_d_beta_k = gm_d_beta_k
            process_gm_d_beta_wy = gm_d_beta_wy
            process_gm_d_lower_unmasked = gm_d_lower_unmasked
            process_gm_qg = gm_qg
            process_gm_kg = gm_kg
            process_gm_d_qg = gm_d_qg
            process_gm_d_kg = gm_d_kg
            process_gm_d_gate_last = gm_d_gate_last
            process_gm_d_query_base = gm_d_query_base
            process_gm_d_key_base = gm_d_key_base
            process_gm_d_gate_base = gm_d_gate_base
            process_gm_query = gm_query
            process_gm_d_Aqk = gm_d_Aqk
            process_gm_d_beta_matrix = gm_d_beta_matrix
            process_gm_d_query_pair = gm_d_query_pair
            process_gm_d_key_pair = gm_d_key_pair
            process_gm_d_gate_pair = gm_d_gate_pair
            process_gm_d_beta_pair = gm_d_beta_pair
            process_gm_d_value = gm_d_value
            process_gm_d_beta = gm_d_beta
            if const_expr(single_aiv):
                process_chunk = 0
                process_gm_inverse = _select_chunk_input(
                    inverse_source,
                    gm_inverse,
                    inverse_row_start,
                    scratch_chunk,
                    CHUNK_SIZE,
                    direct_inputs,
                )
                process_gm_values = _select_chunk_input(
                    value_source,
                    gm_values,
                    raw_row_start,
                    scratch_chunk,
                    SUPPORTED_HEAD_DIM,
                    direct_inputs,
                )
                process_gm_keys = _select_chunk_input(
                    key_source,
                    gm_keys,
                    raw_row_start,
                    scratch_chunk,
                    SUPPORTED_HEAD_DIM,
                    direct_inputs,
                )
                process_gm_gamma = _select_chunk_input(
                    gamma_source,
                    gm_gamma,
                    raw_row_start,
                    scratch_chunk,
                    SUPPORTED_HEAD_DIM,
                    direct_inputs,
                )
                process_gm_beta = tile_slice(gm_beta, (CHUNK_SIZE,), (scratch_chunk,))
                process_gm_d_v_new_low = tile_slice(
                    gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
                )
                process_gm_d_w_low = tile_slice(
                    gm_d_w_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
                )
                process_gm_weighted_v = tile_slice(
                    gm_weighted_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
                )
                process_gm_weighted_k = tile_slice(
                    gm_weighted_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
                )
                process_gm_d_beta_v = tile_slice(
                    gm_d_beta_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
                )
                process_gm_d_beta_k = tile_slice(
                    gm_d_beta_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
                )
                process_gm_d_beta_wy = tile_slice(
                    gm_d_beta_wy, (CHUNK_SIZE,), (scratch_chunk,)
                )
                process_gm_d_lower_unmasked = tile_slice(
                    gm_d_lower_unmasked, (CHUNK_SIZE, CHUNK_SIZE), (scratch_chunk, 0)
                )
                process_gm_qg = _select_chunk_input(
                    qg_source,
                    gm_qg,
                    raw_row_start,
                    scratch_chunk,
                    SUPPORTED_HEAD_DIM,
                    direct_inputs,
                )
                process_gm_kg = _select_chunk_input(
                    kg_source,
                    gm_kg,
                    raw_row_start,
                    scratch_chunk,
                    SUPPORTED_HEAD_DIM,
                    direct_inputs,
                )
                process_gm_d_qg = tile_slice(
                    gm_d_qg, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
                )
                if const_expr(resident_dqg is not None):
                    process_gm_d_qg = _full_token_tile(
                        d_qg_source, query_row, SUPPORTED_HEAD_DIM
                    )
                process_gm_d_kg = _select_chunk_input(
                    d_kg_source,
                    gm_d_kg,
                    compact_row_start,
                    scratch_chunk,
                    SUPPORTED_HEAD_DIM,
                    direct_inputs,
                )
                process_gm_d_gate_last = tile_slice(
                    d_gate_last_source, (1, SUPPORTED_HEAD_DIM), (gradient_slot, 0)
                )
                process_gm_d_query_base = tile_slice(
                    gm_d_query_base,
                    (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                    (scratch_chunk, 0),
                )
                process_gm_d_key_base = tile_slice(
                    gm_d_key_base, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
                )
                process_gm_d_gate_base = tile_slice(
                    gm_d_gate_base, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
                )
                process_gm_query = _select_chunk_input(
                    query_source,
                    gm_query,
                    raw_row_start,
                    scratch_chunk,
                    SUPPORTED_HEAD_DIM,
                    direct_inputs,
                )
                process_gm_d_Aqk = _select_chunk_input(
                    d_Aqk_source, gm_d_Aqk, 0, scratch_chunk, CHUNK_SIZE, direct_inputs
                )
                process_gm_d_beta_matrix = tile_slice(
                    gm_d_beta_matrix,
                    (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                    (scratch_chunk, 0),
                )
                process_gm_d_query_pair = tile_slice(
                    gm_d_query_pair,
                    (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                    (scratch_chunk, 0),
                )
                process_gm_d_key_pair = tile_slice(
                    gm_d_key_pair, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
                )
                process_gm_d_gate_pair = tile_slice(
                    gm_d_gate_pair, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
                )
                process_gm_d_beta_pair = tile_slice(
                    gm_d_beta_pair, (CHUNK_SIZE,), (scratch_chunk,)
                )
                process_gm_d_value = tile_slice(
                    gm_d_value, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
                )
                process_gm_d_beta = tile_slice(
                    gm_d_beta, (CHUNK_SIZE,), (scratch_chunk,)
                )
            process.process_chunk(
                process_gm_inverse,
                process_gm_values,
                process_gm_keys,
                process_gm_gamma,
                process_gm_beta,
                process_gm_d_v_new_low,
                process_gm_d_w_low,
                process_gm_weighted_v,
                process_gm_weighted_k,
                process_gm_d_beta_v,
                process_gm_d_beta_k,
                process_gm_d_beta_wy,
                process_gm_d_lower_unmasked,
                process_gm_qg,
                process_gm_kg,
                process_gm_d_qg,
                process_gm_d_kg,
                process_gm_d_gate_last,
                process_gm_d_query_base,
                process_gm_d_key_base,
                process_gm_d_gate_base,
                process_gm_query,
                process_gm_d_Aqk,
                process_gm_d_beta_matrix,
                process_gm_d_query_pair,
                process_gm_d_key_pair,
                process_gm_d_gate_pair,
                process_gm_d_beta_pair,
                process_gm_d_value,
                process_gm_d_beta,
                scale,
                fused_beta,
                inverse_factor,
                process_chunk,
                valid_rows,
                diagonal_ready,
                _full_token_tile(d_v_new_source, value_row, SUPPORTED_HEAD_DIM),
                _full_token_tile(d_w_source, weight_row, SUPPORTED_HEAD_DIM),
                prepared_dr=prepared_dr,
            )
            # This process uses DirectCausalDelta and has already joined Cube.
            # Keep the chunk's final complete handoff below for the next scan.
            _sync_completed_cube_epilogue(1, reset_sync_id=True)
            vector.begin_gate_chunk()
            alog = 0.0
            if fused_gate:
                alog = gm_A_log[value_head]
            first_half = get_subblock_id()
            half_stride = get_subblock_dim()
            for half in range(first_half, 2, half_stride):
                vector.begin_gate_half()
                gate_rows = valid_rows
                if fused_gate:
                    if valid_rows == CHUNK_SIZE:
                        vector.gate_full_chunk(
                            gm_d_gate_base,
                            gm_d_gate_pair,
                            raw_gate_source,
                            gm_dt_bias,
                            gate_destination,
                            scratch_chunk,
                            raw_row_start,
                            half,
                            value_head,
                            alog,
                            has_bias,
                            softplus,
                            lower_bound,
                        )
                        gate_rows = 0
                    else:
                        vector.gate_padded_chunk(
                            gm_d_gate_base,
                            gm_d_gate_pair,
                            raw_gate_source,
                            gm_dt_bias,
                            gate_destination,
                            scratch_chunk,
                            raw_row_start,
                            valid_rows,
                            half,
                            value_head,
                            alog,
                            has_bias,
                            softplus,
                            lower_bound,
                        )
                        gate_rows = 0
                for reverse_row in range(gate_rows):
                    row = valid_rows - reverse_row - 1
                    vector.gate_row(
                        gm_d_gate_base,
                        gm_d_gate_pair,
                        raw_gate_source,
                        gm_dt_bias,
                        gate_destination,
                        scratch_chunk * CHUNK_SIZE + row,
                        raw_row_start + row,
                        half,
                        value_head,
                        alog,
                        fused_gate,
                        has_bias,
                        softplus,
                        lower_bound,
                    )
                if fused_gate:
                    vector.accumulate_gate_chunk(half)
            for row_half in range(get_subblock_id(), 2, get_subblock_dim()):
                half_start = row_half * (CHUNK_SIZE // 2)
                vector.store_value_window(
                    gm_d_value,
                    scratch_chunk * CHUNK_SIZE + half_start,
                    value_destination,
                    raw_row_start + half_start,
                    max(0, min(CHUNK_SIZE // 2, valid_rows - half_start)),
                )
            if get_subblock_id() == 0:
                beta_output_rows = valid_rows
                if (
                    beta_output_rows == CHUNK_SIZE
                    and beta_destination.physical_layout.stride[-2] == 1
                ):
                    vector.store_contiguous_beta_chunk(
                        gm_d_beta, scratch_chunk, beta_destination, raw_row_start
                    )
                    beta_output_rows = 0
                if beta_output_rows > 0:
                    vector.store_beta_window(
                        gm_d_beta,
                        scratch_chunk,
                        beta_destination,
                        raw_row_start,
                        beta_output_rows,
                    )
            if heads_per_key_head == 1:
                # This value head is the only contributor to its Q/K head.
                # Consume the just-produced rows before the next chunk.
                head_output_rows = valid_rows
                head_output_start = 0
                if valid_rows == CHUNK_SIZE:
                    vector.finish_single_head_chunk(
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
                        scratch_chunk,
                        raw_batch,
                        qk_head,
                        raw_row_start,
                        raw_batch,
                        raw_row_start,
                        use_l2norm,
                    )
                    head_output_rows = 0
                elif valid_rows >= vector.head_batch_rows:
                    vector.finish_single_head_chunk(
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
                        scratch_chunk,
                        raw_batch,
                        qk_head,
                        raw_row_start,
                        raw_batch,
                        raw_row_start,
                        use_l2norm,
                        valid_rows=valid_rows,
                    )
                    head_output_start = (
                        valid_rows // vector.head_batch_rows
                    ) * vector.head_batch_rows
                for row in range(
                    head_output_start + get_subblock_id(),
                    head_output_rows,
                    get_subblock_dim(),
                ):
                    scratch_row = scratch_chunk * CHUNK_SIZE + row
                    vector.begin_head_row()
                    vector.add_head_row(
                        gm_d_query_base,
                        gm_d_query_pair,
                        gm_d_key_base,
                        gm_d_key_pair,
                        scratch_row,
                    )
                    vector.finish_head_row(
                        gm_effective_query,
                        gm_effective_key,
                        gm_q_rstd,
                        gm_k_rstd,
                        gm_public_d_query,
                        gm_public_d_key,
                        raw_batch,
                        qk_head,
                        raw_row_start + row,
                        raw_batch,
                        raw_row_start + row,
                        use_l2norm,
                    )
            _sync_cube_vector_handoff(2, reset_sync_id=True)
    if fused_gate:
        if chunk < chunks:
            if const_expr(staged_gate_bins is not None):
                if use_staged_gate_bins:
                    _accumulate_staged_gate_bins(
                        staged_gate_bins,
                        vector.gate_task_bias_sum,
                        vector.gate_task_alog_sum,
                        gm_public_dA,
                        gm_public_dBias,
                        value_head,
                        has_bias,
                        publish_staged_gate_bins,
                    )
            if not use_staged_gate_bins:
                vector.finish_gate_task_atomic(
                    gm_public_dA, gm_public_dBias, value_head, has_bias
                )

    _sync_cube_vector_handoff(1, reset_sync_id=True)
    # Earlier value heads in this group left FP32 Q/K contributions in
    # this core's slots. Only the last head normalizes and writes the sum.
    if (
        gm_effective_query.shape[2] > 0
        and heads_per_key_head > 1
        and value_head % heads_per_key_head == heads_per_key_head - 1
    ):
        chunk_start = selected_chunk * CHUNK_SIZE
        valid = min(CHUNK_SIZE, max(seq_len - chunk_start, 0))
        for row in range(get_subblock_id(), valid, get_subblock_dim()):
            vector.begin_head_row()
            for local_head in range(heads_per_key_head):
                scratch_row = (
                    block_idx * heads_per_key_head + local_head
                ) * CHUNK_SIZE + row
                vector.add_head_row(
                    gm_d_query_base,
                    gm_d_query_pair,
                    gm_d_key_base,
                    gm_d_key_pair,
                    scratch_row,
                )
            vector.finish_head_row(
                gm_effective_query,
                gm_effective_key,
                gm_q_rstd,
                gm_k_rstd,
                gm_public_d_query,
                gm_public_d_key,
                raw_batch,
                qk_head,
                raw_token_start + chunk_start + row,
                raw_batch,
                raw_token_start + chunk_start + row,
                use_l2norm,
            )

    if padded_layout and selected_chunk == 0:
        vector.zero_task_padding(
            gm_public_d_value,
            gm_public_d_beta,
            gm_public_d_gate,
            gm_public_d_query,
            gm_public_d_key,
            seq_idx,
            value_head,
            heads_per_key_head,
            seq_len,
        )
    _sync_cube_vector_handoff(2, reset_sync_id=True)


class ChunkGradientMatmul:
    """Cube contractions for WY, inverse, and causal gradients."""

    def __init__(self, causal_results=None, causal_l1=None, stacked_matrix=None):
        self.stacked_matrix = stacked_matrix
        self.use_stacked = stacked_matrix is not None
        self.causal_l1 = causal_l1
        self.direct_results = causal_results is not None
        self.causal_results = causal_results
        # Each contraction consumes its L0 inputs before loading the next pair.
        self._operand_a_storage = _cube_ring(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((2 * CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        )
        self._operand_b_storage = _cube_ring(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((2 * CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        )
        if self.use_stacked:
            self.stacked_a = _MatrixSlotView(
                self._operand_a_storage, (2 * CHUNK_SIZE, CHUNK_SIZE)
            )
        # WY, inverse and causal products consume each result sequentially.
        self.shared_c = _cube_ring(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((2 * CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        )
        # Stage 1 runs after Stage 2 in the fused kernel. These addresses
        # reuse its L0 range and stay disjoint within Stage 1.
        self.inverse_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        )
        self.gradient_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        )
        self.key_gradient_l1 = self.gradient_l1
        if _single_aiv():
            self.key_gradient_l1 = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
                depth=1,
            )
        self.inverse_l0a = _MatrixSlotView(
            self._operand_a_storage, (CHUNK_SIZE, CHUNK_SIZE)
        )
        self.gradient_l0b = _MatrixSlotView(
            self._operand_b_storage, (SUPPORTED_HEAD_DIM, CHUNK_SIZE)
        )
        self.gradient_l0c = (
            self.shared_c
            if self.use_stacked
            else _MatrixSlotView(self.shared_c, (CHUNK_SIZE, SUPPORTED_HEAD_DIM))
        )
        self.pair_left_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        )
        self.pair_right_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        )
        self.pair_left_l0a = _MatrixSlotView(
            self._operand_a_storage, (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
        )
        self.pair_right_l0b = _MatrixSlotView(
            self._operand_b_storage, (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
        )
        self.pair_l0c = (
            self.shared_c
            if self.use_stacked
            else _MatrixSlotView(self.shared_c, (CHUNK_SIZE, CHUNK_SIZE))
        )

        self.left_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        )
        self.right_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        )
        self.left_l0a = _MatrixSlotView(
            self._operand_a_storage, (CHUNK_SIZE, CHUNK_SIZE)
        )
        self.right_l0b = _MatrixSlotView(
            self._operand_b_storage, (CHUNK_SIZE, CHUNK_SIZE)
        )
        self.inverse_result_l0c = (
            self.shared_c
            if self.use_stacked
            else _MatrixSlotView(self.shared_c, (CHUNK_SIZE, CHUNK_SIZE))
        )
        self.matrix_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        )
        self.feature_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        )
        self.matrix_l0a = _MatrixSlotView(
            self._operand_a_storage, (CHUNK_SIZE, CHUNK_SIZE)
        )
        self.feature_l0b = _MatrixSlotView(
            self._operand_b_storage, (SUPPORTED_HEAD_DIM, CHUNK_SIZE)
        )
        self.causal_result_l0c = (
            self.shared_c
            if self.use_stacked
            else _MatrixSlotView(self.shared_c, (CHUNK_SIZE, SUPPORTED_HEAD_DIM))
        )

    def compute_weighted_beta_gradient(
        self,
        gm_inverse,
        gm_gradient,
        gm_result,
        *,
        cached_inverse=None,
        key_gradient=False,
    ):
        if cached_inverse is None:
            mem_copy(self.inverse_l1.next_write(), gm_inverse)
            cached_inverse = self.inverse_l1.next_read()
        gradient = self.key_gradient_l1 if key_gradient else self.gradient_l1
        mem_copy(gradient.next_write(), gm_gradient)
        cached_gradient = gradient.next_read()
        mem_copy(self.inverse_l0a.next_write(), cached_inverse.permute((1, 0)))
        mem_copy(
            self.gradient_l0b.next_write(),
            cached_gradient.permute((1, 0)),
        )
        matmul(
            (
                from_tensor(
                    self.gradient_l0c.next_write(),
                    data_format="nz",
                    layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
                )
                if self.use_stacked
                else self.gradient_l0c.next_write()
            ),
            self.inverse_l0a.next_read(),
            self.gradient_l0b.next_read(),
            init=True,
        )
        mem_copy(
            gm_result,
            (
                from_tensor(
                    self.gradient_l0c.next_read(),
                    data_format="nz",
                    layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
                )
                if self.use_stacked
                else self.gradient_l0c.next_read()
            ),
        )
        return cached_inverse, cached_gradient

    def compute_inverse_chain(
        self,
        gm_inverse,
        gm_d_v_new_low,
        gm_d_w_low,
        gm_weighted_v,
        gm_weighted_k,
        gm_d_lower_unmasked,
        *,
        cached_inverse=None,
        cached_dr=None,
        cached_dw=None,
    ):
        # FIXPIPE rounds each intermediate to BF16 directly in L1. Channel
        # dependencies order FIXPIPE -> MTE1 without GM or a Vector round-trip.
        pair_sum = (
            from_tensor(
                self.pair_l0c.next_write(),
                data_format="nz",
                layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)),
            )
            if self.use_stacked
            else self.pair_l0c.next_write()
        )
        dr = cached_dr
        if dr is None:
            mem_copy(self.pair_left_l1.next_write(), gm_d_v_new_low)
            dr = self.pair_left_l1.next_read()
        mem_copy(self.pair_right_l1.next_write(), gm_weighted_v)
        mem_copy(self.pair_left_l0a.next_write(), dr)
        mem_copy(self.pair_right_l0b.next_write(), self.pair_right_l1.next_read())
        matmul(
            pair_sum,
            self.pair_left_l0a.next_read(),
            self.pair_right_l0b.next_read(),
            init=True,
        )
        dw = cached_dw
        if dw is None:
            mem_copy(self.pair_left_l1.next_write(), gm_d_w_low)
            dw = self.pair_left_l1.next_read()
        mem_copy(self.pair_right_l1.next_write(), gm_weighted_k)
        mem_copy(self.pair_left_l0a.next_write(), dw)
        mem_copy(self.pair_right_l0b.next_write(), self.pair_right_l1.next_read())
        matmul(
            pair_sum,
            self.pair_left_l0a.next_read(),
            self.pair_right_l0b.next_read(),
            init=False,
        )
        mem_copy(
            self.right_l1.next_write(),
            (
                from_tensor(
                    self.pair_l0c.next_read(),
                    data_format="nz",
                    layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)),
                )
                if self.use_stacked
                else self.pair_l0c.next_read()
            ),
        )
        inverse = cached_inverse
        if inverse is None:
            mem_copy(self.left_l1.next_write(), gm_inverse)
            inverse = self.left_l1.next_read()
        mem_copy(self.left_l0a.next_write(), inverse.permute((1, 0)))
        mem_copy(self.right_l0b.next_write(), self.right_l1.next_read().permute((1, 0)))
        matmul(
            (
                from_tensor(
                    self.inverse_result_l0c.next_write(),
                    data_format="nz",
                    layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)),
                )
                if self.use_stacked
                else self.inverse_result_l0c.next_write()
            ),
            self.left_l0a.next_read(),
            self.right_l0b.next_read(),
            init=True,
        )
        mem_copy(
            self.left_l1.next_write(),
            (
                from_tensor(
                    self.inverse_result_l0c.next_read(),
                    data_format="nz",
                    layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)),
                )
                if self.use_stacked
                else self.inverse_result_l0c.next_read()
            ),
        )
        inverse = cached_inverse
        if inverse is None:
            mem_copy(self.right_l1.next_write(), gm_inverse)
            inverse = self.right_l1.next_read()
        mem_copy(self.left_l0a.next_write(), self.left_l1.next_read())
        mem_copy(self.right_l0b.next_write(), inverse)
        matmul(
            (
                from_tensor(
                    self.inverse_result_l0c.next_write(),
                    data_format="nz",
                    layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)),
                )
                if self.use_stacked
                else self.inverse_result_l0c.next_write()
            ),
            self.left_l0a.next_read(),
            self.right_l0b.next_read(),
            init=True,
        )
        if const_expr(self.direct_results):
            mem_copy(
                from_tensor(
                    self.causal_results[2],
                    layout=make_layout((CHUNK_SIZE // 2, CHUNK_SIZE)),
                ),
                from_tensor(
                    (
                        from_tensor(
                            self.inverse_result_l0c.next_read(),
                            data_format="nz",
                            layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)),
                        )
                        if self.use_stacked
                        else self.inverse_result_l0c.next_read()
                    ),
                    layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)),
                ).partition(dim=0),
            )
        else:
            mem_copy(
                gm_d_lower_unmasked,
                (
                    from_tensor(
                        self.inverse_result_l0c.next_read(),
                        data_format="nz",
                        layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)),
                    )
                    if self.use_stacked
                    else self.inverse_result_l0c.next_read()
                ),
            )

    def _load_causal_operands(self, gm_matrix, gm_feature, transpose_matrix: bool):
        if const_expr(self.causal_l1 is not None):
            mem_copy(
                self.matrix_l0a.next_write(),
                gm_matrix.permute((1, 0)) if transpose_matrix else gm_matrix,
            )
            mem_copy(self.feature_l0b.next_write(), gm_feature.permute((1, 0)))
        else:
            mem_copy(self.matrix_l1.next_write(), gm_matrix)
            mem_copy(self.feature_l1.next_write(), gm_feature)
            mem_copy(
                self.matrix_l0a.next_write(),
                (
                    self.matrix_l1.next_read().permute((1, 0))
                    if transpose_matrix
                    else self.matrix_l1.next_read()
                ),
            )
            mem_copy(
                self.feature_l0b.next_write(),
                self.feature_l1.next_read().permute((1, 0)),
            )

    def _accumulate_causal_feature_split(
        self,
        gm_matrix,
        gm_feature_high,
        gm_feature_low,
        result,
        transpose_matrix: bool,
        initialize: bool,
    ):
        # Both products use the identical coefficient matrix. Keep its L0A
        # view alive through high then low; only the feature operand changes.
        # No extra storage or change to the FP32 accumulation order is needed.
        self._load_causal_operands(gm_matrix, gm_feature_high, transpose_matrix)
        matrix = self.matrix_l0a.next_read()
        matmul(result, matrix, self.feature_l0b.next_read(), init=initialize)
        if const_expr(self.causal_l1 is not None):
            mem_copy(self.feature_l0b.next_write(), gm_feature_low.permute((1, 0)))
        else:
            mem_copy(self.feature_l1.next_write(), gm_feature_low)
            mem_copy(
                self.feature_l0b.next_write(),
                self.feature_l1.next_read().permute((1, 0)),
            )
        matmul(result, matrix, self.feature_l0b.next_read(), init=False)

    def _compute_causal_feature_split(
        self,
        gm_matrix,
        gm_feature_high,
        gm_feature_low,
        gm_output,
        transpose_matrix: bool,
        output_plane: Constexpr[int] = 0,
    ):
        result = (
            from_tensor(
                self.causal_result_l0c.next_write(),
                data_format="nz",
                layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            )
            if self.use_stacked
            else self.causal_result_l0c.next_write()
        )
        self._accumulate_causal_feature_split(
            gm_matrix, gm_feature_high, gm_feature_low, result, transpose_matrix, True
        )
        if const_expr(self.direct_results):
            mem_copy(
                self.causal_results[output_plane],
                from_tensor(
                    (
                        from_tensor(
                            self.causal_result_l0c.next_read(),
                            data_format="nz",
                            layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
                        )
                        if self.use_stacked
                        else self.causal_result_l0c.next_read()
                    ),
                    layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
                ).partition(dim=0),
            )
        else:
            mem_copy(
                gm_output,
                (
                    from_tensor(
                        self.causal_result_l0c.next_read(),
                        data_format="nz",
                        layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
                    )
                    if self.use_stacked
                    else self.causal_result_l0c.next_read()
                ),
            )

    def compute_causal(
        self,
        gm_output_matrix,
        gm_inverse_matrix,
        gm_inverse_unweighted,
        gm_query_exp,
        gm_key_exp,
        gm_key_inverse_exp,
        gm_d_query_exp,
        gm_d_key_row_exp,
        gm_d_key_col_output,
        gm_d_key_col_inverse,
        gm_d_beta_matrix,
        gm_query_exp_low,
        gm_key_exp_low,
        gm_key_inverse_exp_low,
    ):
        if const_expr(self.causal_l1 is not None):
            gm_query_exp = self.causal_l1[0]
            gm_key_exp = self.causal_l1[1]
            gm_key_inverse_exp = self.causal_l1[2]
            gm_query_exp_low = self.causal_l1[3]
            gm_key_exp_low = self.causal_l1[4]
            gm_key_inverse_exp_low = self.causal_l1[5]
            gm_output_matrix = self.causal_l1[6]
            gm_inverse_unweighted = self.causal_l1[7]
        # The shared row path uses beta * BF16(dL). Use that same dL
        # for the transposed path, with beta carried by the split feature.
        # Independently rounding beta*dL breaks the row/column cancellation
        # of gate derivatives, which the reverse scan amplifies in dA.
        column_inverse = gm_inverse_matrix
        column_inverse = gm_inverse_unweighted
        if const_expr(self.use_stacked):
            self._stacked_query_beta(gm_key_inverse_exp, gm_key_inverse_exp_low)
        else:
            self._compute_causal_feature_split(
                gm_output_matrix,
                gm_key_inverse_exp,
                gm_key_inverse_exp_low,
                gm_d_query_exp,
                False,
            )
        column_sum = (
            from_tensor(
                self.causal_result_l0c.next_write(),
                data_format="nz",
                layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            )
            if self.use_stacked
            else self.causal_result_l0c.next_write()
        )
        self._accumulate_causal_feature_split(
            gm_output_matrix, gm_query_exp, gm_query_exp_low, column_sum, True, True
        )
        self._accumulate_causal_feature_split(
            column_inverse, gm_key_exp, gm_key_exp_low, column_sum, True, False
        )
        if const_expr(self.direct_results):
            mem_copy(
                self.causal_results[1],
                from_tensor(
                    (
                        from_tensor(
                            self.causal_result_l0c.next_read(),
                            data_format="nz",
                            layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
                        )
                        if self.use_stacked
                        else self.causal_result_l0c.next_read()
                    ),
                    layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
                ).partition(dim=0),
            )
        else:
            mem_copy(
                gm_d_key_col_output,
                (
                    from_tensor(
                        self.causal_result_l0c.next_read(),
                        data_format="nz",
                        layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
                    )
                    if self.use_stacked
                    else self.causal_result_l0c.next_read()
                ),
            )
        # T = L @ K_inverse serves both beta and the row-key gradient.
        # The vector epilogue multiplies T by beta; no division by beta is
        # needed, including exact zero or saturated-sigmoid beta values.
        if const_expr(not self.use_stacked):
            self._compute_causal_feature_split(
                gm_inverse_unweighted,
                gm_key_inverse_exp,
                gm_key_inverse_exp_low,
                gm_d_beta_matrix,
                False,
                2,
            )

    def _stacked_query_beta(self, feature_high, feature_low):
        mem_copy(self.stacked_a.next_write(), self.stacked_matrix)
        a = self.stacked_a.next_read()
        mem_copy(self.feature_l0b.next_write(), feature_high.permute((1, 0)))
        result = self.shared_c.next_write()
        matmul(result, a, self.feature_l0b.next_read(), init=True)
        mem_copy(self.feature_l0b.next_write(), feature_low.permute((1, 0)))
        matmul(result, a, self.feature_l0b.next_read(), init=False)
        result_read = self.shared_c.next_read()
        # Each half keeps the 128-row NZ panel stride of the stacked result.
        # Reinterpreting it as a compact 64-row matrix would change that stride.
        mem_copy(
            self.causal_results[0],
            tile_slice(result_read, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (0, 0)).partition(
                dim=0
            ),
        )
        mem_copy(
            self.causal_results[2],
            tile_slice(result_read, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (1, 0)).partition(
                dim=0
            ),
        )


class WyOperandVector:
    """Form beta-weighted BF16 operands for the four WY Cube products."""

    def __init__(self, shared: ChunkWorkspace):
        self.batch_values, self.batch_keys = shared.batch_bf16
        self.batch_gamma = shared.batch_fp32[0]
        self.beta = shared.beta_values

    @jit
    def process_chunk(
        self,
        gm_values,
        gm_keys,
        gm_gamma,
        gm_beta,
        gm_weighted_values,
        gm_weighted_keys,
        chunk,
    ):
        shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
        for row_half in range(get_subblock_id(), 2, get_subblock_dim()):
            row_tile = chunk * 2 + row_half
            mem_copy(
                self.beta.next_write(), tile_slice(gm_beta, (CHUNK_SIZE,), (chunk,))
            )
            mem_copy(self.batch_values, tile_slice(gm_values, shape, (row_tile, 0)))
            mem_copy(self.batch_keys, tile_slice(gm_keys, shape, (row_tile, 0)))
            mem_copy(self.batch_gamma, tile_slice(gm_gamma, shape, (row_tile, 0)))
            self._weight_chunk(
                self.batch_values,
                self.batch_keys,
                self.batch_gamma,
                self.beta.next_read(),
                row_half * (CHUNK_SIZE // 2),
            )
            mem_copy(
                tile_slice(gm_weighted_values, shape, (row_tile, 0)), self.batch_values
            )
            mem_copy(
                tile_slice(gm_weighted_keys, shape, (row_tile, 0)), self.batch_keys
            )

    @jit
    def _weight_chunk(self, values, keys, gamma, beta, token_start):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for row in range(CHUNK_SIZE // 2):
                factor = vload_broadcast(beta, token_start + row)
                for half in range(2):
                    offset = row * SUPPORTED_HEAD_DIM + half * LANES
                    value = vcast(
                        vload_unpack(values, offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                    key = vcast(
                        vload_unpack(keys, offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                    gate = vexp(vload(gamma, offset), mask=full)
                    value_product = vmul(factor, value, mask=full)
                    key_product = vmul(factor, vmul(gate, key, mask=full), mask=full)
                    vstore_pack(
                        values,
                        offset,
                        vcast(value_product, dtypes.bfloat16, mask=full),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    vstore_pack(
                        keys,
                        offset,
                        vcast(key_product, dtypes.bfloat16, mask=full),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
            vmem_bar("vst_vld")


class WyResultVector:
    """Reduce the two beta-gradient branches after the WY Cube products."""

    def __init__(self, shared: ChunkWorkspace):
        self.diagonal_value, self.diagonal_key = shared.wy_diagonal_residual
        self.block_fp32 = shared.batch_fp32
        self.block_bf16 = shared.batch_bf16
        self.block_beta = shared.batch_scalar

    @jit
    def process_chunk(
        self,
        gm_d_value,
        gm_d_key,
        gm_values,
        gm_keys,
        gm_gamma,
        gm_d_beta,
        chunk,
        diagonal_ready,
        wy_d_v_new,
        wy_d_w,
    ):
        """Reduce WY beta rows, optionally restoring the FP32 identity contribution."""
        half_rows = CHUNK_SIZE // 2
        for row_half in range(get_subblock_id(), 2, get_subblock_dim()):
            row_tile = chunk * 2 + row_half
            shape = (half_rows, SUPPORTED_HEAD_DIM)
            d_value, d_key, gamma = self.block_fp32
            values, keys = self.block_bf16
            mem_copy(d_value, tile_slice(gm_d_value, shape, (row_tile, 0)))
            mem_copy(d_key, tile_slice(gm_d_key, shape, (row_tile, 0)))
            mem_copy(values, tile_slice(gm_values, shape, (row_tile, 0)))
            mem_copy(keys, tile_slice(gm_keys, shape, (row_tile, 0)))
            mem_copy(gamma, tile_slice(gm_gamma, shape, (row_tile, 0)))
            if diagonal_ready:
                # Reuse the UB buffers only after consuming the current half.
                mem_copy(
                    self.diagonal_value, tile_slice(wy_d_v_new, shape, (row_half, 0))
                )
                mem_copy(self.diagonal_key, tile_slice(wy_d_w, shape, (row_half, 0)))
            self._reduce_beta_chunk(
                d_value, d_key, values, keys, gamma, self.block_beta, diagonal_ready
            )
            mem_copy(tile_slice(gm_d_beta, (half_rows,), (row_tile,)), self.block_beta)

    @jit
    def _reduce_beta_chunk(
        self, d_value, d_key, values, keys, gamma, out, diagonal_ready=0
    ):
        # Runtime switches are resolved on the scalar side of the VF boundary.
        if diagonal_ready:
            self._reduce_beta_chunk_constexpr(
                d_value,
                d_key,
                values,
                keys,
                gamma,
                out,
                True,
            )
        else:
            self._reduce_beta_chunk_constexpr(
                d_value,
                d_key,
                values,
                keys,
                gamma,
                out,
                False,
            )

    @jit
    def _reduce_beta_chunk_constexpr(
        self,
        d_value,
        d_key,
        values,
        keys,
        gamma,
        out,
        diagonal_ready: Constexpr[bool] = 0,
    ):
        dv_stride, dk_stride = (
            d_value.physical_layout.stride[0],
            d_key.physical_layout.stride[0],
        )
        v_stride, k_stride = (
            values.physical_layout.stride[0],
            keys.physical_layout.stride[0],
        )
        g_stride = gamma.physical_layout.stride[0]
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            one, _ = update_mask(1, elem_bits=32)
            for row in range(CHUNK_SIZE // 2):
                total = vdups(0.0, dtypes.float32, mask=one)
                for half in range(2):
                    offset = half * LANES
                    value = vcast(
                        vload_unpack(
                            values,
                            row * v_stride + offset,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        ),
                        dtypes.float32,
                        mask=full,
                    )
                    key = vcast(
                        vload_unpack(
                            keys,
                            row * k_stride + offset,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        ),
                        dtypes.float32,
                        mask=full,
                    )
                    gate = vexp(vload(gamma, row * g_stride + offset), mask=full)
                    d_value_row = vload(d_value, row * dv_stride + offset)
                    d_key_row = vload(d_key, row * dk_stride + offset)
                    if const_expr(diagonal_ready != 0):
                        diagonal_offset = row * SUPPORTED_HEAD_DIM + offset
                        value_fp32 = vload(self.diagonal_value, diagonal_offset)
                        key_fp32 = vload(self.diagonal_key, diagonal_offset)
                        value_low = vcast(value_fp32, dtypes.bfloat16, mask=full)
                        key_low = vcast(key_fp32, dtypes.bfloat16, mask=full)
                        value_residual = vsub(
                            value_fp32,
                            vcast(value_low, dtypes.float32, mask=full),
                            mask=full,
                        )
                        key_residual = vsub(
                            key_fp32,
                            vcast(key_low, dtypes.float32, mask=full),
                            mask=full,
                        )
                        d_value_row = vadd(d_value_row, value_residual, mask=full)
                        d_key_row = vadd(d_key_row, key_residual, mask=full)
                    value_term = vmul(d_value_row, value, mask=full)
                    key_term = vmul(d_key_row, vmul(gate, key, mask=full), mask=full)
                    total = vadd(total, vreduce_sum(value_term, mask=full), mask=one)
                    total = vadd(total, vreduce_sum(key_term, mask=full), mask=one)
                vstore_first(out, row, total)
                vmem_bar("vst_vld")
