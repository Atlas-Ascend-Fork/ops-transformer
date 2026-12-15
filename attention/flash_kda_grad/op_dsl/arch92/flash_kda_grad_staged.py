# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Staged task scheduling over shared state and chunk implementations."""

from __future__ import annotations

from cannbotdsl import Buffer, Constexpr, MemLoc, const_expr, dtypes, make_layout
from cannbotdsl.lang.jit import jit
from cannbotdsl.ring_buffer import RingBuffer

if __package__:
    from .flash_kda_grad_chunk import _finish_masked_track_chunk
    from .flash_kda_grad_outputs import (
        _allocate_staged_gate_bins,
        _clear_staged_gate_bins,
        _private_a6_gate_bins,
    )
    from .flash_kda_grad_buffer import (
        _rewind_grad_buffers,
        _sync_cube_vector_handoff,
        _ChunkScratchScope,
        _single_aiv,
    )
    from .flash_kda_grad_metadata import (
        ABI_VERSION,
        HEADER_ABI_VERSION,
        HEADER_BATCH,
        HEADER_MAGIC,
        HEADER_STATUS,
        HEADER_VALUE_HEADS,
        MAGIC,
        STATUS_OK,
    )
    from .flash_kda_grad_state import (
        StagedStateBackward,
        StateGradientVector,
        _finish_track_chunk,
    )
    from . import flash_kda_grad_metadata as _metadata
else:
    from flash_kda_grad_chunk import _finish_masked_track_chunk
    from flash_kda_grad_outputs import (
        _allocate_staged_gate_bins,
        _clear_staged_gate_bins,
        _private_a6_gate_bins,
    )
    from flash_kda_grad_buffer import (
        _rewind_grad_buffers,
        _sync_cube_vector_handoff,
        _ChunkScratchScope,
        _single_aiv,
    )
    from flash_kda_grad_metadata import (
        ABI_VERSION,
        HEADER_ABI_VERSION,
        HEADER_BATCH,
        HEADER_MAGIC,
        HEADER_STATUS,
        HEADER_VALUE_HEADS,
        MAGIC,
        STATUS_OK,
    )
    from flash_kda_grad_state import (
        StagedStateBackward,
        StateGradientVector,
        _finish_track_chunk,
    )
    import flash_kda_grad_metadata as _metadata


@jit
def run_staged_flash_kda_grad(
    stage_two_gm_Aqk,
    stage_two_gm_qg,
    stage_two_gm_kg,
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
    stage_two_gm_masked_qg,
    stage_two_gm_masked_v_new,
    stage_two_gm_masked_output_gradient,
    stage_two_gm_d_v_new_output,
    stage_two_gm_d_kg_scratch,
    stage_two_gm_d_v_new_scratch,
    stage_two_gm_d_v_new_low,
    stage_two_gm_d_qg_scratch,
    stage_two_gm_d_w_scratch,
    stage_two_gm_state_high,
    stage_two_gm_state_residual,
    stage_two_gm_saved_state_high,
    stage_one_gm_effective_query,
    stage_one_gm_effective_key,
    stage_one_gm_value,
    stage_one_gm_activated_beta,
    stage_one_gm_Akk,
    stage_one_gm_saved_qg,
    stage_one_gm_saved_kg,
    stage_one_gm_g_cumsum,
    stage_one_gm_stage_two_d_v_new,
    stage_one_gm_stage_two_d_w,
    stage_one_gm_stage_two_d_qg,
    stage_one_gm_stage_two_d_kg,
    stage_one_gm_stage_two_d_Aqk,
    stage_one_gm_stage_two_d_gate_last,
    stage_one_gm_task_metadata,
    stage_one_gm_sequence_lengths,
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
    stage_one_gm_qg,
    stage_one_gm_kg,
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
    gm_owner_schedule,
    stage_one_fused_beta: dtypes.int64,
    stage_one_heads_per_key_head: dtypes.int64,
    stage_one_fused_gate: dtypes.int64,
    stage_one_has_bias: dtypes.int64,
    stage_one_use_l2norm: dtypes.int64,
    stage_one_softplus: dtypes.int64,
    stage_one_beta_fp32: Constexpr[bool],
    padded_layout: dtypes.int64,
    use_full_chunks: Constexpr[bool],
    needs_masked_chunks: Constexpr[bool],
    cube_causal: Constexpr[bool],
    stage_two_scale: dtypes.float32,
    stage_one_scale: dtypes.float32,
    stage_one_inverse_factor: dtypes.float32,
    stage_one_lower_bound: dtypes.float32,
    has_initial_state: dtypes.int64,
    has_dht: dtypes.int64,
    recomputed: Constexpr[bool],
):
    task_count = dtypes.int64(stage_two_gm_task_metadata[HEADER_BATCH]) * dtypes.int64(
        stage_two_gm_task_metadata[HEADER_VALUE_HEADS]
    )
    if (
        stage_two_gm_task_metadata[HEADER_STATUS] != STATUS_OK
        or stage_two_gm_task_metadata[HEADER_MAGIC] != MAGIC
        or stage_two_gm_task_metadata[HEADER_ABI_VERSION] != ABI_VERSION
    ):
        task_count = 0
    task_begin, task_end = _metadata._chunk_task_loop_bounds(
        stage_two_gm_task_metadata, stage_one_heads_per_key_head
    )
    if task_count == 0:
        task_begin, task_end = 0, 0
    # Phase 1: compute QTerm inside the resident reverse-state scan.
    # The terminal gradient is loaded or zeroed by its own reverse owner;
    # no cross-core preparation phase or initialization grid is needed.
    state_parts = stage_two_gm_task_metadata[_metadata.HEADER_STATE_PARTS]
    reverse_result = None
    reverse_vector = None
    reverse_operand = None
    if const_expr(_single_aiv()):
        # All mutually exclusive shard shapes share one FIXPIPE ownership ID.
        # Keep their allocations in one epoch so no branch can cover this UB.
        reverse_result = Buffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((_metadata.SUPPORTED_HEAD_DIM, _metadata.SUPPORTED_HEAD_DIM)),
        )
        reverse_vector = StateGradientVector(window_rows=_metadata.CHUNK_SIZE)
        reverse_operand = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_metadata.SUPPORTED_HEAD_DIM, _metadata.SUPPORTED_HEAD_DIM)),
            depth=1,
        )
    if state_parts == 1:
        reverse = StagedStateBackward(
            stage_two_scale,
            _metadata.STAGED_FULL_VALUE_ROWS,
            reverse_result,
            reverse_vector,
            reverse_operand,
        )
        reverse.run(
            stage_two_gm_kg,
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
            stage_two_gm_masked_qg,
            stage_two_gm_masked_v_new,
            stage_two_gm_d_v_new_output,
            stage_two_gm_state_high,
            padded_layout,
            task_count,
            has_initial_state,
            gm_qg=stage_two_gm_qg,
            has_dht=has_dht,
        )
    elif state_parts == 2:
        if const_expr(not _single_aiv()):
            _rewind_grad_buffers(reset_sync_id=True)
        reverse = StagedStateBackward(
            stage_two_scale,
            _metadata.STAGED_SPLIT_VALUE_ROWS,
            reverse_result,
            reverse_vector,
            reverse_operand,
        )
        reverse.run(
            stage_two_gm_kg,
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
            stage_two_gm_masked_qg,
            stage_two_gm_masked_v_new,
            stage_two_gm_d_v_new_output,
            stage_two_gm_state_high,
            padded_layout,
            task_count,
            has_initial_state,
            gm_qg=stage_two_gm_qg,
            has_dht=has_dht,
        )
    else:
        if const_expr(not _single_aiv()):
            _rewind_grad_buffers(reset_sync_id=True)
        reverse = StagedStateBackward(
            stage_two_scale,
            _metadata.STAGED_NARROW_VALUE_ROWS,
            reverse_result,
            reverse_vector,
            reverse_operand,
        )
        reverse.run(
            stage_two_gm_kg,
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
            stage_two_gm_masked_qg,
            stage_two_gm_masked_v_new,
            stage_two_gm_d_v_new_output,
            stage_two_gm_state_high,
            padded_layout,
            task_count,
            has_initial_state,
            gm_qg=stage_two_gm_qg,
            has_dht=has_dht,
        )
    _sync_cube_vector_handoff(1, grid=True)
    # Phase 2: the chunk plan owns the complete Q/K-head group. Finish its state
    # products and consume them immediately, instead of scanning all chunks
    # once for Stage 3 and again for Stage 4.
    for group in range(
        task_begin // stage_one_heads_per_key_head,
        task_end // stage_one_heads_per_key_head,
    ):
        first_task = group * stage_one_heads_per_key_head
        # Same decode as the per-task stages, anchored on the group's head 0.
        group_context = _metadata._task_info(
            stage_two_gm_task_metadata, stage_two_gm_sequence_lengths, first_task
        )
        chunks = group_context[3]
        first_chunk, end_chunk = _metadata._staged_chunk_bounds(
            stage_two_gm_task_metadata,
            stage_two_gm_sequence_lengths,
            first_task,
            stage_one_heads_per_key_head,
            group_context,
        )
        # With one sequence and one value head per Q/K group, these are
        # all of this block's contributions to the head's private GM row.
        use_gate_bins = 0
        if const_expr(_private_a6_gate_bins(stage_one_gm_public_dA)):
            use_gate_bins = (
                stage_one_fused_gate
                and stage_two_gm_task_metadata[HEADER_BATCH] == 1
                and stage_one_heads_per_key_head == 1
            )
        last_gate_chunk = min(end_chunk, chunks) - 1
        for chunk in range(first_chunk, end_chunk):
            for local_head in range(stage_one_heads_per_key_head):
                task = first_task + local_head
                context = (
                    group_context[0],
                    group_context[1],
                    group_context[2],
                    chunks,
                    group_context[4],
                    group_context[5] + local_head,
                    group_context[6] + local_head * chunks,
                )
                # Reverse-scan storage is dead at the grid boundary. Reserve
                # the live gradient prefix from offset zero in every chunk,
                # including the first one; the consumer rebinds it after rewind.
                _rewind_grad_buffers(reset_sync_id=True)
                if const_expr(_private_a6_gate_bins(stage_one_gm_public_dA)):
                    gate_bins = _allocate_staged_gate_bins()
                    if use_gate_bins and chunk == first_chunk and chunk < chunks:
                        _clear_staged_gate_bins(gate_bins)
                resident_dqg = None
                resident_dr = None
                resident_dw = None
                if const_expr(_single_aiv()):
                    resident_dqg = Buffer(
                        MemLoc.UB,
                        dtypes.float32,
                        make_layout(
                            (_metadata.CHUNK_SIZE, _metadata.SUPPORTED_HEAD_DIM)
                        ),
                    )
                    resident_dr = Buffer(
                        MemLoc.UB,
                        dtypes.float32,
                        make_layout(
                            (_metadata.CHUNK_SIZE, _metadata.SUPPORTED_HEAD_DIM)
                        ),
                    )
                    resident_dw = Buffer(
                        MemLoc.UB,
                        dtypes.float32,
                        make_layout(
                            (_metadata.CHUNK_SIZE, _metadata.SUPPORTED_HEAD_DIM)
                        ),
                    )
                _finish_track_chunk(
                    stage_two_gm_v_new,
                    stage_two_gm_chunk_states,
                    stage_two_gm_output_gradient,
                    stage_two_gm_task_metadata,
                    stage_two_gm_sequence_lengths,
                    stage_two_gm_d_v_new,
                    stage_two_gm_d_qg,
                    stage_two_gm_d_kg,
                    stage_two_gm_d_w,
                    stage_two_gm_d_gate_last,
                    stage_two_gm_state_gradients,
                    stage_two_gm_masked_v_new,
                    stage_two_gm_masked_output_gradient,
                    stage_two_gm_d_v_new_scratch,
                    stage_two_gm_d_v_new_low,
                    stage_two_gm_d_kg_scratch,
                    stage_two_gm_d_qg_scratch,
                    stage_two_gm_d_w_scratch,
                    stage_two_gm_state_high,
                    stage_two_gm_state_residual,
                    stage_two_gm_saved_state_high,
                    stage_two_scale,
                    padded_layout,
                    task,
                    chunk,
                    staged=True,
                    task_context=context,
                    gm_d_Aqk=stage_two_gm_d_Aqk,
                    resident_dqg=resident_dqg,
                    resident_dr=resident_dr,
                    resident_dw=resident_dw,
                )
                _sync_cube_vector_handoff(2, reset_sync_id=True)
                gate_bins = None
                if const_expr(_private_a6_gate_bins(stage_one_gm_public_dA)):
                    gate_bins = _allocate_staged_gate_bins()
                # Masked WY still needs separate half-chunk residual storage;
                # the full-chunk residents must remain unmodified until read.
                with _ChunkScratchScope(resident_dqg=resident_dqg) as scratch:
                    _finish_masked_track_chunk(
                        stage_one_gm_effective_query,
                        stage_one_gm_effective_key,
                        stage_one_gm_value,
                        stage_one_gm_activated_beta,
                        stage_one_gm_Akk,
                        stage_one_gm_saved_qg,
                        stage_one_gm_saved_kg,
                        stage_one_gm_g_cumsum,
                        stage_one_gm_stage_two_d_v_new,
                        stage_one_gm_stage_two_d_w,
                        stage_one_gm_stage_two_d_qg,
                        stage_one_gm_stage_two_d_kg,
                        stage_one_gm_stage_two_d_Aqk,
                        stage_one_gm_stage_two_d_gate_last,
                        stage_one_gm_task_metadata,
                        stage_one_gm_sequence_lengths,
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
                        stage_one_gm_qg,
                        stage_one_gm_kg,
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
                        stage_one_scale,
                        stage_one_fused_beta,
                        stage_one_inverse_factor,
                        stage_one_heads_per_key_head,
                        stage_one_fused_gate,
                        stage_one_has_bias,
                        stage_one_use_l2norm,
                        stage_one_softplus,
                        stage_one_lower_bound,
                        stage_one_beta_fp32,
                        padded_layout,
                        task,
                        chunk,
                        staged=True,
                        round_raw_gate=recomputed,
                        task_context=context,
                        resident_dqg=scratch.resident_dqg,
                        resident_dr=scratch.resident_dr,
                        resident_dw=scratch.resident_dw,
                        cached_dr_low=stage_two_gm_d_v_new_low,
                        staged_gate_bins=gate_bins,
                        use_staged_gate_bins=use_gate_bins,
                        publish_staged_gate_bins=chunk == last_gate_chunk,
                    )
    _sync_cube_vector_handoff(3, reset_sync_id=True)
