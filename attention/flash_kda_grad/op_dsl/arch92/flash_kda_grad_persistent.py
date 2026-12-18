# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Persistent task scheduling over shared state and chunk implementations."""

from __future__ import annotations
from cannbotdsl import Buffer, Constexpr, MemLoc, const_expr, dtypes, make_layout
from cannbotdsl.lang.jit import jit

if __package__:
    from .flash_kda_grad_chunk import (
        _finish_full_track_chunk,
        _finish_masked_track_chunk,
    )
    from .flash_kda_grad_metadata import _owner_loop_bounds, _scheduled_owner
    from . import flash_kda_grad_metadata as _metadata
    from .flash_kda_grad_buffer import (
        CHUNK_SIZE,
        KEY_DIM,
        _ChunkScratchScope,
        _allocate_chunk_gradients,
        _sync_cube_vector_handoff,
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
        _finish_track_chunk,
    )
else:
    from flash_kda_grad_chunk import (
        _finish_full_track_chunk,
        _finish_masked_track_chunk,
    )
    from flash_kda_grad_metadata import _owner_loop_bounds, _scheduled_owner
    import flash_kda_grad_metadata as _metadata
    from flash_kda_grad_buffer import (
        CHUNK_SIZE,
        KEY_DIM,
        _ChunkScratchScope,
        _allocate_chunk_gradients,
        _sync_cube_vector_handoff,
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
        _finish_track_chunk,
    )


@jit
def run_persistent_flash_kda_grad(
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
    # One owner holds a sequence/QK-head group. Chunk specialization never
    # changes ownership, and dh0 bridges the FP32 reverse state between steps.
    groups = task_count // stage_one_heads_per_key_head
    begin, end, step = _owner_loop_bounds(gm_owner_schedule, groups)
    for slot in range(begin, end, step):
        owner = _scheduled_owner(gm_owner_schedule, slot)
        first_task = owner * stage_one_heads_per_key_head
        # ABI v3 keeps no task table: decode the group's scalars from the
        # original length input plus this core's plan anchors. The tuple is
        # (sequence, token_start, first_chunk, chunks, length, head, flat).
        group_info = _metadata._task_info(
            stage_two_gm_task_metadata, stage_two_gm_sequence_lengths, first_task
        )
        chunks = group_info[3]
        length = group_info[4]
        # Empty tasks still transmit dht and clear padded output rows.
        for reverse_index in range(max(chunks, 1)):
            chunk = max(chunks - reverse_index - 1, 0)
            for local_head in range(stage_one_heads_per_key_head):
                task = first_task + local_head
                # A group never crosses a sequence. Reuse its decoded offsets
                # for the reverse step and both epilogues, including empty tasks.
                context = (
                    group_info[0],
                    group_info[1],
                    group_info[2],
                    chunks,
                    length,
                    group_info[5] + local_head,
                    group_info[6] + local_head * chunks,
                )
                full_chunk = dtypes.int64(0)
                if const_expr(use_full_chunks):
                    full_chunk = (chunk + 1) * CHUNK_SIZE <= length
                if const_expr(needs_masked_chunks):
                    # One owner consumes both FP32 scan outputs. Align the
                    # first 128 KiB with the gradient prefix after the handoff.
                    scan_outputs = (
                        Buffer(
                            MemLoc.UB, dtypes.float32, make_layout((KEY_DIM, KEY_DIM))
                        ),
                        Buffer(
                            MemLoc.UB, dtypes.float32, make_layout((KEY_DIM, KEY_DIM))
                        ),
                    )
                    # Compute QTerm from the dO shard in L1. A single result
                    # buffer owns both FIXPIPE writes during the reverse step.
                    reverse_result = Buffer(
                        MemLoc.UB, dtypes.float32, make_layout((KEY_DIM, KEY_DIM))
                    )
                    StagedStateBackward(stage_two_scale, KEY_DIM, reverse_result).run(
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
                        stage_two_gm_d_v_new_low,
                        stage_two_gm_masked_v_new,
                        stage_two_gm_masked_qg,
                        stage_two_gm_state_high,
                        padded_layout,
                        task_count,
                        has_initial_state,
                        task,
                        chunk,
                        gm_qg=stage_two_gm_qg,
                        has_dht=has_dht,
                        task_context=context,
                        scan_outputs=scan_outputs,
                    )
                    # The reverse owner has already retired both FP32 stores.
                    # Match the four leading slots rebound by Stage 1.
                    (
                        resident_dqg,
                        resident_dr,
                        resident_dw,
                        resident_dkg,
                        resident_dr_low,
                        resident_aux,
                        scan_state,
                    ) = _allocate_chunk_gradients(
                        CHUNK_SIZE, not use_full_chunks, restore_state=True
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
                        task_context=context,
                        gm_d_Aqk=stage_two_gm_d_Aqk,
                        resident_dqg=resident_dqg,
                        resident_dr=resident_dr,
                        resident_dw=resident_dw,
                        resident_dr_low=resident_dr_low,
                        resident_dkg=None if use_full_chunks else resident_dkg,
                        resident_aux=resident_aux,
                        scan_state=scan_state,
                    )

                else:
                    # Keep optional slots local to the compile-time variant.
                    # A dynamic loop cannot carry a None-to-Buffer transition.
                    resident_dqg = None

                # Join the full/tail Stage 2 lifetimes before reserving Stage 1 UB.
                # On A6 this also covers the preceding generic finish; the
                # READY/RELEASE pair needs only one handshake at this boundary.
                _sync_cube_vector_handoff(2, reset_sync_id=True)
                # Keep both halves of dR/dW live and use separate half-sized
                # WY residuals, exactly as in the staged chunk consumer.
                with _ChunkScratchScope(
                    resident_dqg=resident_dqg, keep_aux=not use_full_chunks
                ) as stage_one_scratch:
                    if const_expr(use_full_chunks):
                        if full_chunk:
                            _finish_full_track_chunk(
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
                                stage_one_has_bias,
                                stage_one_use_l2norm,
                                stage_one_lower_bound,
                                stage_one_beta_fp32,
                                padded_layout,
                                task,
                                chunk,
                                not needs_masked_chunks,
                                cube_causal,
                                stage_one_scratch.resident_dqg,
                                stage_one_scratch.resident_dr,
                                stage_one_scratch.resident_dw,
                                task_context=context,
                                cached_dr_low=stage_one_scratch.resident_dr_low
                                if needs_masked_chunks
                                else stage_two_gm_d_v_new_low,
                            )
                    if const_expr(needs_masked_chunks):
                        if not use_full_chunks or not full_chunk:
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
                                task_context=context,
                                resident_dqg=stage_one_scratch.resident_dqg,
                                resident_dr=stage_one_scratch.resident_dr,
                                resident_dw=stage_one_scratch.resident_dw,
                                cached_dr_low=stage_one_scratch.resident_dr_low,
                                resident_aux=stage_one_scratch.resident_aux,
                                resident_dkg=None
                                if use_full_chunks
                                else stage_one_scratch.resident_dkg,
                            )
    # Full-chunk dispatch requires a bounded gate; softplus never selects it.
    if const_expr(not use_full_chunks):
        _sync_cube_vector_handoff(3, reset_sync_id=True)
