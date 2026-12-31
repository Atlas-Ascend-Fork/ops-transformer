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
from cannbotdsl.ops.arch import get_block_idx
from cannbotdsl.ops.sync import onchip_rewind
from cannbotdsl.ring_buffer import RingBuffer

if __package__:
    from .flash_kda_grad_chunk import _finish_masked_track_chunk
    from .flash_kda_grad_persistent import run_persistent_flash_kda_grad
    from .flash_kda_grad_outputs import (
        _allocate_gate_bins,
        _clear_gate_bins,
        _load_gate_bias,
        _load_gate_bins,
        _fold_dense_gate_contributions,
        _private_a6_gate_bins,
    )
    from .flash_kda_grad_buffer import (
        _drain_stage_barriers,
        _prime_stage_barriers,
        _rewind_grad_buffers,
        _sync_cube_vector_handoff,
        _ChunkScratchScope,
        _allocate_chunk_gradients,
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
    from flash_kda_grad_persistent import run_persistent_flash_kda_grad
    from flash_kda_grad_outputs import (
        _allocate_gate_bins,
        _clear_gate_bins,
        _load_gate_bias,
        _load_gate_bins,
        _fold_dense_gate_contributions,
        _private_a6_gate_bins,
    )
    from flash_kda_grad_buffer import (
        _drain_stage_barriers,
        _prime_stage_barriers,
        _rewind_grad_buffers,
        _sync_cube_vector_handoff,
        _ChunkScratchScope,
        _allocate_chunk_gradients,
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
def _dense_ranges(wave, teams, lanes, chunks, windows, tasks):
    """One full reverse producer per group, all other lanes read the previous window."""
    core = dtypes.int64(get_block_idx())
    team = core // lanes
    lane = core % lanes
    live = team < teams
    step = _metadata.DENSE_WORKER_CHUNKS
    span = (lanes - 1) * step
    owner = (wave // windows) * teams + team
    last = chunks - (wave % windows) * span
    first = max(last - span, 0)
    phase = wave % 2
    producer = dtypes.int64(0)
    if lane == 0 and live and owner < tasks:
        producer = dtypes.int64(1)
    outgoing = (owner, producer, first, last, span, (team * 2 + phase) * span, 1)
    previous = max(0, wave - 1)
    head = (previous // windows) * teams + team
    top = chunks - (previous % windows) * span
    bottom = max(top - span, 0)
    end = top - max(lane - 1, 0) * step
    start = max(end - step, bottom)
    consumer = dtypes.int64(0)
    if wave > 0 and lane > 0 and live and head < tasks and end > start:
        consumer = dtypes.int64(1)
    offset = (team * 2 + 1 - phase) * span - bottom
    return outgoing, (head, consumer, start, end, offset)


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
    recompute: Constexpr[bool],
    has_initial_state: dtypes.int64,
    has_dht: dtypes.int64,
    dense_track: Constexpr[bool] = False,
    fused_saved: Constexpr[bool] = False,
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
    meta = stage_two_gm_task_metadata
    tail = dtypes.int64(meta[_metadata.HEADER_STAGED_TAIL])
    # Hybrid waves use the common per-task chunk count, not the sum
    # over all sequences. The unmodified total remains in the metadata.
    chunks_per_task = dtypes.int64(meta[_metadata.HEADER_CHUNK_COUNT]) // max(
        dtypes.int64(meta[HEADER_BATCH]), 1
    )
    # Dense saved-state plans can overlap the recurrence with independent
    # chunk epilogues. Ordinary staged and hybrid tasks keep their owner plans.
    streaming = dense_track
    checkpoint_width = None
    if const_expr(
        use_full_chunks
        and needs_masked_chunks
        and not cube_causal
        and not recompute
        and not streaming
    ):
        parts = max(dtypes.int64(meta[_metadata.HEADER_STATE_PARTS]), 1)
        checkpoint_width = chunks_per_task // parts
    windows = dtypes.int64(0)
    waves = dtypes.int64(1)
    if task_count == 0:
        tail = 0
    cores = max(dtypes.int64(meta[_metadata.HEADER_CORE_NUM]), 1)
    if const_expr(streaming):
        lanes = max(min(_metadata.DENSE_GROUP_SIZE, cores), 2)
        teams = max(cores // lanes, 1)
        width = (lanes - 1) * _metadata.DENSE_WORKER_CHUNKS
        windows = max((chunks_per_task + width - 1) // width, 1)
        waves = 1 + windows * ((task_count + teams - 1) // teams)
    elif tail > 0:
        width = max(tail * chunks_per_task // cores, _metadata.PERSISTENT_WINDOW)
        windows = (chunks_per_task + width - 1) // width
        waves = waves + windows * ((task_count - tail) // cores)
    # A pure staged schedule only runs wave zero. In a hybrid schedule the
    # sharded tail runs first so its grid also publishes gate initialization.
    for wave in range(waves):
        if const_expr(streaming):
            state_parts = 1
            window, consume = _dense_ranges(
                wave, teams, lanes, chunks_per_task, windows, task_count
            )
        else:
            window = _metadata._staged_wave(meta, task_count, tail, windows, wave)
            state_parts = window[6]
        # Rebind the gate prefix before the reverse scan. This preserves
        # the accumulated gate parameters across private windows of one head.
        _rewind_grad_buffers(reset_sync_id=False)
        if const_expr(_private_a6_gate_bins(stage_one_gm_public_dA)):
            _allocate_gate_bins()
        # Mutually exclusive shard shapes share one FIXPIPE ownership ID.
        reverse_result = Buffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((_metadata.SUPPORTED_HEAD_DIM, _metadata.SUPPORTED_HEAD_DIM)),
        )
        reverse_vector = StateGradientVector(window_rows=_metadata.CHUNK_SIZE)
        reverse_operand = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout(
                (
                    _metadata.SUPPORTED_HEAD_DIM + _metadata.CHUNK_SIZE,
                    _metadata.SUPPORTED_HEAD_DIM,
                )
            ),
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
                stage_two_gm_d_v_new_low,
                stage_two_gm_masked_v_new,
                stage_two_gm_masked_qg,
                stage_two_gm_state_high,
                padded_layout,
                window[1],
                has_initial_state,
                gm_qg=stage_two_gm_qg,
                has_dht=has_dht,
                window=window,
                uniform_segment=streaming,
                checkpoint_width=checkpoint_width,
            )
        elif state_parts == 2:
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
                stage_two_gm_d_v_new_low,
                stage_two_gm_masked_v_new,
                stage_two_gm_masked_qg,
                stage_two_gm_state_high,
                padded_layout,
                window[1],
                has_initial_state,
                gm_qg=stage_two_gm_qg,
                has_dht=has_dht,
                window=window,
                uniform_segment=streaming,
                checkpoint_width=checkpoint_width,
            )
        elif state_parts == 4:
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
                stage_two_gm_d_v_new_low,
                stage_two_gm_masked_v_new,
                stage_two_gm_masked_qg,
                stage_two_gm_state_high,
                padded_layout,
                window[1],
                has_initial_state,
                gm_qg=stage_two_gm_qg,
                has_dht=has_dht,
                window=window,
                uniform_segment=streaming,
                checkpoint_width=checkpoint_width,
            )
        else:
            reverse = StagedStateBackward(
                stage_two_scale,
                _metadata.STAGED_TILE_VALUE_ROWS,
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
                stage_two_gm_d_v_new_low,
                stage_two_gm_masked_v_new,
                stage_two_gm_masked_qg,
                stage_two_gm_state_high,
                padded_layout,
                window[1],
                has_initial_state,
                gm_qg=stage_two_gm_qg,
                has_dht=has_dht,
                window=window,
                uniform_segment=streaming,
                checkpoint_width=checkpoint_width,
            )
        if const_expr(streaming):
            # Producer and consumers address different GM banks. There is no
            # intra-window dependency. Lane zero keeps its local FP32 dH
            # across the rewind because its consumer range is empty.
            _rewind_grad_buffers(reset_sync_id=False)
            run_persistent_flash_kda_grad(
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
                stage_one_fused_beta,
                stage_one_heads_per_key_head,
                stage_one_fused_gate,
                stage_one_has_bias,
                stage_one_use_l2norm,
                stage_one_softplus,
                stage_one_beta_fp32,
                padded_layout,
                False,
                needs_masked_chunks,
                cube_causal,
                stage_two_scale,
                stage_one_scale,
                stage_one_inverse_factor,
                stage_one_lower_bound,
                recompute,
                has_initial_state,
                has_dht,
                consumer_window=consume,
                fused_saved=fused_saved,
            )

            # All lanes, including fill/drain and short groups, rendezvous
            # before reading this bank or writing the previous bank again.
            _sync_cube_vector_handoff(1, grid=True)
        else:
            if wave == 0:
                _sync_cube_vector_handoff(1, grid=True)
        if const_expr(not streaming and checkpoint_width is None):
            begin, end, left, right = _metadata._staged_wave_tasks(
                window, wave, task_begin, task_end
            )
            # Phase 2: the chunk plan owns the complete Q/K-head group. Finish its state
            # products and consume them immediately, instead of scanning all chunks
            # once for Stage 3 and again for Stage 4.
            for group in range(
                begin // stage_one_heads_per_key_head,
                end // stage_one_heads_per_key_head,
            ):
                first_task = group * stage_one_heads_per_key_head
                # Same decode as the per-task stages, anchored on the group's head 0.
                group_context = _metadata._task_info(
                    stage_two_gm_task_metadata,
                    stage_two_gm_sequence_lengths,
                    first_task,
                )
                chunks = group_context[3]
                first_chunk, end_chunk = window[2], window[3]
                if tail == 0:
                    first_chunk, end_chunk = _metadata._staged_chunk_bounds(
                        meta,
                        stage_two_gm_sequence_lengths,
                        first_task,
                        stage_one_heads_per_key_head,
                        group_context,
                    )
                elif wave == 0:
                    head_start = (first_task - window[0]) * chunks
                    first_chunk = max(left - head_start, 0)
                    end_chunk = min(right - head_start, chunks)
                slot_base = _metadata._staged_slot_base(
                    first_task, group_context[6], window
                )
                # A contiguous run of chunks has one private writer. On a
                # repeated head, restore its sum once and preserve FP32 order.
                use_gate_bins = 0
                if const_expr(_private_a6_gate_bins(stage_one_gm_public_dA)):
                    use_gate_bins = (
                        stage_one_fused_gate and stage_one_heads_per_key_head == 1
                    )
                last_gate_chunk = min(end_chunk, chunks) - 1
                group_alog = 0.0
                if use_gate_bins and first_chunk <= last_gate_chunk:
                    group_alog = stage_one_gm_A_log[group_context[5]]
                # The cache belongs to the chunk range of just this head.
                next_ready = dtypes.int64(0)
                for chunk in range(first_chunk, end_chunk):
                    for local_head in range(stage_one_heads_per_key_head):
                        task = first_task + local_head
                        # Groups never span waves. The legacy staged plan adds one
                        # slot per value head for its empty-sequence representation.
                        slot = slot_base + local_head * (chunks + 1) + chunk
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
                            gate_bins, bias_row = _allocate_gate_bins()
                            # The chunk interval can start in the middle of a head.
                            # Load its bias even when this wave continues the sums.
                            if (
                                use_gate_bins
                                and chunk == first_chunk
                                and chunk < chunks
                            ):
                                if stage_one_has_bias and not stage_one_softplus:
                                    _load_gate_bias(
                                        bias_row, stage_one_gm_dt_bias, group_context[5]
                                    )
                            if (
                                use_gate_bins
                                and chunk == first_chunk
                                and chunk < chunks
                                and (wave == 0 or window[3] == chunks)
                            ):
                                # Shared tasks increase monotonically. Private
                                # windows follow the shared tail in reverse chunk
                                # order, so a later sequence may have written first.
                                heads = dtypes.int64(meta[HEADER_VALUE_HEADS])
                                fresh = first_task - begin < heads
                                if wave > 0:
                                    fresh = (
                                        first_task < heads
                                        and first_task + heads >= task_count
                                    )
                                if fresh:
                                    _clear_gate_bins(gate_bins)
                                else:
                                    _load_gate_bins(
                                        gate_bins,
                                        stage_one_gm_public_dA,
                                        stage_one_gm_public_dBias,
                                        group_context[5],
                                        stage_one_has_bias,
                                    )
                        (
                            resident_dqg,
                            resident_dr,
                            resident_dw,
                            resident_dkg,
                            resident_dr_low,
                            resident_aux,
                        ) = _allocate_chunk_gradients(
                            _metadata.CHUNK_SIZE,
                            True,
                            early_state=stage_two_gm_chunk_states.dtype
                            == dtypes.bfloat16,
                        )
                        # The Cube causal consumer requires raw dAqk. Only the
                        # direct consumer of this same UB tile may skip scaling.
                        prescale_a = not cube_causal and resident_aux is not None
                        wy_ready = _finish_track_chunk(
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
                            staged_slot=slot,
                            task_context=context,
                            gm_d_Aqk=stage_two_gm_d_Aqk,
                            coefficient_scale=stage_one_scale if prescale_a else None,
                            resident_dqg=resident_dqg,
                            resident_dr=resident_dr,
                            resident_dw=resident_dw,
                            resident_dr_low=resident_dr_low,
                            resident_dkg=resident_dkg,
                            resident_aux=resident_aux,
                            prior_ready=next_ready,
                            wy_inputs=(
                                stage_one_gm_value,
                                stage_one_gm_effective_key,
                                stage_one_gm_g_cumsum,
                                stage_one_heads_per_key_head,
                            ),
                        )
                        _sync_cube_vector_handoff(2, reset_sync_id=True)
                        gate_bins = None
                        gate_bias = None
                        if const_expr(_private_a6_gate_bins(stage_one_gm_public_dA)):
                            gate_bins, gate_bias = _allocate_gate_bins()
                        # Keep the two WY residuals and the explicit inverse chain.
                        # Reusing the rounded saved V_new for dLower changes the
                        # rounding of both dBeta and the gate gradient.
                        with _ChunkScratchScope(
                            resident_dqg=resident_dqg,
                            keep_aux=True,
                            prefetch_state=stage_two_gm_chunk_states.dtype
                            == dtypes.bfloat16,
                        ) as scratch:
                            next_ready = _finish_masked_track_chunk(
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
                                wy_ready=wy_ready,
                                following=(
                                    stage_two_gm_chunk_states,
                                    stage_two_gm_d_v_new,
                                    last_gate_chunk,
                                    stage_two_gm_state_gradients,
                                ),
                                staged_slot=slot,
                                task_context=context,
                                resident_dqg=scratch.resident_dqg,
                                resident_dr=scratch.resident_dr,
                                resident_dw=scratch.resident_dw,
                                cached_dr_low=scratch.resident_dr_low,
                                resident_aux=scratch.resident_aux,
                                prescaled_a=prescale_a,
                                resident_dkg=scratch.resident_dkg,
                                gate_bins=gate_bins,
                                gate_bias=gate_bias,
                                group_alog=group_alog,
                                use_gate_bins=use_gate_bins,
                                publish_gate_bins=(
                                    chunk == last_gate_chunk and window[2] == 0
                                ),
                            )
            _sync_cube_vector_handoff(3, reset_sync_id=True)

    if const_expr(streaming and _private_a6_gate_bins(stage_one_gm_public_dA)):
        if task_count > 0 and stage_one_fused_gate:
            gate_base = (
                2 * cores * _metadata.DENSE_WORKER_CHUNKS * _metadata.SUPPORTED_HEAD_DIM
            )
            parts = max(dtypes.int64(meta[_metadata.HEADER_STATE_PARTS]), 1)
            _fold_dense_gate_contributions(
                stage_two_gm_state_gradients,
                gate_base,
                stage_one_gm_public_dA,
                stage_one_gm_public_dBias,
                chunks_per_task,
                parts,
                stage_one_has_bias,
            )
    if const_expr(checkpoint_width is not None):
        # No UB/L1 state crosses the global checkpoint boundary.
        # Drain both owners before reusing buffer and counter IDs.
        _drain_stage_barriers()
        onchip_rewind(reset_sync_id=True)
        _prime_stage_barriers()
        # The grid handoff published every incoming FP32 checkpoint. Each
        # segment now owns one carry and reuses the private resident path.
        run_persistent_flash_kda_grad(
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
            stage_one_fused_beta,
            stage_one_heads_per_key_head,
            stage_one_fused_gate,
            stage_one_has_bias,
            stage_one_use_l2norm,
            stage_one_softplus,
            stage_one_beta_fp32,
            padded_layout,
            False,
            needs_masked_chunks,
            cube_causal,
            stage_two_scale,
            stage_one_scale,
            stage_one_inverse_factor,
            stage_one_lower_bound,
            recompute,
            has_initial_state,
            has_dht,
            segment_width=checkpoint_width,
            fused_saved=fused_saved,
        )
