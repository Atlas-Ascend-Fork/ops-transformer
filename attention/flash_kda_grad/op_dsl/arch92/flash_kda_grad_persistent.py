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
from cannbotdsl.ops.arch import get_block_idx
from cannbotdsl.ring_buffer import RingBuffer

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
    from .flash_kda_grad_outputs import (
        _allocate_gate_bins,
        _clear_gate_bins,
        _load_gate_bias,
        _load_gate_bins,
        _store_dense_gate_contribution,
        _private_a6_gate_bins,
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
    from flash_kda_grad_outputs import (
        _allocate_gate_bins,
        _clear_gate_bins,
        _load_gate_bias,
        _load_gate_bins,
        _store_dense_gate_contribution,
        _private_a6_gate_bins,
    )
    from flash_kda_grad_state import (
        StagedStateBackward,
        _finish_track_chunk,
    )


@jit
def _original_bin(meta, task, cores):
    # Ordered AICPU intervals. Six comparisons cover MAX_AIC_CORES = 64.
    low = dtypes.int64(0)
    high = cores - 1
    for search in range(6):
        middle = (low + high) // 2
        row = _metadata.HEADER_WORDS + middle * _metadata.CORE_WORDS
        if task < meta[row + _metadata.CORE_WORK_END]:
            high = middle
        else:
            low = middle + 1
    row = _metadata.HEADER_WORDS + low * _metadata.CORE_WORDS
    return low, row


@jit
def _safe_wave_cut(meta, boundary, heads, cores):
    # The last half wave changes physical owner at this boundary. Reject a
    # cut if any of those heads shares an original FP32 bin across the cut.
    safe = dtypes.int64(1)
    if boundary > 0 and boundary < meta[HEADER_BATCH]:
        edge = boundary * heads
        writer, row = _original_bin(meta, edge - 1, cores)
        start = dtypes.int64(meta[row + _metadata.CORE_WORK_BEGIN])
        if max(start, edge - cores // 2) + heads < meta[row + _metadata.CORE_WORK_END]:
            safe = 0
    return safe


@jit
def _mixed_wave(meta, lengths, block, batch, heads, cores, total, peak):
    # The original plan can concentrate many masked end tiles on one core
    # even when its estimated peak nearly matches the mean. Check the same
    # 31/32 improvement margin if a tail costs one extra tile instead of half.
    stressed = dtypes.int64(0)
    first_task = dtypes.int64(0)
    last_task = dtypes.int64(0)
    for core in range(cores):
        row = _metadata.HEADER_WORDS + core * _metadata.CORE_WORDS
        start = dtypes.int64(meta[row + _metadata.CORE_WORK_BEGIN])
        stop = dtypes.int64(meta[row + _metadata.CORE_WORK_END])
        bound = dtypes.int64(meta[row + _metadata.CORE_EST_WEIGHT]) + 8 * (stop - start)
        if bound > stressed:
            stressed = bound
            first_task = start
            last_task = stop
    # Slide a half-batch window. Its complement may wrap at the batch end.
    width = batch // 2
    waves = heads // cores
    cost_per_head = total // heads
    best = peak + 1
    extra_prefix = dtypes.int64(0)
    first = dtypes.int64(0)
    window = dtypes.int64(0)
    cumulative = dtypes.int64(0)
    for sequence in range(batch):
        length = _metadata._sequence_length(meta, lengths, sequence)
        cost = 16 * max((length + CHUNK_SIZE - 1) // CHUNK_SIZE, 1) + 1
        if length % CHUNK_SIZE != 0:
            cost = cost + 8
        else:
            # Remove the speculative surcharge on aligned sequences.
            left = max(sequence * heads, first_task)
            right = min((sequence + 1) * heads, last_task)
            stressed = stressed - 8 * max(right - left, 0)
        cumulative = cumulative + cost
        window = window + cost
        if sequence >= width:
            old = _metadata._sequence_length(meta, lengths, sequence - width)
            window = window - 16 * max((old + CHUNK_SIZE - 1) // CHUNK_SIZE, 1) - 1
            if old % CHUNK_SIZE != 0:
                window = window - 8
        if sequence + 1 >= width:
            candidate = waves * cost_per_head + max(window, cost_per_head - window)
            if candidate < best:
                lower = sequence + 1 - width
                safe_left = _safe_wave_cut(meta, lower, heads, cores)
                safe_right = _safe_wave_cut(meta, sequence + 1, heads, cores)
                if safe_left and safe_right:
                    first = lower
                    best = candidate
                    extra_prefix = cumulative - window
                    if block >= cores // 2:
                        extra_prefix = cumulative
    enabled = dtypes.int64(0)
    end = first + width
    # Require no regression under the original AICPU cost model too.
    worst = best + 8 * (waves * batch + batch - width)
    if best <= peak and cumulative * heads == total and worst * 32 < stressed * 31:
        enabled = 2
        if block >= cores // 2:
            end = first + batch
            first = first + width
    return enabled, first, end, extra_prefix


@jit
def _tail_range(meta, lengths, groups, block, allow_segments: Constexpr[bool]):
    """Compare whole-head assignment with a single synchronized reverse cut."""
    enabled = dtypes.int64(0)
    segmented = dtypes.int64(0)
    first = dtypes.int64(0)
    end = dtypes.int64(0)
    batch = dtypes.int64(meta[HEADER_BATCH])
    heads = dtypes.int64(meta[HEADER_VALUE_HEADS])
    cores = max(dtypes.int64(meta[_metadata.HEADER_CORE_NUM]), 1)
    tail = heads % cores
    summary = _metadata.HEADER_PLAN_SUMMARIES
    total = dtypes.int64(meta[summary + _metadata.PLAN_TOTAL_WEIGHT])
    peak = dtypes.int64(meta[summary + _metadata.PLAN_MAX_LOAD])
    extra_prefix = dtypes.int64(0)
    if (
        batch > 1
        and batch <= cores
        and heads > cores
        and 2 * tail == cores
        and groups == batch * heads
        and meta[_metadata.HEADER_FLAGS] == 3
        and peak * cores * 31 <= total * 32
    ):
        enabled, first, end, extra_prefix = _mixed_wave(
            meta, lengths, block, batch, heads, cores, total, peak
        )
    if (
        (
            batch > 1
            or (
                batch == 1
                and 2 * tail == cores
                and meta[_metadata.HEADER_STAGED_TAIL] == tail
            )
        )
        and batch <= cores
        and heads > cores
        and tail > 0
        and 2 * tail <= cores
        and groups == batch * heads
        and peak * cores * 31 > total * 32
    ):
        # A core group has one lane per remaining head. Assign each
        # sequence by the midpoint of its interval in the cost prefix.
        # With two groups this cuts at the boundary closest to half.
        count = min(cores // tail, batch)
        group = block // tail
        target = total // heads
        prior = dtypes.int64(0)
        previous = dtypes.int64(0)
        load = dtypes.int64(0)
        largest = dtypes.int64(0)
        minimum = peak
        prefix = dtypes.int64(0)
        longest = dtypes.int64(0)
        shortest = peak
        left_edge = dtypes.int64(0)
        right_edge = dtypes.int64(0)
        for sequence in range(batch):
            length = _metadata._sequence_length(meta, lengths, sequence)
            chunks = max((length + CHUNK_SIZE - 1) // CHUNK_SIZE, 1)
            cost = 16 * chunks + 1
            if const_expr(allow_segments):
                prefix = prefix + 16 * ((chunks + 1) // 2) + 1
                longest = max(longest, chunks)
                shortest = min(shortest, chunks)
            if length % CHUNK_SIZE != 0:
                cost = cost + 8
            if sequence == 0:
                left_edge = cost
            right_edge = cost
            minimum = min(minimum, cost)
            owner = (2 * prior + cost) * count // max(2 * target, 1)
            if owner < group:
                first = sequence + 1
            if owner <= group:
                end = sequence + 1
            if owner != previous:
                load = 0
            previous = owner
            load = load + cost
            largest = max(largest, load)
            prior = prior + cost
        # Keep one writer per sequence only when the original contiguous
        # plan did not combine contributions to a head across sequences.
        candidate = (heads // cores) * target + largest
        if minimum * heads >= peak and prior * heads == total:
            reference = peak
            if candidate * 32 < peak * 31:
                enabled = 1
                reference = candidate
            if const_expr(allow_segments):
                # A half wave leaves exactly one pair of prefixes per free
                # core. Each suffix keeps the masked final chunk. Charge
                # both segments a setup cost and retain the remap margin.
                if (
                    2 * tail == cores
                    and meta[_metadata.HEADER_FLAGS] == 3
                    and shortest >= 2
                    and longest >= _metadata.PERSISTENT_WINDOW
                ):
                    suffix = target - prefix + batch
                    split_cost = (
                        (heads // cores - 1) * target + suffix + max(2 * prefix, target)
                    )
                    if split_cost * 32 < reference * 31:
                        enabled = 1
                        segmented = 1
                        first = 0
                        end = batch
                        if block < tail:
                            end = 2 * batch
            if (
                enabled
                and not segmented
                and 2 * tail == cores
                and meta[_metadata.HEADER_FLAGS] == 3
            ):
                # With two groups, load is the right interval's weight.
                # Move the outermost sequence around the cyclic boundary
                # only if this strictly reduces the heavier interval.
                difference = target - 2 * load
                if difference > left_edge:
                    if group == 0:
                        first = 1
                    else:
                        end = batch + 1
                elif 0 - difference > right_edge:
                    if group == 0:
                        first = batch - 1
                        end = end + batch
                    else:
                        end = batch - 1
    return enabled, first, end, segmented, extra_prefix


@jit
def _mixed_bin(meta, task, peak, prefix, heads, length, chunks):
    # In a mixed wave 31*peak*cores <= 32*total. At most 64 cores
    # means their combined slack is <= 2*peak. For work prefix W
    # the original owner lies in [W//peak, W//peak + 2].
    weight = 16 * max(chunks, 1) + 1
    if length % CHUNK_SIZE != 0:
        weight = weight + 8
    head = task % heads
    low = (prefix * heads + head * weight) // peak
    row = _metadata.HEADER_WORDS + low * _metadata.CORE_WORDS
    if task >= meta[row + _metadata.CORE_WORK_END]:
        low = low + 1
        row = row + _metadata.CORE_WORDS
        if task >= meta[row + _metadata.CORE_WORK_END]:
            low = low + 1
            row = row + _metadata.CORE_WORDS
    return low, row, weight


@jit
def _tail_task(slot, first, full_count, cores, heads, block, batch, segmented):
    waves = max(heads // cores, 1)
    sequence = slot // waves
    head = slot % waves * cores + block
    if slot >= full_count:
        offset = slot - full_count
        if segmented:
            # The first half of the grid resumes two prefixes per core.
            # The second half runs the remaining whole heads.
            sequence = offset % batch
            head = heads - cores + block
            if block < cores // 2:
                head = head - cores // 2 + (offset // batch) * (cores // 2)
        else:
            sequence = first + offset
            if sequence >= batch:
                sequence = sequence - batch
            head = waves * cores + block % max(heads % cores, 1)
    return sequence * heads + head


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
    recompute: Constexpr[bool],
    has_initial_state: dtypes.int64,
    has_dht: dtypes.int64,
    segment_width=None,
    consumer_window=None,
    dense_track: Constexpr[bool] = False,
    fused_saved: Constexpr[bool] = False,
):
    # Fused BNSD segments use the private projection too. Only a TND
    # owner may index the raw cumulative sequence bounds directly.
    packed_track = (
        fused_saved
        and not dense_track
        and segment_width is None
        and consumer_window is None
    )
    # Keep the explicit chain for reconstructed caches and nonresident schedules.
    reuse_wy = (
        not recompute
        and not use_full_chunks
        and needs_masked_chunks
        and not cube_causal
        and stage_two_gm_chunk_states.dtype == dtypes.bfloat16
        and stage_two_gm_v_new.dtype == dtypes.bfloat16
        and stage_one_gm_effective_query.dtype == dtypes.bfloat16
        and stage_one_gm_effective_key.dtype == dtypes.bfloat16
    )
    wy_inverse = None
    if const_expr(reuse_wy and stage_one_gm_Akk.dtype == dtypes.bfloat16):
        # Reverse consumed the per-core masked Aqk before its handoff.
        # Reuse that GM scratch for Akk only on short or strided tiles.
        wy_inverse = (stage_one_gm_Akk, stage_two_gm_masked_aqk)
    # The next full reverse step reads only the on-chip token planes
    # published by this owner. A new group/segment must issue fresh reads.
    prefetch_tokens = (
        (packed_track or dense_track or segment_width is not None)
        and consumer_window is None
        and wy_inverse is not None
        and stage_two_gm_output_gradient.dtype == dtypes.bfloat16
        and stage_two_gm_qg.dtype == dtypes.bfloat16
        and stage_two_gm_kg.dtype == dtypes.bfloat16
        and stage_two_gm_w.dtype == dtypes.bfloat16
    )
    token_layout = dtypes.int64(0)
    if const_expr(prefetch_tokens):
        if (
            stage_one_heads_per_key_head == 1
            and stage_one_gm_inverse.shape[0] > 0
            and stage_two_gm_output_gradient.physical_layout.stride[-1] == 1
            and stage_two_gm_qg.physical_layout.stride[-1] == 1
            and stage_two_gm_kg.physical_layout.stride[-1] == 1
            and stage_two_gm_w.physical_layout.stride[-1] == 1
            and stage_two_gm_Aqk.physical_layout.stride[-1] == 1
        ):
            token_layout = dtypes.int64(1)
    # The direct consumer can skip scaling only for the same resident UB
    # triangle reserved below. The full and Cube paths use raw dAqk.
    keep_aux = not use_full_chunks
    prescale_a = needs_masked_chunks and keep_aux and not cube_causal
    task_count = dtypes.int64(stage_two_gm_task_metadata[HEADER_BATCH]) * dtypes.int64(
        stage_two_gm_task_metadata[HEADER_VALUE_HEADS]
    )
    if (
        stage_two_gm_task_metadata[HEADER_STATUS] != STATUS_OK
        or stage_two_gm_task_metadata[HEADER_MAGIC] != MAGIC
        or stage_two_gm_task_metadata[HEADER_ABI_VERSION] != ABI_VERSION
    ):
        task_count = 0
    # One FP32 accumulator per writer persists through the reverse scan,
    # state products and chunk epilogue. The full epilogue owns its sums.
    keep_bins = (
        not use_full_chunks
        and needs_masked_chunks
        and _private_a6_gate_bins(stage_one_gm_public_dA)
    )
    # One owner holds a sequence/QK-head group. Chunk specialization never
    # changes ownership, and dh0 bridges the FP32 reverse state between steps.
    groups = task_count // stage_one_heads_per_key_head
    remap = dtypes.int64(0)
    segmented = dtypes.int64(0)
    extra_begin = dtypes.int64(0)
    extra_end = dtypes.int64(0)
    extra_prefix = dtypes.int64(0)
    owner_prefix = dtypes.int64(0)
    peak = dtypes.int64(1)
    cores = max(dtypes.int64(gm_owner_schedule[_metadata.HEADER_CORE_NUM]), 1)
    heads = dtypes.int64(gm_owner_schedule[HEADER_VALUE_HEADS])
    batch = dtypes.int64(gm_owner_schedule[HEADER_BATCH])
    block = dtypes.int64(get_block_idx())
    full_count = batch * (heads // cores)
    first_chunk = dtypes.int64(0)
    carry_state = stage_two_gm_dh0
    initial_output = None
    if const_expr(consumer_window is not None):
        begin, count, first_chunk, last_chunk, slot_base = consumer_window
        end, step = begin + count, 1
    elif const_expr(segment_width is not None):
        # The staged PLAN_CHUNK intervals are contiguous and equal. Writer
        # order remains head-major, while checkpoint storage is segment-major.
        parts = max(dtypes.int64(gm_owner_schedule[_metadata.HEADER_STATE_PARTS]), 1)
        segment = block % parts
        first_chunk = segment * segment_width
        begin = block // parts
        end, step = begin + min(groups, 1), 1
        carry_state = stage_two_gm_state_gradients.view(parts, heads, KEY_DIM, KEY_DIM)[
            segment, None, None, None
        ]
        initial_output = stage_two_gm_dh0
    else:
        begin, end, step = _owner_loop_bounds(gm_owner_schedule, groups)
    if const_expr(
        not use_full_chunks and segment_width is None and consumer_window is None
    ):
        if stage_one_heads_per_key_head == 1:
            remap, extra_begin, extra_end, segmented, extra_prefix = _tail_range(
                gm_owner_schedule,
                stage_two_gm_sequence_lengths,
                groups,
                block,
                reuse_wy and keep_bins,
            )
        if remap:
            begin = 0
            step = 1
            end = full_count + extra_end - extra_begin
            if const_expr(packed_track) and remap == 2:
                peak = max(
                    dtypes.int64(
                        gm_owner_schedule[
                            _metadata.HEADER_PLAN_SUMMARIES + _metadata.PLAN_MAX_LOAD
                        ]
                    ),
                    1,
                )
    for slot in range(begin, end, step):
        owner = _scheduled_owner(gm_owner_schedule, slot)
        writer = block
        if const_expr(
            not use_full_chunks and segment_width is None and consumer_window is None
        ):
            if remap:
                # All cores finish the same number of suffix tasks before
                # publishing FP32 dH and the per-sequence gate sums.
                if segmented and slot == full_count:
                    _sync_cube_vector_handoff(1, grid=True, reset_sync_id=True)
                owner = _tail_task(
                    slot, extra_begin, full_count, cores, heads, block, batch, segmented
                )
                writer = owner // max(heads, 1)
        first_task = owner * stage_one_heads_per_key_head
        # ABI v3 keeps no task table: decode the group's scalars from the
        # original length input plus this core's plan anchors. The tuple is
        # (sequence, token_start, first_chunk, chunks, length, head, flat).
        revisit = dtypes.int64(0)
        if const_expr(
            not use_full_chunks and segment_width is None and consumer_window is None
        ):
            if remap == 2:
                if first_task >= task_count:
                    first_task = first_task - task_count
                if const_expr(not packed_track):
                    writer, row = _original_bin(gm_owner_schedule, first_task, cores)
                    if (
                        first_task
                        >= gm_owner_schedule[row + _metadata.CORE_WORK_BEGIN] + heads
                    ):
                        revisit = dtypes.int64(1)
        if const_expr(packed_track):
            # A private packed step indexes H by the token prefix and sequence.
            # Its scratch lives at get_block_idx(), so neither staged chunk
            # prefix is consumed. No scan over preceding sequences is needed.
            packed_seq = first_task // heads
            packed_row = dtypes.int64(stage_two_gm_sequence_lengths[packed_seq])
            packed_length = (
                dtypes.int64(stage_two_gm_sequence_lengths[packed_seq + 1]) - packed_row
            )
            group_info = (
                packed_seq,
                packed_row,
                dtypes.int64(0),
                (packed_length + CHUNK_SIZE - 1) // CHUNK_SIZE,
                packed_length,
                first_task % heads,
                dtypes.int64(0),
            )
        else:
            group_info = _metadata._task_info(
                stage_two_gm_task_metadata, stage_two_gm_sequence_lengths, first_task
            )
        chunks = group_info[3]
        length = group_info[4]
        if const_expr(packed_track) and remap == 2:
            # Full waves visit sequences in order. The final half wave
            # starts at one of the chosen cuts and can wrap exactly once.
            if slot == full_count:
                owner_prefix = extra_prefix
            if first_task < heads:
                owner_prefix = dtypes.int64(0)
            writer, row, weight = _mixed_bin(
                gm_owner_schedule, first_task, peak, owner_prefix, heads, length, chunks
            )
            if first_task >= gm_owner_schedule[row + _metadata.CORE_WORK_BEGIN] + heads:
                revisit = dtypes.int64(1)
            if group_info[5] >= heads - cores - cores // 2:
                owner_prefix = owner_prefix + weight
        end_chunk = chunks
        if const_expr(consumer_window is not None):
            end_chunk = last_chunk
        elif const_expr(segment_width is not None):
            end_chunk = first_chunk + segment_width
        else:
            first_chunk = dtypes.int64(0)
            if (
                segmented
                and group_info[5] >= heads - cores - cores // 2
                and group_info[5] < heads - cores // 2
            ):
                if slot < full_count:
                    first_chunk = (chunks + 1) // 2
                else:
                    end_chunk = (chunks + 1) // 2
        # A carry is valid only inside this group and from the immediately
        # preceding reverse step. Empty and grouped tasks keep the GM load.
        carry_ready = dtypes.int64(0)
        carry_source = None
        if const_expr(not use_full_chunks and consumer_window is None):
            carry_source = carry_state
        use_bins = 0
        group_alog = 0.0
        if const_expr(keep_bins):
            use_bins = stage_one_fused_gate and stage_one_heads_per_key_head == 1
            if use_bins and chunks > 0:
                group_alog = stage_one_gm_A_log[group_info[5]]
        qterm_sources = None
        if const_expr(prefetch_tokens):
            qterm_sources = (
                stage_two_gm_output_gradient,
                stage_two_gm_qg,
                stage_two_gm_kg,
                stage_two_gm_w,
                first_chunk,
                token_layout,
            )
        # Empty tasks still transmit dht and clear padded output rows.
        for reverse_index in range(max(end_chunk - first_chunk, 1)):
            chunk = max(end_chunk - reverse_index - 1, 0)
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
                wy_ready = dtypes.int64(0)
                if const_expr(keep_bins):
                    _allocate_gate_bins()
                if const_expr(needs_masked_chunks):
                    # The next 128 KiB survive the allocator rewind. Saved H
                    # occupies dQg until it is packed into L1. dR and incoming
                    # dH already match the next epoch's two FP32 views.
                    scan_saved = Buffer(
                        MemLoc.UB, dtypes.bfloat16, make_layout((KEY_DIM, KEY_DIM))
                    )
                    scan_outputs = (
                        Buffer(
                            MemLoc.UB,
                            dtypes.float32,
                            make_layout((CHUNK_SIZE, KEY_DIM)),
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
                    # Only the resident BF16 path rebinds the two WY windows
                    # at the same offsets after the reverse handoff.
                    overlap_export = (
                        not use_full_chunks
                        and stage_two_gm_chunk_states.dtype == dtypes.bfloat16
                    )
                    # First NZ allocation. A full private reverse step already
                    # exports BF16 dR for WTerm. The state and WY passes rebind
                    # its contiguous NZ bytes at the same offset after rewind.
                    reverse_dr = None
                    if const_expr(reuse_wy):
                        reverse_dr = RingBuffer(
                            MemLoc.L1,
                            dtypes.bfloat16,
                            make_layout((CHUNK_SIZE, KEY_DIM)),
                            depth=1,
                            data_format="nz",
                            physical_layout=make_layout(
                                (KEY_DIM // 16, CHUNK_SIZE // 16, 16, 16)
                            ),
                        )
                    qterm_ready = None
                    if const_expr(qterm_sources is not None):
                        # A partial tail can prefetch its full predecessor too.
                        # A new owner or segment always starts at reverse_index 0.
                        qterm_ready = reverse_index > 0 and token_layout == 1
                    reverse = StagedStateBackward(
                        stage_two_scale,
                        KEY_DIM,
                        reverse_result,
                        defer_export=overlap_export,
                        retain_inputs=reuse_wy,
                    )
                    if const_expr(consumer_window is not None):
                        reverse.restore_segment(
                            stage_two_gm_state_gradients,
                            stage_two_gm_d_v_new,
                            stage_two_gm_chunk_states,
                            stage_two_gm_output_gradient,
                            context,
                            slot_base + chunk,
                            chunk,
                            scan_outputs,
                            scan_saved,
                            reverse_dr,
                        )
                    else:
                        reverse.run(
                            stage_two_gm_kg,
                            stage_two_gm_w,
                            stage_two_gm_g_cumsum,
                            stage_two_gm_d_v_new,
                            stage_two_gm_final_state_gradient,
                            stage_two_gm_task_metadata,
                            stage_two_gm_sequence_lengths,
                            stage_two_gm_state_gradients,
                            carry_state,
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
                            prefetch_state=(stage_two_gm_chunk_states, scan_saved),
                            carry_ready=carry_ready,
                            qterm_ready=qterm_ready,
                            uniform_segment=dense_track
                            or segment_width is not None
                            or consumer_window is not None,
                            packed_track=packed_track,
                            retained_dr=reverse_dr,
                            # Only the saved private path preserves the FP32
                            # output and both scratch windows across rewind.
                            defer_suffix=reuse_wy,
                        )
                    if const_expr(keep_bins):
                        bias_row = _allocate_gate_bins()[1]
                        # A short first reverse step can precede a full one.
                        # The state handoff completes this read before reuse.
                        if use_bins and reverse_index == 0 and chunks > 0:
                            if stage_one_has_bias and not stage_one_softplus:
                                _load_gate_bias(
                                    bias_row, stage_one_gm_dt_bias, group_info[5]
                                )
                    # Rebind the same live state prefix after the handoff.
                    deferred_state = None
                    if const_expr(overlap_export):
                        deferred_state = (carry_state, has_initial_state)
                    (
                        resident_dqg,
                        resident_dr,
                        resident_dw,
                        resident_dkg,
                        resident_dr_low,
                        resident_aux,
                        scan_state,
                    ) = _allocate_chunk_gradients(
                        CHUNK_SIZE,
                        keep_aux,
                        restore_state=True,
                        early_state=stage_two_gm_chunk_states.dtype == dtypes.bfloat16,
                    )
                    wy_inputs = None
                    if const_expr(not use_full_chunks):
                        wy_inputs = (
                            stage_one_gm_value,
                            stage_one_gm_effective_key,
                            stage_one_gm_g_cumsum,
                            stage_one_heads_per_key_head,
                        )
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
                        task_context=context,
                        gm_d_Aqk=stage_two_gm_d_Aqk,
                        coefficient_scale=stage_one_scale if prescale_a else None,
                        resident_dqg=resident_dqg,
                        resident_dr=resident_dr,
                        resident_dw=resident_dw,
                        resident_dr_low=resident_dr_low,
                        reuse_wy=reuse_wy,
                        dr_in_l1=reuse_wy,
                        wy_inverse=wy_inverse,
                        defer_suffix=reuse_wy and consumer_window is None,
                        resident_dkg=None if use_full_chunks else resident_dkg,
                        resident_aux=resident_aux,
                        scan_state=scan_state,
                        wy_inputs=wy_inputs,
                        deferred_state=deferred_state,
                        initial_output=initial_output,
                        uniform_segment=dense_track
                        or segment_width is not None
                        or consumer_window is not None,
                        packed_track=packed_track,
                    )

                else:
                    # Keep optional slots local to the compile-time variant.
                    # A dynamic loop cannot carry a None-to-Buffer transition.
                    resident_dqg = None

                # Private dKg has been copied out of the final FIXPIPE slot.
                # Generic routes may still have independent Cube stores.
                _sync_cube_vector_handoff(2, reset_sync_id=True, cube_retired=reuse_wy)
                gate_bins = None
                gate_bias = None
                if const_expr(keep_bins):
                    gate_bins, gate_bias = _allocate_gate_bins()
                    if const_expr(consumer_window is not None):
                        # Store each contribution separately for the original
                        # contiguous writer's ordered fold after the last wave.
                        _clear_gate_bins(gate_bins)
                    elif use_bins and reverse_index == 0 and chunks > 0:
                        # Remapped owners have one writer per sequence.
                        # Otherwise a later sequence may revisit a head.
                        if (segmented and end_chunk < chunks) or (
                            not remap and group_info[0] > 0
                        ):
                            _load_gate_bins(
                                gate_bins,
                                stage_one_gm_public_dA,
                                stage_one_gm_public_dBias,
                                group_info[5],
                                stage_one_has_bias,
                                writer=writer,
                            )
                        else:
                            if revisit:
                                _load_gate_bins(
                                    gate_bins,
                                    stage_one_gm_public_dA,
                                    stage_one_gm_public_dBias,
                                    group_info[5],
                                    stage_one_has_bias,
                                    writer=writer,
                                )
                            else:
                                _clear_gate_bins(gate_bins)
                # Keep both halves of dR/dW live and use separate half-sized
                # WY residuals, exactly as in the staged chunk consumer.
                with _ChunkScratchScope(
                    resident_dqg=resident_dqg,
                    keep_aux=not use_full_chunks,
                    reuse_wy=reuse_wy,
                    early_lambda=wy_inverse is not None,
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
                            carry_ready = _finish_masked_track_chunk(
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
                                wy_sources=stage_one_scratch.wy_sources,
                                qterm_sources=qterm_sources,
                                saved_lambda=stage_one_scratch.saved_lambda,
                                resident_aux=stage_one_scratch.resident_aux,
                                prescaled_a=prescale_a,
                                gate_bins=gate_bins,
                                gate_bias=gate_bias,
                                group_alog=group_alog,
                                use_gate_bins=use_bins,
                                publish_gate_bins=(
                                    chunk == first_chunk
                                    if consumer_window is None
                                    else 0
                                ),
                                segmented_scan=dense_track
                                or segment_width is not None
                                or consumer_window is not None,
                                packed_track=packed_track,
                                project_with_gate=fused_saved,
                                gate_writer=writer,
                                carry_source=carry_source,
                                wy_ready=wy_ready,
                                resident_dkg=None
                                if use_full_chunks
                                else stage_one_scratch.resident_dkg,
                            )
                if const_expr(consumer_window is not None and keep_bins) and use_bins:
                    gate_base = 2 * cores * _metadata.DENSE_WORKER_CHUNKS * KEY_DIM
                    row = gate_base + 2 * (task * chunks + chunks - 1 - chunk)
                    _store_dense_gate_contribution(
                        stage_two_gm_state_gradients, row, gate_bins
                    )
    # Full-chunk dispatch requires a bounded gate; softplus never selects it.
    # Streaming workers go straight to the enclosing grid join, which
    # retires their final gate stores before the next bank can be read.
    if const_expr(not use_full_chunks and consumer_window is None):
        _sync_cube_vector_handoff(3, reset_sync_id=True)
    # Whole-head and segmented remaps publish one bin per sequence. The
    # mixed plan still uses the original, potentially sparse AICPU writers.
    sequence_writers = dtypes.int64(0)
    if const_expr(keep_bins):
        if remap == 1 and stage_one_has_bias:
            sequence_writers = batch
    return sequence_writers
