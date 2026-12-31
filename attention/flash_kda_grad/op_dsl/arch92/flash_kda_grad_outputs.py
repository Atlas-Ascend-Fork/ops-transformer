# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Input-gradient accumulation, activation backward and gradient writeback."""

from __future__ import annotations

from cannbotdsl import (
    Buffer,
    Constexpr,
    MemLoc,
    const_expr,
    dtypes,
    from_tensor,
    make_layout,
    range_constexpr,
)
from cannbotdsl.lang.control_flow import range as drange
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import (
    get_block_idx,
    get_block_num,
    get_subblock_dim,
    get_subblock_id,
)
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    UnpackMode,
    create_mask,
    update_mask,
    vabs,
    vadd,
    vadds,
    vcast,
    vdiv,
    vdup,
    vdups,
    veqs,
    vexp,
    vexp_sub,
    vinterleave,
    vload,
    vload_broadcast,
    vload_unpack,
    vlog,
    vlts,
    vmadd,
    vmaxs,
    vmem_bar,
    vmins,
    vmul,
    vmuls,
    vneg,
    vreduce_sum,
    vreinterpret,
    vreinterpret_lanes,
    vselect,
    vstore,
    vstore_first,
    vstore_pack,
    vsub,
)
from cannbotdsl.ops.sync import vec_sync_all
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import tile_slice

if __package__:
    from .flash_kda_grad_buffer import (
        BF16_ELEMENT_BYTES,
        CHUNK_SIZE,
        D_HALF,
        FP32_ELEMENT_BYTES,
        GATE_BATCH_ROWS,
        GATE_SCALAR_TRANSFER_WIDTH,
        KEY_DIM,
        LANES,
        SUPPORTED_HEAD_DIM,
        VALUE_DIM,
        ChunkWorkspace,
        _split_bf16_odd,
        _sync_cube_vector_handoff,
        _full_token_tile,
        _tnd_chunk_index,
        _grad_gm_to_ub_options,
        _load_zero_padded,
        _token_rows_tile,
    )
    from .flash_kda_grad_metadata import (
        MAX_AIC_CORES,
        _uniform_gate_writers,
    )
else:
    from flash_kda_grad_buffer import (
        BF16_ELEMENT_BYTES,
        CHUNK_SIZE,
        D_HALF,
        FP32_ELEMENT_BYTES,
        GATE_BATCH_ROWS,
        GATE_SCALAR_TRANSFER_WIDTH,
        KEY_DIM,
        LANES,
        SUPPORTED_HEAD_DIM,
        VALUE_DIM,
        ChunkWorkspace,
        _split_bf16_odd,
        _sync_cube_vector_handoff,
        _full_token_tile,
        _tnd_chunk_index,
        _grad_gm_to_ub_options,
        _load_zero_padded,
        _token_rows_tile,
    )
    from flash_kda_grad_metadata import (
        MAX_AIC_CORES,
        _uniform_gate_writers,
    )


@jit
def _gate_parameter_row(dA, head, writer=None):
    # Width 16 is the internal deterministic ABI marker; width 8 retains the
    # original ABI. Each AIV issues its atomic updates into its own row, so
    # there is a single producer per bin, across all chunks.
    if const_expr(dA.shape[1] == 2 * GATE_SCALAR_TRANSFER_WIDTH):
        heads = dA.shape[0] // (1 + 2 * get_block_num())
        if const_expr(writer is None):
            writer = get_block_idx()
        return head + (1 + 2 * writer) * heads
    return head


def _private_a6_gate_bins(dA):
    return dA.shape[1] == 2 * GATE_SCALAR_TRANSFER_WIDTH


def _allocate_gate_bins():
    """Reserve the FP32 sums and one immutable bias row across chunk rewinds."""
    sums = Buffer(
        MemLoc.UB,
        dtypes.float32,
        make_layout((1, SUPPORTED_HEAD_DIM + GATE_SCALAR_TRANSFER_WIDTH)),
    )
    bias = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM)))
    return sums, bias


@jit
def _load_gate_bias(bias, gm_bias, head):
    mem_copy(bias, tile_slice(gm_bias, (1, SUPPORTED_HEAD_DIM), (head, 0)))


@jit
def _clear_gate_bins(bins):
    with vf(mode="simd"):
        full = create_mask(pattern="all")
        zero = vdups(0.0, dtypes.float32, mask=full)
        vstore(bins, 0, zero, full)
        vstore(bins, D_HALF, zero, full)
        scalar, _ = update_mask(GATE_SCALAR_TRANSFER_WIDTH, elem_bits=32)
        vstore(bins, SUPPORTED_HEAD_DIM, zero, scalar)


@jit
def _load_gate_bins(bins, gm_dA, gm_dBias, head, has_bias, writer=None):
    """Continue this writer's FP32 sum when it revisits a head."""
    row = _gate_parameter_row(gm_dA, head, writer)
    if has_bias:
        mem_copy(
            tile_slice(bins, (1, SUPPORTED_HEAD_DIM), (0, 0)),
            tile_slice(gm_dBias, (1, SUPPORTED_HEAD_DIM), (row, 0)),
        )
    mem_copy(
        tile_slice(
            bins,
            (1, GATE_SCALAR_TRANSFER_WIDTH),
            (0, SUPPORTED_HEAD_DIM // GATE_SCALAR_TRANSFER_WIDTH),
        ),
        tile_slice(gm_dA, (1, GATE_SCALAR_TRANSFER_WIDTH), (row, 0)),
    )


@jit
def _accumulate_gate_bins(
    bins,
    bias,
    alog,
    gm_dA,
    gm_dBias,
    head,
    has_bias,
    publish,
    writer=None,
    already_added=None,
):
    if const_expr(already_added is None) or not already_added:
        if has_bias:
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                for offset in range(0, SUPPORTED_HEAD_DIM, D_HALF):
                    vstore(
                        bins,
                        offset,
                        vadd(vload(bins, offset), vload(bias, offset), mask=full),
                        full,
                    )
        with vf(mode="simd"):
            # Neither 8-float tail has space for a 64-float vload. Preserve
            # all eight ABI lanes for callers that supply a full contribution.
            one, _ = update_mask(1, elem_bits=32)
            for lane in range(GATE_SCALAR_TRANSFER_WIDTH):
                index = SUPPORTED_HEAD_DIM + lane
                value = vadd(
                    vload_broadcast(bins, index), vload_broadcast(alog, lane), mask=one
                )
                vstore_first(bins, index, value)
    if publish:
        row = _gate_parameter_row(gm_dA, head, writer)
        if has_bias:
            mem_copy(
                tile_slice(gm_dBias, (1, SUPPORTED_HEAD_DIM), (row, 0)),
                tile_slice(bins, (1, SUPPORTED_HEAD_DIM), (0, 0)),
            )
        mem_copy(
            tile_slice(gm_dA, (1, GATE_SCALAR_TRANSFER_WIDTH), (row, 0)),
            tile_slice(
                bins,
                (1, GATE_SCALAR_TRANSFER_WIDTH),
                (0, SUPPORTED_HEAD_DIM // GATE_SCALAR_TRANSFER_WIDTH),
            ),
        )


@jit
def _store_dense_gate_contribution(storage, row, bins):
    # The tail is a single 32-byte block. No write overlaps another owner.
    mem_copy(
        tile_slice(storage, (1, SUPPORTED_HEAD_DIM), (row, 0)),
        tile_slice(bins, (1, SUPPORTED_HEAD_DIM), (0, 0)),
    )
    mem_copy(
        tile_slice(storage, (1, GATE_SCALAR_TRANSFER_WIDTH), (row + 1, 0)),
        tile_slice(
            bins,
            (1, GATE_SCALAR_TRANSFER_WIDTH),
            (0, SUPPORTED_HEAD_DIM // GATE_SCALAR_TRANSFER_WIDTH),
        ),
    )


@jit
def _fold_dense_gate_contributions(
    storage, base, gm_dA, gm_dBias, chunks, parts, has_bias
):
    # Rebuild each original PLAN_CHUNK writer before the unchanged final
    # writer fold. Physical workers need not own consecutive chunks. Within
    # every original writer the FP32 additions still visit chunks backwards.
    writer = dtypes.int64(get_block_idx())
    task = writer // parts
    heads = gm_dA.shape[0] // (1 + 2 * get_block_num())
    head = task % heads
    segment = writer % parts
    width = chunks // parts
    # Contributions are private to a (batch, head) task. The output
    # parameter is shared across batches, with one row per writer.
    first = base + 2 * (task * chunks + chunks - (segment + 1) * width)
    block = Buffer(MemLoc.UB, dtypes.float32, make_layout((128, SUPPORTED_HEAD_DIM)))
    total = Buffer(MemLoc.UB, dtypes.float32, make_layout((2, SUPPORTED_HEAD_DIM)))
    with vf(mode="simd"):
        full = create_mask(pattern="all")
        zero = vdups(0.0, dtypes.float32, mask=full)
        vstore(total, 0, zero, full)
        vstore(total, D_HALF, zero, full)
        vstore(total, SUPPORTED_HEAD_DIM, zero, full)
        vmem_bar("vst_vld")
    for start in range(0, width, 64):
        count = min(width - start, 64)
        row = first + 2 * start
        mem_copy(block[: 2 * count, None], storage[row : row + 2 * count, None])
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            active, _ = update_mask(GATE_SCALAR_TRANSFER_WIDTH, elem_bits=32)
            lo = vload(total, 0)
            hi = vload(total, D_HALF)
            scalar = vload(total, SUPPORTED_HEAD_DIM)
            for i in range(count):
                index = i * 2 * SUPPORTED_HEAD_DIM
                lo = vadd(lo, vload(block, index), mask=full)
                hi = vadd(hi, vload(block, index + D_HALF), mask=full)
                scalar = vadd(
                    scalar, vload(block, index + SUPPORTED_HEAD_DIM), mask=active
                )
            vstore(total, 0, lo, full)
            vstore(total, D_HALF, hi, full)
            vstore(total, SUPPORTED_HEAD_DIM, scalar, full)
            vmem_bar("vst_vld")
    destination = _gate_parameter_row(gm_dA, head, writer)
    if has_bias:
        mem_copy(
            tile_slice(gm_dBias, (1, SUPPORTED_HEAD_DIM), (destination, 0)),
            tile_slice(total, (1, SUPPORTED_HEAD_DIM), (0, 0)),
        )
    mem_copy(
        tile_slice(gm_dA, (1, GATE_SCALAR_TRANSFER_WIDTH), (destination, 0)),
        tile_slice(total, (1, GATE_SCALAR_TRANSFER_WIDTH), (1, 0)),
    )


@jit
def _add_private_gate_bin(destination, contribution, scratch, width: Constexpr[int]):
    """Only the owning AIV updates this FP32 bin between grid barriers."""
    work = tile_slice(scratch, (1, width), (0, 0))
    # Complete any previous MTE3 store before MTE2 reloads the same GM row.
    vec_sync_all()
    mem_copy(work, destination)
    with vf(mode="simd"):
        mask, _ = update_mask(width, elem_bits=32)
        value = vadd(vload(work, 0), vload(contribution, 0), mask=mask)
        vstore(work, 0, value, mask)
    mem_copy(destination, work)
    vec_sync_all()


@jit
def _reduce_deterministic_parameter_bins(partials, alog_partials, total, alog, writers):
    # Visit AIV bins in a fixed order, independently of core completion order.
    with vf(mode="simd"):
        full = create_mask(pattern="all")
        scalar, _ = update_mask(8, elem_bits=32)
        low_sum = vdups(0.0, dtypes.float32, mask=full)
        high_sum = vdups(0.0, dtypes.float32, mask=full)
        alog_sum = vdups(0.0, dtypes.float32, mask=scalar)
        for writer in range(writers):
            low_sum = vadd(low_sum, vload(partials, writer * 128), mask=full)
            high_sum = vadd(high_sum, vload(partials, writer * 128 + 64), mask=full)
            alog_sum = vadd(alog_sum, vload(alog_partials, writer * 8), mask=scalar)
        vstore(total, 0, low_sum, full)
        vstore(total, 64, high_sum, full)
        vstore(alog, 0, alog_sum, scalar)


@jit
def _reduce_uniform_gate_bins(partials, alog_partials, total, compact, live, writers):
    # Each lane owns one head. Traversing writers in order preserves the
    # independent FP32 folds, including the initial additions with zero.
    with vf(mode="simd"):
        full = create_mask(pattern="all")
        scalar, _ = update_mask(8, elem_bits=32)
        zero = vdups(0.0, dtypes.float32, mask=full)
        for lane in range(live):
            low_sum = zero
            high_sum = zero
            alog_sum = zero
            for writer in range(writers):
                index = writer * live + lane
                low_sum = vadd(low_sum, vload(partials, index * 128), mask=full)
                high_sum = vadd(high_sum, vload(partials, index * 128 + 64), mask=full)
                alog_sum = vadd(alog_sum, vload(alog_partials, index * 8), mask=scalar)
            vstore(total, lane * 128, low_sum, full)
            vstore(total, lane * 128 + 64, high_sum, full)
            vstore_first(compact, lane, alog_sum)
        for lane in range(live, 16):
            vstore_first(compact, lane, zero)


@jit
def _finish_a6_parameter_bins(
    dA, dBias, has_bias, writers_per_head=0, sequence_writers=0
):
    # One AIV owns a complete 64-byte public-output block. Reduce and pack its
    # 16 heads locally, without publishing intermediate per-head sums to GM.
    cores = dtypes.int64(get_block_num())
    heads = dtypes.int64(dA.shape[0] // (1 + 2 * get_block_num()))
    default_writers = cores
    if writers_per_head > 0:
        default_writers = writers_per_head
    if sequence_writers > 0:
        default_writers = sequence_writers
    # A 64 KiB tile holds 16 adjacent heads from up to eight sequences.
    capacity = 2 * MAX_AIC_CORES
    partials = Buffer(MemLoc.UB, dtypes.float32, make_layout((capacity, 128)))
    # vload reads 64 lanes even though only the first eight are accumulated.
    alog_partials = Buffer(MemLoc.UB, dtypes.float32, make_layout((capacity + 7, 8)))
    total = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 128)))
    alog = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 8)))
    compact = Buffer(MemLoc.UB, dtypes.float32, make_layout((64,)))
    group_total = Buffer(MemLoc.UB, dtypes.float32, make_layout((16, 128)))
    for start in range(get_block_idx() * 16, heads, get_block_num() * 16):
        live = min(16, heads - start)
        uniform = (
            writers_per_head > 0
            and writers_per_head <= live
            and writers_per_head * heads == cores
        )
        packed = sequence_writers > 0 and sequence_writers * live <= capacity
        if has_bias and (uniform or packed):
            # A sequence writer uses the same slot on every head, so its
            # pitch is one. Uniform single-sequence plans retain their stride.
            pitch = 1 + 2 * heads * writers_per_head
            for w in range(default_writers):
                first_row = (1 + 2 * w) * heads + start * pitch
                limit = first_row + (live - 1) * pitch + 1
                offset = w * live
                mem_copy(
                    alog_partials[offset : offset + live, None],
                    dA[first_row:limit:pitch, :GATE_SCALAR_TRANSFER_WIDTH],
                )
                mem_copy(
                    partials[offset : offset + live, None],
                    dBias[first_row:limit:pitch, None],
                )
            _reduce_uniform_gate_bins(
                partials, alog_partials, group_total, compact, live, default_writers
            )
            mem_copy(dBias[start : start + live, None], group_total[:live, None])
        else:
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                vstore(compact, 0, vdups(0.0, dtypes.float32, mask=full), full)
            for lane in range(16):
                head = start + lane
                if head < heads:
                    # A6 writes the first of the two ABI rows per block. Copy
                    # the writer axis into UB in ascending order for the FP32 fold.
                    stride = 2 * heads
                    writers = default_writers
                    first_writer = head * writers_per_head
                    if writers_per_head < 0:
                        # Hybrid private heads map 1:1. Tail writers restart at
                        # block zero in the same order as the shared chunk ranges.
                        writers = dtypes.int64(1)
                        first_writer = head
                        if head >= cores:
                            writers = dtypes.int64(0) - writers_per_head
                            first_writer = (head - cores) * writers
                    first = heads + head + first_writer * stride
                    end = first + (writers - 1) * stride + 1
                    mem_copy(
                        alog_partials[:writers, None],
                        dA[first:end:stride, :GATE_SCALAR_TRANSFER_WIDTH],
                    )
                    mem_copy(partials[:writers, None], dBias[first:end:stride, None])
                    _reduce_deterministic_parameter_bins(
                        partials, alog_partials, total, alog, writers
                    )
                    if has_bias:
                        mem_copy(tile_slice(dBias, (1, 128), (head, 0)), total)
                    with vf(mode="simd"):
                        vmem_bar("vst_vld")
                        vstore_first(compact, lane, vload_broadcast(alog, 0))
                        vmem_bar("vst_vld")
        mem_copy(dA.view(dA.shape[0] * dA.shape[1])[start : start + 16], compact[:16])


@jit
def _finish_deterministic_gate_gradients(
    dA, dBias, fused_gate, has_bias, writers_per_head, sequence_writers=0
):
    if const_expr(dA.shape[1] == 2 * GATE_SCALAR_TRANSFER_WIDTH):
        _sync_cube_vector_handoff(0, grid=True, reset_sync_id=True)
        if fused_gate:
            if const_expr(_private_a6_gate_bins(dA)):
                _finish_a6_parameter_bins(
                    dA, dBias, has_bias, writers_per_head, sequence_writers
                )
            else:
                total = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 128)))
                partials = Buffer(
                    MemLoc.UB, dtypes.float32, make_layout((2 * MAX_AIC_CORES, 128))
                )
                alog = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 8)))
                alog_partials = Buffer(
                    MemLoc.UB, dtypes.float32, make_layout((2 * MAX_AIC_CORES, 8))
                )
                heads = dtypes.int64(dA.shape[0] // (1 + 2 * get_block_num()))
                writers = dtypes.int64(2 * get_block_num())
                first = get_block_idx() * get_subblock_dim() + get_subblock_id()
                for head in range(first, heads, get_subblock_dim() * get_block_num()):
                    for writer in range(writers):
                        row = (writer + 1) * heads + head
                        mem_copy(
                            tile_slice(alog_partials, (1, 8), (writer, 0)),
                            tile_slice(dA, (1, 8), (row, 0)),
                        )
                        mem_copy(
                            tile_slice(partials, (1, 128), (writer, 0)),
                            tile_slice(dBias, (1, 128), (row, 0)),
                        )
                    _reduce_deterministic_parameter_bins(
                        partials, alog_partials, total, alog, writers
                    )
                    mem_copy(tile_slice(dA, (1, 8), (heads + head, 0)), alog)
                    if has_bias:
                        mem_copy(tile_slice(dBias, (1, 128), (head, 0)), total)

                # Keep the original per-head parallel reduction. Its finished values
                # occupy the first partial-bin rows, outside the public output prefix.
                # All producers must finish before another AIV reads their bins.
                _sync_cube_vector_handoff(0, grid=True, reset_sync_id=True)
                compact = Buffer(MemLoc.UB, dtypes.float32, make_layout((64,)))
                scalar = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 8)))
                first_head = (
                    get_subblock_dim() * get_block_idx() + get_subblock_id()
                ) * 16
                # A whole 64-byte block belongs to one AIV: adjacent writers never
                # share a GM write block, even for a final group with fewer heads.
                for start in range(
                    first_head, heads, 16 * get_subblock_dim() * get_block_num()
                ):
                    with vf(mode="simd"):
                        full = create_mask(pattern="all")
                        vstore(compact, 0, vdups(0.0, dtypes.float32, mask=full), full)
                    for lane in range(16):
                        head = start + lane
                        if head < heads:
                            mem_copy(scalar, tile_slice(dA, (1, 8), (heads + head, 0)))
                            with vf(mode="simd"):
                                vmem_bar()
                                full = create_mask(pattern="all")
                                before, _ = update_mask(lane, elem_bits=32)
                                through, _ = update_mask(lane + 1, elem_bits=32)
                                previous = vload(compact, 0)
                                value = vload_broadcast(scalar, 0)
                                packed = vselect(value, previous, cond_mask=through)
                                packed = vselect(previous, packed, cond_mask=before)
                                vstore(compact, 0, packed, full)
                    # Padding stays inside the workspace; callers see only [heads].
                    mem_copy(
                        dA.view(dA.shape[0] * dA.shape[1])[start : start + 16],
                        compact[:16],
                    )


@jit
def _zero_parameter_tile(zeros):
    with vf(mode="simd"):
        full = create_mask(pattern="all")
        zero = vdups(0.0, dtypes.float32, mask=full)
        for row in range(16):
            vstore(zeros, row * 128, zero, full)
            vstore(zeros, row * 128 + 64, zero, full)


@jit
def _initialize_backward_gradients(
    dA,
    dBias,
    dht,
    fused_gate: dtypes.int64,
    has_bias: dtypes.int64,
    schedule,
    masked_only: Constexpr[bool],
    has_dht: dtypes.int64,
    staged: Constexpr[bool] = False,
):
    # In a uniform single-sequence plan each writer starts from cleared UB
    # and publishes both parameters exactly once. The final fold reads only
    # these rows, so the entire private GM workspace can remain uninitialized.
    writers_per_head = dtypes.int64(0)
    if const_expr(masked_only and _private_a6_gate_bins(dA)):
        if fused_gate and has_bias:
            writers_per_head = _uniform_gate_writers(schedule, staged)
    if fused_gate and writers_per_head == 0:
        if const_expr(dA.shape[1] == 2 * GATE_SCALAR_TRANSFER_WIDTH):
            zeros = Buffer(MemLoc.UB, dtypes.float32, make_layout((16, 128)))
            _zero_parameter_tile(zeros)
            first = (get_subblock_dim() * get_block_idx() + get_subblock_id()) * 16
            step = get_block_num() * get_subblock_dim() * 16
            for row in range(first, dA.shape[0], step):
                valid = min(16, dA.shape[0] - row)
                mem_copy(dBias[row : row + valid, None], zeros[:valid, None])
                mem_copy(dA[row : row + valid, :8], zeros[:valid, :8])
        else:
            zeros = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SUPPORTED_HEAD_DIM))
            )
            with vf(mode="simd"):
                mask, _ = update_mask(D_HALF, elem_bits=32)
                zero = vdups(0.0, dtypes.float32, mask=mask)
                vstore(zeros, 0, zero, mask)
                vstore(zeros, D_HALF, zero, mask)
            first = get_block_idx() * get_subblock_dim() + get_subblock_id()
            step = get_block_num() * get_subblock_dim()
            for value_head in range(first, dA.shape[0], step):
                mem_copy(
                    tile_slice(dBias, (1, SUPPORTED_HEAD_DIM), (value_head, 0)), zeros
                )
                mem_copy(
                    tile_slice(dA, (1, GATE_SCALAR_TRANSFER_WIDTH), (value_head, 0)),
                    tile_slice(zeros, (1, GATE_SCALAR_TRANSFER_WIDTH), (0, 0)),
                )
    # The staged reverse/chunk boundary publishes parameter bins before accumulation.
    # Persistent has no such boundary, so it retains the initialization grid.
    _sync_cube_vector_handoff(0, grid=not staged)
    return writers_per_head


class ChunkGradientVector(ChunkWorkspace):
    """Shared UB channels for dependent stage-one vector phases.

    A channel is reused only after its preceding producer and consumer have
    completed. The 16 channels stay under the per-vector-core depth limit.
    """

    @jit
    def load_causal_cache(self, gm_query, gm_key, gm_gamma, chunk, row_half=None):
        # WY reductions have finished. Reuse their private tiles until the
        # causal rounds finish; no allocation or arithmetic is added.
        shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
        if const_expr(row_half is None):
            row_half = 0
        half_tile = chunk * 2 + row_half
        mem_copy(self.batch_bf16[0], tile_slice(gm_query, shape, (half_tile, 0)))
        mem_copy(self.batch_bf16[1], tile_slice(gm_key, shape, (half_tile, 0)))
        mem_copy(
            self.wy_diagonal_residual[0], tile_slice(gm_gamma, shape, (half_tile, 0))
        )

    @jit
    def load_wy_tail(
        self,
        gm_v,
        gm_k,
        gm_gamma,
        gm_qg,
        gm_kg,
        chunk,
        valid_rows,
        prefetched: Constexpr[bool] = False,
    ):
        # The four BF16 operands and FP32 gamma have nonoverlapping UB
        # planes. Initialize just their suffixes with one vector loop.
        shape = (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
        raw = self.value_output.next_write()
        value = tile_slice(raw, shape, (0, 0))
        key = tile_slice(raw, shape, (1, 0))
        inputs = from_tensor(
            self.wy_dkbeta,
            dtype=dtypes.bfloat16,
            layout=make_layout((2 * CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
        )
        qg = tile_slice(inputs, shape, (0, 0))
        kg = tile_slice(inputs, shape, (1, 0))
        gamma = self.wy_gamma
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            wide, _ = update_mask(SUPPORTED_HEAD_DIM, elem_bits=16)
            zero = vdups(0.0, dtypes.float32, mask=full)
            low = vdups(0.0, dtypes.bfloat16, mask=wide)
            for row in range(valid_rows, CHUNK_SIZE):
                pos = row * SUPPORTED_HEAD_DIM
                vstore(value, pos, low, wide)
                vstore(key, pos, low, wide)
                vstore(qg, pos, low, wide)
                vstore(kg, pos, low, wide)
                vstore(gamma, pos, zero, full)
                vstore(gamma, pos + LANES, zero, full)
            vmem_bar("vst_vld")
        mem_copy(
            qg[:valid_rows, None],
            tile_slice(gm_qg, shape, (chunk, 0))[:valid_rows, None],
        )
        mem_copy(
            kg[:valid_rows, None],
            tile_slice(gm_kg, shape, (chunk, 0))[:valid_rows, None],
        )
        if const_expr(not prefetched):
            mem_copy(
                value[:valid_rows, None],
                tile_slice(gm_v, shape, (chunk, 0))[:valid_rows, None],
            )
            mem_copy(
                key[:valid_rows, None],
                tile_slice(gm_k, shape, (chunk, 0))[:valid_rows, None],
            )
            mem_copy(
                gamma[:valid_rows, None],
                tile_slice(gm_gamma, shape, (chunk, 0))[:valid_rows, None],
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
        wy_residual: Constexpr[int] = -1,
        valid_rows: dtypes.int64 = CHUNK_SIZE // 2,
        resident=None,
        column_limit: dtypes.int64 = CHUNK_SIZE,
    ):
        """Stage half a chunk through UB, preserving strides and zeroing the tail."""
        rows = CHUNK_SIZE // 2
        if const_expr(gm_source.dtype == dtypes.bfloat16):
            write = from_tensor(
                self.value_output.next_write(), layout=make_layout((rows, width))
            )
            self._load_chunk_input(write, gm_source, source_row, width, valid_rows)
            read = from_tensor(
                self.value_output.next_read(), layout=make_layout((rows, width))
            )
            if const_expr(width == CHUNK_SIZE):
                if column_limit < CHUNK_SIZE:
                    # Invalid inverse columns are not public cache values.
                    with vf(mode="simd"):
                        full = create_mask(pattern="all")
                        live, _ = update_mask(column_limit, elem_bits=32)
                        zero = vdups(0.0, dtypes.float32, mask=full)
                        for row in range(rows):
                            value = vcast(
                                vload_unpack(
                                    read,
                                    row * width,
                                    unpack_mode=UnpackMode.B16_TO_B32,
                                ),
                                dtypes.float32,
                                mask=full,
                            )
                            value = vselect(value, zero, cond_mask=live)
                            vstore_pack(
                                read,
                                row * width,
                                vcast(value, dtypes.bfloat16, mask=full),
                                full,
                                pack_mode=PackMode.B32_TO_B16,
                            )
                        vmem_bar("vst_vld")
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
                    for lane_block in range(rows * width // LANES):
                        offset = lane_block * LANES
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
    def _load_chunk_input(
        self, write, gm_source, source_row, width: Constexpr[int], valid_rows
    ):
        rows = CHUNK_SIZE // 2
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
                _load_zero_padded(write, source[:valid_rows, None])
        else:
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                zero = vdups(0.0, dtypes.float32, mask=full)
                for lane_block in range(rows * width // LANES):
                    if const_expr(gm_source.dtype == dtypes.bfloat16):
                        low = vcast(zero, dtypes.bfloat16, mask=full)
                        vstore_pack(
                            write,
                            lane_block * LANES,
                            low,
                            full,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                    else:
                        vstore(write, lane_block * LANES, zero, full)
                vmem_bar("vst_vld")

    @jit
    def load_beta_window(
        self, gm_source, source_row, gm_destination, chunk, valid_rows
    ):
        window = gm_source[None, None, source_row : source_row + valid_rows, None]
        source = tile_slice(window, (CHUNK_SIZE, 1), (0, 0))[:valid_rows, None]
        output = self.beta_values.next_write()
        if const_expr(gm_source.dtype == dtypes.float32):
            _load_zero_padded(output.view(1, CHUNK_SIZE), source.permute((1, 0)))
        else:
            _load_zero_padded(
                self.bf16_scalars.next_write().view(1, CHUNK_SIZE),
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
        if const_expr(gm_destination is not None):
            mem_copy(
                tile_slice(gm_destination, (CHUNK_SIZE,), (chunk,)),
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
        mem_copy(channel.next_write(), tile_slice(gm_source, (CHUNK_SIZE,), (chunk,)))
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
                    chunk * CHUNK_SIZE + row,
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
            self._zero_fp32_row(channel, SUPPORTED_HEAD_DIM)
        else:
            channel = self.bf16_rows[0]
            self._zero_bf16_row(channel, SUPPORTED_HEAD_DIM)
        mem_copy(
            tile_slice(gm_destination, (1, SUPPORTED_HEAD_DIM), (destination_row, 0)),
            channel,
        )

    @jit
    def store_beta_scalar(self, gm_source, source_row, gm_destination, destination_row):
        if const_expr(gm_source.dtype == dtypes.float32):
            channel = self.beta_gradient
        else:
            channel = self.bf16_scalars
        scalar = tile_slice(channel.next_write(), (1,), (0,))
        mem_copy(scalar, tile_slice(gm_source, (1,), (source_row,)))
        # The destination retains [token, 1]. A rank-one tile addresses its
        # trailing singleton axis, not the token axis (whose stride is Nv).
        mem_copy(
            tile_slice(gm_destination, (1, 1), (destination_row, 0)),
            tile_slice(channel.next_read(), (1,), (0,)).view(1, 1),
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
            tile_slice(gm_destination, (1, 1), (destination_row, 0)),
            tile_slice(channel.next_read(), (1,), (0,)).view(1, 1),
        )

    @jit
    def load_contiguous_beta_chunk(self, gm_source, source_row, gm_destination, chunk):
        """Load a complete contiguous beta vector without 64 scalar DMA calls."""
        # Keep-index slices retain leading singleton axes in the SDK.
        # A tile has exactly 64 contiguous scalars under the caller guard.
        source = _full_token_tile(gm_source, source_row, 1).view(CHUNK_SIZE)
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
        if const_expr(gm_destination is not None):
            mem_copy(
                tile_slice(gm_destination, (CHUNK_SIZE,), (chunk,)),
                self.beta_values.next_read(),
            )

    @jit
    def load_strided_beta_chunk(self, gm_source, source_row, gm_destination, chunk):
        """Gather a strided beta column during DMA, then cast only if needed."""
        source = _full_token_tile(gm_source, source_row, 1)
        output = self.beta_values.next_write()
        if const_expr(gm_source.dtype == dtypes.float32):
            mem_copy(
                output.view(1, CHUNK_SIZE),
                source.permute((1, 0)),
                options=_grad_gm_to_ub_options(),
            )
        else:
            mem_copy(
                self.bf16_scalars.next_write().view(1, CHUNK_SIZE),
                source.permute((1, 0)),
                options=_grad_gm_to_ub_options(),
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
        if const_expr(gm_destination is not None):
            mem_copy(
                tile_slice(gm_destination, (CHUNK_SIZE,), (chunk,)),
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
            for half in range(width // LANES):
                vstore(row, half * LANES, zero, mask)
            if const_expr(width % LANES):
                tail_mask, _ = update_mask(width % LANES, elem_bits=32)
                vstore(row, (width // LANES) * LANES, zero, tail_mask)

    @jit
    def begin_gate_chunk(self):
        with vf(mode="simd"):
            mask, _ = update_mask(GATE_SCALAR_TRANSFER_WIDTH, elem_bits=32)
            vstore(self.gate_alog_sum, 0, vdups(0.0, dtypes.float32, mask=mask), mask)

    @jit
    def begin_gate_task(self):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=mask)
            for half in range(2):
                vstore(self.gate_task_bias_sum, half * D_HALF, zero, mask)
            scalar_mask, _ = update_mask(GATE_SCALAR_TRANSFER_WIDTH, elem_bits=32)
            vstore(
                self.gate_task_alog_sum,
                0,
                vdups(0.0, dtypes.float32, mask=scalar_mask),
                scalar_mask,
            )

    @jit
    def accumulate_gate_chunk(self, half):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            offset = half * D_HALF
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
            scalar_mask, _ = update_mask(GATE_SCALAR_TRANSFER_WIDTH, elem_bits=32)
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
        writer=None,
    ):
        parameter_row = _gate_parameter_row(gm_public_dA, value_head, writer)
        if has_bias:
            for half in range(get_subblock_id(), 2, get_subblock_dim()):
                destination = tile_slice(
                    gm_public_dBias, (1, D_HALF), (parameter_row, half)
                )
                contribution = tile_slice(
                    self.gate_task_bias_sum, (1, D_HALF), (0, half)
                )
                if const_expr(_private_a6_gate_bins(gm_public_dA)):
                    _add_private_gate_bin(
                        destination, contribution, self.fp32_rows[0], D_HALF
                    )
                else:
                    row = tile_slice(self.fp32_rows[0], (1, D_HALF), (0, 0))
                    mem_copy(row, contribution)
                    mem_copy(destination, row, options=copy_options(atomic_add=True))
        if const_expr(store_alog):
            destination = tile_slice(
                gm_public_dA, (1, GATE_SCALAR_TRANSFER_WIDTH), (parameter_row, 0)
            )
            if const_expr(_private_a6_gate_bins(gm_public_dA)):
                _add_private_gate_bin(
                    destination,
                    self.gate_task_alog_sum,
                    self.fp32_rows[0],
                    GATE_SCALAR_TRANSFER_WIDTH,
                )
            else:
                mem_copy(
                    destination,
                    self.gate_task_alog_sum,
                    options=copy_options(atomic_add=True),
                )

    @jit
    def begin_gate_half(self):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=mask)
            vstore(self.gate_running, 0, zero, mask)
            vstore(self.gate_bias_sum, 0, zero, mask)
            # A single AIV reuses this partial across both feature halves.
            scalar_mask, _ = update_mask(GATE_SCALAR_TRANSFER_WIDTH, elem_bits=32)
            vstore(self.gate_alog_sum, 0, zero, scalar_mask)

    @jit
    def gate_external_chunk(
        self, gm_base, gm_pair, gm_out, chunk, row_start, valid_rows, half
    ):
        """An externally activated FP32 gate needs only the reverse prefix."""
        shape = (CHUNK_SIZE, D_HALF)
        slot = self.value_gradient.next_write()
        base = from_tensor(slot, layout=make_layout(shape))
        pair = from_tensor(
            slot,
            offset=CHUNK_SIZE * D_HALF * FP32_ELEMENT_BYTES,
            layout=make_layout(shape),
        )
        mem_copy(
            base[:valid_rows, None],
            tile_slice(gm_base, shape, (chunk, half))[:valid_rows, None],
        )
        mem_copy(
            pair[:valid_rows, None],
            tile_slice(gm_pair, shape, (chunk, half))[:valid_rows, None],
        )
        output = from_tensor(
            self.value_gradient.next_read(),
            offset=2 * CHUNK_SIZE * D_HALF * FP32_ELEMENT_BYTES,
            layout=make_layout(shape),
        )
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            running = vdups(0.0, dtypes.float32, mask=full)
            for reverse_row in range(valid_rows):
                offset = (valid_rows - reverse_row - 1) * D_HALF
                delta = vadd(vload(base, offset), vload(pair, offset), mask=full)
                running = vadd(running, delta, mask=full)
                vstore(output, offset, running, full)
        mem_copy(
            _token_rows_tile(gm_out, row_start, CHUNK_SIZE, D_HALF, half)[
                :valid_rows, None
            ],
            output[:valid_rows, None],
        )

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
        mem_copy(
            tile_slice(self.fp32_rows[0], (1, D_HALF), (0, 0)),
            tile_slice(gm_d_gate_base, (1, D_HALF), (flat_row, raw_half)),
        )
        mem_copy(
            tile_slice(self.fp32_rows[1], (1, D_HALF), (0, 0)),
            tile_slice(gm_d_gate_pair, (1, D_HALF), (flat_row, raw_half)),
        )
        if const_expr(gm_raw_gate.dtype == dtypes.float32):
            if fused:
                mem_copy(
                    tile_slice(self.fp32_rows[3], (1, D_HALF), (0, 0)),
                    tile_slice(gm_raw_gate, (1, D_HALF), (raw_row, raw_half)),
                )
            else:
                self._zero_fp32_row(self.fp32_rows[3], D_HALF)
            raw = self.fp32_rows[3]
        else:
            if fused:
                mem_copy(
                    tile_slice(self.bf16_rows[0], (1, D_HALF), (0, 0)),
                    tile_slice(gm_raw_gate, (1, D_HALF), (raw_row, raw_half)),
                )
            else:
                self._zero_bf16_row(self.bf16_rows[0], D_HALF)
            raw = self.bf16_rows[0]
        if fused and has_bias:
            mem_copy(
                tile_slice(self.fp32_rows[2], (1, D_HALF), (0, 0)),
                tile_slice(gm_dt_bias, (1, D_HALF), (raw_head, raw_half)),
            )
        else:
            self._zero_fp32_row(self.fp32_rows[2], D_HALF)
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
        mem_copy(
            tile_slice(gm_public_d_gate, (1, D_HALF), (raw_row, raw_half)),
            tile_slice(output_channel, (1, D_HALF), (0, 0)),
        )

    @jit
    def gate_resident_tail(
        self,
        gm_raw,
        gm_out,
        row,
        valid_rows,
        bias,
        alog,
        lower_bound,
        bins,
        raw_ready,
    ):
        # The causal pair and base already reside in UB. A rejected panel
        # or a short direct recurrence has no prefetched raw rows.
        shape = (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
        scratch = self.value_gradient.next_write()
        raw = from_tensor(
            self.batch_fp32[0], dtype=dtypes.bfloat16, layout=make_layout(shape)
        )
        out = from_tensor(
            scratch,
            dtype=dtypes.bfloat16,
            offset=CHUNK_SIZE * SUPPORTED_HEAD_DIM * BF16_ELEMENT_BYTES,
            layout=make_layout(shape),
        )
        if not raw_ready:
            mem_copy(
                raw[:valid_rows, None],
                _token_rows_tile(gm_raw, row, CHUNK_SIZE, SUPPORTED_HEAD_DIM)[
                    :valid_rows, None
                ],
            )
        base = tile_slice(self.value_gradient.next_read(), shape, (1, 0))
        self._tail_gate_pair(
            base, self.causal_gates, raw, bias, out, alog, lower_bound, bins, valid_rows
        )
        mem_copy(
            _token_rows_tile(gm_out, row, CHUNK_SIZE, SUPPORTED_HEAD_DIM)[
                :valid_rows, None
            ],
            out[:valid_rows, None],
        )

    @jit
    def _tail_gate_step(
        self,
        base,
        pair,
        out,
        row,
        lane,
        carry,
        db,
        da,
        alpha,
        bound,
        x,
        e,
        full,
        one,
        single,
    ):
        # Match the tail sigmoid and its per-row horizontal reduction. The
        # full-chunk derivative has a different FP32 evaluation order.
        sigmoid = vdiv(
            vselect(e, one, cond_mask=vlts(x, 0.0, mask=full)),
            vadds(e, 1.0, mask=full),
            mask=full,
        )
        pos = row * SUPPORTED_HEAD_DIM + lane
        value = vload(pair, row * D_HALF + lane * CHUNK_SIZE)
        if const_expr(not self.fuse_base):
            value = vadd(vload(base, pos), value, mask=full)
        total = vadd(carry, value, mask=full)
        derivative = vmul(sigmoid, vsub(one, sigmoid, mask=full), mask=full)
        z = vmuls(vmul(total, derivative, mask=full), bound, mask=full)
        grad = vmul(alpha, z, mask=full)
        vstore_pack(
            out,
            pos,
            vcast(grad, dtypes.bfloat16, mask=full),
            full,
            pack_mode=PackMode.B32_TO_B16,
        )
        scalar = vreduce_sum(vmul(z, x, mask=full), mask=full)
        return total, vadd(db, grad, mask=full), vadd(da, scalar, mask=single)

    @jit
    def _tail_gate_pair(self, base, pair, raw, bias, out, alog, bound, bins, valid):
        # Inactive rows contributed only zeros to the reverse scan. Starting
        # at valid - 1 also avoids reading padding from the following sequence.
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            single, _ = update_mask(1, elem_bits=32)
            vmem_bar("vst_vld")
            zero = vdups(0.0, dtypes.float32, mask=full)
            one = vdups(1.0, dtypes.float32, mask=full)
            alpha = vexp(vdups(alog, dtypes.float32, mask=full), mask=full)
            b0 = vload(bias, 0)
            b1 = vload(bias, D_HALF)
            s0 = zero
            s1 = zero
            db0 = zero
            db1 = zero
            da0 = zero
            da1 = zero
            for step in drange(0, valid, 1, unroll=1):
                row = valid - 1 - step
                x0, x1, e0, e1 = self._gate_exp_pair(
                    raw, row, b0, b1, alpha, zero, full
                )
                s0, db0, da0 = self._tail_gate_step(
                    base,
                    pair,
                    out,
                    row,
                    0,
                    s0,
                    db0,
                    da0,
                    alpha,
                    bound,
                    x0,
                    e0,
                    full,
                    one,
                    single,
                )
                s1, db1, da1 = self._tail_gate_step(
                    base,
                    pair,
                    out,
                    row,
                    D_HALF,
                    s1,
                    db1,
                    da1,
                    alpha,
                    bound,
                    x1,
                    e1,
                    full,
                    one,
                    single,
                )
            # Preserve the two additions to a zeroed task, then the bin
            # update, including the original order of the A_log halves.
            db0 = vadd(zero, db0, mask=full)
            db1 = vadd(zero, db1, mask=full)
            total = vadd(vadd(zero, da0, mask=single), da1, mask=single)
            vstore(bins, 0, vadd(vload(bins, 0), db0, mask=full), full)
            vstore(bins, D_HALF, vadd(vload(bins, D_HALF), db1, mask=full), full)
            prior = vload_broadcast(bins, SUPPORTED_HEAD_DIM)
            vstore_first(bins, SUPPORTED_HEAD_DIM, vadd(prior, total, mask=single))

    @jit
    def gate_resident_chunk(
        self,
        gm_raw,
        gm_bias,
        gm_out,
        row,
        head,
        alog,
        has_bias,
        softplus,
        lower_bound,
        raw_ready: dtypes.int64 = 0,
        next_state=None,
        cached_bias=None,
        direct_bins=None,
        use_bins: dtypes.int64 = 0,
        gate_key=None,
    ):
        """Process both gate halves after the causal pass releases the full BF16 tile."""
        shape = (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
        # The final lower triangle is dead at this point, including
        # after a rejected panel. dG remains in the public store slot.
        scratch = self.value_gradient.next_write()
        raw = from_tensor(
            self.batch_fp32[0], dtype=dtypes.bfloat16, layout=make_layout(shape)
        )
        out = from_tensor(
            scratch,
            dtype=dtypes.bfloat16,
            offset=CHUNK_SIZE * SUPPORTED_HEAD_DIM * BF16_ELEMENT_BYTES,
            layout=make_layout(shape),
        )
        if not raw_ready:
            mem_copy(raw, _full_token_tile(gm_raw, row, SUPPORTED_HEAD_DIM))
        if const_expr(next_state is not None and next_state[0] is not None):
            following, slot, ready = next_state
            if const_expr(following[0].dtype == dtypes.bfloat16):
                if ready:
                    # The normalized key still owns the lower 16 KiB. The
                    # upper residual was last used by the causal pair.
                    target = from_tensor(
                        self.wy_diagonal_residual[1],
                        layout=make_layout((CHUNK_SIZE, D_HALF)),
                    )
                    state = tile_slice(
                        following[3], (VALUE_DIM, SUPPORTED_HEAD_DIM), (slot + 1, 0)
                    )
                    mem_copy(target, tile_slice(state, (CHUNK_SIZE, D_HALF), (0, 0)))
        base = tile_slice(self.value_gradient.next_read(), shape, (1, 0))
        if const_expr(gate_key is not None):
            key_base, key_panels, key = gate_key
            key_pair = from_tensor(
                key_panels, layout=make_layout((2 * CHUNK_SIZE, D_HALF))
            )
            scales = from_tensor(
                self.head_rstd,
                offset=CHUNK_SIZE * 8 * FP32_ELEMENT_BYTES,
                layout=make_layout((CHUNK_SIZE, 1)),
            )
            self._gate_and_key(
                base,
                self.causal_gates,
                raw,
                cached_bias,
                out,
                alog,
                lower_bound,
                direct_bins,
                key_base,
                key_pair,
                key,
                scales,
            )
        elif (
            const_expr(direct_bins is not None and cached_bias is not None)
            and use_bins
            and has_bias
            and not softplus
        ):
            self._pipelined_gate_pair(
                base,
                self.causal_gates,
                raw,
                cached_bias,
                out,
                alog,
                lower_bound,
                direct_bins,
            )
        else:
            bias = self.fp32_rows[2]
            if has_bias:
                _load_gate_bias(bias, gm_bias, head)
            else:
                self._zero_fp32_row(bias, SUPPORTED_HEAD_DIM)
            if softplus:
                self.begin_gate_task()
                for half in range(2):
                    self._compute_gate_batch_constexpr(
                        base,
                        self.causal_gates,
                        raw,
                        bias,
                        out,
                        alog,
                        True,
                        True,
                        lower_bound,
                        resident_half=half,
                    )
            else:
                self._bounded_gate_pair(
                    base,
                    self.causal_gates,
                    raw,
                    bias,
                    out,
                    alog,
                    lower_bound,
                )
        mem_copy(_full_token_tile(gm_out, row, SUPPORTED_HEAD_DIM), out)

    @jit
    def _gate_exp_pair(self, raw, row, b0, b1, alpha, zero, full):
        # One aligned BF16 row supplies both halves. Interleave zeros into
        # the low halfwords to promote the two vectors without rounding.
        packed = vload(raw, row * SUPPORTED_HEAD_DIM)
        lo, hi = vinterleave(
            vreinterpret_lanes(zero, dtypes.uint16), vreinterpret(packed, dtypes.uint16)
        )
        left = vreinterpret(vreinterpret_lanes(lo, dtypes.uint32), dtypes.float32)
        right = vreinterpret(vreinterpret_lanes(hi, dtypes.uint32), dtypes.float32)
        x0 = vmul(alpha, vadd(left, b0, mask=full), mask=full)
        x1 = vmul(alpha, vadd(right, b1, mask=full), mask=full)
        e0 = vexp_sub(zero, vabs(x0, mask=full), mask=full)
        e1 = vexp_sub(zero, vabs(x1, mask=full), mask=full)
        return x0, x1, e0, e1

    @jit
    def _gate_derivative(self, decay, full):
        den = vadds(decay, 1.0, mask=full)
        return vdiv(decay, vmul(den, den, mask=full), mask=full)

    @jit
    def _gate_emit(
        self,
        base,
        pair,
        out,
        row,
        lane,
        x,
        derivative,
        carry,
        db,
        da,
        alpha,
        bound,
        full,
    ):
        pos = row * SUPPORTED_HEAD_DIM + lane
        value = vload(pair, row * D_HALF + lane * CHUNK_SIZE)
        if const_expr(not self.fuse_base):
            value = vadd(vload(base, pos), value, mask=full)
        total = vadd(carry, value, mask=full)
        z = vmuls(vmul(total, derivative, mask=full), bound, mask=full)
        grad = vmul(alpha, z, mask=full)
        vstore_pack(
            out,
            pos,
            vcast(grad, dtypes.bfloat16, mask=full),
            full,
            pack_mode=PackMode.B32_TO_B16,
        )
        return total, vadd(db, grad, mask=full), vmadd(z, x, da, mask=full)

    @jit
    def _pipelined_gate_pair(self, base, pair, raw, bias, out, alog, lower_bound, bins):
        # exp and div are independent of the ordered suffix sum. Start
        # both before the sum without keeping a second copy of the raw gate.
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            one, _ = update_mask(1, elem_bits=32)
            vmem_bar("vst_vld")
            zero = vdups(0.0, dtypes.float32, mask=full)
            alpha = vexp(vdups(alog, dtypes.float32, mask=full), mask=full)
            b0 = vload(bias, 0)
            b1 = vload(bias, D_HALF)
            x0, x1, e0, e1 = self._gate_exp_pair(
                raw, CHUNK_SIZE - 1, b0, b1, alpha, zero, full
            )
            d0 = self._gate_derivative(e0, full)
            d1 = self._gate_derivative(e1, full)
            q0, q1, e0, e1 = self._gate_exp_pair(
                raw, CHUNK_SIZE - 2, b0, b1, alpha, zero, full
            )
            s0 = zero
            s1 = zero
            db0 = zero
            db1 = zero
            da0 = zero
            da1 = zero
            for step in drange(0, CHUNK_SIZE - 2, 1, unroll=1):
                row = CHUNK_SIZE - 1 - step
                t0 = self._gate_derivative(e0, full)
                t1 = self._gate_derivative(e1, full)
                y0, y1, e0, e1 = self._gate_exp_pair(
                    raw, row - 2, b0, b1, alpha, zero, full
                )
                s0, db0, da0 = self._gate_emit(
                    base,
                    pair,
                    out,
                    row,
                    0,
                    x0,
                    d0,
                    s0,
                    db0,
                    da0,
                    alpha,
                    lower_bound,
                    full,
                )
                s1, db1, da1 = self._gate_emit(
                    base,
                    pair,
                    out,
                    row,
                    D_HALF,
                    x1,
                    d1,
                    s1,
                    db1,
                    da1,
                    alpha,
                    lower_bound,
                    full,
                )
                x0, d0 = q0, t0
                x1, d1 = q1, t1
                q0, q1 = y0, y1
            s0, db0, da0 = self._gate_emit(
                base,
                pair,
                out,
                1,
                0,
                x0,
                d0,
                s0,
                db0,
                da0,
                alpha,
                lower_bound,
                full,
            )
            s1, db1, da1 = self._gate_emit(
                base,
                pair,
                out,
                1,
                D_HALF,
                x1,
                d1,
                s1,
                db1,
                da1,
                alpha,
                lower_bound,
                full,
            )
            s0, db0, da0 = self._gate_emit(
                base,
                pair,
                out,
                0,
                0,
                q0,
                self._gate_derivative(e0, full),
                s0,
                db0,
                da0,
                alpha,
                lower_bound,
                full,
            )
            s1, db1, da1 = self._gate_emit(
                base,
                pair,
                out,
                0,
                D_HALF,
                q1,
                self._gate_derivative(e1, full),
                s1,
                db1,
                da1,
                alpha,
                lower_bound,
                full,
            )
            self._publish_gate_pair(bins, zero, db0, db1, da0, da1, full, one)

    @jit
    def _publish_gate_pair(self, bins, zero, db0, db1, da0, da1, full, one):
        a0 = vreduce_sum(da0, mask=full)
        a1 = vreduce_sum(da1, mask=full)
        # Add this chunk once to the persistent FP32 bins. Keep both
        # +0 operations and the original order across rows and chunks.
        db0 = vadd(zero, db0, mask=full)
        db1 = vadd(zero, db1, mask=full)
        total = vadd(vadd(zero, a0, mask=one), a1, mask=one)
        # Only the first A_log lane is active. The seven padding lanes stay untouched.
        vstore(bins, 0, vadd(vload(bins, 0), db0, mask=full), full)
        vstore(bins, D_HALF, vadd(vload(bins, D_HALF), db1, mask=full), full)
        prior = vload_broadcast(bins, SUPPORTED_HEAD_DIM)
        vstore_first(bins, SUPPORTED_HEAD_DIM, vadd(prior, total, mask=one))

    @jit
    def _gate_and_key(
        self,
        base,
        pair,
        raw,
        bias,
        out,
        alog,
        lower_bound,
        bins,
        key_base,
        key_pair,
        key,
        scales,
    ):
        # The private, normalized path owns every operand until the next
        # carry read. Interleave the key dot and gate division, and use
        # the ordered gate scan to hide the reduction/broadcast latency.
        # Keep one input row ahead. K can be overwritten after the dot.
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            one, _ = update_mask(1, elem_bits=32)
            vmem_bar("vst_vld")
            zero = vdups(0.0, dtypes.float32, mask=full)
            alpha = vexp(vdups(alog, dtypes.float32, mask=full), mask=full)
            b0 = vload(bias, 0)
            b1 = vload(bias, D_HALF)
            s0 = zero
            s1 = zero
            db0 = zero
            db1 = zero
            da0 = zero
            da1 = zero
            x0, x1, e0, e1 = self._gate_exp_pair(
                raw, CHUNK_SIZE - 1, b0, b1, alpha, zero, full
            )
            k0, k1, n0, n1, product = self._read_projection_row(
                key_base,
                key_pair,
                key,
                CHUNK_SIZE - 1,
                full,
            )
            for step in drange(0, CHUNK_SIZE - 1, 1, unroll=1):
                row = CHUNK_SIZE - 1 - step
                d0 = self._gate_derivative(e0, full)
                d1 = self._gate_derivative(e1, full)
                dot = vreduce_sum(vmadd(n0, k0, product, mask=full), mask=full)
                y0, y1, e0, e1 = self._gate_exp_pair(
                    raw, row - 1, b0, b1, alpha, zero, full
                )
                s0, db0, da0 = self._gate_emit(
                    base,
                    pair,
                    out,
                    row,
                    0,
                    x0,
                    d0,
                    s0,
                    db0,
                    da0,
                    alpha,
                    lower_bound,
                    full,
                )
                scale = vload_broadcast(scales, row)
                neg = vneg(vdup(dot, mask=full), mask=full)
                s1, db1, da1 = self._gate_emit(
                    base,
                    pair,
                    out,
                    row,
                    D_HALF,
                    x1,
                    d1,
                    s1,
                    db1,
                    da1,
                    alpha,
                    lower_bound,
                    full,
                )
                self._write_projection_row(key, row, k0, k1, n0, n1, neg, scale, full)
                k0, k1, n0, n1, product = self._read_projection_row(
                    key_base,
                    key_pair,
                    key,
                    row - 1,
                    full,
                )
                x0, x1 = y0, y1
            d0 = self._gate_derivative(e0, full)
            d1 = self._gate_derivative(e1, full)
            dot = vreduce_sum(vmadd(n0, k0, product, mask=full), mask=full)
            scale = vload_broadcast(scales, 0)
            s0, db0, da0 = self._gate_emit(
                base,
                pair,
                out,
                0,
                0,
                x0,
                d0,
                s0,
                db0,
                da0,
                alpha,
                lower_bound,
                full,
            )
            neg = vneg(vdup(dot, mask=full), mask=full)
            s1, db1, da1 = self._gate_emit(
                base,
                pair,
                out,
                0,
                D_HALF,
                x1,
                d1,
                s1,
                db1,
                da1,
                alpha,
                lower_bound,
                full,
            )
            self._write_projection_row(key, 0, k0, k1, n0, n1, neg, scale, full)
            self._publish_gate_pair(bins, zero, db0, db1, da0, da1, full, one)

    @jit
    def _bounded_gate_pair(self, base, pair, raw, bias, out, alog, lower_bound):
        # A single AIV owns the complete BF16 tile. The bias and gate
        # scans stay in reverse row order. Keep dA lane-wise in FP32
        # until each 64-channel half has finished all rows.
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            one_lane, _ = update_mask(1, elem_bits=32)
            vmem_bar("vst_vld")
            zero = vdups(0.0, dtypes.float32, mask=full)
            alpha = vexp(vdups(alog, dtypes.float32, mask=full), mask=full)
            b0 = vload(bias, 0)
            b1 = vload(bias, D_HALF)
            s0 = zero
            s1 = zero
            db0 = zero
            db1 = zero
            da0 = zero
            da1 = zero
            # Keep the next raw row in registers while the current row
            # executes exp/div. The last lookahead wraps inside the tile.
            last = (CHUNK_SIZE - 1) * SUPPORTED_HEAD_DIM
            r0 = vcast(
                vload_unpack(raw, last, unpack_mode=UnpackMode.B16_TO_B32),
                dtypes.float32,
                mask=full,
            )
            r1 = vcast(
                vload_unpack(raw, last + D_HALF, unpack_mode=UnpackMode.B16_TO_B32),
                dtypes.float32,
                mask=full,
            )
            for step in drange(0, CHUNK_SIZE, 1, unroll=2):
                row = CHUNK_SIZE - 1 - step
                pos = row * SUPPORTED_HEAD_DIM
                off = row * D_HALF
                x0 = vmul(alpha, vadd(r0, b0, mask=full), mask=full)
                x1 = vmul(alpha, vadd(r1, b1, mask=full), mask=full)
                lookahead = ((row + CHUNK_SIZE - 1) % CHUNK_SIZE) * SUPPORTED_HEAD_DIM
                r0 = vcast(
                    vload_unpack(raw, lookahead, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=full,
                )
                r1 = vcast(
                    vload_unpack(
                        raw, lookahead + D_HALF, unpack_mode=UnpackMode.B16_TO_B32
                    ),
                    dtypes.float32,
                    mask=full,
                )
                # sigmoid'(x) = t/(1+t)^2, t = exp(-abs(x)). The
                # denominator is in [1, 4], even at sigmoid saturation.
                e0 = vexp_sub(zero, vabs(x0, mask=full), mask=full)
                e1 = vexp_sub(zero, vabs(x1, mask=full), mask=full)
                a0 = vload(pair, off)
                a1 = vload(pair, off + CHUNK_SIZE * D_HALF)
                den0 = vadds(e0, 1.0, mask=full)
                den1 = vadds(e1, 1.0, mask=full)
                d0 = vdiv(e0, vmul(den0, den0, mask=full), mask=full)
                d1 = vdiv(e1, vmul(den1, den1, mask=full), mask=full)
                if const_expr(not self.fuse_base):
                    a0 = vadd(vload(base, pos), a0, mask=full)
                    a1 = vadd(vload(base, pos + D_HALF), a1, mask=full)
                s0 = vadd(s0, a0, mask=full)
                s1 = vadd(s1, a1, mask=full)
                z0 = vmuls(vmul(s0, d0, mask=full), lower_bound, mask=full)
                z1 = vmuls(vmul(s1, d1, mask=full), lower_bound, mask=full)
                g0 = vmul(alpha, z0, mask=full)
                g1 = vmul(alpha, z1, mask=full)
                da0 = vmadd(z0, x0, da0, mask=full)
                da1 = vmadd(z1, x1, da1, mask=full)
                db0 = vadd(db0, g0, mask=full)
                db1 = vadd(db1, g1, mask=full)
                vstore_pack(
                    out,
                    pos,
                    vcast(g0, dtypes.bfloat16, mask=full),
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )
                vstore_pack(
                    out,
                    pos + D_HALF,
                    vcast(g1, dtypes.bfloat16, mask=full),
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )
            dot0 = vreduce_sum(da0, mask=full)
            dot1 = vreduce_sum(da1, mask=full)
            # A resident task consumes exactly one complete chunk. Seed its
            # FP32 sums in registers, preserving the additions with +0.
            db0 = vadd(zero, db0, mask=full)
            db1 = vadd(zero, db1, mask=full)
            da = vadd(zero, dot0, mask=one_lane)
            vstore(self.gate_task_bias_sum, 0, db0, full)
            vstore(self.gate_task_bias_sum, D_HALF, db1, full)
            da = vadd(da, dot1, mask=one_lane)
            # The bin transfer reads all eight lanes, including padding.
            width, _ = update_mask(GATE_SCALAR_TRANSFER_WIDTH, elem_bits=32)
            vstore(
                self.gate_task_alog_sum, 0, vselect(da, zero, cond_mask=one_lane), width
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
        panel_pair: Constexpr[bool] = False,
    ):
        """Batch gate rows without changing the reverse FP32 recurrence."""
        # The preceding WY/Causal/Value phases have released these Channels.
        # The resident base occupies the upper 32 KiB of value_gradient.
        # Its lower half fits both BF16 input/output and the FP32 raw gate.
        # Keep the pair in value_output intact across both halves.
        raw_plane = 1 if panel_pair else 2
        # Bias is constant across the half-chunk and remains live for 64 rows.
        if has_bias:
            mem_copy(
                tile_slice(self.fp32_rows[2], (1, D_HALF), (0, 0)),
                tile_slice(gm_dt_bias, (1, D_HALF), (raw_head, raw_half)),
            )
        else:
            self._zero_fp32_row(self.fp32_rows[2], D_HALF)
        bias = self.fp32_rows[2]
        groups = CHUNK_SIZE // GATE_BATCH_ROWS
        shape = (GATE_BATCH_ROWS, D_HALF)
        for reverse_group in range(groups):
            group = groups - reverse_group - 1
            flat_tile = flat_chunk * groups + group
            raw_row = raw_row_start + group * GATE_BATCH_ROWS
            fp_write = self.value_gradient.next_write()
            if const_expr(not self.fuse_base and not panel_pair):
                mem_copy(
                    from_tensor(fp_write, layout=make_layout(shape)),
                    tile_slice(gm_d_gate_base, shape, (flat_tile, raw_half)),
                )
            if const_expr(not panel_pair):
                mem_copy(
                    from_tensor(
                        fp_write,
                        offset=GATE_BATCH_ROWS * D_HALF * FP32_ELEMENT_BYTES,
                        layout=make_layout(shape),
                    ),
                    tile_slice(gm_d_gate_pair, shape, (flat_tile, raw_half)),
                )
            low_write = self.value_output.next_write()
            if const_expr(panel_pair):
                low_write = from_tensor(
                    fp_write,
                    dtype=dtypes.bfloat16,
                    layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
                )
            if const_expr(gm_raw_gate.dtype == dtypes.float32):
                mem_copy(
                    from_tensor(
                        fp_write,
                        offset=raw_plane
                        * GATE_BATCH_ROWS
                        * D_HALF
                        * FP32_ELEMENT_BYTES,
                        layout=make_layout(shape),
                    ),
                    _token_rows_tile(
                        gm_raw_gate, raw_row, GATE_BATCH_ROWS, D_HALF, raw_half
                    ),
                )
            else:
                mem_copy(
                    from_tensor(low_write, layout=make_layout(shape)),
                    _token_rows_tile(
                        gm_raw_gate, raw_row, GATE_BATCH_ROWS, D_HALF, raw_half
                    ),
                )
            fp_read = self.value_gradient.next_read()
            low_read = self.value_output.next_read()
            base = from_tensor(fp_read, layout=make_layout(shape))
            pair = from_tensor(
                fp_read,
                offset=GATE_BATCH_ROWS * D_HALF * FP32_ELEMENT_BYTES,
                layout=make_layout(shape),
            )
            if const_expr(panel_pair):
                base = tile_slice(fp_read, shape, (1, raw_half))
                pair = tile_slice(self.causal_gates, shape, (raw_half, 0))
                low_read = from_tensor(
                    fp_read,
                    dtype=dtypes.bfloat16,
                    layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
                )
            if const_expr(gm_raw_gate.dtype == dtypes.float32):
                raw = from_tensor(
                    fp_read,
                    offset=raw_plane * GATE_BATCH_ROWS * D_HALF * FP32_ELEMENT_BYTES,
                    layout=make_layout(shape),
                )
            else:
                raw = from_tensor(low_read, layout=make_layout(shape))
            if const_expr(gm_public_d_gate.dtype == dtypes.float32):
                # Each raw row is dead after its derivative is evaluated.
                output = raw
            else:
                output = from_tensor(
                    low_read,
                    offset=GATE_BATCH_ROWS * D_HALF * BF16_ELEMENT_BYTES,
                    layout=make_layout(shape),
                )
            # Preserve token 63..0 and per-row FP32 reductions, while keeping
            # the running gate and parameter sums in registers for this batch.
            self._compute_gate_batch(
                base, pair, raw, bias, output, alog, True, softplus, lower_bound
            )
            mem_copy(
                _token_rows_tile(
                    gm_public_d_gate, raw_row, GATE_BATCH_ROWS, D_HALF, raw_half
                ),
                output,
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
        # Runtime switches are resolved on the scalar side of the VF boundary.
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
        resident_half=None,
    ):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            vmem_bar("vst_vld")
            scalar_mask, _ = update_mask(1, elem_bits=32)
            if const_expr(resident_half is None):
                running = vload(self.gate_running, 0)
                bias_sum = vload(self.gate_bias_sum, 0)
                alog_sum = vload_broadcast(self.gate_alog_sum, 0)
                feature_start = 0
            else:
                # One full chunk per half, so these sums never spill to UB.
                running = vdups(0.0, dtypes.float32, mask=mask)
                bias_sum = running
                alog_sum = running
                feature_start = resident_half * D_HALF
            alpha = vexp(vdups(alog, dtypes.float32, mask=mask), mask=mask)
            bias_lane = bias_sum
            one = vdups(1.0, dtypes.float32, mask=mask)
            if const_expr(fused):
                bias_lane = vload(bias, feature_start)
            for reverse_row in range(GATE_BATCH_ROWS):
                offset = (GATE_BATCH_ROWS - reverse_row - 1) * D_HALF
                data_offset = offset
                if const_expr(resident_half is not None):
                    data_offset = 2 * offset + feature_start
                    offset = offset + resident_half * CHUNK_SIZE * D_HALF
                if const_expr(self.fuse_base):
                    step = vadd(running, vload(pair, offset), mask=mask)
                else:
                    step = vadd(
                        running,
                        vadd(
                            vload(
                                base,
                                (GATE_BATCH_ROWS - reverse_row - 1)
                                * base.physical_layout.stride[-2]
                                + feature_start,
                            ),
                            vload(pair, offset),
                            mask=mask,
                        ),
                        mask=mask,
                    )
                running = step
                grad = step
                if const_expr(fused):
                    if const_expr(raw.dtype == dtypes.float32):
                        raw32 = vload(raw, data_offset)
                    else:
                        raw32 = vcast(
                            vload_unpack(
                                raw, data_offset, unpack_mode=UnpackMode.B16_TO_B32
                            ),
                            dtypes.float32,
                            mask=mask,
                        )
                    pre = vadd(raw32, bias_lane, mask=mask)
                    if const_expr(softplus):
                        x = pre
                        negative = vmins(x, 0.0, mask=mask)
                        positive = vmaxs(x, 0.0, mask=mask)
                        exponent = vsub(negative, positive, mask=mask)
                    else:
                        x = vmul(alpha, pre, mask=mask)
                        # Stable sigmoid without materializing both halves of x.
                        exponent = vmuls(vabs(x, mask=mask), -1.0, mask=mask)
                    tiny_exp = vexp(exponent, mask=mask)
                    sigmoid = vdiv(
                        vselect(
                            tiny_exp,
                            one,
                            cond_mask=vlts(x, 0.0, mask=mask),
                        ),
                        vadds(tiny_exp, 1.0, mask=mask),
                        mask=mask,
                    )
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
                            vmul(
                                step, vmul(alpha, softplus_value, mask=mask), mask=mask
                            ),
                            -1.0,
                            mask=mask,
                        )
                    else:
                        one_minus = vsub(one, sigmoid, mask=mask)
                        dz = vmuls(
                            vmul(step, vmul(sigmoid, one_minus, mask=mask), mask=mask),
                            lower_bound,
                            mask=mask,
                        )
                        grad = vmul(alpha, dz, mask=mask)
                        dA_channel = vmul(dz, x, mask=mask)
                    bias_sum = vadd(bias_sum, grad, mask=mask)
                    scalar = vreduce_sum(dA_channel, mask=mask)
                    alog_sum = vadd(alog_sum, scalar, mask=scalar_mask)
                if const_expr(out.dtype == dtypes.float32):
                    vstore(out, data_offset, grad, mask)
                else:
                    vstore_pack(
                        out,
                        data_offset,
                        vcast(grad, dtypes.bfloat16, mask=mask),
                        mask,
                        pack_mode=PackMode.B32_TO_B16,
                    )
            if const_expr(resident_half is None):
                vstore(self.gate_running, 0, running, mask)
                if const_expr(fused):
                    vstore(self.gate_bias_sum, 0, bias_sum, mask)
                    vstore_first(self.gate_alog_sum, 0, alog_sum)
            else:
                # Match accumulate_gate_chunk, including the half-0 then
                # half-1 FP32 accumulation order for the scalar parameter.
                task_bias = vload(self.gate_task_bias_sum, feature_start)
                task_alog = vload_broadcast(self.gate_task_alog_sum, 0)
                vstore(
                    self.gate_task_bias_sum,
                    feature_start,
                    vadd(task_bias, bias_sum, mask=mask),
                    mask,
                )
                vstore_first(
                    self.gate_task_alog_sum,
                    0,
                    vadd(task_alog, alog_sum, mask=scalar_mask),
                )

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
        # Runtime switches are resolved on the scalar side of the VF boundary.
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
            tile_slice(self.fp32_rows[0], (1, D_HALF), (0, 0)),
            self.gate_bias_sum,
        )
        mem_copy(
            tile_slice(gm_public_dBias, (1, D_HALF), (value_head, half)),
            tile_slice(self.fp32_rows[0], (1, D_HALF), (0, 0)),
        )
        if half == 1:
            mem_copy(
                tile_slice(self.fp32_rows[0], (1, GATE_SCALAR_TRANSFER_WIDTH), (0, 0)),
                self.gate_alog_sum,
            )
            mem_copy(
                tile_slice(
                    gm_public_dA, (1, GATE_SCALAR_TRANSFER_WIDTH), (value_head, 0)
                ),
                tile_slice(self.fp32_rows[0], (1, GATE_SCALAR_TRANSFER_WIDTH), (0, 0)),
            )

    @jit
    def begin_head_row(self):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=mask)
            for half in range(2):
                vstore(self.head_query_sum, half * D_HALF, zero, mask)
                vstore(self.head_key_sum, half * D_HALF, zero, mask)

    @jit
    def add_head_row(
        self, gm_d_query_base, gm_d_query_pair, gm_d_key_base, gm_d_key_pair, flat_row
    ):
        mem_copy(
            self.fp32_rows[0],
            tile_slice(gm_d_query_base, (1, SUPPORTED_HEAD_DIM), (flat_row, 0)),
        )
        mem_copy(
            self.fp32_rows[1],
            tile_slice(gm_d_query_pair, (1, SUPPORTED_HEAD_DIM), (flat_row, 0)),
        )
        mem_copy(
            self.fp32_rows[2],
            tile_slice(gm_d_key_base, (1, SUPPORTED_HEAD_DIM), (flat_row, 0)),
        )
        mem_copy(
            self.fp32_rows[3],
            tile_slice(gm_d_key_pair, (1, SUPPORTED_HEAD_DIM), (flat_row, 0)),
        )
        self._add_head_row(
            self.fp32_rows[0],
            self.fp32_rows[1],
            self.fp32_rows[2],
            self.fp32_rows[3],
        )

    @jit
    def _add_head_row(self, query_base, query_pair, key_base, key_pair):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            vmem_bar("vst_vld")
            for half in range(2):
                offset = half * D_HALF
                q = vadd(
                    vload(self.head_query_sum, offset),
                    vadd(
                        vload(query_base, offset), vload(query_pair, offset), mask=mask
                    ),
                    mask=mask,
                )
                k = vadd(
                    vload(self.head_key_sum, offset),
                    vadd(vload(key_base, offset), vload(key_pair, offset), mask=mask),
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
                tile_slice(query_source, (1, SUPPORTED_HEAD_DIM), (effective_row, 0)),
            )
            mem_copy(
                self.bf16_rows[1],
                tile_slice(key_source, (1, SUPPORTED_HEAD_DIM), (effective_row, 0)),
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
            tile_slice(query_destination, (1, SUPPORTED_HEAD_DIM), (raw_row, 0)),
            self.bf16_rows[2],
        )
        mem_copy(
            tile_slice(key_destination, (1, SUPPORTED_HEAD_DIM), (raw_row, 0)),
            self.bf16_rows[3],
        )

    @jit
    def _finish_head_row_direct(self, query_out, key_out):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            vmem_bar("vst_vld")
            for half in range(2):
                offset = half * D_HALF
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
    def _read_projection_row(self, base, pair, norm, row, mask):
        col = row * SUPPORTED_HEAD_DIM
        lo = row * D_HALF
        hi = lo + CHUNK_SIZE * D_HALF
        g0 = vadd(vload(base, col), vload(pair, lo), mask=mask)
        g1 = vadd(vload(base, col + D_HALF), vload(pair, hi), mask=mask)
        n0 = vcast(
            vload_unpack(norm, col, unpack_mode=UnpackMode.B16_TO_B32),
            dtypes.float32,
            mask=mask,
        )
        n1 = vcast(
            vload_unpack(norm, col + D_HALF, unpack_mode=UnpackMode.B16_TO_B32),
            dtypes.float32,
            mask=mask,
        )
        return g0, g1, n0, n1, vmul(n1, g1, mask=mask)

    @jit
    def _write_projection_row(self, out, row, g0, g1, n0, n1, neg, scale, mask):
        col = row * SUPPORTED_HEAD_DIM
        q0 = vmul(vmadd(n0, neg, g0, mask=mask), scale, mask=mask)
        q1 = vmul(vmadd(n1, neg, g1, mask=mask), scale, mask=mask)
        vstore_pack(
            out,
            col,
            vcast(q0, dtypes.bfloat16, mask=mask),
            mask,
            pack_mode=PackMode.B32_TO_B16,
        )
        vstore_pack(
            out,
            col + D_HALF,
            vcast(q1, dtypes.bfloat16, mask=mask),
            mask,
            pack_mode=PackMode.B32_TO_B16,
        )

    @jit
    def _project_resident_head(self, base, pair, norm, out, rstd):
        # One 64-row component, compact scales, row zero in both feature panels.
        # Pipe load / dot / broadcast / projection across four independent
        # rows. The delayed store also permits out to alias the BF16 norm.
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            c0, c1, cn0, cn1, product = self._read_projection_row(
                base, pair, norm, 0, full
            )
            cs = vload_broadcast(rstd, 0)
            dot = vreduce_sum(vmadd(cn0, c0, product, mask=full), mask=full)
            b0, b1, bn0, bn1, product = self._read_projection_row(
                base, pair, norm, 1, full
            )
            neg = vneg(vdup(dot, mask=full), mask=full)
            bs = vload_broadcast(rstd, 1)
            dot = vreduce_sum(vmadd(bn0, b0, product, mask=full), mask=full)
            a0, a1, an0, an1, product = self._read_projection_row(
                base, pair, norm, 2, full
            )
            # Retire three register groups per iteration. A consumed
            # group takes the next row in the same registers, so no four
            # FP32 vectors have to slide across a loop boundary.
            for block in drange(1, CHUNK_SIZE // 3, 1, unroll=1):
                row = block * 3
                self._write_projection_row(
                    out, row - 3, c0, c1, cn0, cn1, neg, cs, full
                )
                neg = vneg(vdup(dot, mask=full), mask=full)
                dot = vreduce_sum(vmadd(an0, a0, product, mask=full), mask=full)
                scale_a = vload_broadcast(rstd, row - 1)
                c0, c1, cn0, cn1, product = self._read_projection_row(
                    base, pair, norm, row, full
                )
                self._write_projection_row(
                    out, row - 2, b0, b1, bn0, bn1, neg, bs, full
                )
                neg = vneg(vdup(dot, mask=full), mask=full)
                dot = vreduce_sum(vmadd(cn0, c0, product, mask=full), mask=full)
                cs = vload_broadcast(rstd, row)
                b0, b1, bn0, bn1, product = self._read_projection_row(
                    base, pair, norm, row + 1, full
                )
                self._write_projection_row(
                    out, row - 1, a0, a1, an0, an1, neg, scale_a, full
                )
                neg = vneg(vdup(dot, mask=full), mask=full)
                dot = vreduce_sum(vmadd(bn0, b0, product, mask=full), mask=full)
                bs = vload_broadcast(rstd, row + 1)
                a0, a1, an0, an1, product = self._read_projection_row(
                    base, pair, norm, row + 2, full
                )
            # Rows 60-62 are pending. Fill the last slot exactly once.
            self._write_projection_row(
                out, CHUNK_SIZE - 4, c0, c1, cn0, cn1, neg, cs, full
            )
            neg = vneg(vdup(dot, mask=full), mask=full)
            dot = vreduce_sum(vmadd(an0, a0, product, mask=full), mask=full)
            scale_a = vload_broadcast(rstd, CHUNK_SIZE - 2)
            c0, c1, cn0, cn1, product = self._read_projection_row(
                base, pair, norm, CHUNK_SIZE - 1, full
            )
            self._write_projection_row(
                out, CHUNK_SIZE - 3, b0, b1, bn0, bn1, neg, bs, full
            )
            neg = vneg(vdup(dot, mask=full), mask=full)
            dot = vreduce_sum(vmadd(cn0, c0, product, mask=full), mask=full)
            cs = vload_broadcast(rstd, CHUNK_SIZE - 1)
            self._write_projection_row(
                out, CHUNK_SIZE - 2, a0, a1, an0, an1, neg, scale_a, full
            )
            neg = vneg(vdup(dot, mask=full), mask=full)
            self._write_projection_row(
                out, CHUNK_SIZE - 1, c0, c1, cn0, cn1, neg, cs, full
            )

    @jit
    def _finish_head_component(
        self,
        base,
        pair,
        norm,
        out,
        rstd,
        use_l2norm,
        panel_start,
        rows,
        accumulated: Constexpr[bool],
    ):
        if const_expr(not self.fuse_base and not accumulated):
            if use_l2norm:
                self._project_resident_head(base, pair, norm, out, rstd)
            else:
                self._finish_single_head_batch_constexpr(
                    base,
                    pair,
                    None,
                    None,
                    norm,
                    None,
                    out,
                    None,
                    rstd,
                    None,
                    False,
                    panel_start=panel_start,
                    live_rows=rows,
                )
        else:
            self._finish_single_head_batch(
                base,
                pair,
                None,
                None,
                norm,
                None,
                out,
                None,
                rstd,
                None,
                use_l2norm,
                panel_start=panel_start,
                live_rows=rows,
                accumulated=accumulated,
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
        panel_start=None,
        live_rows=None,
        accumulated: Constexpr[bool] = False,
    ):
        # Runtime switches are resolved on the scalar side of the VF boundary.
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
                panel_start=panel_start,
                live_rows=live_rows,
                accumulated=accumulated,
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
                panel_start=panel_start,
                live_rows=live_rows,
                accumulated=accumulated,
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
        panel_start=None,
        live_rows=None,
        accumulated: Constexpr[bool] = False,
    ):
        # A standalone resident dQ/dK component has exactly one contributor.
        # Its base + pair already is the complete FP32 projection input.
        rows = self.head_batch_rows
        if const_expr(live_rows is not None):
            rows = live_rows
        # A retained component covers a complete tile. Delay its BF16
        # stores by one row so they can run alongside the next dot.
        # The staged destination may alias the input just consumed.
        delayed = (
            key_out is None
            and panel_start is not None
            and use_l2norm
            and not accumulated
            and not self.fuse_base
        )
        first = 1 if delayed else 0
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=mask)
            pending0 = zero
            pending1 = zero
            if const_expr(delayed):
                lo = panel_start * D_HALF
                hi = lo + CHUNK_SIZE * D_HALF
                u0 = vadd(vload(query_base, 0), vload(query_pair, lo), mask=mask)
                u1 = vadd(vload(query_base, D_HALF), vload(query_pair, hi), mask=mask)
                scale0 = vload_broadcast(query_rstd, 0)
                n0 = vcast(
                    vload_unpack(query_norm, 0, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=mask,
                )
                n1 = vcast(
                    vload_unpack(query_norm, D_HALF, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=mask,
                )
                prod = vmadd(n0, u0, vmul(n1, u1, mask=mask), mask=mask)
                neg = vneg(vdup(vreduce_sum(prod, mask=mask), mask=mask), mask=mask)
                pending0 = vmul(vmadd(n0, neg, u0, mask=mask), scale0, mask=mask)
                pending1 = vmul(vmadd(n1, neg, u1, mask=mask), scale0, mask=mask)
            for row in drange(first, rows, 1, unroll=4 if key_out is None else 2):
                if const_expr(delayed):
                    previous = (row - 1) * SUPPORTED_HEAD_DIM
                    vstore_pack(
                        query_out,
                        previous,
                        vcast(pending0, dtypes.bfloat16, mask=mask),
                        mask,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    vstore_pack(
                        query_out,
                        previous + D_HALF,
                        vcast(pending1, dtypes.bfloat16, mask=mask),
                        mask,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                offset = row * SUPPORTED_HEAD_DIM
                left = offset
                right = offset + D_HALF
                if const_expr(panel_start is not None):
                    # Causal retains two 64x64 feature planes, not a 64x128
                    # row-major tile. Base and norm inputs remain row-major.
                    left = (panel_start + row) * D_HALF
                    right = left + CHUNK_SIZE * D_HALF
                if const_expr(accumulated):
                    q0 = vload(query_pair, left)
                elif const_expr(self.fuse_base):
                    q0 = vadd(zero, vload(query_pair, left), mask=mask)
                elif const_expr(key_out is None and panel_start is not None):
                    q0 = vadd(
                        vload(query_base, offset), vload(query_pair, left), mask=mask
                    )
                else:
                    q0 = vadd(
                        zero,
                        vadd(
                            vload(query_base, offset),
                            vload(query_pair, left),
                            mask=mask,
                        ),
                        mask=mask,
                    )
                if const_expr(accumulated):
                    q1 = vload(query_pair, right)
                elif const_expr(self.fuse_base):
                    q1 = vadd(zero, vload(query_pair, right), mask=mask)
                elif const_expr(key_out is None and panel_start is not None):
                    q1 = vadd(
                        vload(query_base, offset + D_HALF),
                        vload(query_pair, right),
                        mask=mask,
                    )
                else:
                    q1 = vadd(
                        zero,
                        vadd(
                            vload(query_base, offset + D_HALF),
                            vload(query_pair, right),
                            mask=mask,
                        ),
                        mask=mask,
                    )
                if const_expr(key_out is not None):
                    if const_expr(accumulated):
                        k0 = vload(key_pair, left)
                    elif const_expr(self.fuse_base):
                        k0 = vadd(zero, vload(key_pair, left), mask=mask)
                    else:
                        k0 = vadd(
                            zero,
                            vadd(
                                vload(key_base, offset),
                                vload(key_pair, left),
                                mask=mask,
                            ),
                            mask=mask,
                        )
                    if const_expr(accumulated):
                        k1 = vload(key_pair, right)
                    elif const_expr(self.fuse_base):
                        k1 = vadd(zero, vload(key_pair, right), mask=mask)
                    else:
                        k1 = vadd(
                            zero,
                            vadd(
                                vload(key_base, offset + D_HALF),
                                vload(key_pair, right),
                                mask=mask,
                            ),
                            mask=mask,
                        )
                qout0 = q0
                qout1 = q1
                if const_expr(key_out is not None):
                    kout0 = k0
                    kout1 = k1
                if const_expr(use_l2norm):
                    qscale = vload_broadcast(
                        query_rstd, row * query_rstd.physical_layout.stride[0]
                    )
                    if const_expr(key_out is not None):
                        kscale = vload_broadcast(
                            key_rstd, row * key_rstd.physical_layout.stride[0]
                        )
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
                            offset + D_HALF,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        ),
                        dtypes.float32,
                        mask=mask,
                    )
                    if const_expr(key_out is not None):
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
                                offset + D_HALF,
                                unpack_mode=UnpackMode.B16_TO_B32,
                            ),
                            dtypes.float32,
                            mask=mask,
                        )
                    if const_expr(
                        key_out is None and panel_start is not None and not accumulated
                    ):
                        # The resident single-component path has both halves
                        # in registers. Reduce once, then reuse -dot twice.
                        lanes = vmadd(qn0, q0, vmul(qn1, q1, mask=mask), mask=mask)
                        dot = vdup(vreduce_sum(lanes, mask=mask), mask=mask)
                        neg_dot = vneg(dot, mask=mask)
                        qout0 = vmul(
                            vmadd(qn0, neg_dot, q0, mask=mask), qscale, mask=mask
                        )
                        qout1 = vmul(
                            vmadd(qn1, neg_dot, q1, mask=mask), qscale, mask=mask
                        )
                    else:
                        qdot = vdup(
                            vadd(
                                vreduce_sum(vmul(qn0, q0, mask=mask), mask=mask),
                                vreduce_sum(vmul(qn1, q1, mask=mask), mask=mask),
                                mask=mask,
                            ),
                            mask=mask,
                        )
                        if const_expr(key_out is not None):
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
                        if const_expr(key_out is not None):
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
                if const_expr(delayed):
                    pending0 = qout0
                    pending1 = qout1
                else:
                    vstore_pack(
                        query_out,
                        offset,
                        vcast(qout0, dtypes.bfloat16, mask=mask),
                        mask,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    vstore_pack(
                        query_out,
                        offset + D_HALF,
                        vcast(qout1, dtypes.bfloat16, mask=mask),
                        mask,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                if const_expr(key_out is not None):
                    vstore_pack(
                        key_out,
                        offset,
                        vcast(kout0, dtypes.bfloat16, mask=mask),
                        mask,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    vstore_pack(
                        key_out,
                        offset + D_HALF,
                        vcast(kout1, dtypes.bfloat16, mask=mask),
                        mask,
                        pack_mode=PackMode.B32_TO_B16,
                    )
            if const_expr(delayed):
                final = (rows - 1) * SUPPORTED_HEAD_DIM
                vstore_pack(
                    query_out,
                    final,
                    vcast(pending0, dtypes.bfloat16, mask=mask),
                    mask,
                    pack_mode=PackMode.B32_TO_B16,
                )
                vstore_pack(
                    query_out,
                    final + D_HALF,
                    vcast(pending1, dtypes.bfloat16, mask=mask),
                    mask,
                    pack_mode=PackMode.B32_TO_B16,
                )

    @jit
    def _finish_head_row_normalized(
        self, query_norm, key_norm, query_out, key_out, query_rstd, key_rstd
    ):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            vmem_bar("vst_vld")
            q0 = vload(self.head_query_sum, 0)
            q1 = vload(self.head_query_sum, D_HALF)
            k0 = vload(self.head_key_sum, 0)
            k1 = vload(self.head_key_sum, D_HALF)
            qn0 = vcast(
                vload_unpack(query_norm, 0, unpack_mode=UnpackMode.B16_TO_B32),
                dtypes.float32,
                mask=mask,
            )
            qn1 = vcast(
                vload_unpack(query_norm, D_HALF, unpack_mode=UnpackMode.B16_TO_B32),
                dtypes.float32,
                mask=mask,
            )
            kn0 = vcast(
                vload_unpack(key_norm, 0, unpack_mode=UnpackMode.B16_TO_B32),
                dtypes.float32,
                mask=mask,
            )
            kn1 = vcast(
                vload_unpack(key_norm, D_HALF, unpack_mode=UnpackMode.B16_TO_B32),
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
                D_HALF,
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
                D_HALF,
                vcast(kout1, dtypes.bfloat16, mask=mask),
                mask,
                pack_mode=PackMode.B32_TO_B16,
            )

    @jit
    def _head_batch_plane(self, slot, plane: Constexpr[int]):
        return tile_slice(slot, (self.head_batch_rows, SUPPORTED_HEAD_DIM), (plane, 0))

    @jit
    def _accumulate_head_batch(self, slot, rows, first):
        """Sum each head's FP32 (base + pair) before adding the next head."""
        query_base = self._head_batch_plane(slot, 0)
        query_pair = self._head_batch_plane(slot, 1)
        key_base = self._head_batch_plane(slot, 2)
        key_pair = self._head_batch_plane(slot, 3)
        query_sum = self.batch_fp32[0]
        key_sum = self.batch_fp32[1]
        if first:
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                zero = vdups(0.0, dtypes.float32, mask=full)
                for lane in range(rows * 2):
                    vstore(query_sum, lane * D_HALF, zero, full)
                    vstore(key_sum, lane * D_HALF, zero, full)
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            vmem_bar("vst_vld")
            for lane in range(rows * 2):
                offset = lane * D_HALF
                q = vadd(
                    vload(query_base, offset), vload(query_pair, offset), mask=full
                )
                k = vadd(vload(key_base, offset), vload(key_pair, offset), mask=full)
                vstore(
                    query_sum,
                    offset,
                    vadd(vload(query_sum, offset), q, mask=full),
                    full,
                )
                vstore(
                    key_sum, offset, vadd(vload(key_sum, offset), k, mask=full), full
                )
            vmem_bar("vst_vld")

    @jit
    def prefetch_head_scales(self, query, key, batch, head, row, live_rows=None):
        # The two dense planes have a dedicated buffer through WY and causal.
        for index in range_constexpr(0, 2):
            scales = from_tensor(
                self.head_rstd,
                offset=index * CHUNK_SIZE * 8 * FP32_ELEMENT_BYTES,
                layout=make_layout((CHUNK_SIZE, 1)),
            )
            source = (query, key)[index][batch, head, None, None]
            if const_expr(live_rows is None):
                self._load_head_rstd(scales, source, row, CHUNK_SIZE, CHUNK_SIZE, True)
            else:
                tile = _full_token_tile(source, row, 1)
                if source.physical_layout.stride[-2] == 1:
                    mem_copy(
                        scales.view(CHUNK_SIZE)[:live_rows,],
                        tile.view(CHUNK_SIZE)[:live_rows,],
                    )
                else:
                    mem_copy(
                        scales.view(1, CHUNK_SIZE)[None, :live_rows],
                        tile.permute((1, 0))[None, :live_rows],
                        options=_grad_gm_to_ub_options(),
                    )

    @jit
    def _load_head_rstd(
        self,
        destination,
        source,
        start,
        rows,
        batch_rows: Constexpr[int],
        compact: Constexpr[bool],
    ):
        if const_expr(compact):
            # The retained Q/K path consumes a complete 64-token vector.
            # Match the beta loader for packed and interleaved token layouts.
            tile = _full_token_tile(source, start, 1)
            if source.physical_layout.stride[-2] == 1:
                mem_copy(destination.view(CHUNK_SIZE), tile.view(CHUNK_SIZE))
            else:
                mem_copy(
                    destination.view(1, CHUNK_SIZE),
                    tile.permute((1, 0)),
                    options=_grad_gm_to_ub_options(),
                )
        else:
            column = tile_slice(destination, (batch_rows, 1), (0, 0))
            mem_copy(
                column[:rows, None],
                _token_rows_tile(source, start, batch_rows, 1)[:rows, None],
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
        valid_rows: dtypes.int64 = CHUNK_SIZE,
        selected_half=None,
        resident_base: Constexpr[bool] = False,
        pair_tiles=None,
        group_heads=None,
        retained_query=None,
        retained_key=None,
        next_args=None,
        carry_source=None,
        rstd_ready=None,
        carry_tail_ready: dtypes.int64 = 0,
        projected_key: Constexpr[bool] = False,
        clip_resident: Constexpr[bool] = False,
    ):
        # A retained tile has room for all 64 rows. A clipped tile uses
        # only its live prefix and the same two-half reduction as GM tails.
        # When the norm inputs are already in UB, their two 32-row
        # staging planes are free. Use both halves for one full dQ/dK store.
        full_output = (
            resident_base
            and pair_tiles is not None
            and retained_query is not None
            and retained_key is not None
            and selected_half is None
            and group_heads is None
            and not resident_pair
        )
        batch_rows = CHUNK_SIZE if full_output else self.head_batch_rows
        query_destination = gm_public_d_query[raw_batch, effective_head, None, None]
        key_destination = gm_public_d_key[raw_batch, effective_head, None, None]
        query_source = gm_effective_query[effective_batch, effective_head, None, None]
        key_source = gm_effective_key[effective_batch, effective_head, None, None]
        # Both gate-prefetched and late scales use dense 64-element planes.
        # Keep the K offset fixed for the fallback layout and alias schedule.
        # A tail can end at the last token of packed storage. Use the
        # clipped scale DMA and its original eight-float row pitch.
        compact_rstd = full_output and (not clip_resident or rstd_ready is not None)
        rstd_layout = make_layout((batch_rows, 1 if compact_rstd else 8))
        query_rstd = from_tensor(self.head_rstd, layout=rstd_layout)
        key_rstd = from_tensor(
            self.head_rstd,
            offset=batch_rows * 8 * FP32_ELEMENT_BYTES,
            layout=rstd_layout,
        )
        begin, end, step = (
            get_subblock_id(),
            CHUNK_SIZE // batch_rows,
            get_subblock_dim(),
        )
        if const_expr(full_output):
            # A6 has one AIV per Cube. A full resident tile has one owner.
            begin, end, step = 0, 1, 1
        elif const_expr(selected_half is not None):
            begin, end, step = selected_half, selected_half + 1, 1
        for owner in range(begin, end, step):
            row_half = owner % 2
            group = owner // 2
            first_row = row_half * (CHUNK_SIZE // 2) + group * batch_rows
            rows = batch_rows
            if const_expr(clip_resident or (not resident_pair and not resident_base)):
                rows = min(batch_rows, valid_rows - first_row)
            if first_row < valid_rows:
                flat_tile = (
                    flat_chunk * (CHUNK_SIZE // batch_rows) + first_row // batch_rows
                )
                effective_row = effective_row_start + first_row
                raw_row = raw_row_start + first_row
                shape = (batch_rows, SUPPORTED_HEAD_DIM)
                fp_write = self.value_gradient.next_write()
                contributors = 1
                if const_expr(group_heads is not None):
                    contributors = group_heads
                for contributor in range(contributors):
                    tile = flat_tile + contributor * (CHUNK_SIZE // batch_rows)
                    if const_expr(not self.fuse_base and not resident_base):
                        mem_copy(
                            self._head_batch_plane(fp_write, 0)[:rows, None],
                            tile_slice(gm_d_query_base, shape, (tile, 0))[:rows, None],
                        )
                    if const_expr(not resident_pair and pair_tiles is None):
                        mem_copy(
                            self._head_batch_plane(fp_write, 1)[:rows, None],
                            tile_slice(gm_d_query_pair, shape, (tile, 0))[:rows, None],
                        )
                    if const_expr(not self.fuse_base and not resident_base):
                        mem_copy(
                            self._head_batch_plane(fp_write, 1 if resident_pair else 2)[
                                :rows, None
                            ],
                            tile_slice(gm_d_key_base, shape, (tile, 0))[:rows, None],
                        )
                    if const_expr(not resident_pair and pair_tiles is None):
                        mem_copy(
                            self._head_batch_plane(fp_write, 3)[:rows, None],
                            tile_slice(gm_d_key_pair, shape, (tile, 0))[:rows, None],
                        )
                    if const_expr(group_heads is not None):
                        self._accumulate_head_batch(fp_write, rows, contributor == 0)
                load_norm = use_l2norm
                if const_expr(rstd_ready is not None):
                    load_norm = use_l2norm and not rstd_ready
                if load_norm:
                    self._load_head_rstd(
                        query_rstd,
                        gm_q_rstd[effective_batch, effective_head, None, None],
                        effective_row,
                        rows,
                        batch_rows,
                        compact_rstd,
                    )
                    self._load_head_rstd(
                        key_rstd,
                        gm_k_rstd[effective_batch, effective_head, None, None],
                        effective_row,
                        rows,
                        batch_rows,
                        compact_rstd,
                    )
                low_write = self.value_output.next_write()
                if use_l2norm and not resident_pair:
                    if const_expr(retained_query is None):
                        mem_copy(
                            self._head_batch_plane(low_write, 0)[:rows, None],
                            _token_rows_tile(
                                query_source,
                                effective_row,
                                batch_rows,
                                SUPPORTED_HEAD_DIM,
                            )[:rows, None],
                        )
                    if const_expr(retained_key is None):
                        mem_copy(
                            self._head_batch_plane(low_write, 1)[:rows, None],
                            _token_rows_tile(
                                key_source,
                                effective_row,
                                batch_rows,
                                SUPPORTED_HEAD_DIM,
                            )[:rows, None],
                        )
                fp_read = self.value_gradient.next_read()
                # Consume the output slot once before selecting the VF variant.
                # Both variants write the same planes; a conditional channel
                # cursor obscures their shared resource from sync verification.
                low_rows = self.value_output.next_read()
                query_base = self._head_batch_plane(fp_read, 0)
                query_pair = self._head_batch_plane(fp_read, 1)
                key_base = self._head_batch_plane(fp_read, 1 if resident_pair else 2)
                key_pair = self._head_batch_plane(fp_read, 3)
                panel_start = None
                if const_expr(pair_tiles is not None):
                    layout = make_layout((2 * CHUNK_SIZE, D_HALF))
                    query_pair = from_tensor(pair_tiles[0], layout=layout)
                    key_pair = from_tensor(pair_tiles[1], layout=layout)
                    panel_start = first_row
                if const_expr(resident_base):
                    base_tile = first_row // batch_rows
                    query_base = tile_slice(gm_d_query_base, shape, (base_tile, 0))
                    key_base = tile_slice(gm_d_key_base, shape, (base_tile, 0))
                if const_expr(full_output):
                    query_out = tile_slice(low_rows, shape, (0, 0))
                    key_out = tile_slice(low_rows, shape, (1, 0))
                else:
                    query_out = self._head_batch_plane(low_rows, 2)
                    key_out = self._head_batch_plane(low_rows, 3)
                query_norm = self._head_batch_plane(low_rows, 0)
                key_norm = self._head_batch_plane(low_rows, 1)
                if const_expr(retained_query is not None):
                    query_norm = tile_slice(
                        retained_query, shape, (first_row // batch_rows, 0)
                    )
                if const_expr(retained_key is not None):
                    key_norm = tile_slice(
                        retained_key, shape, (first_row // batch_rows, 0)
                    )
                if const_expr(resident_pair):
                    query_norm = tile_slice(self.batch_bf16[0], shape, (group, 0))
                    key_norm = tile_slice(self.batch_bf16[1], shape, (group, 0))
                if const_expr(resident_pair):
                    query_pair = tile_slice(self.batch_fp32[0], shape, (group, 0))
                    key_pair = tile_slice(self.batch_fp32[1], shape, (group, 0))
                elif const_expr(group_heads is not None):
                    query_pair = self.batch_fp32[0]
                    key_pair = self.batch_fp32[1]
                split_output = (
                    full_output and next_args is not None and next_args[0] is not None
                )
                # A streaming consumer also owns a full private tile, but
                # receives no carry and has no following staged prefetch.
                # Keep the checkpoint's single-reduction dK and dQ order.
                reverse_output = full_output and (
                    carry_source is not None
                    or (next_args is not None and next_args[0] is None)
                )
                if const_expr(reverse_output):
                    ready, context, dest = next_args[1], next_args[4], next_args[7]
                    if const_expr(carry_source is not None):
                        incoming = carry_source[context[0], context[5], None, None]
                        if ready:
                            if carry_tail_ready:
                                # The gate has consumed rows 0:32 of dest.
                                # Preserve the already-prefetched dH[96:128].
                                half_tile = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
                                mem_copy(
                                    tile_slice(dest, half_tile, (0, 0)),
                                    tile_slice(incoming, half_tile, (2, 0)),
                                )
                            else:
                                mem_copy(dest, tile_slice(incoming, shape, (1, 0)))
                    # dG may still be draining from value_gradient on MTE3.
                    # After the two-half dot, the retained BF16 K row is
                    # dead. Reuse it without touching the carry or dG slot.
                    key_out = key_norm
                    if const_expr(not projected_key):
                        self._finish_head_component(
                            key_base,
                            key_pair,
                            key_norm,
                            key_out,
                            key_rstd,
                            use_l2norm,
                            panel_start,
                            rows,
                            group_heads is not None,
                        )
                    if const_expr(carry_source is not None):
                        if ready:
                            mem_copy(
                                key_base,
                                tile_slice(
                                    carry_source[context[0], context[5], None, None],
                                    shape,
                                    (0, 0),
                                ),
                            )
                    mem_copy(
                        _token_rows_tile(
                            key_destination, raw_row, batch_rows, SUPPORTED_HEAD_DIM
                        ),
                        key_out,
                    )
                    self._finish_head_component(
                        query_base,
                        query_pair,
                        query_norm,
                        query_out,
                        query_rstd,
                        use_l2norm,
                        panel_start,
                        rows,
                        group_heads is not None,
                    )
                elif const_expr(split_output):
                    # Staged owners release the dR slot after dQ and
                    # load the next dR while calculating dK.
                    (
                        following,
                        ready,
                        gradient_slot,
                        resident_dr,
                        context,
                        chunk,
                        padded_layout,
                        dest,
                    ) = next_args
                    if const_expr(dest is not None):
                        if const_expr(following[0].dtype == dtypes.bfloat16):
                            if ready:
                                # Gate no longer reads dKg. Keep the next
                                # saved H in that slot across the allocator rewind.
                                seq_idx, start, _, _, _, value_head, _ = context
                                state_batch = dtypes.int64(seq_idx)
                                state_chunk = dtypes.int64(chunk + 1)
                                if not padded_layout:
                                    state_batch = 0
                                    state_chunk = _tnd_chunk_index(
                                        start, seq_idx, chunk + 1
                                    )
                                cached = following[0][
                                    state_batch, value_head, state_chunk, None, None
                                ]
                                state_layout = make_layout((VALUE_DIM, KEY_DIM))
                                mem_copy(
                                    from_tensor(
                                        dest, dtype=dtypes.bfloat16, layout=state_layout
                                    ),
                                    from_tensor(cached, layout=state_layout),
                                )
                    # Q and K occupy disjoint private UB copies. After
                    # the row dot product dQ can replace the consumed Q
                    # without waiting for the previous gate write.
                    query_out = query_norm
                    self._finish_head_component(
                        query_base,
                        query_pair,
                        query_norm,
                        query_out,
                        query_rstd,
                        use_l2norm,
                        panel_start,
                        rows,
                        group_heads is not None,
                    )
                    if ready:
                        source_dr = following[1][0, 0, None, None]
                        mem_copy(
                            resident_dr,
                            _full_token_tile(
                                source_dr, (gradient_slot + 1) * CHUNK_SIZE, VALUE_DIM
                            ),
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
                        panel_start=panel_start,
                        live_rows=rows,
                        accumulated=group_heads is not None,
                    )
                mem_copy(
                    _token_rows_tile(
                        query_destination,
                        raw_row,
                        batch_rows,
                        SUPPORTED_HEAD_DIM,
                    )[:rows, None],
                    query_out[:rows, None],
                )
                if const_expr(split_output):
                    self._finish_head_component(
                        key_base,
                        key_pair,
                        key_norm,
                        key_out,
                        key_rstd,
                        use_l2norm,
                        panel_start,
                        rows,
                        group_heads is not None,
                    )
                if const_expr(not reverse_output):
                    mem_copy(
                        _token_rows_tile(
                            key_destination,
                            raw_row,
                            batch_rows,
                            SUPPORTED_HEAD_DIM,
                        )[:rows, None],
                        key_out[:rows, None],
                    )

    @jit
    def _load_gate_window(self, destination, source, row, valid_rows, half):
        if const_expr(source.rank == 4):
            window = source[
                None, None, row : row + valid_rows, half * D_HALF : (half + 1) * D_HALF
            ]
        else:
            window = source[row : row + valid_rows, half * D_HALF : (half + 1) * D_HALF]
        _load_zero_padded(
            destination,
            tile_slice(window, (CHUNK_SIZE, D_HALF), (0, 0))[:valid_rows, None],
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
            mem_copy(
                tile_slice(self.fp32_rows[2], (1, D_HALF), (0, 0)),
                tile_slice(gm_dt_bias, (1, D_HALF), (raw_head, raw_half)),
            )
        else:
            self._zero_fp32_row(self.fp32_rows[2], D_HALF)
        bias = self.fp32_rows[2]
        shape = (CHUNK_SIZE, D_HALF)
        fp_write = self.value_gradient.next_write()
        self._load_gate_window(
            from_tensor(fp_write, layout=make_layout(shape)),
            gm_d_gate_base,
            flat_chunk * CHUNK_SIZE,
            valid_rows,
            raw_half,
        )
        self._load_gate_window(
            from_tensor(
                fp_write,
                offset=CHUNK_SIZE * D_HALF * FP32_ELEMENT_BYTES,
                layout=make_layout(shape),
            ),
            gm_d_gate_pair,
            flat_chunk * CHUNK_SIZE,
            valid_rows,
            raw_half,
        )
        low_write = self.value_output.next_write()
        if const_expr(gm_raw_gate.dtype == dtypes.float32):
            self._load_gate_window(
                from_tensor(
                    fp_write,
                    offset=2 * CHUNK_SIZE * D_HALF * FP32_ELEMENT_BYTES,
                    layout=make_layout(shape),
                ),
                gm_raw_gate,
                raw_row_start,
                valid_rows,
                raw_half,
            )
        else:
            self._load_gate_window(
                from_tensor(low_write, layout=make_layout(shape)),
                gm_raw_gate,
                raw_row_start,
                valid_rows,
                raw_half,
            )
        fp_read = self.value_gradient.next_read()
        low_read = self.value_output.next_read()
        base = from_tensor(fp_read, layout=make_layout(shape))
        pair = from_tensor(
            fp_read,
            offset=CHUNK_SIZE * D_HALF * FP32_ELEMENT_BYTES,
            layout=make_layout(shape),
        )
        if const_expr(gm_raw_gate.dtype == dtypes.float32):
            raw = from_tensor(
                fp_read,
                offset=2 * CHUNK_SIZE * D_HALF * FP32_ELEMENT_BYTES,
                layout=make_layout(shape),
            )
        else:
            raw = from_tensor(low_read, layout=make_layout(shape))
        if const_expr(gm_public_d_gate.dtype == dtypes.float32):
            output = raw
        else:
            output = from_tensor(
                low_read,
                offset=CHUNK_SIZE * D_HALF * BF16_ELEMENT_BYTES,
                layout=make_layout(shape),
            )
        # Invalid rows are zero in both gradient planes. They contribute
        # exactly zero before the first valid reverse-scan row.
        self._compute_gate_batch(
            base, pair, raw, bias, output, alog, True, softplus, lower_bound
        )
        destination = gm_public_d_gate[
            None,
            None,
            raw_row_start : raw_row_start + valid_rows,
            raw_half * D_HALF : (raw_half + 1) * D_HALF,
        ]
        mem_copy(
            tile_slice(destination, (CHUNK_SIZE, D_HALF), (0, 0))[:valid_rows, None],
            output[:valid_rows, None],
        )

    @jit
    def store_value_window(
        self, source, source_row, destination, destination_row, valid_rows
    ):
        rows = CHUNK_SIZE // 2
        if valid_rows > 0:
            mem_copy(
                from_tensor(
                    self.value_output.next_write(),
                    layout=make_layout((rows, VALUE_DIM)),
                ),
                tile_slice(source, (rows, VALUE_DIM), (source_row // rows, 0)),
            )
            packed = from_tensor(
                self.value_output.next_read(), layout=make_layout((rows, VALUE_DIM))
            )
            window = destination[
                None, None, destination_row : destination_row + valid_rows, None
            ]
            mem_copy(
                tile_slice(window, (CHUNK_SIZE // 2, VALUE_DIM), (0, 0))[
                    :valid_rows, None
                ],
                packed[:valid_rows, None],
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
        gate_destination = gm_d_gate[sequence, value_head, None, None]
        beta_destination = gm_d_beta[sequence, value_head, None, 0]
        for row in range(
            length + get_subblock_id(), gm_d_value.shape[2], get_subblock_dim()
        ):
            self.zero_output_row(value_destination, row)
            self.zero_output_row(gate_destination, row)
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
    def prefetch_fused_base_half(
        self,
        gm_qg,
        gm_kg,
        gm_gamma,
        gm_dkbeta,
        gm_dkg,
        gm_dgamma,
        chunk,
        row_half,
        gm_dqg=None,
    ):
        shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
        tile = chunk * 2 + row_half
        fp = self.value_gradient.next_write()
        low = self.value_output.next_write()
        mem_copy(tile_slice(fp, shape, (0, 0)), tile_slice(gm_dkbeta, shape, (tile, 0)))
        mem_copy(tile_slice(fp, shape, (1, 0)), tile_slice(gm_dkg, shape, (tile, 0)))
        if const_expr(gm_dqg is not None):
            mem_copy(
                tile_slice(fp, shape, (2, 0)), tile_slice(gm_dqg, shape, (tile, 0))
            )
        mem_copy(tile_slice(low, shape, (0, 0)), tile_slice(gm_qg, shape, (tile, 0)))
        mem_copy(tile_slice(low, shape, (1, 0)), tile_slice(gm_kg, shape, (tile, 0)))
        mem_copy(
            self.fp32_rows[0],
            tile_slice(
                gm_gamma,
                (1, SUPPORTED_HEAD_DIM),
                (chunk * CHUNK_SIZE + CHUNK_SIZE - 1, 0),
            ),
        )
        mem_copy(
            self.fp32_rows[1],
            tile_slice(gm_dgamma, (1, SUPPORTED_HEAD_DIM), (chunk, 0)),
        )

    @jit
    def fuse_base_chunk(
        self,
        gm_keys,
        gm_qg,
        gm_kg,
        gm_gamma,
        gm_dkbeta,
        gm_dqg,
        gm_dkg,
        gm_dgamma,
        gm_gate_pair,
        chunk,
        resident_dqg=None,
        row_half=None,
    ):
        # Prefetch is complete at the causal handoff. The causal cache has
        # overwritten gamma with inverse exponents; reload raw gamma now.
        shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
        if const_expr(row_half is None):
            row_half = 0
        fp = self.value_gradient.next_read()
        dqg = resident_dqg
        if const_expr(resident_dqg is None):
            dqg = tile_slice(fp, shape, (2, 0))
        low = self.value_output.next_read()
        mem_copy(
            self.wy_diagonal_residual[0],
            tile_slice(gm_gamma, shape, (chunk * 2 + row_half, 0)),
        )
        self._fuse_base_batch(
            self.batch_bf16[1],
            tile_slice(low, shape, (0, 0)),
            tile_slice(low, shape, (1, 0)),
            self.wy_diagonal_residual[0],
            tile_slice(fp, shape, (0, 0)),
            dqg,
            tile_slice(fp, shape, (1, 0)),
            self.fp32_rows[0],
            self.fp32_rows[1],
            row_half * (CHUNK_SIZE // 2),
            self.batch_fp32[0],
            self.batch_fp32[1],
            self.batch_fp32[2],
        )
        mem_copy(
            tile_slice(gm_gate_pair, shape, (chunk * 2 + row_half, 0)),
            self.batch_fp32[2],
        )

    @jit
    def _reset_fused_terminal(self):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=mask)
            vstore(self.fused_terminal, 0, zero, mask)
            vstore(self.fused_terminal, D_HALF, zero, mask)
            vmem_bar("vst_vld")

    @jit
    def _fused_terminal_prefix(self, kg, dkg):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            for half in range(2):
                terminal = vload(self.fused_terminal, half * D_HALF)
                for row in range(CHUNK_SIZE // 2):
                    offset = row * SUPPORTED_HEAD_DIM + half * D_HALF
                    kg_v = vcast(
                        vload_unpack(kg, offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=mask,
                    )
                    terminal = vadd(
                        terminal, vmul(kg_v, vload(dkg, offset), mask=mask), mask=mask
                    )
                vstore(self.fused_terminal, half * D_HALF, terminal, mask)
            vmem_bar("vst_vld")

    @jit
    def _fuse_base_batch(
        self,
        key,
        qg,
        kg,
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
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            for half in range(2):
                terminal = vload(self.fused_terminal, half * D_HALF)
                last_g = vload(last_gamma, half * D_HALF)
                dg = vload(dgamma, half * D_HALF)
                for row in range(32):
                    offset = row * SUPPORTED_HEAD_DIM + half * D_HALF
                    token = first + row
                    key_v = vcast(
                        vload_unpack(key, offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=mask,
                    )
                    qg_v = vcast(
                        vload_unpack(qg, offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=mask,
                    )
                    kg_v = vcast(
                        vload_unpack(kg, offset, unpack_mode=UnpackMode.B16_TO_B32),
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
                    kr_term = vmul(kg_v, dk, mask=mask)
                    rho = vexp(vsub(last_g, g, mask=mask), mask=mask)
                    qgrad = vmul(eg, dq, mask=mask)
                    kgrad = vadd(
                        vmul(eg, dkt, mask=mask), vmul(rho, dk, mask=mask), mask=mask
                    )
                    ggrad = vsub(
                        vadd(
                            vmul(qg_v, dq, mask=mask),
                            vmul(ktilde, dkt, mask=mask),
                            mask=mask,
                        ),
                        kr_term,
                        mask=mask,
                    )
                    terminal = vadd(terminal, kr_term, mask=mask)
                    last_row = veqs(
                        vdups(token, dtypes.int32, mask=mask), CHUNK_SIZE - 1, mask=mask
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
                vstore(self.fused_terminal, half * D_HALF, terminal, mask)
            vmem_bar("vst_vld")


class BaseGradientVector:
    """Own UB rows for the FP32 value, query, key, and gate gradients."""

    def __init__(self, shared: ChunkWorkspace, prefetch=False, resident_dkg=None):
        self.input_panels = shared.wy_dkbeta if resident_dkg is not None else None
        self.resident_dkg = resident_dkg
        self.batch_rows = 16
        self.batch_float = shared.value_gradient
        self.batch_low = shared.value_output
        self.last_gamma, self.dgamma = shared.fp32_rows[4:6]
        # Private adjoint reads the final gamma directly. Until causal
        # starts its scratch row can hold a dense 64-lane -beta vector.
        self.signed_beta = self.last_gamma
        self.beta = shared.beta_values
        self.terminal_sum = shared.terminal_sum
        self.prefetch = prefetch
        if prefetch and resident_dkg is None:
            # Separate from the general-purpose pool so output writes do not
            # block MTE2 from using the other input slot.
            # Qg/Kg share each 4 KiB slot. Only nonresident dKg needs
            # a matching FP32 input queue.
            self.prefetch_low = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((2 * self.batch_rows, LANES)),
                depth=2,
            )
            self.prefetch_float = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((self.batch_rows, LANES)),
                depth=2,
            )

    @jit
    def load_resident_inputs(self, gm_qg, gm_kg, chunk):
        shape = (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
        pool = self.input_panels
        inputs = from_tensor(
            pool,
            dtype=dtypes.bfloat16,
            layout=make_layout((2 * CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
        )
        qg = tile_slice(inputs, shape, (0, 0))
        kg = tile_slice(inputs, shape, (1, 0))
        mem_copy(qg, tile_slice(gm_qg, shape, (chunk, 0)))
        mem_copy(kg, tile_slice(gm_kg, shape, (chunk, 0)))

    @jit
    def prepare_private_value(self, dr, lam, values, wy_beta, length):
        # This entry only uses AIV-owned tiles. Keep the FIXPIPE result
        # out of the signature so both WY contractions can run in parallel.
        dv = from_tensor(
            self.batch_float.next_write(),
            dtype=dtypes.bfloat16,
            layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
        )
        self._produce_private_value(
            dr,
            lam,
            values,
            self.beta.next_read(),
            dv,
            wy_beta,
            length,
        )

    @jit
    def _expand_private_row(self, tensor, pos, zeros):
        # One 256-byte BF16 row. Its bit patterns are the high halfwords
        # of two FP32 vectors. Keep the original low/high lane order.
        lo, hi = vinterleave(zeros, vreinterpret(vload(tensor, pos), dtypes.uint16))
        left = vreinterpret(vreinterpret_lanes(lo, dtypes.uint32), dtypes.float32)
        right = vreinterpret(vreinterpret_lanes(hi, dtypes.uint32), dtypes.float32)
        return left, right

    @jit
    def _read_private_half(self, dr, lam, pos, full):
        coeff = vload(lam, pos)
        grad = vload(dr, pos)
        _, diff = _split_bf16_odd(grad, full)
        _, error = _split_bf16_odd(coeff, full)
        return coeff, diff, error

    @jit
    def _write_private_row(
        self,
        dv,
        wy_beta,
        beta,
        row,
        coeff0,
        diff0,
        error0,
        val0,
        coeff1,
        diff1,
        error1,
        val1,
        full,
    ):
        # dV uses the original lambda. Only the two rounding errors
        # contribute to dBeta since Cube supplies the main diagonal.
        pos = row * SUPPORTED_HEAD_DIM
        factor = vload_broadcast(beta, row)
        low = vcast(vmul(coeff0, factor, mask=full), dtypes.bfloat16, mask=full)
        high = vcast(vmul(coeff1, factor, mask=full), dtypes.bfloat16, mask=full)
        vstore_pack(dv, pos, low, full, pack_mode=PackMode.B32_TO_B16)
        vstore_pack(dv, pos + LANES, high, full, pack_mode=PackMode.B32_TO_B16)
        left = vmul(vadd(diff0, error0, mask=full), val0, mask=full)
        lanes = vmadd(vadd(diff1, error1, mask=full), val1, left, mask=full)
        vstore_first(wy_beta, row, vreduce_sum(lanes, mask=full))

    @jit
    def _produce_private_value(self, dr, lam, values, beta, dv, wy_beta, length):
        # Prime one row so the next two BF16 conversions can issue while
        # the preceding row's lane reduction drains.
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            # dV consumes the positive beta. Keep its negation for the
            # two dK halves. The beta tile always has 64 lanes and the
            # adjoint only broadcasts the first length of them.
            vstore(self.signed_beta, 0, vneg(vload(beta, 0), mask=full), full)
            active, _ = update_mask(SUPPORTED_HEAD_DIM, elem_bits=16)
            zeros = vdups(0, dtypes.uint16, mask=active)
            v0, v1 = self._expand_private_row(values, 0, zeros)
            a0, d0, e0 = self._read_private_half(dr, lam, 0, full)
            a1, d1, e1 = self._read_private_half(dr, lam, LANES, full)
            for row in drange(0, length - 1, 1, unroll=2):
                self._write_private_row(
                    dv, wy_beta, beta, row, a0, d0, e0, v0, a1, d1, e1, v1, full
                )
                nxt = (row + 1) * SUPPORTED_HEAD_DIM
                v0, v1 = self._expand_private_row(values, nxt, zeros)
                a0, d0, e0 = self._read_private_half(dr, lam, nxt, full)
                a1, d1, e1 = self._read_private_half(dr, lam, nxt + LANES, full)
            self._write_private_row(
                dv, wy_beta, beta, length - 1, a0, d0, e0, v0, a1, d1, e1, v1, full
            )
            vmem_bar("vst_vld")

    @jit
    def process_adjoint_chunk(
        self,
        out_q,
        out_k,
        key_product,
        values,
        keys,
        gamma,
        dqg,
        dgamma,
        gm_dv,
        wy_beta,
        gm_out_g,
        chunk,
        length,
        keep_gate,
        diagonal_ready,
        cube_beta: dtypes.int64 = 0,
        keep_tail: dtypes.int64 = 0,
        packed_output: Constexpr[bool] = False,
    ):
        # The diagonal path has already consumed dR and lambda and left dV
        # in the fixed value_gradient slot. Other paths still read dR and
        # lambda from out_q and out_k before replacing them with gradients.
        shape = (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
        pool = self.batch_float.next_write()
        dv = from_tensor(pool, dtype=dtypes.bfloat16, layout=make_layout(shape))
        gate = tile_slice(pool, shape, (1, 0))
        inputs = from_tensor(
            self.input_panels,
            dtype=dtypes.bfloat16,
            layout=make_layout((2 * CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
        )
        qg = tile_slice(inputs, shape, (0, 0))
        kg = tile_slice(inputs, shape, (1, 0))
        beta = self.beta.next_read()
        if cube_beta:
            if length == CHUNK_SIZE:
                # The residual VF has finished dV in bytes [0, 16 KiB).
                # Adjoint reads no dV and only writes the gate in [32, 64 KiB).
                # Queue its store before the adjoint waits for the FIX result.
                mem_copy(tile_slice(gm_dv, shape, (chunk, 0)), dv)
            self._compute_adjoint(
                out_q,
                out_k,
                key_product,
                values,
                keys,
                gamma,
                dqg,
                dgamma,
                dv,
                wy_beta,
                gate,
                length,
                qg,
                kg,
                beta,
                True,
                residual_only=True,
            )
        elif diagonal_ready:
            self._compute_adjoint(
                out_q,
                out_k,
                key_product,
                values,
                keys,
                gamma,
                dqg,
                dgamma,
                dv,
                wy_beta,
                gate,
                length,
                qg,
                kg,
                beta,
                True,
            )
        else:
            self._compute_adjoint(
                out_q,
                out_k,
                key_product,
                values,
                keys,
                gamma,
                dqg,
                dgamma,
                dv,
                wy_beta,
                gate,
                length,
                qg,
                kg,
                beta,
                False,
            )
        if cube_beta == 0 or length != CHUNK_SIZE:
            target = tile_slice(gm_dv, shape, (chunk, 0))
            if const_expr(packed_output):
                mem_copy(target[:length, None], dv[:length, None])
            else:
                mem_copy(target, dv)
        if not keep_gate or (length != CHUNK_SIZE and not keep_tail):
            mem_copy(tile_slice(gm_out_g, shape, (chunk, 0)), gate)

    @jit
    def _read_private_key(
        self,
        gamma,
        key_product,
        pos,
        last_gate,
        full,
        key,
        cached_exp=None,
    ):
        g = vload(gamma, pos)
        dkb = vload(key_product, pos)
        if const_expr(cached_exp is None):
            decay = vexp(g, mask=full)
        else:
            decay = vload(cached_exp, pos)
        return (
            dkb,
            decay,
            vexp_sub(last_gate, g, mask=full),
            key,
            vload(self.resident_dkg, pos),
        )

    @jit
    def _adjoint_half(
        self,
        out_q,
        out_k,
        key_product,
        values,
        keys,
        gamma,
        dqg,
        dv,
        gate,
        qg,
        kg,
        pos,
        factor,
        last_gate,
        terminal,
        full,
        correct: Constexpr[bool],
        lam,
        dr,
        dgamma=None,
        channel: Constexpr[int] = 0,
        partial=None,
        residual_only: Constexpr[bool] = False,
        cached_decay=None,
        cached_k=None,
        cached_y=None,
        cached_relative=None,
        cached_dkb=None,
        cached_key=None,
        cached_q=None,
    ):
        v_term = factor
        if const_expr(not residual_only):
            vstore_pack(
                dv,
                pos,
                vcast(vmul(lam, factor, mask=full), dtypes.bfloat16, mask=full),
                full,
                pack_mode=PackMode.B32_TO_B16,
            )
            # Only the V contribution to dBeta needs the BF16 dR residual.
            if const_expr(correct):
                _, diff = _split_bf16_odd(dr, full)
                lam = vadd(lam, diff, mask=full)
            val = vcast(
                vload_unpack(values, pos, unpack_mode=UnpackMode.B16_TO_B32),
                dtypes.float32,
                mask=full,
            )
            # Keep V0 - K0 in registers while processing the second half.
            # The second V term can accumulate directly into these lanes.
            if const_expr(partial is None):
                v_term = vmul(lam, val, mask=full)
            else:
                v_term = vmadd(lam, val, partial, mask=full)
        # Cube returns +lambda @ H. Subtract its contribution lane-wise.
        dkb = cached_dkb
        decay = cached_decay
        relative = cached_relative
        if const_expr(not residual_only):
            dkb = vload(key_product, pos)
            g = last_gate
            if const_expr(dgamma is None):
                g = vload(gamma, pos)
            decay = vexp(g, mask=full)
            relative = vexp_sub(last_gate, g, mask=full)
        key = cached_key
        if const_expr(not residual_only):
            key = vcast(
                vload_unpack(keys, pos, unpack_mode=UnpackMode.B16_TO_B32),
                dtypes.float32,
                mask=full,
            )
        beta_lanes = v_term
        if const_expr(not residual_only):
            ke = vmul(decay, key, mask=full)
            beta_lanes = vsub(v_term, vmul(dkb, ke, mask=full), mask=full)
        # lambda @ H has the opposite sign from the explicit dW product.
        # Keep the signed FP32 key contribution for both dK and dGamma.
        if const_expr(residual_only):
            signed_key = vmul(decay, vmul(factor, dkb, mask=full), mask=full)
        else:
            weighted = vmul(decay, vmul(factor, dkb, mask=full), mask=full)
            signed_key = vneg(weighted, mask=full)
        x = vload(dqg, pos)
        y = cached_y
        if const_expr(not residual_only):
            y = vload(self.resident_dkg, pos)
        q = cached_q
        if const_expr(not residual_only):
            q = vcast(
                vload_unpack(qg, pos, unpack_mode=UnpackMode.B16_TO_B32),
                dtypes.float32,
                mask=full,
            )
        k = cached_k
        if const_expr(not residual_only):
            k = vcast(
                vload_unpack(kg, pos, unpack_mode=UnpackMode.B16_TO_B32),
                dtypes.float32,
                mask=full,
            )
        ky = vmul(k, y, mask=full)
        gate_key = vmul(key, signed_key, mask=full)
        grad_k = vmadd(relative, y, signed_key, mask=full)
        grad_g = vsub(vmadd(q, x, gate_key, mask=full), ky, mask=full)
        terminal = vadd(terminal, ky, mask=full)
        if const_expr(dgamma is not None):
            # Complete the last row while grad_g and exp(gamma) are live.
            extra = vmul(decay, vload(dgamma, channel), mask=full)
            grad_g = vadd(vadd(grad_g, terminal, mask=full), extra, mask=full)
        vstore(out_q, pos, vmul(decay, x, mask=full), full)
        vstore(out_k, pos, grad_k, full)
        vstore(gate, pos, grad_g, full)
        return terminal, beta_lanes

    @jit
    def _compute_adjoint(
        self,
        out_q,
        out_k,
        key_product,
        values,
        keys,
        gamma,
        dqg,
        dgamma,
        dv,
        wy_beta,
        gate,
        length,
        qg,
        kg,
        beta,
        correct: Constexpr[bool],
        residual_only: Constexpr[bool] = False,
        cached_exp=None,
    ):
        last = (length - 1) * SUPPORTED_HEAD_DIM
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            terminal0 = zero
            terminal1 = zero
            last0 = vload(gamma, last)
            last1 = vload(gamma, last + LANES)
            # Prime the first live row. The explicit WY path already
            # signed dK and cached exp(g) in the future gate output. Read
            # that row before replacing it, and use the positive beta.
            dr0 = zero
            dr1 = zero
            lam0 = zero
            lam1 = zero
            dk0 = zero
            dk1 = zero
            g0 = zero
            g1 = zero
            r0 = zero
            r1 = zero
            k0 = zero
            k1 = zero
            y0 = zero
            y1 = zero
            factor = zero
            # The frontend collects loop state before folding the packed
            # branches. Seed all lanes with real vectors. The unpacked
            # specialization still loads the original BF16 halves.
            zeros = zero
            kg0, kg1 = zero, zero
            key0, key1 = zero, zero
            q0, q1 = zero, zero
            if const_expr(residual_only):
                zeros = vreinterpret_lanes(zero, dtypes.uint16)
                kg0, kg1 = self._expand_private_row(kg, 0, zeros)
                if const_expr(cached_exp is None):
                    factor = vload_broadcast(self.signed_beta, 0)
                else:
                    factor = vload_broadcast(beta, 0)
                dk0, g0, r0, k0, y0 = self._read_private_key(
                    gamma, key_product, 0, last0, full, kg0, cached_exp
                )
                dk1, g1, r1, k1, y1 = self._read_private_key(
                    gamma, key_product, LANES, last1, full, kg1, cached_exp
                )
            else:
                factor = vload_broadcast(beta, 0)
                if const_expr(correct):
                    dr0 = vload(out_q, 0)
                    dr1 = vload(out_q, LANES)
                lam0 = vload(out_k, 0)
                lam1 = vload(out_k, LANES)
            for row in range(length - 1):
                pos = row * SUPPORTED_HEAD_DIM
                if const_expr(residual_only):
                    key0, key1 = self._expand_private_row(keys, pos, zeros)
                    q0, q1 = self._expand_private_row(qg, pos, zeros)
                terminal0, lanes0 = self._adjoint_half(
                    out_q,
                    out_k,
                    key_product,
                    values,
                    keys,
                    gamma,
                    dqg,
                    dv,
                    gate,
                    qg,
                    kg,
                    pos,
                    factor,
                    last0,
                    terminal0,
                    full,
                    correct,
                    lam0,
                    dr0,
                    residual_only=residual_only,
                    cached_decay=g0,
                    cached_k=k0,
                    cached_y=y0,
                    cached_relative=r0,
                    cached_dkb=dk0,
                    cached_key=key0,
                    cached_q=q0,
                )
                terminal1, lanes1 = self._adjoint_half(
                    out_q,
                    out_k,
                    key_product,
                    values,
                    keys,
                    gamma,
                    dqg,
                    dv,
                    gate,
                    qg,
                    kg,
                    pos + LANES,
                    factor,
                    last1,
                    terminal1,
                    full,
                    correct,
                    lam1,
                    dr1,
                    partial=lanes0,
                    residual_only=residual_only,
                    cached_decay=g1,
                    cached_k=k1,
                    cached_y=y1,
                    cached_relative=r1,
                    cached_dkb=dk1,
                    cached_key=key1,
                    cached_q=q1,
                )
                # Overlap the next row's independent reads with the beta
                # reduction. The largest lookahead is the last valid row.
                nxt = pos + SUPPORTED_HEAD_DIM
                if const_expr(residual_only):
                    if const_expr(cached_exp is None):
                        factor = vload_broadcast(self.signed_beta, row + 1)
                    else:
                        factor = vload_broadcast(beta, row + 1)
                    kg0, kg1 = self._expand_private_row(kg, nxt, zeros)
                    dk0, g0, r0, k0, y0 = self._read_private_key(
                        gamma, key_product, nxt, last0, full, kg0, cached_exp
                    )
                    dk1, g1, r1, k1, y1 = self._read_private_key(
                        gamma, key_product, nxt + LANES, last1, full, kg1, cached_exp
                    )
                else:
                    factor = vload_broadcast(beta, row + 1)
                    if const_expr(correct):
                        dr0 = vload(out_q, nxt)
                        dr1 = vload(out_q, nxt + LANES)
                    lam0 = vload(out_k, nxt)
                    lam1 = vload(out_k, nxt + LANES)
                    vstore_first(wy_beta, row, vreduce_sum(lanes1, mask=full))
            # A single-row chunk uses the primed inputs directly.
            if const_expr(residual_only):
                key0, key1 = self._expand_private_row(keys, last, zeros)
                q0, q1 = self._expand_private_row(qg, last, zeros)
            _, last_lanes0 = self._adjoint_half(
                out_q,
                out_k,
                key_product,
                values,
                keys,
                gamma,
                dqg,
                dv,
                gate,
                qg,
                kg,
                last,
                factor,
                last0,
                terminal0,
                full,
                correct,
                lam0,
                dr0,
                dgamma,
                residual_only=residual_only,
                cached_decay=g0,
                cached_k=k0,
                cached_y=y0,
                cached_relative=r0,
                cached_dkb=dk0,
                cached_key=key0,
                cached_q=q0,
            )
            _, last_lanes1 = self._adjoint_half(
                out_q,
                out_k,
                key_product,
                values,
                keys,
                gamma,
                dqg,
                dv,
                gate,
                qg,
                kg,
                last + LANES,
                factor,
                last1,
                terminal1,
                full,
                correct,
                lam1,
                dr1,
                dgamma,
                LANES,
                partial=last_lanes0,
                residual_only=residual_only,
                cached_decay=g1,
                cached_k=k1,
                cached_y=y1,
                cached_relative=r1,
                cached_dkb=dk1,
                cached_key=key1,
                cached_q=q1,
            )
            if const_expr(not residual_only):
                vstore_first(wy_beta, length - 1, vreduce_sum(last_lanes1, mask=full))
            for row in range(length, CHUNK_SIZE):
                if const_expr(wy_beta is not None):
                    vstore_first(wy_beta, row, zero)
                for half in range(2):
                    pos = row * SUPPORTED_HEAD_DIM + half * LANES
                    vstore(out_q, pos, zero, full)
                    vstore(out_k, pos, zero, full)
                    vstore(gate, pos, zero, full)
                    if const_expr(dv is not None):
                        vstore_pack(
                            dv,
                            pos,
                            vcast(zero, dtypes.bfloat16, mask=full),
                            full,
                            pack_mode=PackMode.B32_TO_B16,
                        )
            vmem_bar("vst_vld")

    @jit
    def process_resident_chunk(
        self,
        gm_qg,
        gm_kg,
        dqg,
        dgamma,
        out_q,
        out_k,
        gm_out_g,
        chunk,
        length,
        cached_key,
        cached_gamma,
        cached_dkbeta,
        keep_gate,
        keep_tail: dtypes.int64 = 0,
    ):
        shape = (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
        pool = self.batch_float.next_write()
        inputs = from_tensor(
            self.input_panels,
            dtype=dtypes.bfloat16,
            layout=make_layout((2 * CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
        )
        qg = tile_slice(inputs, shape, (0, 0))
        kg = tile_slice(inputs, shape, (1, 0))
        gate = tile_slice(pool, shape, (1, 0))
        beta = self.beta.next_read()
        # The explicit WY path finished dV and dBeta before releasing K.
        # Use both halves of each BF16 row together and apply the terminal
        # correction in registers, avoiding a second read of the last gate.
        self._compute_adjoint(
            out_q,
            out_k,
            cached_dkbeta,
            None,
            cached_key,
            cached_gamma,
            dqg,
            dgamma,
            None,
            None,
            gate,
            length,
            qg,
            kg,
            beta,
            True,
            residual_only=True,
            cached_exp=gate,
        )
        if not keep_gate or (length != CHUNK_SIZE and not keep_tail):
            mem_copy(tile_slice(gm_out_g, shape, (chunk, 0)), gate)

    @jit
    def process_chunk(
        self,
        gm_key,
        gm_qg,
        gm_kg,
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
        resident_base: Constexpr[bool] = False,
        cached_dkbeta=None,
        cached_gamma=None,
        cached_key=None,
        keep_gate: dtypes.int64 = 0,
    ):
        row_base = chunk * CHUNK_SIZE
        if const_expr(gm_beta is not None):
            mem_copy(
                self.beta.next_write(), tile_slice(gm_beta, (CHUNK_SIZE,), (chunk,))
            )
        beta = self.beta.next_read()
        for half in range(get_subblock_id(), 2, get_subblock_dim()):
            col = half
            last_gamma = self.last_gamma
            if const_expr(cached_gamma is not None) and length == CHUNK_SIZE:
                last_gamma = tile_slice(cached_gamma, (1, LANES), (CHUNK_SIZE - 1, col))
            else:
                mem_copy(
                    tile_slice(self.last_gamma, (1, LANES), (0, 0)),
                    tile_slice(gm_gamma, (1, LANES), (row_base + length - 1, col)),
                )
            mem_copy(
                tile_slice(self.dgamma, (1, LANES), (0, 0)),
                tile_slice(gm_dgamma, (1, LANES), (chunk, col)),
            )
            dgamma = self.dgamma
            self._reset_terminal()
            prefetched = 0
            if const_expr(
                self.prefetch
                and cached_key is not None
                and cached_gamma is not None
                and cached_dkbeta is not None
            ):
                if length == CHUNK_SIZE:
                    self._process_chunk_batch(
                        gm_key,
                        gm_qg,
                        gm_kg,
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
                        prefetch=True,
                        cached_dkbeta=cached_dkbeta,
                        cached_gamma=cached_gamma,
                        cached_key=cached_key,
                        resident_base=resident_base,
                        cached_exp=tile_slice(
                            self.batch_float.next_read(),
                            (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                            (1, 0),
                        ),
                    )
                    prefetched = 1
            if not prefetched:
                self._process_chunk_batch(
                    gm_key,
                    gm_qg,
                    gm_kg,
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
                    resident_base=resident_base,
                )

        # The A6 owner has now completed both halves, including the last
        # token correction. Nonresident consumers need one contiguous store.
        if const_expr(
            self.prefetch
            and cached_key is not None
            and cached_gamma is not None
            and cached_dkbeta is not None
        ):
            if length == CHUNK_SIZE and not keep_gate:
                shape = (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
                mem_copy(
                    tile_slice(gm_out_g, shape, (chunk, 0)),
                    tile_slice(self.batch_float.next_read(), shape, (1, 0)),
                )

    @jit
    def _batch_plane(
        self,
        slot,
        plane: Constexpr[int],
        element_bytes: Constexpr[int],
        rows: Constexpr[int],
    ):
        # Compact batch-by-64 planes do not inherit the slot's 128-column stride.
        return from_tensor(
            slot,
            offset=plane * rows * LANES * element_bytes,
            layout=make_layout((rows, LANES)),
        )

    @jit
    def _load_batch(
        self,
        low,
        fp,
        gm_key,
        gm_qg,
        gm_kg,
        gm_gamma,
        gm_dkbeta,
        gm_dkg,
        row_tile,
        col,
        rows: Constexpr[int],
        prefetch: Constexpr[bool],
    ):
        shape = (rows, LANES)
        qg_plane = 0 if prefetch else 1
        dkg_plane = 0 if prefetch else 3
        if const_expr(not prefetch):
            mem_copy(
                self._batch_plane(low, 0, BF16_ELEMENT_BYTES, rows),
                tile_slice(gm_key, shape, (row_tile, col)),
            )
        mem_copy(
            self._batch_plane(low, qg_plane, BF16_ELEMENT_BYTES, rows),
            tile_slice(gm_qg, shape, (row_tile, col)),
        )
        mem_copy(
            self._batch_plane(low, qg_plane + 1, BF16_ELEMENT_BYTES, rows),
            tile_slice(gm_kg, shape, (row_tile, col)),
        )
        if const_expr(not prefetch):
            mem_copy(
                self._batch_plane(fp, 0, FP32_ELEMENT_BYTES, rows),
                tile_slice(gm_gamma, shape, (row_tile, col)),
            )
            mem_copy(
                self._batch_plane(fp, 1, FP32_ELEMENT_BYTES, rows),
                tile_slice(gm_dkbeta, shape, (row_tile, col)),
            )
        if const_expr(self.resident_dkg is None):
            mem_copy(
                self._batch_plane(fp, dkg_plane, FP32_ELEMENT_BYTES, rows),
                tile_slice(gm_dkg, shape, (row_tile, col)),
            )

    @jit
    def _process_chunk_batch(
        self,
        gm_key,
        gm_qg,
        gm_kg,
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
        prefetch: Constexpr[bool] = False,
        resident_base: Constexpr[bool] = False,
        cached_exp=None,
        cached_dkbeta=None,
        cached_gamma=None,
        cached_key=None,
    ):
        rows = self.batch_rows
        qg_plane = 0 if prefetch else 1
        batches = CHUNK_SIZE // rows
        first_tile = chunk * batches
        shape = (rows, LANES)
        if const_expr(prefetch):
            self._load_batch(
                self.prefetch_low.next_write(),
                self.prefetch_float.next_write(),
                gm_key,
                gm_qg,
                gm_kg,
                gm_gamma,
                gm_dkbeta,
                gm_dkg,
                first_tile,
                col,
                rows,
                prefetch=True,
            )
        for group in range(batches):
            row_tile = first_tile + group
            if const_expr(prefetch):
                # Next batch DMA is submitted before the current batch's VF.
                if group + 1 < batches:
                    self._load_batch(
                        self.prefetch_low.next_write(),
                        self.prefetch_float.next_write(),
                        gm_key,
                        gm_qg,
                        gm_kg,
                        gm_gamma,
                        gm_dkbeta,
                        gm_dkg,
                        row_tile + 1,
                        col,
                        rows,
                        prefetch=True,
                    )
                low = self.prefetch_low.next_read()
                fp = self.prefetch_float.next_read()
                dqg = tile_slice(gm_dqg, shape, (row_tile, col))
                dkg = self._batch_plane(fp, 0, FP32_ELEMENT_BYTES, rows)
                output = self.batch_float.next_write()
            else:
                fp_write = self.batch_float.next_write()
                self._load_batch(
                    self.batch_low.next_write(),
                    fp_write,
                    gm_key,
                    gm_qg,
                    gm_kg,
                    gm_gamma,
                    gm_dkbeta,
                    gm_dkg,
                    row_tile,
                    col,
                    rows,
                    prefetch=False,
                )
                mem_copy(
                    self._batch_plane(fp_write, 2, FP32_ELEMENT_BYTES, rows),
                    tile_slice(gm_dqg, shape, (row_tile, col)),
                )
                low = self.batch_low.next_read()
                fp = self.batch_float.next_read()
                dqg = self._batch_plane(fp, 2, FP32_ELEMENT_BYTES, rows)
                dkg = self._batch_plane(fp, 3, FP32_ELEMENT_BYTES, rows)
                output = fp
            if const_expr(self.resident_dkg is not None):
                dkg = tile_slice(self.resident_dkg, shape, (group, col))
            out_q = self._batch_plane(output, 4, FP32_ELEMENT_BYTES, rows)
            out_k = self._batch_plane(output, 5, FP32_ELEMENT_BYTES, rows)
            out_g = self._batch_plane(output, 6, FP32_ELEMENT_BYTES, rows)
            if const_expr(resident_base):
                out_q = tile_slice(gm_out_q, shape, (group, col))
                out_k = tile_slice(gm_out_k, shape, (group, col))
            if const_expr(prefetch):
                key = tile_slice(cached_key, shape, (group, col))
                gamma = tile_slice(cached_gamma, shape, (group, col))
                dkbeta = tile_slice(cached_dkbeta, shape, (group, col))
            else:
                key = self._batch_plane(low, 0, BF16_ELEMENT_BYTES, rows)
                gamma = self._batch_plane(fp, 0, FP32_ELEMENT_BYTES, rows)
                dkbeta = self._batch_plane(fp, 1, FP32_ELEMENT_BYTES, rows)
            exp_tile = None
            if const_expr(cached_exp is not None):
                exp_tile = tile_slice(cached_exp, shape, (group, col))
                # The original exponential has no later readers. Preserve
                # the FP32 gate base here through causal NZ packing.
                out_g = exp_tile
            self._compute_batch(
                key,
                self._batch_plane(low, qg_plane, BF16_ELEMENT_BYTES, rows),
                self._batch_plane(low, qg_plane + 1, BF16_ELEMENT_BYTES, rows),
                gamma,
                dkbeta,
                dqg,
                dkg,
                beta,
                last_gamma,
                dgamma,
                group * rows,
                length,
                out_q,
                out_k,
                out_g,
                rows,
                full_chunk=prefetch,
                cached_exp=exp_tile,
            )
            if const_expr(not resident_base):
                mem_copy(tile_slice(gm_out_q, shape, (row_tile, col)), out_q)
                mem_copy(tile_slice(gm_out_k, shape, (row_tile, col)), out_k)
            if const_expr(cached_exp is None):
                mem_copy(tile_slice(gm_out_g, shape, (row_tile, col)), out_g)

    @jit
    def _reset_terminal(self):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            vstore(self.terminal_sum, 0, vdups(0.0, dtypes.float32, mask=mask), mask)
            vmem_bar("vst_vld")

    @jit
    def _compute_batch(
        self,
        key,
        qg,
        kg,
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
        rows: Constexpr[int],
        full_chunk: Constexpr[bool] = False,
        cached_exp=None,
    ):
        live_rows = rows
        if const_expr(rows == CHUNK_SIZE):
            live_rows = length
        with vf(mode="simd"):
            full_mask = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full_mask)
            terminal = zero
            if const_expr(rows != CHUNK_SIZE):
                terminal = vload(self.terminal_sum, 0)
            last_gate = vload(last_gamma, 0)
            last_gradient = zero
            if const_expr(not full_chunk):
                last_gradient = vload(dgamma, 0)
            for row in drange(0, live_rows, 1, unroll=2):
                token = token_start + row
                offset = row * qg.physical_layout.stride[-2]
                row_valid = full_mask
                zero_terminal = terminal
                if const_expr(not full_chunk):
                    row_valid = vlts(
                        vdups(token, dtypes.int32, mask=full_mask),
                        length,
                        mask=full_mask,
                    )
                key_f32 = vcast(
                    vload_unpack(
                        key,
                        row * key.physical_layout.stride[-2],
                        unpack_mode=UnpackMode.B16_TO_B32,
                    ),
                    dtypes.float32,
                    mask=full_mask,
                )
                qg_f32 = vcast(
                    vload_unpack(qg, offset, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=full_mask,
                )
                kg_f32 = vcast(
                    vload_unpack(kg, offset, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=full_mask,
                )
                gk_lane = vload(gamma, row * gamma.physical_layout.stride[-2])
                beta_lane = vload_broadcast(beta, token)
                dkbeta_lane = vload(dkbeta, row * dkbeta.physical_layout.stride[-2])
                dqg_lane = vload(dqg, row * dqg.physical_layout.stride[-2])
                dkg_lane = vload(dkg, row * dkg.physical_layout.stride[-2])
                if const_expr(cached_exp is None):
                    exp_gk = vexp(gk_lane, mask=full_mask)
                else:
                    exp_gk = vload(
                        cached_exp, row * cached_exp.physical_layout.stride[-2]
                    )
                # Use the same FP32 rounding points as the private adjoint.
                # Here the explicit dW product already carries the minus sign.
                signed_key = vmul(
                    exp_gk, vmul(beta_lane, dkbeta_lane, mask=full_mask), mask=full_mask
                )
                kg_dkg = vmul(kg_f32, dkg_lane, mask=full_mask)
                relative_decay = vexp_sub(last_gate, gk_lane, mask=full_mask)
                qgrad = vmul(exp_gk, dqg_lane, mask=full_mask)
                gate_key = vmul(key_f32, signed_key, mask=full_mask)
                kgrad = vmadd(relative_decay, dkg_lane, signed_key, mask=full_mask)
                ggrad = vsub(
                    vmadd(qg_f32, dqg_lane, gate_key, mask=full_mask),
                    kg_dkg,
                    mask=full_mask,
                )
                terminal = vadd(terminal, kg_dkg, mask=full_mask)
                if const_expr(not full_chunk):
                    is_last_row = veqs(
                        vdups(token, dtypes.int32, mask=full_mask),
                        length - 1,
                        mask=row_valid,
                    )
                    ggrad_before_terminal = ggrad
                    ggrad = vadd(ggrad, terminal, mask=full_mask)
                    ggrad = vadd(
                        ggrad,
                        vmul(exp_gk, last_gradient, mask=full_mask),
                        mask=full_mask,
                    )
                    ggrad = vselect(ggrad, ggrad_before_terminal, cond_mask=is_last_row)
                    qgrad = vselect(qgrad, zero, cond_mask=row_valid)
                    kgrad = vselect(kgrad, zero, cond_mask=row_valid)
                    ggrad = vselect(ggrad, zero, cond_mask=row_valid)
                    terminal = vselect(terminal, zero_terminal, cond_mask=row_valid)
                vstore(out_q, row * out_q.physical_layout.stride[-2], qgrad, full_mask)
                vstore(out_k, row * out_k.physical_layout.stride[-2], kgrad, full_mask)
                vstore(out_g, row * out_g.physical_layout.stride[-2], ggrad, full_mask)
            if const_expr(rows == CHUNK_SIZE):
                # Only nonempty chunks reach Base. Keep the accumulator live
                # until its last valid row, in the same FP32 reduction order.
                for row in range(live_rows, CHUNK_SIZE):
                    vstore(
                        out_q, row * out_q.physical_layout.stride[-2], zero, full_mask
                    )
                    vstore(
                        out_k, row * out_k.physical_layout.stride[-2], zero, full_mask
                    )
                    vstore(
                        out_g, row * out_g.physical_layout.stride[-2], zero, full_mask
                    )
                vmem_bar("vst_vld")
                last = (live_rows - 1) * out_g.physical_layout.stride[-2]
                corrected = vadd(vload(out_g, last), terminal, mask=full_mask)
                corrected = vadd(
                    corrected,
                    vmul(
                        vexp(last_gate, mask=full_mask),
                        vload(dgamma, 0),
                        mask=full_mask,
                    ),
                    mask=full_mask,
                )
                vstore(out_g, last, corrected, full_mask)
            else:
                vstore(self.terminal_sum, 0, terminal, full_mask)
            vmem_bar("vst_vld")
        # Full batches need the terminal correction only at token 63.
        # Keep the two FP32 additions in the same order as the masked path.
        if const_expr(full_chunk and rows != CHUNK_SIZE):
            if token_start + rows == CHUNK_SIZE:
                with vf(mode="simd"):
                    full = create_mask(pattern="all")
                    last = (rows - 1) * out_g.physical_layout.stride[-2]
                    corrected = vadd(
                        vload(out_g, last), vload(self.terminal_sum, 0), mask=full
                    )
                    corrected = vadd(
                        corrected,
                        vmul(
                            vexp(
                                vload(
                                    gamma, (rows - 1) * gamma.physical_layout.stride[-2]
                                ),
                                mask=full,
                            ),
                            vload(dgamma, 0),
                            mask=full,
                        ),
                        mask=full,
                    )
                    vstore(out_g, last, corrected, full)
                    vmem_bar("vst_vld")


class ValueBetaEpilogueVector:
    """Process both halves of the FP32 value gradient and BF16 output."""

    def __init__(self, shared: ChunkWorkspace):
        self.beta = shared.beta_values
        self.d_value = shared.value_gradient
        self.d_value_out = shared.value_output

    @jit
    def store_wy_rows(
        self,
        gm_d_value_out,
        d_value,
        row_tile,
        part,
        valid_rows,
        rows: Constexpr[int],
        retired_dr=None,
    ):
        # WY, Base and causal read the same resident activated beta.
        beta = self.beta.next_read()
        output = self.d_value_out.next_write()
        if const_expr(retired_dr is not None):
            # Only the V reduction needed dR. Use it until Base writes dQ,
            # leaving the V/K input slot independent of the public dV store.
            output = from_tensor(
                retired_dr, dtype=dtypes.bfloat16, layout=make_layout((rows, VALUE_DIM))
            )
        if valid_rows == CHUNK_SIZE:
            self._compute(beta, d_value, output, valid_rows, part * rows, True, rows)
        else:
            self._compute(beta, d_value, output, valid_rows, part * rows, False, rows)
        shape = (rows, VALUE_DIM)
        if const_expr(retired_dr is None):
            output = self.d_value_out.next_read()
        mem_copy(
            tile_slice(gm_d_value_out, shape, (row_tile, 0)),
            tile_slice(output, shape, (0, 0)),
        )

    @jit
    def process_chunk(
        self, gm_beta, gm_d_value, gm_d_value_out, chunk, valid_rows, cached_beta=None
    ):
        if const_expr(cached_beta is None):
            mem_copy(
                self.beta.next_write(), tile_slice(gm_beta, (CHUNK_SIZE,), (chunk,))
            )
        for row_half in range(get_subblock_id(), 2, get_subblock_dim()):
            row_tile = chunk * 2 + row_half
            source = tile_slice(gm_d_value, (CHUNK_SIZE // 2, VALUE_DIM), (row_tile, 0))
            destination = tile_slice(
                gm_d_value_out, (CHUNK_SIZE // 2, VALUE_DIM), (row_tile, 0)
            )
            mem_copy(
                tile_slice(
                    self.d_value.next_write(), (CHUNK_SIZE // 2, VALUE_DIM), (0, 0)
                ),
                source,
            )
            beta = cached_beta
            if const_expr(cached_beta is None):
                beta = self.beta.next_read()
            source_ub = self.d_value.next_read()
            output = self.d_value_out.next_write()
            start = row_half * (CHUNK_SIZE // 2)
            if valid_rows == CHUNK_SIZE:
                self._compute(beta, source_ub, output, valid_rows, start, True)
            else:
                self._compute(beta, source_ub, output, valid_rows, start, False)
            mem_copy(
                destination,
                tile_slice(
                    self.d_value_out.next_read(), (CHUNK_SIZE // 2, VALUE_DIM), (0, 0)
                ),
            )

    @jit
    def _compute(
        self,
        beta,
        d_value,
        output,
        valid_rows,
        row_start,
        full_chunk: Constexpr[bool],
        rows: Constexpr[int] = CHUNK_SIZE // 2,
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for token in drange(0, rows, 1, unroll=4):
                factor = vload_broadcast(beta, row_start + token)
                row_valid = full
                if const_expr(not full_chunk):
                    row_valid = vlts(
                        vdups(row_start + token, dtypes.int32, mask=full),
                        valid_rows,
                        mask=full,
                    )
                for half in range(2):
                    offset = token * VALUE_DIM + half * LANES
                    value = vmul(vload(d_value, offset), factor, mask=full)
                    if const_expr(not full_chunk):
                        value = vselect(value, zero, cond_mask=row_valid)
                    vstore_pack(
                        output,
                        offset,
                        vcast(value, dtypes.bfloat16, mask=full),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )


class BetaCombineVector:
    """Combine FP32 beta branches and round only for BF16 outputs."""

    def __init__(self, shared: ChunkWorkspace):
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
        panels=None,
        cached_beta=None,
        beta_diagonal=None,
        cube_beta: dtypes.int64 = 0,
        packed_output: Constexpr[bool] = False,
    ):
        beta = cached_beta
        pair = panels
        if const_expr(panels is None):
            mem_copy(
                self.beta.next_write(), tile_slice(gm_beta, (CHUNK_SIZE,), (chunk,))
            )
            mem_copy(
                self.d_beta_wy.next_write(),
                tile_slice(gm_d_beta_wy, (CHUNK_SIZE,), (chunk,)),
            )
            self._save_wy_gradient(self.d_beta_wy.next_read())
            mem_copy(
                self.d_beta_wy.next_write(),
                tile_slice(gm_d_beta_pair, (CHUNK_SIZE,), (chunk,)),
            )
            beta = self.beta.next_read()
            pair = self.d_beta_wy.next_read()
        if const_expr(gm_d_beta_out.dtype == dtypes.float32):
            output = self.beta_gradient_sum
        else:
            output = self.d_beta_out.next_write()
        if const_expr(beta_diagonal is not None) and cube_beta:
            self._combine_cube_beta(beta, beta_diagonal, output)
        else:
            self._combine_single_pair(
                beta,
                pair,
                output,
                valid_rows,
                fused,
                inverse_factor,
                panels is not None,
            )
        if const_expr(gm_d_beta_out.dtype != dtypes.float32):
            output = self.d_beta_out.next_read()
        target = tile_slice(gm_d_beta_out, (CHUNK_SIZE,), (chunk,))
        if const_expr(packed_output):
            mem_copy(target[:valid_rows,], output[:valid_rows,])
        else:
            mem_copy(target, output)

    @jit
    def _combine_cube_beta(self, beta, diagonal, output):
        # R_i = beta_i * (V_i - Ke_i @ H.T) - sum_{j<i} L_ij * R_j.
        # Thus <lambda_i, R_i> includes both WY and strict-lower terms
        # scaled by beta_i. Apply the sigmoid derivative without dividing.
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            b = vload(beta, 0)
            correction = vmul(b, vload(self.beta_gradient_sum, 0), mask=full)
            dot = vadd(vload(diagonal, 0), correction, mask=full)
            total = vmul(dot, vadds(vneg(b, mask=full), 1.0, mask=full), mask=full)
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

    @jit
    def _save_wy_gradient(self, d_beta_wy):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            vstore(self.beta_gradient_sum, 0, vload(d_beta_wy, 0), mask)
            vmem_bar("vst_vld")

    @jit
    def _combine_single_pair(
        self,
        beta,
        d_beta_pair,
        output,
        valid_rows,
        fused: dtypes.int64,
        inverse_factor: dtypes.float32,
        split_pair: Constexpr[bool] = False,
    ):
        # Runtime switches are resolved on the scalar side of the VF boundary.
        if fused:
            self._combine_single_pair_constexpr(
                beta,
                d_beta_pair,
                output,
                valid_rows,
                True,
                inverse_factor,
                split_pair,
            )
        else:
            self._combine_single_pair_constexpr(
                beta,
                d_beta_pair,
                output,
                valid_rows,
                False,
                inverse_factor,
                split_pair,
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
        split_pair: Constexpr[bool] = False,
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            pair = vload(d_beta_pair, 0)
            if const_expr(split_pair):
                # Preserve the original FP32 order: WY + (left + right).
                pair = vadd(pair, vload(d_beta_pair, CHUNK_SIZE), mask=full)
            total = vadd(vload(self.beta_gradient_sum, 0), pair, mask=full)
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
