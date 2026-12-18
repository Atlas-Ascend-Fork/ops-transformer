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
    PIPE,
    Buffer,
    Constexpr,
    MemLoc,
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
    vload,
    vload_broadcast,
    vload_unpack,
    vlog,
    vlts,
    vmaxs,
    vmem_bar,
    vmins,
    vmul,
    vmuls,
    vreduce_sum,
    vselect,
    vstore,
    vstore_first,
    vstore_pack,
    vsub,
)
from cannbotdsl.ops.sync import (
    vec_sync_all,
    vec_sync_notify,
    vec_sync_wait,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import tile_slice

_STAGE4_INPUT_MTE2_TO_V_EVENT = 1

if __package__:
    from .flash_kda_grad_buffer import (
        BF16_ELEMENT_BYTES,
        CHUNK_SIZE,
        D_HALF,
        FP32_ELEMENT_BYTES,
        GATE_BATCH_ROWS,
        GATE_SCALAR_TRANSFER_WIDTH,
        LANES,
        SUPPORTED_HEAD_DIM,
        VALUE_DIM,
        ChunkWorkspace,
        _sync_cube_vector_handoff,
        _full_token_tile,
        _grad_gm_to_ub_options,
        _load_zero_padded,
        _token_rows_tile,
    )
    from .flash_kda_grad_metadata import (
        MAX_AIC_CORES,
    )
else:
    from flash_kda_grad_buffer import (
        BF16_ELEMENT_BYTES,
        CHUNK_SIZE,
        D_HALF,
        FP32_ELEMENT_BYTES,
        GATE_BATCH_ROWS,
        GATE_SCALAR_TRANSFER_WIDTH,
        LANES,
        SUPPORTED_HEAD_DIM,
        VALUE_DIM,
        ChunkWorkspace,
        _sync_cube_vector_handoff,
        _full_token_tile,
        _grad_gm_to_ub_options,
        _load_zero_padded,
        _token_rows_tile,
    )
    from flash_kda_grad_metadata import (
        MAX_AIC_CORES,
    )


@jit
def _gate_parameter_row(dA, head):
    # Width 16 is the internal deterministic ABI marker; width 8 retains the
    # original ABI. Each AIV issues its atomic updates into its own row, so
    # there is a single producer per bin, across all chunks.
    if const_expr(dA.shape[1] == 2 * GATE_SCALAR_TRANSFER_WIDTH):
        heads = dA.shape[0] // (1 + 2 * get_block_num())
        return head + (1 + 2 * get_block_idx()) * heads
    return head


def _private_a6_gate_bins(dA):
    return dA.shape[1] == 2 * GATE_SCALAR_TRANSFER_WIDTH


def _allocate_staged_gate_bins():
    """Reserve the same leading UB addresses in the two chunk epochs."""
    return Buffer(
        MemLoc.UB,
        dtypes.float32,
        make_layout((1, SUPPORTED_HEAD_DIM + GATE_SCALAR_TRANSFER_WIDTH)),
    )


@jit
def _clear_staged_gate_bins(bins):
    with vf(mode="simd"):
        full = create_mask(pattern="all")
        zero = vdups(0.0, dtypes.float32, mask=full)
        vstore(bins, 0, zero, full)
        vstore(bins, D_HALF, zero, full)
        scalar, _ = update_mask(GATE_SCALAR_TRANSFER_WIDTH, elem_bits=32)
        vstore(bins, SUPPORTED_HEAD_DIM, zero, scalar)


@jit
def _accumulate_staged_gate_bins(
    bins, bias, alog, gm_dA, gm_dBias, head, has_bias, publish
):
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
        scalar, _ = update_mask(GATE_SCALAR_TRANSFER_WIDTH, elem_bits=32)
        vstore(
            bins,
            SUPPORTED_HEAD_DIM,
            vadd(vload(bins, SUPPORTED_HEAD_DIM), vload(alog, 0), mask=scalar),
            scalar,
        )
    if publish:
        row = _gate_parameter_row(gm_dA, head)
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
def _finish_a6_parameter_bins(dA, dBias, has_bias):
    # One AIV owns a complete 64-byte public-output block. Reduce and pack its
    # 16 heads locally, without publishing intermediate per-head sums to GM.
    writers = dtypes.int64(get_block_num())
    heads = dtypes.int64(dA.shape[0] // (1 + 2 * get_block_num()))
    partials = Buffer(MemLoc.UB, dtypes.float32, make_layout((MAX_AIC_CORES, 128)))
    # vload reads 64 lanes even though only the first eight are accumulated.
    alog_partials = Buffer(
        MemLoc.UB, dtypes.float32, make_layout((MAX_AIC_CORES + 7, 8))
    )
    total = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 128)))
    alog = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 8)))
    compact = Buffer(MemLoc.UB, dtypes.float32, make_layout((64,)))
    for start in range(get_block_idx() * 16, heads, get_block_num() * 16):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            vstore(compact, 0, vdups(0.0, dtypes.float32, mask=full), full)
        for lane in range(16):
            head = start + lane
            if head < heads:
                # A6 writes the first of the two ABI rows per block. Copy
                # the writer axis into UB in ascending order for the FP32 fold.
                first = heads + head
                stride = 2 * heads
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
def _finish_deterministic_gate_gradients(dA, dBias, fused_gate, has_bias):
    if const_expr(dA.shape[1] == 2 * GATE_SCALAR_TRANSFER_WIDTH):
        _sync_cube_vector_handoff(0, grid=True, reset_sync_id=True)
        if fused_gate:
            if const_expr(_private_a6_gate_bins(dA)):
                _finish_a6_parameter_bins(dA, dBias, has_bias)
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
    has_dht: dtypes.int64,
    staged: Constexpr[bool] = False,
):
    # Each reverse owner now initializes absent terminal gradients in UB.
    # Clear the gate parameter gradients before accumulating them. Constructing ChunkGradientVector
    # here carries all of its channels through the following recurrent scan.
    # A single plain buffer also gives each head exactly one AIV writer.
    if fused_gate:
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
        fixed_tail_rows: Constexpr[bool] = False,
        rows: Constexpr[int] = CHUNK_SIZE // 2,
        column_limit: dtypes.int64 = CHUNK_SIZE,
    ):
        """Stage valid rows through UB, preserving strides and zeroing the tail."""
        if const_expr(gm_source.dtype == dtypes.bfloat16):
            write = from_tensor(
                self.value_output.next_write(), layout=make_layout((rows, width))
            )
            if const_expr(fixed_tail_rows):
                self._load_stage4_input_rows(
                    write, gm_source, source_row, width, valid_rows
                )
            else:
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
    def _load_stage4_input_rows(
        self, write, gm_source, source_row, width: Constexpr[int], valid_rows
    ):
        rows = write.shape[0]
        if valid_rows > 0:
            if const_expr(gm_source.rank == 4):
                window = gm_source[
                    None, None, source_row : source_row + valid_rows, None
                ]
            else:
                window = gm_source[source_row : source_row + valid_rows, None]
            source = tile_slice(window, (rows, width), (0, 0))
            mem_copy(write[:valid_rows, None], source[:valid_rows, None])
        if valid_rows < rows:
            if valid_rows > 0:
                vec_sync_notify(PIPE.MTE2, PIPE.V, _STAGE4_INPUT_MTE2_TO_V_EVENT)
                vec_sync_wait(PIPE.MTE2, PIPE.V, _STAGE4_INPUT_MTE2_TO_V_EVENT)
            with vf(mode="simd"):
                for col in range(0, width, LANES):
                    mask, _ = update_mask(min(LANES, width - col), elem_bits=16)
                    zero = vdups(0.0, dtypes.bfloat16, mask=mask)
                    for row in range(valid_rows, rows):
                        vstore(write, row * width + col, zero, mask)
                vmem_bar("vst_vld")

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
    ):
        parameter_row = _gate_parameter_row(gm_public_dA, value_head)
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
    def gate_resident_chunk(
        self, gm_raw, gm_bias, gm_out, row, head, alog, has_bias, softplus, lower_bound
    ):
        """Process both gate halves after the causal pass releases the full BF16 tile."""
        shape = (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
        # The upper 32 KiB still hold the FP32 base. The lower 32 KiB
        # can hold a full BF16 raw gate and its distinct BF16 gradient.
        scratch = self.value_gradient.next_write()
        raw = from_tensor(scratch, dtype=dtypes.bfloat16, layout=make_layout(shape))
        out = from_tensor(
            scratch,
            dtype=dtypes.bfloat16,
            offset=CHUNK_SIZE * SUPPORTED_HEAD_DIM * BF16_ELEMENT_BYTES,
            layout=make_layout(shape),
        )
        mem_copy(raw, _full_token_tile(gm_raw, row, SUPPORTED_HEAD_DIM))
        bias = self.fp32_rows[2]
        if has_bias:
            mem_copy(bias, tile_slice(gm_bias, (1, SUPPORTED_HEAD_DIM), (head, 0)))
        else:
            self._zero_fp32_row(bias, SUPPORTED_HEAD_DIM)
        base = tile_slice(self.value_gradient.next_read(), shape, (1, 0))
        for half in range(2):
            if softplus:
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
                self._compute_gate_batch_constexpr(
                    base,
                    self.causal_gates,
                    raw,
                    bias,
                    out,
                    alog,
                    True,
                    False,
                    lower_bound,
                    resident_half=half,
                )
        mem_copy(_full_token_tile(gm_out, row, SUPPORTED_HEAD_DIM), out)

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
            if const_expr(fused):
                bias_lane = vload(bias, feature_start)
                one = vdups(1.0, dtypes.float32, mask=mask)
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
        # Preserve the initial zero addition on the single-contributor
        # path. Grouped inputs already include this addition.
        rows = self.head_batch_rows
        if const_expr(live_rows is not None):
            rows = live_rows
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=mask)
            for row in range(rows):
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
                if const_expr(accumulated):
                    k0 = vload(key_pair, left)
                elif const_expr(self.fuse_base):
                    k0 = vadd(zero, vload(key_pair, left), mask=mask)
                else:
                    k0 = vadd(
                        zero,
                        vadd(vload(key_base, offset), vload(key_pair, left), mask=mask),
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
                kout0 = k0
                kout1 = k1
                if const_expr(use_l2norm):
                    qscale = vload_broadcast(query_rstd, row * 8)
                    kscale = vload_broadcast(key_rstd, row * 8)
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
                    kn0 = vcast(
                        vload_unpack(
                            key_norm, offset, unpack_mode=UnpackMode.B16_TO_B32
                        ),
                        dtypes.float32,
                        mask=mask,
                    )
                    kn1 = vcast(
                        vload_unpack(
                            key_norm, offset + D_HALF, unpack_mode=UnpackMode.B16_TO_B32
                        ),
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
    ):
        # Retained panels are always complete. GM outputs may have a
        # partial final batch or multiple ordered GQA contributions.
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
        rstd_layout = make_layout((batch_rows, 8))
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
        if const_expr(selected_half is not None):
            begin, end, step = selected_half, selected_half + 1, 1
        for owner in range(begin, end, step):
            row_half = owner % 2
            group = owner // 2
            first_row = row_half * (CHUNK_SIZE // 2) + group * batch_rows
            rows = batch_rows
            if const_expr(not resident_pair and not resident_base):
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
                q_rstd_tile = tile_slice(query_rstd, (batch_rows, 1), (0, 0))
                k_rstd_tile = tile_slice(key_rstd, (batch_rows, 1), (0, 0))
                if use_l2norm:
                    mem_copy(
                        q_rstd_tile[:rows, None],
                        _token_rows_tile(
                            gm_q_rstd[effective_batch, effective_head, None, None],
                            effective_row,
                            batch_rows,
                            1,
                        )[:rows, None],
                    )
                    mem_copy(
                        k_rstd_tile[:rows, None],
                        _token_rows_tile(
                            gm_k_rstd[effective_batch, effective_head, None, None],
                            effective_row,
                            batch_rows,
                            1,
                        )[:rows, None],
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
        self.resident_dkg = resident_dkg
        self.batch_rows = 16
        self.batch_float = shared.value_gradient
        self.batch_low = shared.value_output
        self.last_gamma, self.dgamma = shared.fp32_rows[4:6]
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
    ):
        # WY has consumed dBetaV. Its 32 KiB can now hold both complete
        # BF16 input tiles. The other half keeps exp(gamma) until each
        # element is replaced by the FP32 gate base.
        shape = (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
        pool = self.batch_float.next_write()
        inputs = from_tensor(
            pool,
            dtype=dtypes.bfloat16,
            layout=make_layout((2 * CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
        )
        qg = tile_slice(inputs, shape, (0, 0))
        kg = tile_slice(inputs, shape, (1, 0))
        mem_copy(qg, tile_slice(gm_qg, shape, (chunk, 0)))
        mem_copy(kg, tile_slice(gm_kg, shape, (chunk, 0)))
        gate = tile_slice(pool, shape, (1, 0))
        beta = self.beta.next_read()
        panel = (CHUNK_SIZE, LANES)
        for col in range(get_subblock_id(), 2, get_subblock_dim()):
            cached_exp = tile_slice(gate, panel, (0, col))
            self._compute_batch(
                tile_slice(cached_key, panel, (0, col)),
                tile_slice(qg, panel, (0, col)),
                tile_slice(kg, panel, (0, col)),
                tile_slice(cached_gamma, panel, (0, col)),
                tile_slice(cached_dkbeta, panel, (0, col)),
                tile_slice(dqg, panel, (0, col)),
                tile_slice(self.resident_dkg, panel, (0, col)),
                beta,
                tile_slice(cached_gamma, (1, LANES), (length - 1, col)),
                tile_slice(dgamma, (1, LANES), (0, col)),
                0,
                length,
                tile_slice(out_q, panel, (0, col)),
                tile_slice(out_k, panel, (0, col)),
                cached_exp,
                CHUNK_SIZE,
                full_chunk=True,
                cached_exp=cached_exp,
            )
        if length != CHUNK_SIZE or not keep_gate:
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
            if const_expr(not full_chunk):
                last_gradient = vload(dgamma, 0)
            for row in range(live_rows):
                token = token_start + row
                offset = row * qg.physical_layout.stride[-2]
                if const_expr(not full_chunk):
                    row_valid = vlts(
                        vdups(token, dtypes.int32, mask=full_mask),
                        length,
                        mask=full_mask,
                    )
                    zero_terminal = terminal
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
                key_exp_gk = vmul(exp_gk, key_f32, mask=full_mask)
                beta_dkbeta = vmul(beta_lane, dkbeta_lane, mask=full_mask)
                kg_dkg = vmul(kg_f32, dkg_lane, mask=full_mask)
                relative_decay = vexp(
                    vsub(last_gate, gk_lane, mask=full_mask),
                    mask=full_mask,
                )
                qgrad = vmul(exp_gk, dqg_lane, mask=full_mask)
                kgrad = vadd(
                    vmul(exp_gk, beta_dkbeta, mask=full_mask),
                    vmul(relative_decay, dkg_lane, mask=full_mask),
                    mask=full_mask,
                )
                ggrad = vsub(
                    vadd(
                        vmul(qg_f32, dqg_lane, mask=full_mask),
                        vmul(key_exp_gk, beta_dkbeta, mask=full_mask),
                        mask=full_mask,
                    ),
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
        self, gm_d_value_out, d_value, row_tile, part, valid_rows, rows: Constexpr[int]
    ):
        # WY, Base and causal read the same resident activated beta.
        beta = self.beta.next_read()
        output = self.d_value_out.next_write()
        if valid_rows == CHUNK_SIZE:
            self._compute(beta, d_value, output, valid_rows, part * rows, True, rows)
        else:
            self._compute(beta, d_value, output, valid_rows, part * rows, False, rows)
        shape = (rows, VALUE_DIM)
        mem_copy(
            tile_slice(gm_d_value_out, shape, (row_tile, 0)),
            tile_slice(self.d_value_out.next_read(), shape, (0, 0)),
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
            if const_expr(not full_chunk):
                zero = vdups(0.0, dtypes.float32, mask=full)
            for token in range(rows):
                factor = vload_broadcast(beta, row_start + token)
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
        mem_copy(
            tile_slice(gm_d_beta_out, (CHUNK_SIZE,), (chunk,)),
            output,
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
