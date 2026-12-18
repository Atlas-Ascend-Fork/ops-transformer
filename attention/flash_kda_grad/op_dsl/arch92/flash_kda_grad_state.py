# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Recurrent-state backward and its shared Cube/Vector implementations."""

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
from cannbotdsl.lang.control_flow import range as drange
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_subblock_dim, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.sync import PIPE, vec_sync_all, vec_sync_notify, vec_sync_wait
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
    vload_unpack,
    vlts,
    vmadd,
    vmem_bar,
    vmul,
    vmuls,
    vpack,
    vreinterpret,
    vreinterpret_lanes,
    vselect,
    vstore,
    vstore_pack,
    vstore_strided,
    vsub,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import tile_slice

if __package__:
    from .flash_kda_grad_buffer import (
        StateMatmulResources,
        CHUNK_SIZE,
        CUBE_TILE_ROWS,
        D_HALF,
        KEY_DIM,
        LANES,
        NZ_BLOCK_WIDTH,
        SUPPORTED_HEAD_DIM,
        VALUE_DIM,
        _FixedScratchSlot,
        _MatrixSlotView,
        _cube_ring,
        _full_token_tile,
        _load_zero_padded,
        _sync_cube_vector_handoff,
        _tnd_chunk_index,
        _token_rows_tile,
    )
    from . import flash_kda_grad_metadata as _metadata
else:
    from flash_kda_grad_buffer import (
        StateMatmulResources,
        CHUNK_SIZE,
        CUBE_TILE_ROWS,
        D_HALF,
        KEY_DIM,
        LANES,
        NZ_BLOCK_WIDTH,
        SUPPORTED_HEAD_DIM,
        VALUE_DIM,
        _FixedScratchSlot,
        _MatrixSlotView,
        _cube_ring,
        _full_token_tile,
        _load_zero_padded,
        _sync_cube_vector_handoff,
        _tnd_chunk_index,
        _token_rows_tile,
    )
    import flash_kda_grad_metadata as _metadata


# Recurrent-state implementations used by scheduling templates
# ---------------------------------------------------------------------------


@jit
def _cast_state_operand_nd(source, destination):
    with vf(mode="simd"):
        full = create_mask(pattern="all")
        for row in range(source.shape[-2]):
            for column in range(0, source.shape[-1], D_HALF):
                source_offset = row * source.physical_layout.stride[0] + column
                destination_offset = (
                    row * destination.physical_layout.stride[0] + column
                )
                value = vcast(
                    vload(source, source_offset),
                    dtypes.bfloat16,
                    mask=full,
                    rounding=RoundingMode.RN,
                )
                vstore_pack(
                    destination,
                    destination_offset,
                    value,
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )


class BackwardCastVector:
    """Round FP32 matrix operands to BF16 before Cube products.

    rows=1 supports scalar row transfers. The batched specialization uses
    rows=16 to amortize DMA without changing casts.
    """

    def __init__(
        self,
        width: int,
        rows: int = 1,
        stage_fp32: bool = True,
        split_output: bool = True,
    ):
        self.width = width
        self.rows = rows
        self.source = None
        if stage_fp32:
            self.source = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((rows, width)), depth=1
            )
        low_storage = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout(((2 if split_output else 1) * rows, width)),
            depth=1,
        ).next_write()
        self.destination = _FixedScratchSlot(low_storage[:rows, None])
        self.residual_destination = (
            _FixedScratchSlot(low_storage[rows : 2 * rows, None])
            if split_output
            else None
        )

    @jit
    def run(self, gm_source, gm_destination, resident_source=None):
        if const_expr(gm_source.dtype == dtypes.bfloat16):
            # Keep a private, contiguous Cube operand even when the saved
            # forward cache is a strided view. Batch the identity copy without
            # promoting or rounding BF16, using the same slot for both DMAs.
            if gm_source.shape[-2] % self.rows == 0:
                for group in range(
                    get_subblock_id(),
                    gm_source.shape[-2] // self.rows,
                    get_subblock_dim(),
                ):
                    mem_copy(
                        self.destination.next_write(),
                        tile_slice(gm_source, (self.rows, self.width), (group, 0)),
                    )
                    mem_copy(
                        tile_slice(gm_destination, (self.rows, self.width), (group, 0)),
                        self.destination.next_read(),
                    )
            else:
                for row in range(
                    get_subblock_id(), gm_source.shape[-2], get_subblock_dim()
                ):
                    low = tile_slice(
                        self.destination.next_write(), (1, self.width), (0, 0)
                    )
                    mem_copy(low, tile_slice(gm_source, (1, self.width), (row, 0)))
                    mem_copy(
                        tile_slice(gm_destination, (1, self.width), (row, 0)),
                        tile_slice(
                            self.destination.next_read(), (1, self.width), (0, 0)
                        ),
                    )
        elif self.rows > 1 and gm_source.shape[-2] % self.rows == 0:
            for group in range(
                get_subblock_id(), gm_source.shape[-2] // self.rows, get_subblock_dim()
            ):
                if const_expr(self.source is None):
                    # The FP32 resident is the DMA destination and cast input;
                    # no temporary source or UB-to-resident copy is needed.
                    source_read = tile_slice(
                        resident_source, (self.rows, self.width), (group, 0)
                    )
                    mem_copy(
                        source_read,
                        tile_slice(gm_source, (self.rows, self.width), (group, 0)),
                    )
                else:
                    mem_copy(
                        self.source.next_write(),
                        tile_slice(gm_source, (self.rows, self.width), (group, 0)),
                    )
                    source_read = self.source.next_read()
                    if const_expr(resident_source is not None):
                        mem_copy(
                            tile_slice(
                                resident_source, (self.rows, self.width), (group, 0)
                            ),
                            source_read,
                        )
                self._cast(source_read, self.destination.next_write())
                mem_copy(
                    tile_slice(gm_destination, (self.rows, self.width), (group, 0)),
                    self.destination.next_read(),
                )
        else:
            for row in range(
                get_subblock_id(), gm_source.shape[-2], get_subblock_dim()
            ):
                if const_expr(self.source is None):
                    source_read = tile_slice(resident_source, (1, self.width), (row, 0))
                    mem_copy(
                        source_read, tile_slice(gm_source, (1, self.width), (row, 0))
                    )
                else:
                    mem_copy(
                        tile_slice(self.source.next_write(), (1, self.width), (0, 0)),
                        tile_slice(gm_source, (1, self.width), (row, 0)),
                    )
                    source_read = tile_slice(
                        self.source.next_read(), (1, self.width), (0, 0)
                    )
                    if const_expr(resident_source is not None):
                        mem_copy(
                            tile_slice(resident_source, (1, self.width), (row, 0)),
                            source_read,
                        )
                self._cast(
                    source_read,
                    tile_slice(self.destination.next_write(), (1, self.width), (0, 0)),
                )
                mem_copy(
                    tile_slice(gm_destination, (1, self.width), (row, 0)),
                    tile_slice(self.destination.next_read(), (1, self.width), (0, 0)),
                )

    @jit
    def run_split(self, gm_source, gm_high, gm_residual):
        if self.rows > 1 and gm_source.shape[-2] % self.rows == 0:
            for group in range(
                get_subblock_id(), gm_source.shape[-2] // self.rows, get_subblock_dim()
            ):
                mem_copy(
                    self.source.next_write(),
                    tile_slice(gm_source, (self.rows, self.width), (group, 0)),
                )
                self._split(
                    self.source.next_read(),
                    self.destination.next_write(),
                    self.residual_destination.next_write(),
                )
                mem_copy(
                    tile_slice(gm_high, (self.rows, self.width), (group, 0)),
                    self.destination.next_read(),
                )
                mem_copy(
                    tile_slice(gm_residual, (self.rows, self.width), (group, 0)),
                    self.residual_destination.next_read(),
                )
        else:
            for row in range(
                get_subblock_id(), gm_source.shape[-2], get_subblock_dim()
            ):
                mem_copy(
                    tile_slice(self.source.next_write(), (1, self.width), (0, 0)),
                    tile_slice(gm_source, (1, self.width), (row, 0)),
                )
                self._split(
                    tile_slice(self.source.next_read(), (1, self.width), (0, 0)),
                    tile_slice(self.destination.next_write(), (1, self.width), (0, 0)),
                    tile_slice(
                        self.residual_destination.next_write(), (1, self.width), (0, 0)
                    ),
                )
                mem_copy(
                    tile_slice(gm_high, (1, self.width), (row, 0)),
                    tile_slice(self.destination.next_read(), (1, self.width), (0, 0)),
                )
                mem_copy(
                    tile_slice(gm_residual, (1, self.width), (row, 0)),
                    tile_slice(
                        self.residual_destination.next_read(), (1, self.width), (0, 0)
                    ),
                )

    @jit
    def _cast(self, source, destination):
        _cast_state_operand_nd(source, destination)

    @jit
    def _split(self, source, high_destination, residual_destination):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for row in range(source.shape[-2]):
                for half in range(self.width // D_HALF):
                    source_offset = (
                        row * source.physical_layout.stride[0] + half * D_HALF
                    )
                    high_offset = (
                        row * high_destination.physical_layout.stride[0] + half * D_HALF
                    )
                    residual_offset = (
                        row * residual_destination.physical_layout.stride[0]
                        + half * D_HALF
                    )
                    source_value = vload(source, source_offset)
                    high = vcast(source_value, dtypes.bfloat16, mask=full)
                    restored = vcast(high, dtypes.float32, mask=full)
                    residual = vcast(
                        vsub(source_value, restored, mask=full),
                        dtypes.bfloat16,
                        mask=full,
                    )
                    vstore_pack(
                        high_destination,
                        high_offset,
                        high,
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    vstore_pack(
                        residual_destination,
                        residual_offset,
                        residual,
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )


class _StateUpdate:
    """Identical recurrent-state update used by both scheduling templates."""

    @jit
    def prepare_state_update(self):
        """Decay and output-state addition need no dR.T @ W result."""
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            for key in range(0, KEY_DIM, D_HALF):
                decay = vexp(vload(self.gate_last, key), mask=mask)
                for value in drange(self.live_rows):
                    offset = value * self.state_gradient.physical_layout.stride[0] + key
                    state = vmul(vload(self.state_gradient, offset), decay, mask=mask)
                    output = vmuls(
                        vload(self.output_state_gradient, offset), self.scale, mask=mask
                    )
                    vstore(
                        self.state_gradient,
                        offset,
                        vadd(state, output, mask=mask),
                        mask,
                    )
            vmem_bar("vst_vld")

    @jit
    def finish_state_update(self, contribution):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            for offset in range(0, self.live_rows * KEY_DIM, D_HALF):
                value = vsub(
                    vload(self.state_gradient, offset),
                    vload(contribution, offset),
                    mask=mask,
                )
                vstore(self.state_gradient, offset, value, mask)
            vmem_bar("vst_vld")


class StagedStateBackward(_StateUpdate):
    """Keep a value shard of FP32 dH resident throughout the reverse scan."""

    def __init__(
        self,
        scale,
        value_shard_rows,
        result_buffer=None,
        shared_vector=None,
        shared_operand=None,
    ):
        self.scale = scale
        self.value_parts = VALUE_DIM // value_shard_rows
        self.live_rows = value_shard_rows
        self.cube_rows = max(CUBE_TILE_ROWS, value_shard_rows)
        self.aiv_rows = self.cube_rows
        # State is sharded by value; token-major dR is sharded by token.
        # Cube/FIXP changes ownership at the two products without a VF transpose.
        self.value_rows = value_shard_rows
        resources = StateMatmulResources(value_shard_rows, operand_l1=shared_operand)
        self.d_v_new_state_matmul = StatePipelineMatmul(
            value_shard_rows, True, resources
        )
        self.d_state_value_matmul = StatePipelineMatmul(
            value_shard_rows, False, resources
        )
        self.state_gradient = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((self.aiv_rows, KEY_DIM))
        )
        self.output_state_gradient = result_buffer
        if result_buffer is None:
            self.output_state_gradient = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((self.aiv_rows, KEY_DIM))
            )
        self.shared_vector = shared_vector
        self.direct_reverse = result_buffer is not None
        self.gate_last = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, KEY_DIM)))

    @jit
    def _load_terminal_state(self, terminal, has_dht):
        destination = tile_slice(self.state_gradient, (self.live_rows, KEY_DIM), (0, 0))
        if has_dht:
            mem_copy(destination, terminal)
        else:
            # Each reverse owner initializes its own value shard. It never
            # reads a dht row that another core still needs to clear.
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                zero = vdups(0.0, dtypes.float32, mask=full)
                for offset in range(0, self.live_rows * KEY_DIM, D_HALF):
                    vstore(destination, offset, zero, full)

    @jit
    def _load_full_reverse_do(self, do_l1, source, start, value_part):
        mem_copy(
            do_l1.next_write(),
            _token_rows_tile(source, start, CHUNK_SIZE, self.value_rows, value_part),
        )

    @jit
    def run(
        self,
        gm_kg,
        gm_w,
        gm_g_cumsum,
        gm_d_v_new,
        gm_final_state_gradient,
        gm_task_metadata,
        gm_sequence_lengths,
        gm_state_gradients,
        gm_dh0,
        gm_Aqk,
        gm_output_gradient,
        gm_masked_aqk,
        gm_masked_output_gradient,
        gm_masked_kg,
        gm_masked_w,
        gm_masked_qg,
        gm_state_high,
        padded_layout: dtypes.int64,
        task_count: dtypes.int64,
        write_dh0: dtypes.int64,
        selected_task=None,
        selected_chunk=None,
        gm_qg=None,
        has_dht: dtypes.int64 = 1,
        task_context=None,
        window=None,
        scan_outputs=None,
    ):
        # In either schedule the owner has an independent FIXPIPE slot.
        # A complete chunk can overlap QTerm and the Kg/W prefetch.
        reorder_full_chunk = self.direct_reverse and gm_qg is not None
        vector = self.shared_vector
        if const_expr(vector is None):
            vector = StateGradientVector(window_rows=CHUNK_SIZE)
        state_high_ub = None
        if const_expr(self.direct_reverse):
            state_high_ub = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((self.live_rows, KEY_DIM)),
                depth=1,
                data_format="nz",
                physical_layout=make_layout(
                    (KEY_DIM // 16, self.live_rows // 16, 16, 16),
                    stride=(self.live_rows * 16 + 16, 256, 16, 1),
                ),
            )
        else:
            state_high_ub = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((self.live_rows, KEY_DIM)),
                depth=1,
            )
        aqk_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        )
        do_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, self.value_rows)),
            depth=1,
        )
        aqk_l0a = _cube_ring(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, CHUNK_SIZE)),
            depth=1,
        )
        do_l0b = _cube_ring(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((self.value_rows, CHUNK_SIZE)),
            depth=1,
        )
        value_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, self.value_rows)),
            depth=1,
        )

        if const_expr(selected_task is None):
            begin, end, step = _metadata._staged_reverse_loop_bounds(
                task_count, self.value_parts
            )
        else:
            begin, end, step = 0, self.value_parts, 1
        for owner in range(begin, end, step):
            if const_expr(selected_task is None):
                task, value_part = _metadata._staged_reverse_owner(
                    owner, self.value_parts
                )
            else:
                task, value_part = selected_task, owner
            if const_expr(window is not None):
                task = task + window[0]
            value_tile = value_part
            if const_expr(task_context is None):
                context = _metadata._task_info(
                    gm_task_metadata, gm_sequence_lengths, task
                )
            else:
                context = task_context
            (
                seq_idx,
                compact_token_start,
                first_chunk,
                chunks,
                seq_len,
                value_head,
                flat_chunk_start,
            ) = context
            state_rows = tile_slice(
                self.state_gradient, (self.live_rows, KEY_DIM), (0, 0)
            )
            terminal = tile_slice(
                gm_final_state_gradient[seq_idx, value_head, None, None],
                (self.live_rows, KEY_DIM),
                (value_tile, 0),
            )
            first = dtypes.int64(0)
            end_chunk = chunks
            first_slot = flat_chunk_start + task
            if const_expr(window is not None):
                first_slot = _metadata._staged_slot_base(task, flat_chunk_start, window)
                if window[4] > 0:
                    first = window[2]
                    end_chunk = window[3]
            if const_expr(selected_task is not None):
                first = selected_chunk
                end_chunk = min(chunks, selected_chunk + 1)
                first_slot = get_block_idx() - selected_chunk
            initial_state_gradient = gm_dh0[seq_idx, value_head, None, None]
            if end_chunk < chunks:
                # Internal window boundaries always carry FP32 dH, even
                # when the caller did not request the final dh0 output.
                mem_copy(
                    state_rows,
                    tile_slice(
                        initial_state_gradient,
                        (self.live_rows, KEY_DIM),
                        (value_tile, 0),
                    ),
                )
            else:
                self._load_terminal_state(terminal, has_dht)
            storage_batch = seq_idx
            source_token_start = 0
            if not padded_layout:
                storage_batch = 0
                source_token_start = compact_token_start
            kg_source = gm_kg[storage_batch, value_head, None, None]
            w_source = gm_w[storage_batch, value_head, None, None]
            gate_source = gm_g_cumsum[storage_batch, value_head, None, None]
            d_v_new_destination = gm_d_v_new[0, 0, None, None]
            output_state_gradient_rows = tile_slice(
                self.output_state_gradient, (self.live_rows, KEY_DIM), (0, 0)
            )
            for reverse_index in range(end_chunk - first):
                chunk = end_chunk - reverse_index - 1
                gradient_slot = first_slot + chunk
                valid_rows = seq_len - chunk * CHUNK_SIZE
                if valid_rows > CHUNK_SIZE:
                    valid_rows = CHUNK_SIZE
                source_row_start = source_token_start + chunk * CHUNK_SIZE
                compact_row_start = gradient_slot * CHUNK_SIZE
                state_slot = 2 * gradient_slot + 1
                if const_expr(window is not None and reorder_full_chunk):
                    # Staged reverse keeps QTerm in UB, leaving one dH per slot.
                    state_slot = gradient_slot
                current_state_tile = tile_slice(
                    gm_state_gradients,
                    (self.live_rows, KEY_DIM),
                    (state_slot * (VALUE_DIM // self.live_rows) + value_tile, 0),
                )
                if const_expr(scan_outputs is not None):
                    current_state_tile = scan_outputs[1]
                mem_copy(
                    current_state_tile,
                    tile_slice(self.state_gradient, (self.live_rows, KEY_DIM), (0, 0)),
                )
                matrix_batch = dtypes.int64(storage_batch)
                matrix_row = source_row_start
                matrix_source = gm_Aqk[matrix_batch, value_head, None, None]
                output_source = gm_output_gradient[
                    storage_batch, value_head, None, None
                ]
                direct = 0
                if (
                    valid_rows == CHUNK_SIZE
                    and kg_source.physical_layout.stride[-1] == 1
                    and w_source.physical_layout.stride[-1] == 1
                    and matrix_source.physical_layout.stride[-1] == 1
                    and output_source.physical_layout.stride[-1] == 1
                ):
                    direct = 1
                kg_tile = tile_slice(
                    gm_masked_kg, (CHUNK_SIZE, KEY_DIM), (get_block_idx(), 0)
                )
                w_tile = tile_slice(
                    gm_masked_w, (CHUNK_SIZE, KEY_DIM), (get_block_idx(), 0)
                )
                aqk_tile = tile_slice(
                    gm_masked_aqk, (CHUNK_SIZE, CHUNK_SIZE), (get_block_idx(), 0)
                )
                do_tile = tile_slice(
                    gm_masked_output_gradient,
                    (CHUNK_SIZE, VALUE_DIM),
                    (get_block_idx(), 0),
                )
                if const_expr(gm_qg is not None):
                    if gm_qg.physical_layout.stride[-1] != 1:
                        direct = 0
                window_rows = CHUNK_SIZE
                row = 0
                valid = max(0, min(window_rows, valid_rows - row))
                if direct == 0:
                    vector.copy_window(
                        kg_source,
                        source_row_start + row,
                        kg_tile,
                        row,
                        valid,
                        KEY_DIM,
                        False,
                    )
                    vector.copy_window(
                        w_source,
                        source_row_start + row,
                        w_tile,
                        row,
                        valid,
                        KEY_DIM,
                        False,
                    )
                    vector.copy_window(
                        matrix_source,
                        matrix_row + row,
                        aqk_tile,
                        row,
                        valid,
                        CHUNK_SIZE,
                        False,
                        column_limit=valid_rows,
                    )
                    vector.copy_window(
                        output_source,
                        source_row_start + row,
                        do_tile,
                        row,
                        valid,
                        KEY_DIM,
                        False,
                    )
                    _sync_cube_vector_handoff(0)
                # With gm_qg both schedules form QTerm from the loaded dO shard.
                output_state_gradient_tile = current_state_tile
                if const_expr(not reorder_full_chunk):
                    output_state_gradient_tile = tile_slice(
                        gm_state_gradients,
                        (self.live_rows, KEY_DIM),
                        (
                            (2 * gradient_slot) * (VALUE_DIM // self.live_rows)
                            + value_tile,
                            0,
                        ),
                    )
                if const_expr(gm_qg is None):
                    mem_copy(output_state_gradient_rows, output_state_gradient_tile)
                mem_copy(
                    self.gate_last,
                    tile_slice(
                        gate_source,
                        (1, KEY_DIM),
                        (source_row_start + valid_rows - 1, 0),
                    ),
                )
                early_qterm = 0
                if const_expr(reorder_full_chunk):
                    early_qterm = direct
                product = self.d_v_new_state_matmul
                state_product = self.d_state_value_matmul
                if const_expr(self.direct_reverse):
                    _cast_reverse_state_nz(
                        tile_slice(
                            self.state_gradient, (self.live_rows, KEY_DIM), (0, 0)
                        ),
                        state_high_ub.next_write(),
                    )
                    mem_copy(
                        product.operand_l1.next_write()[: self.live_rows, None],
                        state_high_ub.next_read(),
                    )
                    if const_expr(reorder_full_chunk):
                        if early_qterm:
                            self._load_full_reverse_do(
                                do_l1, output_source, source_row_start, value_part
                            )
                            qg_source = gm_qg[storage_batch, value_head, None, None]
                            mem_copy(
                                state_product.token_gm_l1.next_write(),
                                _full_token_tile(qg_source, source_row_start, KEY_DIM),
                            )
                            qterm = state_product._matmul(
                                do_l1.next_read(),
                                state_product.token_gm_l1.next_read(),
                            )
                            mem_copy(
                                product.token_gm_l1.next_write(),
                                _full_token_tile(kg_source, source_row_start, KEY_DIM),
                            )
                            mem_copy(output_state_gradient_rows, qterm)
                            # QTerm and the packed dH have separate FIXPIPE
                            # and L1 events. Cube can consume BF16 dH while
                            # the vector owner updates the live FP32 state.
                            self.prepare_state_update()
                else:
                    state_high = tile_slice(
                        gm_state_high, (VALUE_DIM, KEY_DIM), (get_block_idx(), 0)
                    )[: self.live_rows, None]
                    _cast_state_operand_nd(
                        tile_slice(
                            self.state_gradient, (self.live_rows, KEY_DIM), (0, 0)
                        ),
                        state_high_ub.next_write(),
                    )
                    mem_copy(state_high, state_high_ub.next_read())
                    _sync_cube_vector_handoff(0)
                    mem_copy(
                        product.operand_l1.next_write()[: self.live_rows, None],
                        state_high,
                    )
                if direct == 1:
                    if early_qterm == 0:
                        mem_copy(
                            product.token_gm_l1.next_write(),
                            _full_token_tile(kg_source, source_row_start, KEY_DIM),
                        )
                else:
                    mem_copy(product.token_gm_l1.next_write(), kg_tile)
                # Keep the two dependent products in the A6 operand shapes
                # already used by the original reverse scan. L0 stays packed:
                # no partial K=192 concatenation and no enlarged L0B view.
                mem_copy(product.left_l0a.next_write(), product.token_gm_l1.next_read())
                mem_copy(
                    product.right_l0b.next_write(),
                    tile_slice(
                        product.operand_l1.next_read(), product.operand_shape, (0, 0)
                    ),
                )
                total = product.result_l0c.next_write()
                matmul(
                    total,
                    product.left_l0a.next_read(),
                    product.right_l0b.next_read(),
                    init=True,
                )
                if const_expr(reorder_full_chunk):
                    if early_qterm:
                        # Kg is in L0A. Prefetch W while the first dR MMAD runs.
                        mem_copy(
                            state_product.token_gm_l1.next_write(),
                            _full_token_tile(w_source, source_row_start, KEY_DIM),
                        )
                if direct == 1:
                    mem_copy(
                        aqk_l1.next_write(),
                        _full_token_tile(matrix_source, matrix_row, CHUNK_SIZE),
                    )
                else:
                    mem_copy(aqk_l1.next_write(), aqk_tile)
                if direct == 1:
                    if early_qterm == 0:
                        self._load_full_reverse_do(
                            do_l1, output_source, source_row_start, value_part
                        )
                else:
                    mem_copy(
                        do_l1.next_write(),
                        tile_slice(
                            do_tile, (CHUNK_SIZE, self.value_rows), (0, value_part)
                        ),
                    )
                mem_copy(aqk_l0a.next_write(), aqk_l1.next_read().permute((1, 0)))
                mem_copy(do_l0b.next_write(), do_l1.next_read().permute((1, 0)))
                matmul(total, aqk_l0a.next_read(), do_l0b.next_read(), init=False)
                summed = product.result_l0c.next_read()
                # The Cube consumer uses BF16 L1. Preserve the original
                # FP32 sum for the diagonal and the second-stage dW operand.
                mem_copy(value_l1.next_write(), summed)
                if const_expr(scan_outputs is not None):
                    mem_copy(
                        tile_slice(scan_outputs[0], (CHUNK_SIZE, VALUE_DIM), (1, 0)),
                        summed,
                    )
                else:
                    # dR is an internal compact tile, including the masked
                    # rows. Each shard writes its own value columns once.
                    mem_copy(
                        _token_rows_tile(
                            d_v_new_destination,
                            compact_row_start,
                            CHUNK_SIZE,
                            self.value_rows,
                            value_part,
                        ),
                        summed,
                    )
                if const_expr(gm_qg is not None):
                    if early_qterm == 0:
                        qg_source = gm_qg[storage_batch, value_head, None, None]
                        if direct == 1:
                            mem_copy(
                                state_product.token_gm_l1.next_write(),
                                _full_token_tile(qg_source, source_row_start, KEY_DIM),
                            )
                        else:
                            # The AIV can reach this store before the AIC reads
                            # padded Kg. Kg borrows the per-core BF16 dR tile
                            # until the reverse scan finishes. Keep Qg separate.
                            qg_tile = tile_slice(
                                gm_masked_qg,
                                (CHUNK_SIZE, KEY_DIM),
                                (get_block_idx(), 0),
                            )
                            vector.copy_window(
                                qg_source,
                                source_row_start + row,
                                qg_tile,
                                row,
                                valid,
                                KEY_DIM,
                                False,
                            )
                            _sync_cube_vector_handoff(2)
                            mem_copy(state_product.token_gm_l1.next_write(), qg_tile)
                        qterm = state_product._matmul(
                            do_l1.next_read(), state_product.token_gm_l1.next_read()
                        )
                        if const_expr(self.direct_reverse):
                            # The first Vector read waits for this FIXPIPE slot.
                            mem_copy(output_state_gradient_rows, qterm)
                        else:
                            # Use the same full-shard FIXPIPE->GM->UB exchange as
                            # the state contribution. The first local handoff
                            # publishes Cube's store before AIV reloads the tile.
                            mem_copy(output_state_gradient_tile, qterm)
                            _sync_cube_vector_handoff(2)
                            mem_copy(
                                output_state_gradient_rows, output_state_gradient_tile
                            )
                            # Complete this MTE2 read before Cube can reuse the
                            # even state slot for dR.T @ W later in the iteration.
                            _sync_cube_vector_handoff(2)
                if direct == 1:
                    if early_qterm == 0:
                        mem_copy(
                            state_product.token_gm_l1.next_write(),
                            _full_token_tile(w_source, source_row_start, KEY_DIM),
                        )
                else:
                    mem_copy(state_product.token_gm_l1.next_write(), w_tile)
                if early_qterm == 0:
                    self.prepare_state_update()
                if const_expr(self.direct_reverse):
                    # The same ownership channel prevents FIXPIPE from replacing
                    # QTerm until prepare_state_update's Vector read is complete.
                    mem_copy(
                        output_state_gradient_rows,
                        state_product._matmul(
                            value_l1.next_read(), state_product.token_gm_l1.next_read()
                        ),
                    )
                    # The same channel publishes the second product. The
                    # final owner handoff still drains GM before slot reuse.
                    self.finish_state_update(output_state_gradient_rows)
                else:
                    # QTerm has already been consumed by prepare_state_update.
                    # Reuse its per-chunk GM slot for the state contribution;
                    # the explicit read-completion handoff above precedes this store.
                    mem_copy(
                        output_state_gradient_tile,
                        state_product._matmul(
                            value_l1.next_read(), state_product.token_gm_l1.next_read()
                        ),
                    )
                    _sync_cube_vector_handoff(3)
                    mem_copy(output_state_gradient_rows, output_state_gradient_tile)
                    self.finish_state_update(output_state_gradient_rows)
            if write_dh0 or first > 0:
                mem_copy(
                    tile_slice(
                        initial_state_gradient,
                        (self.live_rows, KEY_DIM),
                        (value_tile, 0),
                    ),
                    tile_slice(self.state_gradient, (self.live_rows, KEY_DIM), (0, 0)),
                )
            _sync_cube_vector_handoff(3)


@jit
def _prepare_track_chunk(
    gm_Aqk,
    gm_qg,
    gm_v_new,
    gm_output_gradient,
    gm_task_metadata,
    gm_sequence_lengths,
    gm_d_v_new,
    gm_d_Aqk,
    gm_state_gradients,
    gm_masked_qg,
    gm_masked_v_new,
    gm_masked_output_gradient,
    padded_layout: dtypes.int64,
    selected_task: dtypes.int64,
    selected_chunk: dtypes.int64,
    staged: Constexpr[bool] = False,
    task_context=None,
):
    """Prepare the current owner chunk before its recurrent state update.

    QTerm occupies the first of two state slots. The reverse scan consumes it
    and publishes the outgoing state gradient in the second slot. Persistent
    execution reuses these slots per core; staged retains them for every chunk.
    """

    window_rows = CHUNK_SIZE
    matmul = StateGradientMatmul()
    vector = StateGradientVector(window_rows=window_rows)
    output_vector = StateOutputVector(window_rows)
    block_idx = get_block_idx()
    row_part = 0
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
    storage_batch = seq_idx
    source_token_start = 0
    if not padded_layout:
        storage_batch = 0
        source_token_start = compact_token_start
    qg_source = gm_qg[storage_batch, value_head, None, None]
    v_new_source = gm_v_new[storage_batch, value_head, None, None]
    output_source = gm_output_gradient[storage_batch, value_head, None, None]
    d_v_new_destination = gm_d_v_new[0, 0, None, None]
    chunk = selected_chunk
    if chunk < chunks:
        valid_rows = seq_len - chunk * CHUNK_SIZE
        if valid_rows > CHUNK_SIZE:
            valid_rows = CHUNK_SIZE
        source_row_start = source_token_start + chunk * CHUNK_SIZE
        matrix_batch = dtypes.int64(storage_batch)
        matrix_source = gm_Aqk[matrix_batch, value_head, None, None]
        # Keep-index GM slices preserve singleton batch/head axes.
        # The last two dimensions are always token and feature.
        direct_gm = 0
        if (
            (qg_source.shape[-2] >= CHUNK_SIZE)
            and (qg_source.physical_layout.stride[-1] == 1)
            and (v_new_source.shape[-2] >= CHUNK_SIZE)
            and (v_new_source.physical_layout.stride[-1] == 1)
            and (output_source.shape[-2] >= CHUNK_SIZE)
            and (output_source.physical_layout.stride[-1] == 1)
            and (matrix_source.shape[-2] >= CHUNK_SIZE)
            and (matrix_source.physical_layout.stride[-1] == 1)
            and (d_v_new_destination.shape[-2] >= CHUNK_SIZE)
            and (d_v_new_destination.physical_layout.stride[-1] == 1)
        ):
            if valid_rows == CHUNK_SIZE:
                direct_gm = 1
        if direct_gm == 1:
            # Full tiles need no row masks. Cube can read the original
            # strided GM view, avoiding GM->UB->scratch-GM round trips.
            qg_tile = _full_token_tile(qg_source, source_row_start, KEY_DIM)
            value_tile = _full_token_tile(v_new_source, source_row_start, VALUE_DIM)
            output_tile = _full_token_tile(
                output_source, source_token_start + chunk * CHUNK_SIZE, VALUE_DIM
            )
            d_Aqk = tile_slice(
                gm_d_Aqk,
                (CHUNK_SIZE, CHUNK_SIZE),
                (gradient_slot, 0),
            )
            qterm = tile_slice(
                gm_state_gradients,
                (VALUE_DIM, KEY_DIM),
                (2 * gradient_slot, 0),
            )
            # Publish dAqk directly to the AIV. Its masking can run
            # while Cube computes QTerm and loads the next chunk.
            matmul.compute_d_Aqk(
                output_tile, value_tile, output_vector.matrix_destination()
            )
            output_vector.mask_matrix(d_Aqk, valid_rows, row_part)
            matmul.compute_state_outer(output_tile, qg_tile, qterm)
        else:
            row = row_part * window_rows
            valid = max(0, min(window_rows, valid_rows - row))
            vector.copy_window(
                qg_source,
                source_row_start + row,
                tile_slice(
                    gm_masked_qg,
                    (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                row,
                valid,
                KEY_DIM,
                False,
            )
            vector.copy_window(
                v_new_source,
                source_row_start + row,
                tile_slice(
                    gm_masked_v_new,
                    (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                row,
                valid,
                KEY_DIM,
                False,
            )
            vector.copy_window(
                output_source,
                source_token_start + chunk * CHUNK_SIZE + row,
                tile_slice(
                    gm_masked_output_gradient,
                    (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                row,
                valid,
                KEY_DIM,
                False,
            )
            _sync_cube_vector_handoff(0)
            d_Aqk = tile_slice(
                gm_d_Aqk,
                (CHUNK_SIZE, CHUNK_SIZE),
                (gradient_slot, 0),
            )
            qterm = tile_slice(
                gm_state_gradients,
                (VALUE_DIM, KEY_DIM),
                (2 * gradient_slot, 0),
            )
            matmul.compute_d_Aqk(
                tile_slice(
                    gm_masked_output_gradient,
                    (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                tile_slice(
                    gm_masked_v_new,
                    (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                output_vector.matrix_destination(),
            )
            # Each AIV masks and writes its own 32 d_Aqk rows.
            output_vector.mask_matrix(d_Aqk, valid_rows, row_part)
            matmul.compute_state_outer(
                tile_slice(
                    gm_masked_output_gradient,
                    (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                tile_slice(
                    gm_masked_qg, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)
                ),
                qterm,
            )
            _sync_cube_vector_handoff(1)


@jit
def _prepare_saved_state_operand(
    saved_state,
    private_operand,
    caster,
    cached_bf16=None,
    publish_private: Constexpr[bool] = True,
):
    """Retain the private Cube operand and cache a contiguous BF16 tile in UB."""
    if const_expr(cached_bf16 is not None):
        if (
            saved_state.physical_layout.stride[-2] == KEY_DIM
            and saved_state.physical_layout.stride[-1] == 1
        ):
            source = from_tensor(saved_state, layout=make_layout((VALUE_DIM, KEY_DIM)))
            mem_copy(cached_bf16, source)
            if const_expr(publish_private):
                mem_copy(private_operand, cached_bf16)
        else:
            # Preserve the general-stride staging route. Drain its MTE3 writes
            # before reloading the private tile into the per-core UB cache.
            caster.run(saved_state, private_operand)
            vec_sync_all()
            mem_copy(cached_bf16, private_operand)
    elif const_expr(caster is not None):
        caster.run(saved_state, private_operand)
    # A6 FP32 saved state is cast by the fused gate preparation below.
    return private_operand


@jit
def _finish_track_chunk(
    gm_v_new,
    gm_chunk_states,
    gm_output_gradient,
    gm_task_metadata,
    gm_sequence_lengths,
    gm_d_v_new,
    gm_d_qg,
    gm_d_kg,
    gm_d_w,
    gm_d_gate_last,
    gm_state_gradients,
    gm_masked_v_new,
    gm_masked_output_gradient,
    gm_d_v_new_scratch,
    gm_d_v_new_low,
    gm_d_kg_scratch,
    gm_d_qg_scratch,
    gm_d_w_scratch,
    gm_state_high,
    gm_state_residual,
    gm_saved_state_high,
    scale: dtypes.float32,
    padded_layout: dtypes.int64,
    selected_task: dtypes.int64,
    selected_chunk: dtypes.int64,
    staged: Constexpr[bool] = False,
    resident_dqg=None,
    resident_dr=None,
    resident_dw=None,
    task_context=None,
    gm_d_Aqk=None,
    staged_slot=None,
    resident_dr_low=None,
    resident_dkg=None,
    resident_aux=None,
    scan_state=None,
):
    """Consume the incoming dH and dR for one chunk on its local owner."""

    window_rows = CHUNK_SIZE
    matmul = StateGradientMatmul()
    vector = StateGradientVector(window_rows=window_rows)
    # A6's 376-KiB usable UB budget admits 64-row state reductions alongside
    # the four live gradient tiles.
    pre_vector = StateReductionVector(
        rows=64,
        stage_bf16=gm_chunk_states.dtype == dtypes.float32,
        direct_l1=True,
    )
    post_vector = StateReductionResultVector(window_rows)
    if const_expr(gm_d_Aqk is not None):
        output_vector = StateOutputVector(window_rows, post_vector.result, resident_aux)
    saved_bf16_cache = None
    if const_expr(gm_chunk_states.dtype == dtypes.bfloat16):
        saved_bf16_cache = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((VALUE_DIM, KEY_DIM))
        )
    saved_state_cast = None
    if const_expr(gm_chunk_states.dtype == dtypes.bfloat16):
        saved_state_cast = BackwardCastVector(KEY_DIM, rows=16, stage_fp32=False)
    d_v_new_cast = None
    if const_expr(resident_dr_low is None):
        direct_resident_cast = resident_dr is not None
        d_v_new_cast = BackwardCastVector(
            VALUE_DIM,
            rows=CHUNK_SIZE if direct_resident_cast else 16,
            stage_fp32=not direct_resident_cast,
            split_output=not direct_resident_cast,
        )
    block_idx = get_block_idx()
    row_part = 0
    task = selected_task
    if const_expr(task_context is None):
        context = _metadata._task_info(gm_task_metadata, gm_sequence_lengths, task)
    else:
        context = task_context
    gradient_slot = get_block_idx()
    if const_expr(staged_slot is not None):
        gradient_slot = staged_slot
    elif const_expr(staged):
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
    storage_batch = seq_idx
    source_token_start = 0
    if not padded_layout:
        storage_batch = 0
        source_token_start = compact_token_start
    v_new_source = gm_v_new[storage_batch, value_head, None, None]
    output_source = gm_output_gradient[storage_batch, value_head, None, None]
    d_v_new_source = gm_d_v_new[0, 0, None, None]
    d_qg_destination = gm_d_qg[0, 0, None, None]
    d_kg_destination = gm_d_kg[0, 0, None, None]
    d_w_destination = gm_d_w[0, 0, None, None]
    d_gate_destination = gm_d_gate_last[0, 0, None, None]
    chunk = selected_chunk
    if chunk < chunks:
        valid_rows = seq_len - chunk * CHUNK_SIZE
        if valid_rows > CHUNK_SIZE:
            valid_rows = CHUNK_SIZE
        source_row_start = source_token_start + chunk * CHUNK_SIZE
        value_row = gradient_slot * CHUNK_SIZE
        compact_row_start = block_idx * CHUNK_SIZE
        state_slot = 2 * gradient_slot + 1
        if const_expr(staged):
            state_slot = gradient_slot
        d_gate_last = tile_slice(d_gate_destination, (1, KEY_DIM), (block_idx, 0))
        if const_expr(resident_aux is not None):
            d_gate_last = tile_slice(resident_aux, (1, KEY_DIM), (CHUNK_SIZE // 2, 0))
        # Keep-index GM slices preserve singleton batch/head axes.
        # The last two dimensions are always token and feature.
        direct_gm = 0
        if (
            (v_new_source.shape[-2] >= CHUNK_SIZE)
            and (v_new_source.physical_layout.stride[-1] == 1)
            and (output_source.shape[-2] >= CHUNK_SIZE)
            and (output_source.physical_layout.stride[-1] == 1)
            and (d_v_new_source.shape[-2] >= CHUNK_SIZE)
            and (d_v_new_source.physical_layout.stride[-1] == 1)
            and (d_qg_destination.shape[-2] >= CHUNK_SIZE)
            and (d_qg_destination.physical_layout.stride[-1] == 1)
            and (d_kg_destination.shape[-2] >= CHUNK_SIZE)
            and (d_kg_destination.physical_layout.stride[-1] == 1)
            and (d_w_destination.shape[-2] >= CHUNK_SIZE)
            and (d_w_destination.physical_layout.stride[-1] == 1)
        ):
            if valid_rows == CHUNK_SIZE:
                direct_gm = 1
        # Select the same contiguous token tiles for either schedule. Only
        # tail or strided inputs need a GM publication before the Cube loads.
        token_shape = (CHUNK_SIZE, VALUE_DIM)
        value_tile = tile_slice(gm_masked_v_new, token_shape, (block_idx, 0))
        output_tile = tile_slice(gm_masked_output_gradient, token_shape, (block_idx, 0))
        d_value_tile = _full_token_tile(d_v_new_source, value_row, VALUE_DIM)
        if direct_gm:
            value_tile = _full_token_tile(v_new_source, source_row_start, VALUE_DIM)
            output_tile = _full_token_tile(output_source, source_row_start, VALUE_DIM)
        else:
            vector.copy_window(
                v_new_source,
                source_row_start,
                value_tile,
                0,
                valid_rows,
                KEY_DIM,
                False,
            )
            vector.copy_window(
                output_source,
                source_row_start,
                output_tile,
                0,
                valid_rows,
                KEY_DIM,
                False,
            )
            if const_expr(resident_dr_low is None):
                d_value_tile = tile_slice(
                    gm_d_v_new_scratch, token_shape, (block_idx, 0)
                )
                vector.copy_window(
                    d_v_new_source,
                    value_row,
                    d_value_tile,
                    0,
                    valid_rows,
                    KEY_DIM,
                    True,
                )
            _sync_cube_vector_handoff(0)
        # Use the same high/low L1 chain and dAqk operand reuse on padded rows.
        d_qg_tile = _full_token_tile(d_qg_destination, compact_row_start, KEY_DIM)
        d_kg_tile = _full_token_tile(d_kg_destination, compact_row_start, KEY_DIM)
        d_w_tile = _full_token_tile(d_w_destination, compact_row_start, KEY_DIM)
        current_state = tile_slice(
            gm_state_gradients,
            (VALUE_DIM, KEY_DIM),
            (state_slot, 0),
        )
        if const_expr(scan_state is not None):
            current_state = scan_state
        state_batch = dtypes.int64(storage_batch)
        state_chunk = dtypes.int64(chunk)
        if not padded_layout:
            state_batch = 0
            state_chunk = _tnd_chunk_index(compact_token_start, seq_idx, chunk)
        saved_state = gm_chunk_states[state_batch, value_head, state_chunk, None, None]
        cached_output_l1 = None
        cached_value_l1 = None
        if const_expr(gm_d_Aqk is not None):
            cached_output_l1, cached_value_l1 = matmul.compute_d_Aqk(
                output_tile, value_tile, output_vector.matrix_destination()
            )
        # Keep a private contiguous Cube operand. BF16 also remains in UB
        # for gate reduction; recomputed FP32 retains its original cast.
        saved_state_operand = tile_slice(
            gm_saved_state_high,
            (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
            (block_idx, 0),
        )
        saved_state_operand = _prepare_saved_state_operand(
            saved_state,
            saved_state_operand,
            saved_state_cast,
            saved_bf16_cache,
            publish_private=False,
        )
        if const_expr(resident_dr_low is not None):
            if const_expr(scan_state is None):
                mem_copy(resident_dr, d_value_tile)
            if valid_rows < CHUNK_SIZE:
                # Keep invalid dR out of the Cube operand and WY diagonal
                # even when the caller supplied non-finite padding.
                with vf(mode="simd"):
                    full = create_mask(pattern="all")
                    zero = vdups(0.0, dtypes.float32, mask=full)
                    for token in range(valid_rows, CHUNK_SIZE):
                        vstore(resident_dr, token * VALUE_DIM, zero, full)
                        vstore(resident_dr, token * VALUE_DIM + D_HALF, zero, full)
                    vmem_bar("vst_vld")
            pre_vector.publish_dr(resident_dr, resident_dr_low)
        else:
            d_v_new_cast.run(
                d_value_tile,
                tile_slice(gm_d_v_new_low, token_shape, (block_idx, 0)),
                resident_source=resident_dr,
            )
        saved_state_operand = pre_vector.saved_l1
        pre_vector.prepare_state_operands_l1(
            current_state,
            saved_state,
            pre_vector.high_l1,
            pre_vector.low_l1,
            d_gate_last,
            cached_saved=saved_bf16_cache,
            prepared_saved=saved_state_operand,
        )
        # In the resident route all inputs now travel through explicit
        # L1 or FIXPIPE channels, including both dH operands and dAqk.
        if const_expr(resident_aux is None):
            _sync_cube_vector_handoff(0)
        if const_expr(gm_d_Aqk is not None):
            output_vector.mask_matrix(
                tile_slice(gm_d_Aqk, (CHUNK_SIZE, CHUNK_SIZE), (block_idx, 0)),
                valid_rows,
                row_part,
            )
        saved_state_l1 = matmul.load_saved_state(saved_state_operand)
        saved_state_l0b = matmul.load_saved_state_right(saved_state_l1, True)
        matmul.compute_token_state(
            output_tile,
            saved_state_operand,
            post_vector.result.next_write(),
            True,
            saved_state_l1=saved_state_l1,
            saved_state_l0b=saved_state_l0b,
            token_l1=cached_output_l1,
        )
        post_vector.finish_token_gradient(
            d_qg_tile,
            scale,
            row_part,
            resident=resident_dqg,
            direct_resident=resident_dqg is not None,
        )
        matmul.compute_token_state(
            tile_slice(
                gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)
            ),
            saved_state_operand,
            post_vector.result.next_write(),
            True,
            saved_state_l1=saved_state_l1,
            saved_state_l0b=saved_state_l0b,
            token_l1=resident_dr_low,
        )
        post_vector.finish_token_gradient(
            d_w_tile,
            -1.0,
            row_part,
            resident=resident_dw,
            direct_resident=resident_dw is not None,
        )
        if const_expr(resident_dkg is not None):
            d_kg_tile = post_vector.result.next_write()
        matmul.compute_token_state_split(
            value_tile,
            pre_vector.high_l1,
            pre_vector.low_l1,
            d_kg_tile,
            token_l1=cached_value_l1,
        )
        if const_expr(resident_dkg is not None):
            mem_copy(resident_dkg, post_vector.result.next_read())
        # Both schedules join immediately on return, before rebinding UB.


# Shared state-gradient Vector and Cube operations
# ---------------------------------------------------------------------------


class StateReductionVector:
    """Reduce each AIV's 64 key channels in the original value-row order."""

    def __init__(self, rows: int = 1, stage_bf16: bool = True, direct_l1=False):
        self.rows = rows
        storage = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((2 * rows + 2, D_HALF)), depth=1
        ).next_write()
        self.state = _FixedScratchSlot(storage[:rows, None])
        self.saved_state = _FixedScratchSlot(storage[rows : 2 * rows, None])
        self.saved_low = None
        if stage_bf16:
            self.saved_low = RingBuffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((rows, D_HALF)), depth=1
            ).next_write()
        self.gate_accumulator = storage[2 * rows : 2 * rows + 1, None]
        self.gate_result = _FixedScratchSlot(storage[2 * rows + 1 : 2 * rows + 2, None])
        self.packed_nz = None
        if direct_l1:
            # One padded NZ window is reused after each UB-to-L1 publication.
            # RingBuffer tracks the producer/consumer dependencies of that slot.
            self.packed_nz = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((3 * rows, D_HALF)),
                depth=1,
                data_format="nz",
                physical_layout=make_layout(
                    (D_HALF // 16, 3 * rows // 16, 16, 16),
                    stride=(3 * rows * 16 + 16, 256, 16, 1),
                ),
            )
            # The three state tiles have the same lifetime. Publish them
            # through one L1 channel so the dR operand fits the same ID budget
            # in saved and recompute kernels.
            state_size = VALUE_DIM * KEY_DIM * 2
            state_pool = Buffer(
                MemLoc.L1,
                dtypes.uint8,
                make_layout((3 * state_size,)),
                data_format="nd",
            )
            self.high_l1, self.low_l1, self.saved_l1 = tuple(
                from_tensor(
                    state_pool,
                    offset=index * state_size,
                    dtype=dtypes.bfloat16,
                    layout=make_layout((VALUE_DIM, KEY_DIM)),
                    physical_layout=make_layout(
                        (KEY_DIM // 16, VALUE_DIM // 16, 16, 16)
                    ),
                    data_format="nz",
                )
                for index in range(3)
            )

    @jit
    def publish_dr(self, source, low_l1):
        # The 64x128 padded NZ tile fits in the state preparation buffer.
        # Reuse the L1 copy in both dW and WY. The FP32 diagonal stays live.
        packed = from_tensor(
            self.packed_nz.next_write(),
            dtype=dtypes.bfloat16,
            data_format="nz",
            layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            physical_layout=make_layout(
                (SUPPORTED_HEAD_DIM // 16, CHUNK_SIZE // 16, 16, 16),
                stride=((CHUNK_SIZE + 1) * 16, 256, 16, 1),
            ),
        )
        _cast_reverse_state_nz(source, packed)
        mem_copy(low_l1, packed)

    @jit
    def reduce_gate_last(
        self, gm_d_state, gm_saved_state, gm_d_gate_last, subblock_idx
    ):
        self._clear_gate()
        # Groups and their inner rows are visited strictly from value 0 to
        # 127. Splitting ownership remains along key channels, never values.
        for group in range(VALUE_DIM // self.rows):
            mem_copy(
                self.state.next_write(),
                tile_slice(gm_d_state, (self.rows, D_HALF), (group, subblock_idx)),
            )
            if const_expr(gm_saved_state.dtype == dtypes.bfloat16):
                # Both key halves keep the original value-row reduction order.
                # Batch only the lossless BF16 load/promotion: one DMA and VF
                # replace self.rows separate row transfers and VF launches.
                mem_copy(
                    self.saved_low,
                    tile_slice(
                        gm_saved_state, (self.rows, D_HALF), (group, subblock_idx)
                    ),
                )
                _promote_state_row(self.saved_state.next_write(), self.saved_low)
            else:
                mem_copy(
                    self.saved_state.next_write(),
                    tile_slice(
                        gm_saved_state, (self.rows, D_HALF), (group, subblock_idx)
                    ),
                )
            self._accumulate_gate(
                self.state.next_read(),
                self.saved_state.next_read(),
                gm_saved_state.dtype == dtypes.float32,
            )
        mem_copy(self.gate_result.next_write(), self.gate_accumulator)
        mem_copy(
            tile_slice(gm_d_gate_last, (1, D_HALF), (0, subblock_idx)),
            self.gate_result.next_read(),
        )

    @jit
    def _store_state_nz(self, destination, row, value, cast_result: Constexpr[bool]):
        active, _ = update_mask(D_HALF, elem_bits=16)
        if const_expr(cast_result):
            value = vreinterpret(
                vpack(vreinterpret_lanes(value, dtypes.uint32), dtypes.uint16),
                dtypes.bfloat16,
            )
        vstore_strided(
            destination,
            row * NZ_BLOCK_WIDTH,
            value,
            active,
            block_stride=destination.physical_layout.stride[0] // NZ_BLOCK_WIDTH,
            repeat_stride=0,
        )

    @jit
    def prepare_state_operands_l1(
        self,
        gm_d_state,
        gm_saved_state,
        high_l1,
        low_l1,
        gm_gate,
        cached_saved=None,
        prepared_saved=None,
    ):
        """Fuse ordered gate FMAs and three state casts into one NZ publication."""
        for half in range(2):
            self._clear_gate()
            for group in range(VALUE_DIM // self.rows):
                mem_copy(
                    self.state.next_write(),
                    tile_slice(gm_d_state, (self.rows, D_HALF), (group, half)),
                )
                cached_tile = None
                if const_expr(gm_saved_state.dtype == dtypes.bfloat16):
                    cached_tile = tile_slice(
                        cached_saved, (self.rows, D_HALF), (group, half)
                    )
                else:
                    mem_copy(
                        self.saved_state.next_write(),
                        tile_slice(gm_saved_state, (self.rows, D_HALF), (group, half)),
                    )
                current, saved = self.state.next_read(), self.saved_state.next_read()
                packed = self.packed_nz.next_write()
                upper = tile_slice(packed, (self.rows, D_HALF), (0, 0))
                residual = tile_slice(packed, (self.rows, D_HALF), (1, 0))
                saved_low = tile_slice(packed, (self.rows, D_HALF), (2, 0))
                with vf(mode="simd"):
                    full = create_mask(pattern="all")
                    total = vload(self.gate_accumulator, 0)
                    for row in range(self.rows):
                        value = vload(current, row * current.physical_layout.stride[0])
                        if const_expr(gm_saved_state.dtype == dtypes.float32):
                            state = vload(saved, row * saved.physical_layout.stride[0])
                            # Keep the gate's original default cast and the
                            # Cube operand's explicit RN rounding separately.
                            rounded = vcast(state, dtypes.bfloat16, mask=full)
                            gate_state = vcast(rounded, dtypes.float32, mask=full)
                            saved_bits = vcast(
                                state,
                                dtypes.bfloat16,
                                mask=full,
                                rounding=RoundingMode.RN,
                            )
                        else:
                            # One 128-byte read supplies the gate and the NZ tile.
                            # Repack the low lanes to preserve the cached BF16
                            # payload without reading past the final half-row.
                            offset = row * cached_tile.physical_layout.stride[0]
                            unpacked = vload_unpack(
                                cached_tile, offset, unpack_mode=UnpackMode.B16_TO_B32
                            )
                            gate_state = vcast(unpacked, dtypes.float32, mask=full)
                            saved_bits = unpacked
                        total = vmadd(value, gate_state, total, mask=full)
                        high = vcast(value, dtypes.bfloat16, mask=full)
                        low = vcast(
                            vsub(
                                value, vcast(high, dtypes.float32, mask=full), mask=full
                            ),
                            dtypes.bfloat16,
                            mask=full,
                        )
                        self._store_state_nz(upper, row, high, True)
                        self._store_state_nz(residual, row, low, True)
                        self._store_state_nz(saved_low, row, saved_bits, True)
                    vstore(self.gate_accumulator, 0, total, full)
                    vmem_bar("vst_vld")
                # All three planes belong to one selected RingBuffer version.
                # The following write waits for every UB-to-L1 reader.
                selected = self.packed_nz.next_read()
                mem_copy(
                    tile_slice(high_l1, (self.rows, D_HALF), (group, half)),
                    tile_slice(selected, (self.rows, D_HALF), (0, 0)),
                )
                mem_copy(
                    tile_slice(low_l1, (self.rows, D_HALF), (group, half)),
                    tile_slice(selected, (self.rows, D_HALF), (1, 0)),
                )
                mem_copy(
                    tile_slice(prepared_saved, (self.rows, D_HALF), (group, half)),
                    tile_slice(selected, (self.rows, D_HALF), (2, 0)),
                )
            mem_copy(self.gate_result.next_write(), self.gate_accumulator)
            mem_copy(
                tile_slice(gm_gate, (1, D_HALF), (0, half)),
                self.gate_result.next_read(),
            )

    @jit
    def prepare_state_operands(
        self,
        gm_d_state,
        gm_saved_state,
        gm_high,
        gm_residual,
        gm_gate,
        cached_saved=None,
        prepared_saved=None,
    ):
        """Load dH once for ordered gate reduction and both BF16 operands."""
        for half in range(2):
            self._clear_gate()
            for group in range(VALUE_DIM // self.rows):
                mem_copy(
                    self.state.next_write(),
                    tile_slice(gm_d_state, (self.rows, D_HALF), (group, half)),
                )
                if const_expr(gm_saved_state.dtype == dtypes.bfloat16):
                    if const_expr(cached_saved is None):
                        mem_copy(
                            self.saved_low,
                            tile_slice(
                                gm_saved_state, (self.rows, D_HALF), (group, half)
                            ),
                        )
                        _promote_state_row(
                            self.saved_state.next_write(), self.saved_low
                        )
                    else:
                        _promote_state_row(
                            self.saved_state.next_write(),
                            tile_slice(
                                cached_saved, (self.rows, D_HALF), (group, half)
                            ),
                        )
                else:
                    mem_copy(
                        self.saved_state.next_write(),
                        tile_slice(gm_saved_state, (self.rows, D_HALF), (group, half)),
                    )
                self._accumulate_gate(
                    self.state.next_read(),
                    self.saved_state.next_read(),
                    gm_saved_state.dtype == dtypes.float32,
                )
                if const_expr(
                    gm_saved_state.dtype == dtypes.float32
                    and prepared_saved is not None
                ):
                    # Publish RN-rounded H through an independent BF16 plane;
                    # its source stays FP32 until the cast has consumed it.
                    _cast_state_operand_nd(self.saved_state.next_read(), self.saved_low)
                    mem_copy(
                        tile_slice(prepared_saved, (self.rows, D_HALF), (group, half)),
                        self.saved_low,
                    )
                # The saved-state rows have been consumed by the reduction.
                # Reuse their FP32 reservation for two disjoint BF16 planes.
                packed = from_tensor(
                    self.saved_state.next_write(),
                    dtype=dtypes.bfloat16,
                    layout=make_layout((2 * self.rows, D_HALF)),
                )
                high = tile_slice(packed, (self.rows, D_HALF), (0, 0))
                low = tile_slice(packed, (self.rows, D_HALF), (1, 0))
                self._split_current(self.state.next_read(), high, low)
                mem_copy(tile_slice(gm_high, (self.rows, D_HALF), (group, half)), high)
                mem_copy(
                    tile_slice(gm_residual, (self.rows, D_HALF), (group, half)), low
                )
            mem_copy(self.gate_result.next_write(), self.gate_accumulator)
            mem_copy(
                tile_slice(gm_gate, (1, D_HALF), (0, half)),
                self.gate_result.next_read(),
            )

    @jit
    def _split_current(self, source, high_destination, residual_destination):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for row in range(self.rows):
                offset = row * D_HALF
                value = vload(source, offset)
                high = vcast(value, dtypes.bfloat16, mask=full)
                restored = vcast(high, dtypes.float32, mask=full)
                low = vcast(
                    vsub(value, restored, mask=full), dtypes.bfloat16, mask=full
                )
                vstore_pack(
                    high_destination, offset, high, full, pack_mode=PackMode.B32_TO_B16
                )
                vstore_pack(
                    residual_destination,
                    offset,
                    low,
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )

    @jit
    def _clear_gate(self):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            vstore(self.gate_accumulator, 0, zero, full)
            vmem_bar("vst_vld")

    @jit
    def _accumulate_gate(self, state, saved_state, round_saved: Constexpr[bool]):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            total = vload(self.gate_accumulator, 0)
            for row in range(self.rows):
                # Each vmadd still produces FP32 in exactly the original
                # row order; keeping that FP32 value in a register avoids
                # a redundant UB store/reload inside this DMA group.
                saved = vload(saved_state, row * saved_state.physical_layout.stride[0])
                if const_expr(round_saved):
                    saved = vcast(
                        vcast(saved, dtypes.bfloat16, mask=full),
                        dtypes.float32,
                        mask=full,
                    )
                total = vmadd(
                    vload(state, row * state.physical_layout.stride[0]),
                    saved,
                    total,
                    mask=full,
                )
            vstore(self.gate_accumulator, 0, total, full)
            vmem_bar("vst_vld")


class StateReductionResultVector:
    """Consume each Cube result as soon as it reaches the owning AIV."""

    def __init__(self, rows=CHUNK_SIZE // 2):
        self.rows = rows
        self.result = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((rows, KEY_DIM)), depth=2
        )

    @jit
    def finish_token_gradient(
        self,
        gm_destination,
        scale: dtypes.float32,
        row_part,
        resident=None,
        direct_resident: Constexpr[bool] = False,
    ):
        result = self.result.next_read()
        # Staged full tiles have an independent FP32 destination across rewind.
        target = result
        if const_expr(direct_resident and resident is not None):
            target = resident
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for half in range(self.rows * KEY_DIM // D_HALF):
                offset = half * D_HALF
                vstore(
                    target, offset, vmuls(vload(result, offset), scale, mask=full), full
                )
        if const_expr(resident is None):
            mem_copy(
                tile_slice(gm_destination, (self.rows, KEY_DIM), (row_part, 0)),
                result,
            )
        elif const_expr(not direct_resident):
            mem_copy(resident, result)


class StateOutputVector:
    """Mask the rows of the causal matrix owned by this Vector."""

    def __init__(self, rows=CHUNK_SIZE // 2, result=None, resident_aux=None):
        self.rows = rows
        self.resident_aux = resident_aux
        # dAqk is published and masked before the token products start.
        # Both directions must advance the same two-slot FIXPIPE ring.
        self.matrix_in = result
        if result is None:
            self.matrix_in = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((rows, CHUNK_SIZE)), depth=1
            )
        if resident_aux is None:
            self.matrix_out = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((rows, CHUNK_SIZE)),
                depth=1,
            )

    def matrix_destination(self):
        return from_tensor(
            self.matrix_in.next_write(), layout=make_layout((self.rows, CHUNK_SIZE))
        )

    def mask_matrix(self, gm_matrix, valid_rows, subblock_idx):
        source = from_tensor(
            self.matrix_in.next_read(), layout=make_layout((self.rows, CHUNK_SIZE))
        )
        if self.resident_aux is not None:
            destination = from_tensor(
                self.resident_aux, layout=make_layout((self.rows, CHUNK_SIZE))
            )
            self._mask_matrix(source, destination, valid_rows, subblock_idx)
        else:
            self._mask_matrix(
                source, self.matrix_out.next_write(), valid_rows, subblock_idx
            )
            owned_rows = tile_slice(
                gm_matrix, (self.rows, CHUNK_SIZE), (subblock_idx, 0)
            )
            mem_copy(owned_rows, self.matrix_out.next_read())

    @jit
    def _mask_matrix(self, source, destination, valid_rows, subblock_idx):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for row in range(self.rows):
                global_row = subblock_idx * self.rows + row
                result = zero
                row_valid = vlts(
                    vdups(global_row, dtypes.int32, mask=full), valid_rows, mask=full
                )
                row_valid_result = result
                causal, _ = update_mask(global_row + 1, elem_bits=32)
                result = vselect(
                    vload(source, row * CHUNK_SIZE), zero, cond_mask=causal
                )
                result = vselect(result, row_valid_result, cond_mask=row_valid)
                vstore(destination, row * CHUNK_SIZE, result, full)


class StateGradientVector:
    """Load tail-safe cache rows and publish compact stage-two gradients."""

    def __init__(self, double_window=False, *, window_rows=CHUNK_SIZE // 2):
        self.window_rows = window_rows
        # The full-track tail benefits from overlapping window transfers.
        # Generic/empty tasks retain the original channel resources.
        self.low_window = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((window_rows, KEY_DIM)),
            depth=2 if double_window else 1,
        )
        self.fp_window = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((window_rows, KEY_DIM)), depth=1
        )
        self.state_row = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, KEY_DIM)), depth=1
        )

    @jit
    def copy_window(
        self,
        gm_source,
        source_row,
        gm_destination,
        destination_row,
        valid_rows,
        width: Constexpr[int],
        fp32: Constexpr[bool],
        column_limit: dtypes.int64 = CHUNK_SIZE,
    ):
        rows = self.window_rows
        if const_expr(fp32):
            write = from_tensor(
                self.fp_window.next_write(), layout=make_layout((rows, width))
            )
        else:
            write = from_tensor(
                self.low_window.next_write(), layout=make_layout((rows, width))
            )
        if valid_rows > 0:
            if const_expr(gm_source.rank == 4):
                window = gm_source[
                    None, None, source_row : source_row + valid_rows, None
                ]
            else:
                window = gm_source[source_row : source_row + valid_rows, None]
            source = tile_slice(window, (rows, width), (0, 0))[:valid_rows, None]
            _load_zero_padded(write, source)
        else:
            with vf(mode="simd"):
                mask = create_mask(pattern="all")
                zero = vdups(0.0, dtypes.float32, mask=mask)
                for lane_block in range(rows * width // LANES):
                    if const_expr(fp32):
                        vstore(write, lane_block * LANES, zero, mask)
                    else:
                        vstore_pack(
                            write,
                            lane_block * LANES,
                            vcast(zero, dtypes.bfloat16, mask=mask),
                            mask,
                            pack_mode=PackMode.B32_TO_B16,
                        )
        if const_expr(fp32):
            read = from_tensor(
                self.fp_window.next_read(), layout=make_layout((rows, width))
            )
        else:
            read = from_tensor(
                self.low_window.next_read(), layout=make_layout((rows, width))
            )
        if const_expr(not fp32 and width == CHUNK_SIZE):
            if column_limit < CHUNK_SIZE:
                # Padded cache columns are not public inputs. Mask them before
                # Cube products so even poisoned columns cannot enter dH.
                with vf(mode="simd"):
                    full = create_mask(pattern="all")
                    live, _ = update_mask(column_limit, elem_bits=32)
                    zero = vdups(0.0, dtypes.float32, mask=full)
                    for row in range(rows):
                        value = vcast(
                            vload_unpack(
                                read, row * width, unpack_mode=UnpackMode.B16_TO_B32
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


class StateGradientMatmul:
    """Reuse L0 operands across the eight Stage 2 contractions."""

    def __init__(self):
        self.token_left_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, VALUE_DIM)), depth=1
        )
        self.token_right_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, VALUE_DIM)), depth=1
        )
        self.state_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((VALUE_DIM, KEY_DIM)), depth=1
        )
        self.token_l0a = _cube_ring(
            MemLoc.L0A, dtypes.bfloat16, make_layout((CHUNK_SIZE, VALUE_DIM)), depth=1
        )
        self.token_transposed_l0a = _cube_ring(
            MemLoc.L0A, dtypes.bfloat16, make_layout((VALUE_DIM, CHUNK_SIZE)), depth=1
        )
        self.token_l0b = _cube_ring(
            MemLoc.L0B, dtypes.bfloat16, make_layout((CHUNK_SIZE, VALUE_DIM)), depth=1
        )
        # Transposed L0 operands use explicit logical axes in DSL 0.8.
        self.token_transposed_l0b = _cube_ring(
            MemLoc.L0B, dtypes.bfloat16, make_layout((VALUE_DIM, CHUNK_SIZE)), depth=1
        )
        self.state_l0b = _cube_ring(
            MemLoc.L0B, dtypes.bfloat16, make_layout((VALUE_DIM, KEY_DIM)), depth=1
        )
        # Each method publishes its result before the next contraction starts.
        # Reusing one slot also keeps Cube buffer IDs within the DSL 0.8 limit.
        result_storage = _cube_ring(
            MemLoc.L0C, dtypes.float32, make_layout((VALUE_DIM, KEY_DIM)), depth=1
        )
        self.token_result_l0c = _MatrixSlotView(result_storage, (CHUNK_SIZE, VALUE_DIM))
        self.matrix_result_l0c = _MatrixSlotView(
            result_storage, (CHUNK_SIZE, CHUNK_SIZE)
        )
        self.state_result_l0c = _MatrixSlotView(result_storage, (VALUE_DIM, KEY_DIM))

    def compute_d_Aqk(self, gm_d_output, gm_v_new, ub_result):
        mem_copy(self.token_left_l1.next_write(), gm_d_output)
        mem_copy(self.token_right_l1.next_write(), gm_v_new)
        left = self.token_left_l1.next_read()
        right = self.token_right_l1.next_read()
        mem_copy(self.token_l0a.next_write(), left)
        mem_copy(self.token_l0b.next_write(), right)
        matmul(
            self.matrix_result_l0c.next_write(),
            self.token_l0a.next_read(),
            self.token_l0b.next_read(),
            init=True,
        )
        mem_copy(ub_result, self.matrix_result_l0c.next_read())
        return left, right

    def load_saved_state(self, gm_state):
        if gm_state.memloc == MemLoc.L1:
            return gm_state
        mem_copy(self.state_l1.next_write(), gm_state)
        return self.state_l1.next_read()

    def load_saved_state_right(self, state, transpose_state):
        mem_copy(
            self.state_l0b.next_write(),
            state.permute((1, 0)) if transpose_state else state,
        )
        return self.state_l0b.next_read()

    def compute_token_state(
        self,
        gm_token,
        gm_state_high,
        gm_result,
        transpose_state: bool,
        *,
        saved_state_l1=None,
        saved_state_l0b=None,
        token_l1=None,
    ):
        if token_l1 is None:
            mem_copy(self.token_left_l1.next_write(), gm_token)
            token_l1 = self.token_left_l1.next_read()
        right = saved_state_l0b
        if right is None:
            state = saved_state_l1
            if state is None:
                state = self.load_saved_state(gm_state_high)
            right = self.load_saved_state_right(state, transpose_state)
        mem_copy(self.token_l0a.next_write(), token_l1)
        matmul(
            self.token_result_l0c.next_write(),
            self.token_l0a.next_read(),
            right,
            init=True,
        )
        result = self.token_result_l0c.next_read()
        mem_copy(gm_result, result)

    def compute_token_state_split(
        self,
        gm_token,
        gm_state_high,
        gm_state_residual,
        gm_result,
        *,
        token_l1=None,
    ):
        """Accumulate BF16 high and residual state products in FP32 L0C."""
        result = self.token_result_l0c.next_write()
        if token_l1 is None:
            mem_copy(self.token_left_l1.next_write(), gm_token)
            token_l1 = self.token_left_l1.next_read()
        high = self.load_saved_state(gm_state_high)
        mem_copy(self.token_l0a.next_write(), token_l1)
        mem_copy(self.state_l0b.next_write(), high.permute((1, 0)))
        token_left = self.token_l0a.next_read()
        matmul(result, token_left, self.state_l0b.next_read(), init=True)
        low = self.load_saved_state(gm_state_residual)
        mem_copy(self.state_l0b.next_write(), low.permute((1, 0)))
        matmul(result, token_left, self.state_l0b.next_read(), init=False)
        mem_copy(gm_result, self.token_result_l0c.next_read())

    def compute_state_outer(self, gm_token_gradient, gm_saved_token, gm_result):
        mem_copy(self.token_left_l1.next_write(), gm_token_gradient)
        mem_copy(self.token_right_l1.next_write(), gm_saved_token)
        mem_copy(
            self.token_transposed_l0a.next_write(),
            self.token_left_l1.next_read().permute((1, 0)),
        )
        mem_copy(
            self.token_transposed_l0b.next_write(),
            self.token_right_l1.next_read().permute((1, 0)),
        )
        matmul(
            self.state_result_l0c.next_write(),
            self.token_transposed_l0a.next_read(),
            self.token_transposed_l0b.next_read(),
            init=True,
        )
        mem_copy(gm_result, self.state_result_l0c.next_read())


@jit
def _cast_reverse_state_nz(source, destination):
    """RN-cast the live A6 reverse state directly into its padded NZ window."""
    rows, columns = source.shape
    with vf(mode="simd"):
        full = create_mask(pattern="all")
        active, _ = update_mask(D_HALF, elem_bits=16)
        for row in range(rows):
            for column in range(0, columns, D_HALF):
                high = vcast(
                    vload(source, row * source.physical_layout.stride[0] + column),
                    dtypes.bfloat16,
                    mask=full,
                    rounding=RoundingMode.RN,
                )
                bits = vreinterpret(
                    vpack(vreinterpret_lanes(high, dtypes.uint32), dtypes.uint16),
                    dtypes.bfloat16,
                )
                vstore_strided(
                    destination,
                    row * NZ_BLOCK_WIDTH
                    + (column // NZ_BLOCK_WIDTH)
                    * destination.physical_layout.stride[0],
                    bits,
                    active,
                    block_stride=destination.physical_layout.stride[0]
                    // NZ_BLOCK_WIDTH,
                    repeat_stride=0,
                )
        vmem_bar("vst_vld")


class StatePipelineMatmul:
    """Compute Kg @ G.T or dR.T @ W with token-major dR throughout UB."""

    def __init__(self, value_rows, value_product, resources):
        self.value_product = value_product
        self.operand_shape = (
            (value_rows, KEY_DIM) if value_product else (CHUNK_SIZE, value_rows)
        )
        self.result_shape = (
            (CHUNK_SIZE, value_rows) if value_product else (value_rows, KEY_DIM)
        )
        self.operand_l1 = resources.operand_l1
        self.token_gm_l1 = resources.token_gm_l1
        self.left_l0a = _cube_ring(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout(
                (CHUNK_SIZE, KEY_DIM) if value_product else (value_rows, CHUNK_SIZE)
            ),
            depth=1,
        )
        self.right_l0b = _cube_ring(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout(self.operand_shape if value_product else (KEY_DIM, CHUNK_SIZE)),
            depth=1,
        )
        self.result_l0c = _cube_ring(
            MemLoc.L0C, dtypes.float32, make_layout(self.result_shape), depth=1
        )

    @jit
    def _matmul(self, operand, token):
        if const_expr(self.value_product):
            # Token-major dR: [L,K] @ [V,K].T -> [L,V].
            mem_copy(self.left_l0a.next_write(), token)
            mem_copy(self.right_l0b.next_write(), operand)
        else:
            # Transpose dR at Cube load, never in Vector: [L,V].T @ [L,K].
            mem_copy(self.left_l0a.next_write(), operand.permute((1, 0)))
            mem_copy(self.right_l0b.next_write(), token.permute((1, 0)))
        matmul(
            self.result_l0c.next_write(),
            self.left_l0a.next_read(),
            self.right_l0b.next_read(),
            init=True,
        )
        return from_tensor(
            self.result_l0c.next_read(), layout=make_layout(self.result_shape)
        )


@jit
def _promote_state_row(dst, src):
    with vf(mode="simd"):
        full = create_mask(pattern="all")
        for row in range(dst.shape[-2]):
            for column in range(dst.shape[-1] // D_HALF):
                source_offset = row * src.physical_layout.stride[-2] + column * D_HALF
                destination_offset = (
                    row * dst.physical_layout.stride[-2] + column * D_HALF
                )
                value = vload_unpack(
                    src, source_offset, unpack_mode=UnpackMode.B16_TO_B32
                )
                vstore(
                    dst,
                    destination_offset,
                    vcast(value, dtypes.float32, mask=full),
                    full,
                )
