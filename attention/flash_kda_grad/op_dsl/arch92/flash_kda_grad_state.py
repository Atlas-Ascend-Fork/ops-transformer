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
        _gradient_slot,
        _FixedScratchSlot,
        _MatrixSlotView,
        _cube_ring,
        _full_token_tile,
        _load_zero_padded,
        _sync_cube_vector_handoff,
        _tnd_chunk_index,
        _token_rows_tile,
    )
    from .flash_kda_grad_metadata import (
        HEADER_WORDS,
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
        _gradient_slot,
        _FixedScratchSlot,
        _MatrixSlotView,
        _cube_ring,
        _full_token_tile,
        _load_zero_padded,
        _sync_cube_vector_handoff,
        _tnd_chunk_index,
        _token_rows_tile,
    )
    from flash_kda_grad_metadata import (
        HEADER_WORDS,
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


class PersistentStateBackward(_StateUpdate):
    """Update one head's FP32 state for the current reverse-scan chunk."""

    def __init__(self, scale):
        self.scale = scale
        value_shard_rows = VALUE_DIM
        self.live_rows = VALUE_DIM // 2
        self.cube_rows = max(CUBE_TILE_ROWS, value_shard_rows)
        self.aiv_rows = self.cube_rows // 2
        # State is sharded by value; token-major dR is sharded by token.
        # Cube/FIXP changes ownership at the two products without a VF transpose.
        self.value_rows = value_shard_rows
        resources = StateMatmulResources(value_shard_rows)
        self.d_v_new_state_matmul = StatePipelineMatmul(
            value_shard_rows, True, resources
        )
        self.d_state_value_matmul = StatePipelineMatmul(
            value_shard_rows, False, resources
        )
        fp32_storage = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((2 * self.aiv_rows + 1, KEY_DIM)),
            depth=1,
        ).next_write()
        self.state_gradient = fp32_storage[: self.aiv_rows, None]
        self.output_state_gradient = fp32_storage[
            self.aiv_rows : 2 * self.aiv_rows, None
        ]
        self.gate_last = fp32_storage[2 * self.aiv_rows : 2 * self.aiv_rows + 1, None]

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
        gm_value_scratch,
        padded_layout: dtypes.int64,
        selected_task: dtypes.int64,
        selected_chunk: dtypes.int64,
        write_dh0: dtypes.int64,
    ):
        vector = StateGradientVector()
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
            MemLoc.L0A, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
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

        # The previous chunk of this value head published FP32 dh0. Other
        # value heads in a GQA owner have separate dh0 matrices.
        task = selected_task
        value_tile = get_subblock_id()
        # ABI v3 stores no per-task table: decode the scalars from the
        # original length input and this core's plan anchors.
        (
            seq_idx,
            compact_token_start,
            first_chunk,
            chunks,
            seq_len,
            value_head,
            flat_chunk_start,
        ) = _metadata._task_info(gm_task_metadata, gm_sequence_lengths, task)
        if selected_chunk + 1 < chunks:
            mem_copy(
                tile_slice(self.state_gradient, (self.live_rows, KEY_DIM), (0, 0)),
                tile_slice(
                    gm_dh0[seq_idx, value_head, None, None],
                    (self.live_rows, KEY_DIM),
                    (value_tile, 0),
                ),
            )
        else:
            mem_copy(
                tile_slice(self.state_gradient, (self.live_rows, KEY_DIM), (0, 0)),
                tile_slice(
                    gm_final_state_gradient[seq_idx, value_head, None, None],
                    (self.live_rows, KEY_DIM),
                    (value_tile, 0),
                ),
            )
        storage_batch = seq_idx
        source_token_start = 0
        if not padded_layout:
            storage_batch = 0
            source_token_start = compact_token_start
        kg_source = gm_kg[storage_batch, value_head, None, None]
        w_source = gm_w[storage_batch, value_head, None, None]
        gate_source = gm_g_cumsum[storage_batch, value_head, None, None]
        d_v_new_destination = gm_d_v_new[0, 0, None, None]
        initial_state_gradient = gm_dh0[seq_idx, value_head, None, None]
        output_state_gradient_rows = tile_slice(
            self.output_state_gradient, (self.live_rows, KEY_DIM), (0, 0)
        )
        if chunks > 0:
            chunk = selected_chunk
            valid_rows = seq_len - chunk * CHUNK_SIZE
            if valid_rows > CHUNK_SIZE:
                valid_rows = CHUNK_SIZE
            source_row_start = source_token_start + chunk * CHUNK_SIZE
            compact_row_start = get_block_idx() * CHUNK_SIZE
            current_state_tile = tile_slice(
                gm_state_gradients,
                (self.live_rows, KEY_DIM),
                (
                    (2 * get_block_idx() + 1) * (VALUE_DIM // self.live_rows)
                    + value_tile,
                    0,
                ),
            )
            mem_copy(
                current_state_tile,
                tile_slice(self.state_gradient, (self.live_rows, KEY_DIM), (0, 0)),
            )
            matrix_batch = dtypes.int64(storage_batch)
            matrix_row = source_row_start
            matrix_source = gm_Aqk[matrix_batch, value_head, None, None]
            output_source = gm_output_gradient[storage_batch, value_head, None, None]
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
                gm_masked_output_gradient, (CHUNK_SIZE, VALUE_DIM), (get_block_idx(), 0)
            )
            if direct == 0:
                row = get_subblock_id() * (CHUNK_SIZE // 2)
                valid = max(0, min(CHUNK_SIZE // 2, valid_rows - row))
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
                    w_source, source_row_start + row, w_tile, row, valid, KEY_DIM, False
                )
                vector.copy_window(
                    matrix_source,
                    matrix_row + row,
                    aqk_tile,
                    row,
                    valid,
                    CHUNK_SIZE,
                    False,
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
            # QTerm/gate are ready after the phase handoff and independent
            # of dH packing. Launch their DMA before that VF.
            output_state_gradient_tile = tile_slice(
                gm_state_gradients,
                (self.live_rows, KEY_DIM),
                (
                    (2 * get_block_idx()) * (VALUE_DIM // self.live_rows) + value_tile,
                    0,
                ),
            )
            mem_copy(output_state_gradient_rows, output_state_gradient_tile)
            mem_copy(
                self.gate_last,
                tile_slice(
                    gate_source,
                    (1, KEY_DIM),
                    (source_row_start + valid_rows - 1, 0),
                ),
            )
            self.d_v_new_state_matmul._publish_left(self.state_gradient)
            product = self.d_v_new_state_matmul
            if direct == 1:
                mem_copy(
                    product.token_gm_l1.next_write(),
                    _full_token_tile(kg_source, source_row_start, KEY_DIM),
                )
            else:
                mem_copy(product.token_gm_l1.next_write(), kg_tile)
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
            if direct == 1:
                mem_copy(
                    aqk_l1.next_write(),
                    _full_token_tile(matrix_source, matrix_row, CHUNK_SIZE),
                )
            else:
                mem_copy(aqk_l1.next_write(), aqk_tile)
            if direct == 1:
                mem_copy(
                    do_l1.next_write(),
                    _token_rows_tile(
                        output_source, source_row_start, CHUNK_SIZE, self.value_rows, 0
                    ),
                )
            else:
                mem_copy(
                    do_l1.next_write(),
                    tile_slice(do_tile, (CHUNK_SIZE, self.value_rows), (0, 0)),
                )
            mem_copy(aqk_l0a.next_write(), aqk_l1.next_read().permute((1, 0)))
            mem_copy(do_l0b.next_write(), do_l1.next_read().permute((1, 0)))
            matmul(total, aqk_l0a.next_read(), do_l0b.next_read(), init=False)
            summed = product.result_l0c.next_read()
            # Preserve FP32 in GM; the Cube consumer still requires BF16 L1.
            mem_copy(value_l1.next_write(), summed)
            if direct == 1:
                mem_copy(
                    _token_rows_tile(
                        d_v_new_destination,
                        compact_row_start,
                        CHUNK_SIZE,
                        self.value_rows,
                        0,
                    ),
                    summed,
                )
            else:
                mem_copy(
                    tile_slice(
                        gm_value_scratch,
                        (CHUNK_SIZE, self.value_rows),
                        (get_block_idx(), 0),
                    ),
                    summed,
                )
            state_product = self.d_state_value_matmul
            if direct == 1:
                mem_copy(
                    state_product.token_gm_l1.next_write(),
                    _full_token_tile(w_source, source_row_start, KEY_DIM),
                )
            else:
                mem_copy(state_product.token_gm_l1.next_write(), w_tile)
            state_product._compute(
                value_l1.next_read(), state_product.token_gm_l1.next_read()
            )
            if direct == 0:
                _sync_cube_vector_handoff(1)
                for row in range(get_subblock_id(), valid_rows, get_subblock_dim()):
                    # Copy this value shard through the existing FP32 row channel.
                    mem_copy(
                        tile_slice(
                            vector.state_row.next_write(), (1, self.value_rows), (0, 0)
                        ),
                        tile_slice(
                            gm_value_scratch,
                            (1, self.value_rows),
                            (get_block_idx() * CHUNK_SIZE + row, 0),
                        ),
                    )
                    mem_copy(
                        tile_slice(
                            d_v_new_destination,
                            (1, self.value_rows),
                            (compact_row_start + row, 0),
                        ),
                        tile_slice(
                            vector.state_row.next_read(), (1, self.value_rows), (0, 0)
                        ),
                    )
                _sync_cube_vector_handoff(3)
            self.prepare_state_update()
            self.finish_state_update(self.d_state_value_matmul.next_read())
        # Chunks before this one still need the outgoing dH in GM.
        # The first chunk (or empty sequence) only writes a public result.
        if selected_chunk > 0 or write_dh0:
            mem_copy(
                tile_slice(
                    initial_state_gradient, (self.live_rows, KEY_DIM), (value_tile, 0)
                ),
                tile_slice(self.state_gradient, (self.live_rows, KEY_DIM), (0, 0)),
            )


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
        from cannbotdsl.core.toolchain.ascendc import npu_arch_mix_aiv_per_aic

        self.single_aiv = npu_arch_mix_aiv_per_aic() == 1
        self.aiv_parts = 1 if self.single_aiv else 2
        self.scale = scale
        self.value_parts = VALUE_DIM // value_shard_rows
        self.live_rows = value_shard_rows // self.aiv_parts
        self.cube_rows = max(CUBE_TILE_ROWS, value_shard_rows)
        self.aiv_rows = self.cube_rows // self.aiv_parts
        # State is sharded by value; token-major dR is sharded by token.
        # Cube/FIXP changes ownership at the two products without a VF transpose.
        self.value_rows = value_shard_rows
        resources = StateMatmulResources(
            value_shard_rows, single_aiv=self.single_aiv, operand_l1=shared_operand
        )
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
        self.direct_reverse = self.single_aiv and result_buffer is not None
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
        gm_value_scratch,
        gm_state_high,
        padded_layout: dtypes.int64,
        task_count: dtypes.int64,
        write_dh0: dtypes.int64,
        selected_task=None,
        selected_chunk=None,
        gm_qg=None,
        has_dht: dtypes.int64 = 1,
    ):
        vector = self.shared_vector
        if const_expr(vector is None):
            vector = StateGradientVector(window_rows=CHUNK_SIZE // self.aiv_parts)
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
        elif const_expr(self.single_aiv):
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
            if const_expr(self.single_aiv):
                value_tile = value_part
            else:
                value_tile = value_part * self.aiv_parts + get_subblock_id()
            (
                seq_idx,
                compact_token_start,
                first_chunk,
                chunks,
                seq_len,
                value_head,
                flat_chunk_start,
            ) = _metadata._task_info(gm_task_metadata, gm_sequence_lengths, task)
            state_rows = tile_slice(
                self.state_gradient, (self.live_rows, KEY_DIM), (0, 0)
            )
            terminal = tile_slice(
                gm_final_state_gradient[seq_idx, value_head, None, None],
                (self.live_rows, KEY_DIM),
                (value_tile, 0),
            )
            if const_expr(selected_task is None):
                self._load_terminal_state(terminal, has_dht)
            else:
                if selected_chunk + 1 < chunks:
                    mem_copy(
                        state_rows,
                        tile_slice(
                            gm_dh0[seq_idx, value_head, None, None],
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
            initial_state_gradient = gm_dh0[seq_idx, value_head, None, None]
            output_state_gradient_rows = tile_slice(
                self.output_state_gradient, (self.live_rows, KEY_DIM), (0, 0)
            )
            if const_expr(selected_task is None):
                iterations = chunks
            else:
                iterations = min(chunks, 1)
            for reverse_index in range(iterations):
                if const_expr(selected_task is None):
                    chunk = chunks - reverse_index - 1
                    gradient_slot = flat_chunk_start + task + chunk
                else:
                    chunk = selected_chunk
                    gradient_slot = get_block_idx()
                valid_rows = seq_len - chunk * CHUNK_SIZE
                if valid_rows > CHUNK_SIZE:
                    valid_rows = CHUNK_SIZE
                source_row_start = source_token_start + chunk * CHUNK_SIZE
                compact_row_start = gradient_slot * CHUNK_SIZE
                current_state_tile = tile_slice(
                    gm_state_gradients,
                    (self.live_rows, KEY_DIM),
                    (
                        (2 * gradient_slot + 1) * (VALUE_DIM // self.live_rows)
                        + value_tile,
                        0,
                    ),
                )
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
                window_rows = CHUNK_SIZE // self.aiv_parts
                if const_expr(self.single_aiv):
                    row = 0
                else:
                    row = get_subblock_id() * window_rows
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
                # Persistent callers retain their precomputed QTerm. Staged
                # callers form it below from the already loaded dO shard.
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
                product = self.d_v_new_state_matmul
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
                    _sync_cube_vector_handoff(0)
                elif const_expr(self.single_aiv):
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
                else:
                    product._publish_left(self.state_gradient)
                if direct == 1:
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
                if direct == 1:
                    mem_copy(
                        aqk_l1.next_write(),
                        _full_token_tile(matrix_source, matrix_row, CHUNK_SIZE),
                    )
                else:
                    mem_copy(aqk_l1.next_write(), aqk_tile)
                if direct == 1:
                    mem_copy(
                        do_l1.next_write(),
                        _token_rows_tile(
                            output_source,
                            source_row_start,
                            CHUNK_SIZE,
                            self.value_rows,
                            value_part,
                        ),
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
                # Preserve FP32 in GM; the Cube consumer still requires BF16 L1.
                mem_copy(value_l1.next_write(), summed)
                if direct == 1:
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
                else:
                    mem_copy(
                        tile_slice(
                            gm_value_scratch,
                            (CHUNK_SIZE, self.value_rows),
                            (get_block_idx(), 0),
                        ),
                        summed,
                    )
                state_product = self.d_state_value_matmul
                if const_expr(gm_qg is not None):
                    qg_source = gm_qg[storage_batch, value_head, None, None]
                    if direct == 1:
                        mem_copy(
                            state_product.token_gm_l1.next_write(),
                            _full_token_tile(qg_source, source_row_start, KEY_DIM),
                        )
                    else:
                        # Kg has been consumed. Reuse its private padded tile.
                        vector.copy_window(
                            qg_source,
                            source_row_start + row,
                            kg_tile,
                            row,
                            valid,
                            KEY_DIM,
                            False,
                        )
                        _sync_cube_vector_handoff(2)
                        mem_copy(state_product.token_gm_l1.next_write(), kg_tile)
                    qterm = state_product._matmul(
                        do_l1.next_read(), state_product.token_gm_l1.next_read()
                    )
                    if const_expr(self.direct_reverse):
                        # This independent UB Buffer owns its FIXPIPE channel.
                        # Publish before prepare_state_update consumes QTerm.
                        mem_copy(output_state_gradient_rows, qterm)
                        _sync_cube_vector_handoff(2)
                    elif const_expr(self.single_aiv):
                        # Use the same full-shard FIXPIPE->GM->UB exchange as
                        # the state contribution. The first local handoff
                        # publishes Cube's store before AIV reloads the tile.
                        mem_copy(output_state_gradient_tile, qterm)
                        _sync_cube_vector_handoff(2)
                        mem_copy(output_state_gradient_rows, output_state_gradient_tile)
                        # Complete this MTE2 read before Cube can reuse the
                        # even state slot for dR.T @ W later in the iteration.
                        _sync_cube_vector_handoff(2)
                    else:
                        mem_copy(output_state_gradient_rows, qterm.partition(dim=0))
                if direct == 1:
                    mem_copy(
                        state_product.token_gm_l1.next_write(),
                        _full_token_tile(w_source, source_row_start, KEY_DIM),
                    )
                else:
                    mem_copy(state_product.token_gm_l1.next_write(), w_tile)
                if const_expr(not self.single_aiv):
                    state_product._compute(
                        value_l1.next_read(), state_product.token_gm_l1.next_read()
                    )
                if direct == 0:
                    _sync_cube_vector_handoff(1)
                    if const_expr(self.single_aiv):
                        first_row, row_step = 0, 1
                    else:
                        first_row, row_step = get_subblock_id(), get_subblock_dim()
                    for output_row in range(first_row, valid_rows, row_step):
                        # Copy this value shard through the existing FP32 row channel.
                        mem_copy(
                            tile_slice(
                                vector.state_row.next_write(),
                                (1, self.value_rows),
                                (0, 0),
                            ),
                            tile_slice(
                                gm_value_scratch,
                                (1, self.value_rows),
                                (get_block_idx() * CHUNK_SIZE + output_row, 0),
                            ),
                        )
                        mem_copy(
                            tile_slice(
                                d_v_new_destination,
                                (1, self.value_rows),
                                (compact_row_start + output_row, value_part),
                            ),
                            tile_slice(
                                vector.state_row.next_read(),
                                (1, self.value_rows),
                                (0, 0),
                            ),
                        )
                    _sync_cube_vector_handoff(3)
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
                    _sync_cube_vector_handoff(3)
                    self.finish_state_update(output_state_gradient_rows)
                elif const_expr(self.single_aiv):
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
                else:
                    self.finish_state_update(state_product.next_read())
            if write_dh0 or (selected_task is not None and selected_chunk > 0):
                mem_copy(
                    tile_slice(
                        initial_state_gradient,
                        (self.live_rows, KEY_DIM),
                        (value_tile, 0),
                    ),
                    tile_slice(self.state_gradient, (self.live_rows, KEY_DIM), (0, 0)),
                )
            _sync_cube_vector_handoff(3)


class FullChunkStateBackward:
    """Full chunk Stage 2: keep operands in L1 and state columns in AIV UB."""

    def __init__(self, scale, dqg_cache=None, dr_cache=None, dw_cache=None):
        self.dqg_cache = dqg_cache
        self.dr_cache = dr_cache
        self.dw_cache = dw_cache
        self.scale = scale
        fp32_storage = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((2 * VALUE_DIM + 2, D_HALF)), depth=1
        ).next_write()
        self.state = fp32_storage[:VALUE_DIM, None]
        self.saved = fp32_storage[VALUE_DIM : 2 * VALUE_DIM, None]
        self.saved_low = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, D_HALF)), depth=1
        ).next_write()
        self.gate = fp32_storage[2 * VALUE_DIM : 2 * VALUE_DIM + 1, None]
        self.gate_product = fp32_storage[2 * VALUE_DIM + 1 : 2 * VALUE_DIM + 2, None]
        self.state_nz = Buffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((2 * VALUE_DIM, D_HALF)),
            data_format="nz",
            physical_layout=make_layout(
                (
                    ((2 * VALUE_DIM, D_HALF)[1] + 15) // 16,
                    ((2 * VALUE_DIM, D_HALF)[0] + 15) // 16,
                    16,
                    16,
                ),
                stride=(
                    ((2 * VALUE_DIM, D_HALF)[0] + 15) // 16 * 256 + NZ_BLOCK_WIDTH,
                    256,
                    16,
                    1,
                ),
            ),
        )
        self.saved_nz = Buffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((VALUE_DIM, D_HALF)),
            data_format="nz",
            physical_layout=make_layout(
                (
                    ((VALUE_DIM, D_HALF)[1] + 15) // 16,
                    ((VALUE_DIM, D_HALF)[0] + 15) // 16,
                    16,
                    16,
                ),
                stride=(
                    ((VALUE_DIM, D_HALF)[0] + 15) // 16 * 256 + NZ_BLOCK_WIDTH,
                    256,
                    16,
                    1,
                ),
            ),
        )
        self.state_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((2 * VALUE_DIM, KEY_DIM)), depth=1
        )
        self.saved_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((VALUE_DIM, KEY_DIM)), depth=1
        )
        result_width = D_HALF if dqg_cache is not None else KEY_DIM
        result_depth = 2 if dqg_cache is not None else 1
        self.result = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((VALUE_DIM, result_width)),
            depth=result_depth,
        )
        self.tokens = tuple(
            RingBuffer(
                MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, KEY_DIM)), depth=1
            )
            for _ in range(5)
        )
        self.aqk = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        )
        self.dr = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, VALUE_DIM)), depth=1
        )
        self.token_a = _cube_ring(
            MemLoc.L0A, dtypes.bfloat16, make_layout((CHUNK_SIZE, KEY_DIM)), depth=1
        )
        self.outer_a = _cube_ring(
            MemLoc.L0A, dtypes.bfloat16, make_layout((VALUE_DIM, CHUNK_SIZE)), depth=1
        )
        self.matrix_a = _cube_ring(
            MemLoc.L0A, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        )
        self.token_b = _cube_ring(
            MemLoc.L0B, dtypes.bfloat16, make_layout((CHUNK_SIZE, KEY_DIM)), depth=1
        )
        self.state_b = _cube_ring(
            MemLoc.L0B, dtypes.bfloat16, make_layout((VALUE_DIM, KEY_DIM)), depth=1
        )
        self.token_c = _cube_ring(
            MemLoc.L0C, dtypes.float32, make_layout((CHUNK_SIZE, KEY_DIM)), depth=1
        )
        self.state_c = _cube_ring(
            MemLoc.L0C, dtypes.float32, make_layout((VALUE_DIM, KEY_DIM)), depth=1
        )
        self.matrix_c = _cube_ring(
            MemLoc.L0C, dtypes.float32, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        )
        self.output_vector = StateOutputVector()

    @jit
    def _publish_state(self):
        # The AIVs own disjoint key columns. Preserve the exact BF16 high/low
        # split used by the dependent dKg product, and share high with dR.
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            packed, _ = update_mask(D_HALF, elem_bits=16)
            state_nz_stride = self.state_nz.physical_layout.stride[0]
            saved_nz_stride = self.saved_nz.physical_layout.stride[0]

            gate_gradient = vdups(0.0, dtypes.float32, mask=full)

            for row in range(VALUE_DIM):
                dh_row = vload(self.state, row * D_HALF)
                saved_state_row = vload(self.saved, row * D_HALF)

                gate_gradient = vmadd(dh_row, saved_state_row, gate_gradient, mask=full)

                saved_state_high = vcast(
                    saved_state_row,
                    dtypes.bfloat16,
                    mask=full,
                    rounding=RoundingMode.RN,
                )
                saved_high_pair = vreinterpret(
                    vpack(
                        vreinterpret_lanes(saved_state_high, dtypes.uint32),
                        dtypes.uint16,
                    ),
                    dtypes.bfloat16,
                )
                vstore_strided(
                    self.saved_nz,
                    row * NZ_BLOCK_WIDTH,
                    saved_high_pair,
                    packed,
                    block_stride=saved_nz_stride // NZ_BLOCK_WIDTH,
                    repeat_stride=0,
                )

                dh_high = vcast(dh_row, dtypes.bfloat16, mask=full)
                dh_low = vcast(
                    vsub(dh_row, vcast(dh_high, dtypes.float32, mask=full), mask=full),
                    dtypes.bfloat16,
                    mask=full,
                )
                dh_high_pair = vreinterpret(
                    vpack(vreinterpret_lanes(dh_high, dtypes.uint32), dtypes.uint16),
                    dtypes.bfloat16,
                )
                dh_low_pair = vreinterpret(
                    vpack(vreinterpret_lanes(dh_low, dtypes.uint32), dtypes.uint16),
                    dtypes.bfloat16,
                )
                vstore_strided(
                    self.state_nz,
                    row * NZ_BLOCK_WIDTH,
                    dh_high_pair,
                    packed,
                    block_stride=state_nz_stride // NZ_BLOCK_WIDTH,
                    repeat_stride=0,
                )
                vstore_strided(
                    self.state_nz,
                    (row + VALUE_DIM) * NZ_BLOCK_WIDTH,
                    dh_low_pair,
                    packed,
                    block_stride=state_nz_stride // NZ_BLOCK_WIDTH,
                    repeat_stride=0,
                )

            vstore(self.gate_product, 0, gate_gradient, full)
            vmem_bar("vst_vld")

        mem_copy(
            self.state_l1.next_write()[
                : (2 * VALUE_DIM, KEY_DIM)[0], : (2 * VALUE_DIM, KEY_DIM)[1]
            ].partition(dim=1, part_id=get_subblock_id()),
            self.state_nz,
        )

    @jit
    def _prepare_state(self, qterm):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            decay = vexp(vload(self.gate, 0), mask=full)
            for row in range(VALUE_DIM):
                offset = row * D_HALF
                decayed_row = vmul(vload(self.state, offset), decay, mask=full)
                qterm_row = vmuls(vload(qterm, offset), self.scale, mask=full)
                vstore(
                    self.state, offset, vadd(decayed_row, qterm_row, mask=full), full
                )
            vmem_bar("vst_vld")

    @jit
    def _finish_state(self, contribution):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for row in range(VALUE_DIM):
                offset = row * D_HALF
                vstore(
                    self.state,
                    offset,
                    vsub(
                        vload(self.state, offset),
                        vload(contribution, offset),
                        mask=full,
                    ),
                    full,
                )
            vmem_bar("vst_vld")

    @jit
    def _scale_result(self, result, scale: dtypes.float32):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for offset in range(0, (CHUNK_SIZE // 2) * KEY_DIM, D_HALF):
                vstore(
                    result, offset, vmuls(vload(result, offset), scale, mask=full), full
                )
            vmem_bar("vst_vld")

    @jit
    def _outer(self, left, right):
        mem_copy(self.outer_a.next_write(), left.permute((1, 0)))
        mem_copy(
            from_tensor(
                self.token_b.next_write(),
                data_format="nz",
                layout=make_layout((KEY_DIM, CHUNK_SIZE)),
            ),
            right.permute((1, 0)),
        )
        matmul(
            self.state_c.next_write(),
            self.outer_a.next_read(),
            from_tensor(
                self.token_b.next_read(),
                data_format="nz",
                layout=make_layout((KEY_DIM, CHUNK_SIZE)),
            ),
            init=True,
        )
        mem_copy(
            (
                from_tensor(
                    self.result.next_write(),
                    data_format="nd",
                    layout=make_layout((VALUE_DIM, D_HALF)),
                )
                if self.dqg_cache is not None
                else from_tensor(
                    self.result.next_write(), layout=make_layout((VALUE_DIM, D_HALF))
                )
            ),
            from_tensor(
                self.state_c.next_read(), layout=make_layout((VALUE_DIM, KEY_DIM))
            ).partition(dim=1),
        )

    @jit
    def _store_token_result(self, result, destination, resident=None):
        mem_copy(
            (
                from_tensor(
                    self.result.next_write(),
                    data_format="nd",
                    layout=make_layout((CHUNK_SIZE // 2, KEY_DIM)),
                )
                if self.dqg_cache is not None
                else from_tensor(
                    self.result.next_write(),
                    layout=make_layout((CHUNK_SIZE // 2, KEY_DIM)),
                )
            ),
            from_tensor(result, layout=make_layout((CHUNK_SIZE, KEY_DIM))).partition(
                dim=0
            ),
        )
        local_result = (
            from_tensor(
                self.result.next_read(),
                data_format="nd",
                layout=make_layout((CHUNK_SIZE // 2, KEY_DIM)),
            )
            if self.dqg_cache is not None
            else from_tensor(
                self.result.next_read(), layout=make_layout((CHUNK_SIZE // 2, KEY_DIM))
            )
        )
        if const_expr(resident is None):
            mem_copy(
                destination[
                    : (CHUNK_SIZE, KEY_DIM)[0], : (CHUNK_SIZE, KEY_DIM)[1]
                ].partition(dim=0, part_id=get_subblock_id()),
                local_result,
            )
        else:
            mem_copy(resident, local_result)

    @jit
    def _token_state(
        self, token, state, destination, scale: dtypes.float32, resident=None
    ):
        mem_copy(self.token_a.next_write(), token)
        mem_copy(self.state_b.next_write(), state.permute((1, 0)))
        matmul(
            self.token_c.next_write(),
            self.token_a.next_read(),
            self.state_b.next_read(),
            init=True,
        )
        mem_copy(
            (
                from_tensor(
                    self.result.next_write(),
                    data_format="nd",
                    layout=make_layout((CHUNK_SIZE // 2, KEY_DIM)),
                )
                if self.dqg_cache is not None
                else from_tensor(
                    self.result.next_write(),
                    layout=make_layout((CHUNK_SIZE // 2, KEY_DIM)),
                )
            ),
            from_tensor(
                self.token_c.next_read(), layout=make_layout((CHUNK_SIZE, KEY_DIM))
            ).partition(dim=0),
        )
        result = (
            from_tensor(
                self.result.next_read(),
                data_format="nd",
                layout=make_layout((CHUNK_SIZE // 2, KEY_DIM)),
            )
            if self.dqg_cache is not None
            else from_tensor(
                self.result.next_read(), layout=make_layout((CHUNK_SIZE // 2, KEY_DIM))
            )
        )
        self._scale_result(result, scale)
        if const_expr(resident is None):
            mem_copy(
                destination[
                    : (CHUNK_SIZE, KEY_DIM)[0], : (CHUNK_SIZE, KEY_DIM)[1]
                ].partition(dim=0, part_id=get_subblock_id()),
                result,
            )
        else:
            mem_copy(resident, result)

    @jit
    def run_step(
        self,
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
        padded_layout: dtypes.int64,
        task: dtypes.int64,
        chunk: dtypes.int64,
        scratch_qg,
        scratch_kg,
        scratch_w,
        scratch_v,
        scratch_do,
        scratch_aqk,
        write_dh0: dtypes.int64,
        tail_safe: Constexpr[bool] = False,
    ):
        (
            sequence,
            compact_start,
            first_chunk,
            chunks,
            length,
            head,
            flat_chunk_start,
        ) = _metadata._task_info(
            stage_two_gm_task_metadata, stage_two_gm_sequence_lengths, task
        )
        valid_rows = min(CHUNK_SIZE, length - chunk * CHUNK_SIZE)
        batch = sequence
        token_row = chunk * CHUNK_SIZE
        if not padded_layout:
            batch = 0
            token_row = token_row + compact_start
        matrix_batch = dtypes.int64(batch)
        matrix_row = token_row
        saved_batch = dtypes.int64(batch)
        saved_chunk = dtypes.int64(chunk)
        if not padded_layout:
            saved_batch = 0
            saved_chunk = _tnd_chunk_index(compact_start, sequence, chunk)
        destination_row = get_block_idx() * CHUNK_SIZE
        # Full chunks are the only callers; every view preserves original GM strides.
        gm_qg = _full_token_tile(
            stage_two_gm_qg[batch, head, None, None], token_row, KEY_DIM
        )
        gm_kg = _full_token_tile(
            stage_two_gm_kg[batch, head, None, None], token_row, KEY_DIM
        )
        gm_w = _full_token_tile(
            stage_two_gm_w[batch, head, None, None], token_row, KEY_DIM
        )
        gm_v_new = _full_token_tile(
            stage_two_gm_v_new[batch, head, None, None], token_row, VALUE_DIM
        )
        gm_do = _full_token_tile(
            stage_two_gm_output_gradient[batch, head, None, None], token_row, VALUE_DIM
        )
        gm_aqk = _full_token_tile(
            stage_two_gm_Aqk[matrix_batch, head, None, None], matrix_row, CHUNK_SIZE
        )
        gm_d_v_new = _full_token_tile(
            stage_two_gm_d_v_new[0, 0, None, None], destination_row, VALUE_DIM
        )
        gm_dqg = _full_token_tile(
            stage_two_gm_d_qg[0, 0, None, None], destination_row, KEY_DIM
        )
        gm_dkg = _full_token_tile(
            stage_two_gm_d_kg[0, 0, None, None], destination_row, KEY_DIM
        )
        gm_dw = _full_token_tile(
            stage_two_gm_d_w[0, 0, None, None], destination_row, KEY_DIM
        )
        if chunk == chunks - 1:
            mem_copy(
                self.state,
                tile_slice(
                    stage_two_gm_final_state_gradient[sequence, head, None, None],
                    (VALUE_DIM, D_HALF),
                    (0, get_subblock_id()),
                ),
            )
        else:
            mem_copy(
                self.state,
                tile_slice(
                    stage_two_gm_dh0[sequence, head, None, None],
                    (VALUE_DIM, D_HALF),
                    (0, get_subblock_id()),
                ),
            )
        saved_source = stage_two_gm_chunk_states[
            saved_batch, head, saved_chunk, None, None
        ]
        if const_expr(saved_source.dtype == dtypes.bfloat16):
            for saved_value_row in range(VALUE_DIM):
                mem_copy(
                    self.saved_low,
                    tile_slice(
                        saved_source, (1, D_HALF), (saved_value_row, get_subblock_id())
                    ),
                )
                _promote_state_row(
                    tile_slice(self.saved, (1, D_HALF), (saved_value_row, 0)),
                    self.saved_low,
                )
        else:
            mem_copy(
                self.saved,
                tile_slice(saved_source, (VALUE_DIM, D_HALF), (0, get_subblock_id())),
            )
        mem_copy(
            self.gate,
            tile_slice(
                stage_two_gm_g_cumsum[batch, head, None, None],
                (1, D_HALF),
                (token_row + valid_rows - 1, get_subblock_id()),
            ),
        )
        if const_expr(tail_safe):
            if valid_rows < CHUNK_SIZE:
                tail_vector = StateGradientVector(double_window=True)
                half_offset = get_subblock_id() * (CHUNK_SIZE // 2)
                live_rows = max(0, min(CHUNK_SIZE // 2, valid_rows - half_offset))
                scratch_slot_row = get_block_idx() * CHUNK_SIZE + half_offset
                tail_vector.copy_window(
                    stage_two_gm_qg[batch, head, None, None],
                    token_row + half_offset,
                    scratch_qg,
                    scratch_slot_row,
                    live_rows,
                    KEY_DIM,
                    False,
                )
                tail_vector.copy_window(
                    stage_two_gm_kg[batch, head, None, None],
                    token_row + half_offset,
                    scratch_kg,
                    scratch_slot_row,
                    live_rows,
                    KEY_DIM,
                    False,
                )
                tail_vector.copy_window(
                    stage_two_gm_w[batch, head, None, None],
                    token_row + half_offset,
                    scratch_w,
                    scratch_slot_row,
                    live_rows,
                    KEY_DIM,
                    False,
                )
                tail_vector.copy_window(
                    stage_two_gm_v_new[batch, head, None, None],
                    token_row + half_offset,
                    scratch_v,
                    scratch_slot_row,
                    live_rows,
                    VALUE_DIM,
                    False,
                )
                tail_vector.copy_window(
                    stage_two_gm_output_gradient[batch, head, None, None],
                    token_row + half_offset,
                    scratch_do,
                    scratch_slot_row,
                    live_rows,
                    VALUE_DIM,
                    False,
                )
                tail_vector.copy_window(
                    stage_two_gm_Aqk[matrix_batch, head, None, None],
                    matrix_row + half_offset,
                    scratch_aqk,
                    scratch_slot_row,
                    live_rows,
                    CHUNK_SIZE,
                    False,
                    valid_rows,
                )
                _sync_cube_vector_handoff(0)
                mem_copy(
                    self.tokens[0].next_write(),
                    tile_slice(scratch_qg, (CHUNK_SIZE, KEY_DIM), (get_block_idx(), 0)),
                )
                mem_copy(
                    self.tokens[1].next_write(),
                    tile_slice(scratch_kg, (CHUNK_SIZE, KEY_DIM), (get_block_idx(), 0)),
                )
                mem_copy(
                    self.tokens[2].next_write(),
                    tile_slice(scratch_w, (CHUNK_SIZE, KEY_DIM), (get_block_idx(), 0)),
                )
                mem_copy(
                    self.tokens[3].next_write(),
                    tile_slice(
                        scratch_v, (CHUNK_SIZE, VALUE_DIM), (get_block_idx(), 0)
                    ),
                )
                mem_copy(
                    self.tokens[4].next_write(),
                    tile_slice(
                        scratch_do, (CHUNK_SIZE, VALUE_DIM), (get_block_idx(), 0)
                    ),
                )
                mem_copy(
                    self.aqk.next_write(),
                    tile_slice(
                        scratch_aqk, (CHUNK_SIZE, CHUNK_SIZE), (get_block_idx(), 0)
                    ),
                )
            else:
                # Load each immutable token tile once for all its Cube consumers.
                mem_copy(self.tokens[0].next_write(), gm_qg)
                mem_copy(self.tokens[1].next_write(), gm_kg)
                mem_copy(self.tokens[2].next_write(), gm_w)
                mem_copy(self.tokens[3].next_write(), gm_v_new)
                mem_copy(self.tokens[4].next_write(), gm_do)
                mem_copy(self.aqk.next_write(), gm_aqk)
        else:
            # Load each immutable token tile once for all its Cube consumers.
            mem_copy(self.tokens[0].next_write(), gm_qg)
            mem_copy(self.tokens[1].next_write(), gm_kg)
            mem_copy(self.tokens[2].next_write(), gm_w)
            mem_copy(self.tokens[3].next_write(), gm_v_new)
            mem_copy(self.tokens[4].next_write(), gm_do)
            mem_copy(self.aqk.next_write(), gm_aqk)
        qg_l1, kg_l1, w_l1, v_new_l1, do_l1 = (
            self.tokens[0].next_read(),
            self.tokens[1].next_read(),
            self.tokens[2].next_read(),
            self.tokens[3].next_read(),
            self.tokens[4].next_read(),
        )
        aqk_l1 = self.aqk.next_read()
        self._publish_state()
        mem_copy(
            tile_slice(
                stage_two_gm_d_gate_last[0, 0, None, None],
                (1, D_HALF),
                (get_block_idx(), get_subblock_id()),
            ),
            self.gate_product,
        )
        mem_copy(
            self.saved_l1.next_write()[
                : (VALUE_DIM, KEY_DIM)[0], : (VALUE_DIM, KEY_DIM)[1]
            ].partition(dim=1, part_id=get_subblock_id()),
            self.saved_nz,
        )
        dh_packed_l1 = self.state_l1.next_read()
        dh_high_l1 = tile_slice(dh_packed_l1, (VALUE_DIM, KEY_DIM), (0, 0))
        dh_low_l1 = tile_slice(dh_packed_l1, (VALUE_DIM, KEY_DIM), (1, 0))
        saved_state_l1 = self.saved_l1.next_read()
        # dAqk has no state dependency. Masking overlaps the following products.
        mem_copy(self.token_a.next_write(), do_l1)
        mem_copy(self.token_b.next_write(), v_new_l1)
        matmul(
            self.matrix_c.next_write(),
            self.token_a.next_read(),
            self.token_b.next_read(),
            init=True,
        )
        mem_copy(
            self.output_vector.matrix_in.next_write(),
            self.matrix_c.next_read().partition(dim=0),
        )
        self.output_vector.mask_matrix(
            tile_slice(
                stage_two_gm_d_Aqk, (CHUNK_SIZE, CHUNK_SIZE), (get_block_idx(), 0)
            ),
            valid_rows,
            get_subblock_id(),
        )
        # high/low already capture dH_next, so the independent Q contribution
        # can update the private FP32 state while Cube starts computing dR.
        if const_expr(not tail_safe):
            self._outer(do_l1, qg_l1)
            self._prepare_state(
                (
                    from_tensor(
                        self.result.next_read(),
                        data_format="nd",
                        layout=make_layout((VALUE_DIM, D_HALF)),
                    )
                    if self.dqg_cache is not None
                    else from_tensor(
                        self.result.next_read(), layout=make_layout((VALUE_DIM, D_HALF))
                    )
                )
            )
        # Keep the accepted L0C accumulation order and FP32 public scratch.
        mem_copy(self.token_a.next_write(), kg_l1)
        mem_copy(self.state_b.next_write(), dh_high_l1)
        dr_l0c = self.token_c.next_write()
        matmul(dr_l0c, self.token_a.next_read(), self.state_b.next_read(), init=True)
        mem_copy(self.matrix_a.next_write(), aqk_l1.permute((1, 0)))
        mem_copy(
            from_tensor(
                self.token_b.next_write(),
                data_format="nz",
                layout=make_layout((KEY_DIM, CHUNK_SIZE)),
            ),
            do_l1.permute((1, 0)),
        )
        matmul(
            dr_l0c,
            self.matrix_a.next_read(),
            from_tensor(
                self.token_b.next_read(),
                data_format="nz",
                layout=make_layout((KEY_DIM, CHUNK_SIZE)),
            ),
            init=False,
        )
        dr_fp32 = self.token_c.next_read()
        self._store_token_result(dr_fp32, gm_d_v_new, self.dr_cache)
        mem_copy(self.dr.next_write(), dr_fp32)
        dr_l1 = self.dr.next_read()
        if const_expr(tail_safe):
            self._outer(do_l1, qg_l1)
            self._prepare_state(
                (
                    from_tensor(
                        self.result.next_read(),
                        data_format="nd",
                        layout=make_layout((VALUE_DIM, D_HALF)),
                    )
                    if self.dqg_cache is not None
                    else from_tensor(
                        self.result.next_read(), layout=make_layout((VALUE_DIM, D_HALF))
                    )
                )
            )
        self._outer(dr_l1, w_l1)
        self._finish_state(
            (
                from_tensor(
                    self.result.next_read(),
                    data_format="nd",
                    layout=make_layout((VALUE_DIM, D_HALF)),
                )
                if self.dqg_cache is not None
                else from_tensor(
                    self.result.next_read(), layout=make_layout((VALUE_DIM, D_HALF))
                )
            )
        )
        if chunk > 0 or write_dh0:
            mem_copy(
                tile_slice(
                    stage_two_gm_dh0[sequence, head, None, None],
                    (VALUE_DIM, D_HALF),
                    (0, get_subblock_id()),
                ),
                self.state,
            )
        self._token_state(do_l1, saved_state_l1, gm_dqg, self.scale, self.dqg_cache)
        mem_copy(self.token_a.next_write(), v_new_l1)
        dkg_left = self.token_a.next_read()
        mem_copy(self.state_b.next_write(), dh_high_l1.permute((1, 0)))
        dkg_l0c = self.token_c.next_write()
        matmul(dkg_l0c, dkg_left, self.state_b.next_read(), init=True)
        mem_copy(self.state_b.next_write(), dh_low_l1.permute((1, 0)))
        matmul(dkg_l0c, dkg_left, self.state_b.next_read(), init=False)
        self._store_token_result(self.token_c.next_read(), gm_dkg)
        self._token_state(dr_l1, saved_state_l1, gm_dw, -1.0, self.dw_cache)


# Per-chunk state-gradient data flow
# ---------------------------------------------------------------------------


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
    from cannbotdsl.core.toolchain.ascendc import npu_arch_mix_aiv_per_aic

    single_aiv = npu_arch_mix_aiv_per_aic() == 1
    window_rows = CHUNK_SIZE if single_aiv else CHUNK_SIZE // 2
    matmul = StateGradientMatmul(split_fixpipe=not single_aiv)
    vector = StateGradientVector(window_rows=window_rows)
    output_vector = StateOutputVector(window_rows)
    block_idx = get_block_idx()
    if const_expr(single_aiv):
        row_part = 0
    else:
        row_part = get_subblock_id()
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
            # Publish dAqk directly to the two AIVs. Its masking can run
            # while Cube computes QTerm and loads the next chunk.
            matmul.compute_d_Aqk(
                output_tile, value_tile, output_vector.matrix_in.next_write()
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
                output_vector.matrix_in.next_write(),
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
            # Single-AIV local handoffs share the same READY/RELEASE pair.
            if const_expr(not single_aiv):
                _sync_cube_vector_handoff(3)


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
):
    """Finish the current chunk using the two live per-core state slots."""
    from cannbotdsl.core.toolchain.ascendc import npu_arch_mix_aiv_per_aic

    single_aiv = npu_arch_mix_aiv_per_aic() == 1
    window_rows = CHUNK_SIZE if single_aiv else CHUNK_SIZE // 2
    matmul = StateGradientMatmul(split_fixpipe=not single_aiv)
    vector = StateGradientVector(window_rows=window_rows)
    # A6's 376-KiB usable UB budget admits 64-row state reductions alongside
    # the three live gradient tiles. Keep A5's smaller batch specialization.
    pre_vector = StateReductionVector(
        rows=64 if single_aiv else 16,
        stage_bf16=not single_aiv or gm_chunk_states.dtype == dtypes.float32,
        direct_l1=single_aiv,
    )
    post_vector = StateReductionResultVector(window_rows)
    if const_expr(gm_d_Aqk is not None):
        output_vector = StateOutputVector(window_rows)
    state_cast = None
    if const_expr(not single_aiv):
        state_cast = BackwardCastVector(KEY_DIM, rows=16)
    saved_bf16_cache = None
    if const_expr(single_aiv and gm_chunk_states.dtype == dtypes.bfloat16):
        saved_bf16_cache = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((VALUE_DIM, KEY_DIM))
        )
    saved_state_cast = None
    if const_expr(not single_aiv or gm_chunk_states.dtype == dtypes.bfloat16):
        saved_state_cast = BackwardCastVector(
            KEY_DIM, rows=16, stage_fp32=not single_aiv
        )
    direct_resident_cast = single_aiv and resident_dr is not None
    d_v_new_cast = BackwardCastVector(
        VALUE_DIM,
        rows=CHUNK_SIZE if direct_resident_cast else 16,
        stage_fp32=not direct_resident_cast,
        split_output=not direct_resident_cast,
    )
    block_idx = get_block_idx()
    if const_expr(single_aiv):
        row_part = 0
    else:
        row_part = get_subblock_id()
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
        compact_row_start = gradient_slot * CHUNK_SIZE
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
        if direct_gm == 1:
            # Keep the FP32 state/high-low numerical path unchanged.
            # Only bypass row staging and copy completed gradients to
            # their final compact GM tiles directly.
            value_tile = _full_token_tile(v_new_source, source_row_start, VALUE_DIM)
            output_tile = _full_token_tile(
                output_source, source_token_start + chunk * CHUNK_SIZE, VALUE_DIM
            )
            d_value_tile = _full_token_tile(
                d_v_new_source, compact_row_start, VALUE_DIM
            )
            d_qg_tile = _full_token_tile(d_qg_destination, compact_row_start, KEY_DIM)
            d_kg_tile = _full_token_tile(d_kg_destination, compact_row_start, KEY_DIM)
            d_w_tile = _full_token_tile(d_w_destination, compact_row_start, KEY_DIM)
            current_state = tile_slice(
                gm_state_gradients,
                (VALUE_DIM, KEY_DIM),
                (2 * gradient_slot + 1, 0),
            )
            state_batch = dtypes.int64(storage_batch)
            state_chunk = dtypes.int64(chunk)
            if not padded_layout:
                state_batch = 0
                state_chunk = _tnd_chunk_index(compact_token_start, seq_idx, chunk)
            saved_state = gm_chunk_states[
                state_batch, value_head, state_chunk, None, None
            ]
            cached_output_l1 = None
            cached_value_l1 = None
            if const_expr(gm_d_Aqk is not None):
                cached_output_l1, cached_value_l1 = matmul.compute_d_Aqk(
                    output_tile, value_tile, output_vector.matrix_in.next_write()
                )
            if const_expr(not single_aiv):
                state_cast.run_split(
                    current_state,
                    tile_slice(
                        gm_state_high,
                        (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                        (block_idx, 0),
                    ),
                    tile_slice(
                        gm_state_residual,
                        (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                        (block_idx, 0),
                    ),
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
                publish_private=not single_aiv,
            )
            d_v_new_cast.run(
                d_value_tile,
                tile_slice(
                    gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)
                ),
                resident_source=resident_dr,
            )
            d_gate_last = tile_slice(
                d_gate_destination, (1, KEY_DIM), (gradient_slot, 0)
            )
            if const_expr(single_aiv):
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
            _sync_cube_vector_handoff(0)
            if const_expr(gm_d_Aqk is not None):
                output_vector.mask_matrix(
                    tile_slice(gm_d_Aqk, (CHUNK_SIZE, CHUNK_SIZE), (gradient_slot, 0)),
                    valid_rows,
                    row_part,
                )
            if const_expr(not single_aiv):
                pre_vector.reduce_gate_last(
                    current_state, saved_state, d_gate_last, row_part
                )
            saved_state_l1 = matmul.load_saved_state(saved_state_operand)
            saved_state_l0b = matmul.load_saved_state_right(saved_state_l1, True)
            matmul.compute_token_state(
                output_tile,
                saved_state_operand,
                post_vector.result.next_write(),
                True,
                split_result=not single_aiv,
                saved_state_l1=saved_state_l1,
                saved_state_l0b=saved_state_l0b,
                token_l1=cached_output_l1 if single_aiv else None,
            )
            post_vector.finish_token_gradient(
                d_qg_tile, scale, row_part, resident=resident_dqg
            )
            matmul.compute_token_state(
                tile_slice(
                    gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)
                ),
                saved_state_operand,
                post_vector.result.next_write(),
                True,
                split_result=not single_aiv,
                saved_state_l1=saved_state_l1,
                saved_state_l0b=saved_state_l0b,
            )
            post_vector.finish_token_gradient(
                d_w_tile, -1.0, row_part, resident=resident_dw
            )
            matmul.compute_token_state_split(
                value_tile,
                (
                    pre_vector.high_l1
                    if single_aiv
                    else tile_slice(
                        gm_state_high,
                        (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                        (block_idx, 0),
                    )
                ),
                (
                    pre_vector.low_l1
                    if single_aiv
                    else tile_slice(
                        gm_state_residual,
                        (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                        (block_idx, 0),
                    )
                ),
                d_kg_tile,
                token_l1=cached_value_l1 if single_aiv else None,
            )
            _sync_cube_vector_handoff(3)
        else:
            row = row_part * window_rows
            valid = max(0, min(window_rows, valid_rows - row))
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
            vector.copy_window(
                d_v_new_source,
                compact_row_start + row,
                tile_slice(
                    gm_d_v_new_scratch,
                    (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                row,
                valid,
                KEY_DIM,
                True,
            )
            current_state = tile_slice(
                gm_state_gradients,
                (VALUE_DIM, KEY_DIM),
                (2 * gradient_slot + 1, 0),
            )
            state_batch = dtypes.int64(storage_batch)
            state_chunk = dtypes.int64(chunk)
            if not padded_layout:
                state_batch = 0
                state_chunk = _tnd_chunk_index(compact_token_start, seq_idx, chunk)
            saved_state = gm_chunk_states[
                state_batch, value_head, state_chunk, None, None
            ]
            if const_expr(not single_aiv):
                state_cast.run_split(
                    current_state,
                    tile_slice(
                        gm_state_high,
                        (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                        (block_idx, 0),
                    ),
                    tile_slice(
                        gm_state_residual,
                        (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                        (block_idx, 0),
                    ),
                )
            # Keep a private contiguous Cube operand. BF16 also remains in UB
            # for gate reduction; recomputed FP32 retains its original cast.
            saved_state_operand = tile_slice(
                gm_saved_state_high,
                (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                (block_idx, 0),
            )
            saved_state_operand = _prepare_saved_state_operand(
                saved_state, saved_state_operand, saved_state_cast, saved_bf16_cache
            )
            if const_expr(single_aiv):
                if valid_rows < CHUNK_SIZE:
                    # Both persistent and staged reload the padded dR tile from GM.
                    vec_sync_notify(PIPE.MTE3, PIPE.MTE2, 0)
                    vec_sync_wait(PIPE.MTE3, PIPE.MTE2, 0)
            d_v_new_cast.run(
                tile_slice(
                    gm_d_v_new_scratch,
                    (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                tile_slice(
                    gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)
                ),
                resident_source=resident_dr,
            )
            d_gate_last = tile_slice(
                d_gate_destination, (1, KEY_DIM), (gradient_slot, 0)
            )
            if const_expr(single_aiv):
                pre_vector.prepare_state_operands(
                    current_state,
                    saved_state,
                    tile_slice(
                        gm_state_high,
                        (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                        (block_idx, 0),
                    ),
                    tile_slice(
                        gm_state_residual,
                        (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                        (block_idx, 0),
                    ),
                    d_gate_last,
                    cached_saved=saved_bf16_cache,
                    prepared_saved=saved_state_operand,
                )
            _sync_cube_vector_handoff(0)
            if const_expr(gm_d_Aqk is not None):
                matmul.compute_d_Aqk(
                    tile_slice(
                        gm_masked_output_gradient,
                        (CHUNK_SIZE, VALUE_DIM),
                        (block_idx, 0),
                    ),
                    tile_slice(
                        gm_masked_v_new, (CHUNK_SIZE, VALUE_DIM), (block_idx, 0)
                    ),
                    output_vector.matrix_in.next_write(),
                )
                output_vector.mask_matrix(
                    tile_slice(gm_d_Aqk, (CHUNK_SIZE, CHUNK_SIZE), (gradient_slot, 0)),
                    valid_rows,
                    row_part,
                )
            if const_expr(not single_aiv):
                pre_vector.reduce_gate_last(
                    current_state, saved_state, d_gate_last, row_part
                )
            saved_state_l1 = matmul.load_saved_state(saved_state_operand)
            saved_state_l0b = matmul.load_saved_state_right(saved_state_l1, True)
            matmul.compute_token_state(
                tile_slice(
                    gm_masked_output_gradient,
                    (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                saved_state_operand,
                post_vector.result.next_write(),
                True,
                split_result=not single_aiv,
                saved_state_l1=saved_state_l1,
                saved_state_l0b=saved_state_l0b,
            )
            post_vector.finish_token_gradient(
                tile_slice(gm_d_qg_scratch, (CHUNK_SIZE, KEY_DIM), (block_idx, 0)),
                scale,
                row_part,
                resident=resident_dqg,
            )
            matmul.compute_token_state(
                tile_slice(
                    gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)
                ),
                saved_state_operand,
                post_vector.result.next_write(),
                True,
                split_result=not single_aiv,
                saved_state_l1=saved_state_l1,
                saved_state_l0b=saved_state_l0b,
            )
            post_vector.finish_token_gradient(
                tile_slice(gm_d_w_scratch, (CHUNK_SIZE, KEY_DIM), (block_idx, 0)),
                -1.0,
                row_part,
                resident=resident_dw,
            )
            matmul.compute_token_state_split(
                tile_slice(
                    gm_masked_v_new,
                    (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                tile_slice(
                    gm_state_high,
                    (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                tile_slice(
                    gm_state_residual,
                    (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                tile_slice(
                    gm_d_kg_scratch,
                    (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
            )
            _sync_cube_vector_handoff(2)
            row = row_part * window_rows
            valid = max(0, min(window_rows, valid_rows - row))
            compact_row = compact_row_start + row
            if const_expr(resident_dqg is None):
                vector.copy_window(
                    tile_slice(
                        gm_d_qg_scratch,
                        (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                        (block_idx, 0),
                    ),
                    row,
                    d_qg_destination,
                    compact_row,
                    valid,
                    KEY_DIM,
                    True,
                )
            vector.copy_window(
                tile_slice(
                    gm_d_kg_scratch,
                    (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                row,
                d_kg_destination,
                compact_row,
                valid,
                KEY_DIM,
                True,
            )
            if const_expr(resident_dw is None):
                vector.copy_window(
                    tile_slice(
                        gm_d_w_scratch,
                        (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                        (block_idx, 0),
                    ),
                    row,
                    d_w_destination,
                    compact_row,
                    valid,
                    KEY_DIM,
                    True,
                )
            _sync_cube_vector_handoff(3)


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
            self.high_l1, self.low_l1, self.saved_l1 = tuple(
                Buffer(
                    MemLoc.L1,
                    dtypes.bfloat16,
                    make_layout((VALUE_DIM, KEY_DIM)),
                    data_format="nz",
                )
                for _ in range(3)
            )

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
                    _promote_state_row(self.saved_state.next_write(), cached_tile)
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
                        state = vload(saved, row * saved.physical_layout.stride[0])
                        if const_expr(gm_saved_state.dtype == dtypes.float32):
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
                            gate_state = state
                            saved_bits = vload(
                                cached_tile, row * cached_tile.physical_layout.stride[0]
                            )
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
                        self._store_state_nz(
                            saved_low,
                            row,
                            saved_bits,
                            gm_saved_state.dtype == dtypes.float32,
                        )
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
        self, gm_destination, scale: dtypes.float32, row_part, resident=None
    ):
        result = self.result.next_read()
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for half in range(self.rows * KEY_DIM // D_HALF):
                offset = half * D_HALF
                vstore(
                    result, offset, vmuls(vload(result, offset), scale, mask=full), full
                )
        if const_expr(resident is None):
            mem_copy(
                tile_slice(gm_destination, (self.rows, KEY_DIM), (row_part, 0)),
                result,
            )
        else:
            mem_copy(resident, result)


class StateOutputVector:
    """Mask the rows of the causal matrix owned by this Vector."""

    def __init__(self, rows=CHUNK_SIZE // 2):
        self.rows = rows
        self.matrix_in = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((rows, CHUNK_SIZE)),
            depth=2,
        )
        self.matrix_out = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((rows, CHUNK_SIZE)),
            depth=1,
        )

    def mask_matrix(self, gm_matrix, valid_rows, subblock_idx):
        # tile_slice offsets count whole row tiles.
        owned_rows = tile_slice(gm_matrix, (self.rows, CHUNK_SIZE), (subblock_idx, 0))
        self._mask_matrix(
            self.matrix_in.next_read(),
            self.matrix_out.next_write(),
            valid_rows,
            subblock_idx,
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

    def __init__(self, *, split_fixpipe: bool = True):
        self.split_fixpipe = split_fixpipe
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

    def _l0c_fixpipe_source(self, src):
        if self.split_fixpipe:
            return src.partition(dim=0)
        return src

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
        mem_copy(
            ub_result, self._l0c_fixpipe_source(self.matrix_result_l0c.next_read())
        )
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
        split_result=True,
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
        if const_expr(split_result):
            result = result.partition(dim=0)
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
def _cast_state_operand_nz(dst, src, scratch, rows, cols):
    """Cast one FP32 operand to BF16 NZ, preserving its logical axes."""
    src_stride = src.physical_layout.stride[0]
    nz_stride = dst.physical_layout.stride[0]
    if const_expr(cols == NZ_BLOCK_WIDTH and src_stride == cols):
        # One NZ column block has the same element order as packed ND.
        # Cast complete consecutive rows together; do not exchange any axes.
        with vf(mode="simd"):
            for offset in range(0, rows * cols, D_HALF):
                mask, _ = update_mask(min(D_HALF, rows * cols - offset), elem_bits=32)
                value = vcast(
                    vload(src, offset),
                    dtypes.bfloat16,
                    mask=mask,
                    rounding=RoundingMode.RN,
                )
                vstore_pack(dst, offset, value, mask, pack_mode=PackMode.B32_TO_B16)
            vmem_bar("vst_vld")
    else:
        with vf(mode="simd"):
            for row in range(rows):
                for col in range(0, cols, D_HALF):
                    mask, _ = update_mask(min(D_HALF, cols - col), elem_bits=32)
                    value = vcast(
                        vload(src, row * src_stride + col),
                        dtypes.bfloat16,
                        mask=mask,
                        rounding=RoundingMode.RN,
                    )
                    vstore_pack(
                        scratch, col, value, mask, pack_mode=PackMode.B32_TO_B16
                    )
                vmem_bar("vst_vld")
                for col in range(0, cols, KEY_DIM):
                    mask16, _ = update_mask(min(KEY_DIM, cols - col), elem_bits=16)
                    vstore_strided(
                        dst,
                        row * NZ_BLOCK_WIDTH + (col // NZ_BLOCK_WIDTH) * nz_stride,
                        vload(scratch, col),
                        mask16,
                        block_stride=nz_stride // NZ_BLOCK_WIDTH,
                        repeat_stride=0,
                    )
                vmem_bar("vst_vld")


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
        self.operand_nz = resources.operand_nz
        self.row_scratch = resources.row_scratch
        self.result_to_vector = resources.result_to_vector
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
    def _publish_left(self, operand):
        _cast_state_operand_nz(
            self.operand_nz,
            operand,
            self.row_scratch,
            self.operand_shape[0] // 2,
            self.operand_shape[1],
        )
        destination = self.operand_l1.next_write()[
            : self.operand_shape[0], : self.operand_shape[1]
        ].partition(dim=0, part_id=get_subblock_id())
        mem_copy(
            destination,
            tile_slice(
                self.operand_nz,
                (self.operand_shape[0] // 2, self.operand_shape[1]),
                (0, 0),
            ),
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
    def _compute(self, operand, token):
        source = self._matmul(operand, token).partition(dim=0)
        mem_copy(
            from_tensor(
                self.result_to_vector.next_write(),
                layout=make_layout((self.result_shape[0] // 2, self.result_shape[1])),
            ),
            source,
        )

    @jit
    def next_read(self):
        return from_tensor(
            self.result_to_vector.next_read(),
            layout=make_layout((self.result_shape[0] // 2, self.result_shape[1])),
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
