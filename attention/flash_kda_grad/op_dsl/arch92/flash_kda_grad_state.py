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
    range_constexpr,
)
from cannbotdsl.lang.control_flow import range as drange
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_subblock_dim, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import cube_fill_l1_zero, mem_copy
from cannbotdsl.ops.sync import (
    PIPE,
    cube_sync_pipe,
    vec_sync_all,
    vec_sync_notify,
    vec_sync_wait,
)
from cannbotdsl.ops.reg import (
    PackMode,
    RegLayout,
    UnpackMode,
    create_mask,
    update_mask,
    vadd,
    vcast,
    vdeinterleave,
    vdups,
    vexp,
    vinterleave,
    vload,
    vload_unpack,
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
        _split_bf16_odd,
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
        _split_bf16_odd,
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
        staging=None,
    ):
        self.width = width
        self.rows = rows
        self.source = None
        if stage_fp32:
            self.source = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((rows, width)), depth=1
            )
        if staging is None:
            low_storage = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout(((2 if split_output else 1) * rows, width)),
                depth=1,
            ).next_write()
        else:
            low_storage = from_tensor(
                staging,
                dtype=dtypes.bfloat16,
                layout=make_layout(((2 if split_output else 1) * rows, width)),
            )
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
    def prepare_state_update(self, source=None, decays=None, slot: dtypes.int64 = 0):
        """Decay and output-state addition need no dR.T @ W result."""
        if const_expr(source is None):
            source = self.state_gradient
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            # dH is value-major. Load both adjacent halves of each row
            # while the matching QTerm row is live, keeping both decay
            # vectors in registers instead of walking the tile twice.
            if const_expr(decays is None):
                left_decay = vexp(vload(self.gate_last, 0), mask=mask)
                right_decay = vexp(vload(self.gate_last, D_HALF), mask=mask)
            else:
                offset = slot * KEY_DIM
                left_decay = vload(decays, offset)
                right_decay = vload(decays, offset + D_HALF)
            # Load row i, scale row i-1 and retire row i-2. All owners have
            # at least sixteen rows and the input can alias the output.
            stride = self.state_gradient.physical_layout.stride[0]
            state0 = vmul(vload(source, 0), left_decay, mask=mask)
            state1 = vmul(vload(source, D_HALF), right_decay, mask=mask)
            q0 = vmuls(vload(self.output_state_gradient, 0), self.scale, mask=mask)
            q1 = vmuls(vload(self.output_state_gradient, D_HALF), self.scale, mask=mask)
            x0 = vload(source, stride)
            x1 = vload(source, stride + D_HALF)
            y0 = vload(self.output_state_gradient, stride)
            y1 = vload(self.output_state_gradient, stride + D_HALF)
            for value in drange(0, self.live_rows - 2, 1, unroll=4):
                left = value * stride
                right = left + D_HALF
                first = vadd(state0, q0, mask=mask)
                second = vadd(state1, q1, mask=mask)
                state0 = vmul(x0, left_decay, mask=mask)
                state1 = vmul(x1, right_decay, mask=mask)
                q0 = vmuls(y0, self.scale, mask=mask)
                q1 = vmuls(y1, self.scale, mask=mask)
                x0 = vload(source, left + 2 * stride)
                x1 = vload(source, right + 2 * stride)
                y0 = vload(self.output_state_gradient, left + 2 * stride)
                y1 = vload(self.output_state_gradient, right + 2 * stride)
                vstore(self.state_gradient, left, first, mask)
                vstore(self.state_gradient, right, second, mask)
            tail = (self.live_rows - 2) * stride
            vstore(self.state_gradient, tail, vadd(state0, q0, mask=mask), mask)
            vstore(
                self.state_gradient, tail + D_HALF, vadd(state1, q1, mask=mask), mask
            )
            last = tail + stride
            end0 = vadd(
                vmul(x0, left_decay, mask=mask),
                vmuls(y0, self.scale, mask=mask),
                mask=mask,
            )
            end1 = vadd(
                vmul(x1, right_decay, mask=mask),
                vmuls(y1, self.scale, mask=mask),
                mask=mask,
            )
            vstore(self.state_gradient, last, end0, mask)
            vstore(self.state_gradient, last + D_HALF, end1, mask)
            vmem_bar("vst_vld")

    @jit
    def finish_state_update(self, contribution, defer_suffix: Constexpr[bool] = False):
        rows = self.live_rows
        if const_expr(defer_suffix):
            # Retire the whole FIXPIPE transfer by reading its first 33
            # rows here. These bytes become dAqk + gate on allocator rewind.
            # Only the private BF16 path rebinds the other 95 rows below.
            rows = CHUNK_SIZE // 2 + 1
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            # All reverse owners compute at least one 16-row Cube tile.
            # Load row i+2, subtract row i+1 and store row i on different
            # pipes. No reduction crosses a row, even in the in-place scan.
            out = self.state_gradient
            low = vsub(vload(out, 0), vload(contribution, 0), mask=mask)
            high = vsub(vload(out, D_HALF), vload(contribution, D_HALF), mask=mask)
            x0 = vload(out, KEY_DIM)
            y0 = vload(contribution, KEY_DIM)
            x1 = vload(out, KEY_DIM + D_HALF)
            y1 = vload(contribution, KEY_DIM + D_HALF)
            for row in drange(0, rows - 2, 1, unroll=2):
                pos = row * KEY_DIM
                nxt = pos + 2 * KEY_DIM
                vstore(out, pos, low, mask)
                low = vsub(x0, y0, mask=mask)
                x0 = vload(out, nxt)
                y0 = vload(contribution, nxt)
                vstore(out, pos + D_HALF, high, mask)
                high = vsub(x1, y1, mask=mask)
                x1 = vload(out, nxt + D_HALF)
                y1 = vload(contribution, nxt + D_HALF)
            end = (rows - 2) * KEY_DIM
            vstore(out, end, low, mask)
            vstore(out, end + KEY_DIM, vsub(x0, y0, mask=mask), mask)
            vstore(out, end + D_HALF, high, mask)
            vstore(out, end + KEY_DIM + D_HALF, vsub(x1, y1, mask=mask), mask)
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
        defer_export=False,
        retain_inputs=False,
    ):
        self.scale = scale
        self.value_parts = VALUE_DIM // value_shard_rows
        self.live_rows = value_shard_rows
        self.defer_export = defer_export
        self.cube_rows = max(CUBE_TILE_ROWS, value_shard_rows)
        self.aiv_rows = self.cube_rows
        # State is sharded by value; token-major dR is sharded by token.
        # Cube/FIXP changes ownership at the two products without a VF transpose.
        self.value_rows = value_shard_rows
        # Only the padded private path still publishes Kg together with dH.
        # Retain the full reservation so tails need no temporary GM exchange.
        operand_rows = (
            value_shard_rows + CHUNK_SIZE if defer_export else value_shard_rows
        )
        self.retained_do = None
        self.retained_qg = None
        self.retained_kg = None
        self.retained_w = None
        if retain_inputs:
            # A private step owns one 128-row scan. Match the L1 prefix in KiB:
            # dR 0:16, H 16:48, R 48:64, dO 64:80, dH (+ padded Kg) 80:128.
            # Reserve H/R in the same allocation as dO so that even an unused
            # prefix cannot be dropped. The dH ring immediately follows it.
            prefix_rows = VALUE_DIM + CHUNK_SIZE
            storage = Buffer(
                MemLoc.L1,
                dtypes.uint8,
                make_layout(((prefix_rows + CHUNK_SIZE) * KEY_DIM * 2,)),
                data_format="nd",
            )
            # The retired H image is two independent NZ operands for
            # reverse. The following state pass replaces both with H again.
            self.retained_kg = _FixedScratchSlot(
                from_tensor(
                    storage,
                    dtype=dtypes.bfloat16,
                    layout=make_layout((CHUNK_SIZE, KEY_DIM)),
                    physical_layout=make_layout(
                        (KEY_DIM // 16, CHUNK_SIZE // 16, 16, 16)
                    ),
                    data_format="nz",
                )
            )
            self.retained_w = _FixedScratchSlot(
                from_tensor(
                    storage,
                    offset=CHUNK_SIZE * KEY_DIM * 2,
                    dtype=dtypes.bfloat16,
                    layout=make_layout((CHUNK_SIZE, KEY_DIM)),
                    physical_layout=make_layout(
                        (KEY_DIM // 16, CHUNK_SIZE // 16, 16, 16)
                    ),
                    data_format="nz",
                )
            )
            # Qg can reuse v_new until the state products rebind this prefix.
            self.retained_qg = _FixedScratchSlot(
                from_tensor(
                    storage,
                    offset=VALUE_DIM * KEY_DIM * 2,
                    dtype=dtypes.bfloat16,
                    layout=make_layout((CHUNK_SIZE, KEY_DIM)),
                    physical_layout=make_layout(
                        (KEY_DIM // 16, CHUNK_SIZE // 16, 16, 16)
                    ),
                    data_format="nz",
                )
            )
            self.retained_do = _FixedScratchSlot(
                from_tensor(
                    storage,
                    offset=prefix_rows * KEY_DIM * 2,
                    dtype=dtypes.bfloat16,
                    layout=make_layout((CHUNK_SIZE, VALUE_DIM)),
                    physical_layout=make_layout(
                        (VALUE_DIM // 16, CHUNK_SIZE // 16, 16, 16)
                    ),
                    data_format="nz",
                )
            )
        resources = StateMatmulResources(operand_rows, operand_l1=shared_operand)
        self.d_v_new_state_matmul = StatePipelineMatmul(
            value_shard_rows, True, resources
        )
        self.d_state_value_matmul = StatePipelineMatmul(
            value_shard_rows, False, resources
        )
        if defer_export:
            # Keep the outgoing state after the same 128 KiB prefix.
            # FIXPIPE + gate + padded low window (64 KiB + 512 B + 16.5 KiB)
            # match the next epoch's aux, WY inputs and padded gamma window.
            self.gate_last = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((1, KEY_DIM))
            )
            self.shared_vector = StateGradientVector(
                window_rows=CHUNK_SIZE, export_state=True
            )
            self.state_gradient = self.shared_vector.export_state
        else:
            self.state_gradient = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((self.aiv_rows, KEY_DIM))
            )
        self.output_state_gradient = result_buffer
        if result_buffer is None:
            self.output_state_gradient = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((self.aiv_rows, KEY_DIM))
            )
        self.direct_reverse = result_buffer is not None
        if not defer_export:
            self.shared_vector = shared_vector
            self.gate_last = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((1, KEY_DIM))
            )

    @jit
    def restore_segment(
        self,
        gm_state_gradients,
        gm_d_v_new,
        gm_chunk_states,
        gm_output_gradient,
        context,
        slot,
        chunk,
        scan_outputs,
        saved,
        retained_dr,
    ):
        # Rebuild the exact private UB/L1 prefix without a second reverse
        # iteration. All FP32 rows retain their original rounding.
        seq_idx = context[0]
        head = context[5]
        dr, dh = scan_outputs
        mem_copy(
            dr,
            tile_slice(
                gm_d_v_new[0, 0, None, None], (CHUNK_SIZE, VALUE_DIM), (slot, 0)
            ),
        )
        mem_copy(dh, tile_slice(gm_state_gradients, (VALUE_DIM, KEY_DIM), (slot, 0)))
        if const_expr(gm_chunk_states.dtype == dtypes.bfloat16):
            state = gm_chunk_states[seq_idx, head, chunk, None, None]
            mem_copy(
                saved, from_tensor(state, layout=make_layout((VALUE_DIM, KEY_DIM)))
            )
        if const_expr(retained_dr is not None):
            mem_copy(
                self.retained_do.next_write(),
                _full_token_tile(
                    gm_output_gradient[seq_idx, head, None, None],
                    chunk * CHUNK_SIZE,
                    VALUE_DIM,
                ),
            )
            self._restore_operand(dr, retained_dr.next_write(), CHUNK_SIZE)
            self._restore_operand(
                dh,
                self.d_v_new_state_matmul.operand_l1.next_write()[:VALUE_DIM, None],
                VALUE_DIM,
            )
        _sync_cube_vector_handoff(3)

    @jit
    def _restore_operand(self, data, dst, rows: Constexpr[int]):
        packed = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((rows, KEY_DIM)),
            depth=1,
            data_format="nz",
            physical_layout=make_layout(
                (KEY_DIM // 16, rows // 16, 16, 16),
                stride=((rows + 1) * 16, 256, 16, 1),
            ),
        ).next_write()
        _cast_reverse_state_nz(data, packed)
        mem_copy(dst, packed)

    @jit
    def _load_terminal_state(self, terminal, has_dht, destination=None):
        if const_expr(destination is None):
            destination = tile_slice(
                self.state_gradient, (self.live_rows, KEY_DIM), (0, 0)
            )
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
    def _pack_reverse_key(self, raw, packed):
        """Append raw BF16 Kg to each NZ column after the dH shard."""
        with vf(mode="simd"):
            active, _ = update_mask(KEY_DIM, elem_bits=16)
            for row in drange(0, CHUNK_SIZE, 1, unroll=4):
                vstore_strided(
                    packed,
                    (self.live_rows + row) * NZ_BLOCK_WIDTH,
                    vload(raw, row * KEY_DIM),
                    active,
                    block_stride=packed.physical_layout.stride[0] // NZ_BLOCK_WIDTH,
                    repeat_stride=0,
                )
            vmem_bar("vst_vld")

    @jit
    def _load_reverse_decays(self, decays, gate, row, slot, packed):
        """Collect the terminal gate rows of up to 16 complete chunks in ascending order."""
        count = slot + 1
        last = row + CHUNK_SIZE - 1
        if packed:
            start = last - slot * CHUNK_SIZE
            endpoints = gate[None, None, start : last + 1 : CHUNK_SIZE, None]
            rows = tile_slice(endpoints, (16, KEY_DIM), (0, 0))
            mem_copy(decays[:count, None], rows[:count, None])
        else:
            mem_copy(
                tile_slice(decays, (1, KEY_DIM), (0, 0)),
                tile_slice(gate, (1, KEY_DIM), (last, 0)),
            )
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            for i in drange(0, count * (KEY_DIM // D_HALF), 1, unroll=2):
                offset = i * D_HALF
                vstore(decays, offset, vexp(vload(decays, offset), mask=mask), mask)
            vmem_bar("vst_vld")

    @jit
    def _load_reverse_tail(self, dst, source, start, live, width: Constexpr[int]):
        # Clear the whole NZ allocation before a partial ND-to-NZ load.
        # The inactive rows and both axes of the attention matrix must stay zero.
        cube_fill_l1_zero(dst, blk_num=CHUNK_SIZE * width // 16)
        cube_sync_pipe(PIPE.MTE2)
        tile = _full_token_tile(source, start, width)
        if const_expr(width == CHUNK_SIZE):
            mem_copy(dst[:live, :live], tile[:live, :live])
        else:
            mem_copy(dst[:live, None], tile[:live, None])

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
        prefetch_state=None,
        carry_ready: dtypes.int64 = 0,
        qterm_ready=None,
        uniform_segment: Constexpr[bool] = False,
        retained_dr=None,
        defer_suffix: Constexpr[bool] = False,
        checkpoint_width=None,
        packed_track: Constexpr[bool] = False,
    ):
        # In either schedule the owner has an independent FIXPIPE slot.
        # A complete chunk can overlap QTerm and the Kg/W prefetch.
        reorder_full_chunk = self.direct_reverse and gm_qg is not None
        resident_kg = (
            (window is not None or self.defer_export)
            and reorder_full_chunk
            and gm_kg.dtype == dtypes.bfloat16
        )
        # All split staged windows can load Kg directly into the Cube's
        # own L1 slot. Avoid a 64x128 BF16 UB pack and AIV -> L1 copy.
        # Private and unsplit owners keep their original operand layout.
        cube_kg = (
            window is not None
            and resident_kg
            and (uniform_segment or self.value_rows <= CHUNK_SIZE)
        )
        vector_kg = resident_kg and not cube_kg
        private_kg = vector_kg and self.defer_export
        kg_l1 = None
        if const_expr(cube_kg):
            kg_l1 = RingBuffer(
                MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, KEY_DIM)), depth=1
            )
        # Use the existing two-slot Qg/W pipeline on every split scan.
        pipeline_reverse = cube_kg
        # Streaming producers transfer two 64-KiB FP32 results each step.
        # Separate FIXPIPE slots let the next QTerm retire while Vector
        # subtracts WTerm and packs the next dH.
        split_product = uniform_segment and window is not None and pipeline_reverse
        weight_result = None
        if const_expr(split_product):
            weight_result = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((self.live_rows, KEY_DIM))
            )
        # Narrow staged shards have room for an 8 KiB private FP32 tile.
        # Keep masked chunks on the single-row path.
        decays = None
        if const_expr(pipeline_reverse):
            decays = Buffer(MemLoc.UB, dtypes.float32, make_layout((16, KEY_DIM)))
        # The staged scan exports the incoming FP32 dH before each update.
        # Keep that store off the live state channel so the recurrence can
        # advance as soon as QTerm and the packed dH are ready.
        outgoing = None
        if const_expr(window is not None and reorder_full_chunk):
            outgoing = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((self.live_rows, KEY_DIM))
            )
        vector = self.shared_vector
        if const_expr(vector is None):
            vector = StateGradientVector(window_rows=CHUNK_SIZE)
        state_high_ub = None
        packed_rows = self.live_rows + CHUNK_SIZE if vector_kg else self.live_rows
        if const_expr(self.direct_reverse):
            state_high_ub = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((packed_rows, KEY_DIM)),
                depth=1,
                data_format="nz",
                physical_layout=make_layout(
                    (KEY_DIM // 16, packed_rows // 16, 16, 16),
                    stride=(packed_rows * 16 + 16, 256, 16, 1),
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
        do_l1 = self.retained_do
        if const_expr(do_l1 is None):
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
        value_l1 = retained_dr
        if const_expr(retained_dr is None):
            value_l1 = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((CHUNK_SIZE, self.value_rows)),
                depth=1,
            )

        if const_expr(uniform_segment and window is not None):
            # Full-width producer. Its local task range is empty on worker lanes.
            begin, end, step = 0, window[1], 1
        elif const_expr(selected_task is None):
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
            if const_expr(scan_outputs is not None):
                # One reverse step per persistent chunk. Read the incoming
                # dH in place and update into the independent FP32 state.
                state_rows = scan_outputs[1]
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
            if const_expr(checkpoint_width is not None):
                # The first segment has no predecessor that needs its dH.
                first = checkpoint_width
            initial_state_gradient = gm_dh0[seq_idx, value_head, None, None]
            if end_chunk < chunks:
                # Internal window boundaries always carry FP32 dH, even
                # when the caller did not request the final dh0 output.
                # The streaming producer never executes a consumer chunk.
                # Its FP32 state stays in the same UB allocation across the
                # grid join. A new head always takes the terminal branch.
                if (
                    const_expr(not (uniform_segment and window is not None))
                    and not carry_ready
                ):
                    mem_copy(
                        state_rows,
                        tile_slice(
                            initial_state_gradient,
                            (self.live_rows, KEY_DIM),
                            (value_tile, 0),
                        ),
                    )
            else:
                self._load_terminal_state(terminal, has_dht, state_rows)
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
            contribution = output_state_gradient_rows
            if const_expr(split_product):
                contribution = weight_result
            packed_decays = dtypes.int64(0)
            if const_expr(pipeline_reverse):
                # The DMA stride is expressed in bytes between terminal rows.
                if (
                    gate_source.physical_layout.stride[-1] == 1
                    and gate_source.physical_layout.stride[-2] > 0
                    and gate_source.physical_layout.stride[-2]
                    <= 2147483647 // (CHUNK_SIZE * 4)
                ):
                    packed_decays = dtypes.int64(1)
            prefetched = dtypes.int64(0)
            for reverse_index in range(end_chunk - first):
                chunk = end_chunk - reverse_index - 1
                gradient_slot = first_slot + chunk
                if const_expr(uniform_segment):
                    valid_rows = CHUNK_SIZE
                else:
                    valid_rows = seq_len - chunk * CHUNK_SIZE
                    if valid_rows > CHUNK_SIZE:
                        valid_rows = CHUNK_SIZE
                source_row_start = source_token_start + chunk * CHUNK_SIZE
                compact_row_start = gradient_slot * CHUNK_SIZE
                state_slot = 2 * gradient_slot + 1
                if const_expr(window is not None and reorder_full_chunk):
                    # Staged reverse keeps QTerm in UB, leaving one dH per slot.
                    state_slot = gradient_slot
                if const_expr(checkpoint_width is not None or scan_outputs is not None):
                    # No per-chunk GM exchange on either resident path.
                    state_slot = get_block_idx()
                current_state_tile = tile_slice(
                    gm_state_gradients,
                    (self.live_rows, KEY_DIM),
                    (state_slot * (VALUE_DIM // self.live_rows) + value_tile, 0),
                )
                if const_expr(
                    scan_outputs is None and (not reorder_full_chunk or window is None)
                ):
                    mem_copy(current_state_tile, state_rows)
                matrix_batch = dtypes.int64(storage_batch)
                matrix_row = source_row_start
                matrix_source = gm_Aqk[matrix_batch, value_head, None, None]
                output_source = gm_output_gradient[
                    storage_batch, value_head, None, None
                ]
                # The saved packed ABI fixes every token's innermost stride
                # at one. Its retained dO and dR support a clipped NZ load
                # even on the first, partial step of a reverse scan.
                if const_expr(uniform_segment or packed_track):
                    direct = 1
                else:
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
                if const_expr(
                    not uniform_segment and not packed_track and gm_qg is not None
                ):
                    if gm_qg.physical_layout.stride[-1] != 1:
                        direct = 0
                window_rows = CHUNK_SIZE
                row = 0
                valid = max(0, min(window_rows, valid_rows - row))
                # The saved private path retains dO in the same L1 slot
                # for the following state products. It has no GM dO reader.
                tail_l1 = (
                    not uniform_segment
                    and private_kg
                    and self.retained_do is not None
                    and self.value_rows == VALUE_DIM
                    and gm_Aqk.dtype == dtypes.bfloat16
                    and gm_w.dtype == dtypes.bfloat16
                    and gm_output_gradient.dtype == dtypes.bfloat16
                    and gm_qg is not None
                    and gm_qg.dtype == dtypes.bfloat16
                )
                clipped = dtypes.int64(0)
                if const_expr(packed_track):
                    clipped = valid < CHUNK_SIZE
                elif const_expr(tail_l1) and valid > 0 and valid < CHUNK_SIZE:
                    if (
                        w_source.physical_layout.stride[-1] == 1
                        and matrix_source.physical_layout.stride[-1] == 1
                        and output_source.physical_layout.stride[-1] == 1
                        and gm_qg.physical_layout.stride[-1] == 1
                        and kg_source.physical_layout.stride[-1] == 1
                    ):
                        clipped = dtypes.int64(1)
                        direct = 1
                if direct == 0:
                    if const_expr(not vector_kg):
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
                if const_expr(not pipeline_reverse) or not prefetched:
                    if const_expr(cube_kg):
                        kg_slot = kg_l1.next_write()
                        if direct:
                            mem_copy(
                                kg_slot,
                                _full_token_tile(kg_source, source_row_start, KEY_DIM),
                            )
                        else:
                            # The padded GM tile was published by the tail handoff.
                            mem_copy(kg_slot, kg_tile)
                    elif const_expr(vector_kg):
                        source = _full_token_tile(kg_source, source_row_start, KEY_DIM)
                        if direct == 0:
                            # Preserve the original UB-only padding for tails.
                            _load_zero_padded(
                                vector.low_window.next_write(), source[:valid, None]
                            )
                        elif const_expr(not private_kg):
                            mem_copy(vector.low_window.next_write(), source)
                    if const_expr(not pipeline_reverse) or not direct:
                        mem_copy(
                            self.gate_last,
                            tile_slice(
                                gate_source,
                                (1, KEY_DIM),
                                (source_row_start + valid_rows - 1, 0),
                            ),
                        )
                gate_slot = dtypes.int64(0)
                if const_expr(pipeline_reverse):
                    # Anchor each group to this window's lower bound. The first
                    # direct step can follow a masked tail or a window rewind.
                    if packed_decays:
                        gate_slot = (chunk - first) % 16
                    if direct and (
                        not prefetched or gate_slot == 15 or not packed_decays
                    ):
                        self._load_reverse_decays(
                            decays,
                            gate_source,
                            source_row_start,
                            gate_slot,
                            packed_decays,
                        )
                if const_expr(prefetch_state is not None):
                    states, destination = prefetch_state
                    if const_expr(states.dtype == dtypes.bfloat16):
                        if (
                            states.physical_layout.stride[-2] == KEY_DIM
                            and states.physical_layout.stride[-1] == 1
                        ):
                            state_chunk = dtypes.int64(chunk)
                            if not padded_layout:
                                state_chunk = _tnd_chunk_index(
                                    compact_token_start, seq_idx, chunk
                                )
                            saved = states[
                                storage_batch, value_head, state_chunk, None, None
                            ]
                            mem_copy(
                                destination,
                                from_tensor(
                                    saved, layout=make_layout((VALUE_DIM, KEY_DIM))
                                ),
                            )
                early_qterm = 0
                if const_expr(reorder_full_chunk):
                    early_qterm = direct
                product = self.d_v_new_state_matmul
                state_product = self.d_state_value_matmul
                weight_slot = state_product.token_gm_l1
                if const_expr(qterm_ready is not None):
                    weight_slot = self.retained_w
                if const_expr(self.direct_reverse):
                    # QTerm depends only on dO and Qg. Issue it ahead of the
                    # cross-core dH publication so Cube can run while Vector
                    # finishes the preceding subtraction and NZ pack. Hold
                    # the product in L0C slot 0, not in the cross-core UB
                    # channel shared by QTerm and the later dR.T @ W.
                    if const_expr(reorder_full_chunk):
                        if early_qterm:
                            if const_expr(tail_l1) and clipped:
                                # Match the full private pass: issue QTerm before
                                # dH publication, and release the Kg slot before W.
                                self._load_reverse_tail(
                                    do_l1.next_write(),
                                    output_source,
                                    source_row_start,
                                    valid,
                                    VALUE_DIM,
                                )
                                qg_source = gm_qg[storage_batch, value_head, None, None]
                                self._load_reverse_tail(
                                    state_product.token_gm_l1.next_write(),
                                    qg_source,
                                    source_row_start,
                                    valid,
                                    KEY_DIM,
                                )
                                self._load_reverse_tail(
                                    aqk_l1.next_write(),
                                    matrix_source,
                                    matrix_row,
                                    valid,
                                    CHUNK_SIZE,
                                )
                                state_product._issue_matmul(
                                    do_l1.next_read(),
                                    state_product.token_gm_l1.next_read(),
                                )
                                self._load_reverse_tail(
                                    product.token_gm_l1.next_write(),
                                    kg_source,
                                    source_row_start,
                                    valid,
                                    KEY_DIM,
                                )
                                mem_copy(
                                    product.left_l0a.next_write(),
                                    product.token_gm_l1.next_read(),
                                )
                                self._load_reverse_tail(
                                    weight_slot.next_write(),
                                    w_source,
                                    source_row_start,
                                    valid,
                                    KEY_DIM,
                                )
                            else:
                                qg_l1 = state_product.token_gm_l1
                                if const_expr(qterm_ready is not None):
                                    qg_l1 = self.retained_qg
                                if const_expr(not pipeline_reverse) or not prefetched:
                                    if (
                                        const_expr(qterm_ready is None)
                                        or not qterm_ready
                                    ):
                                        self._load_full_reverse_do(
                                            do_l1,
                                            output_source,
                                            source_row_start,
                                            value_part,
                                        )
                                        qg_source = gm_qg[
                                            storage_batch, value_head, None, None
                                        ]
                                        mem_copy(
                                            qg_l1.next_write(),
                                            _full_token_tile(
                                                qg_source, source_row_start, KEY_DIM
                                            ),
                                        )
                                    if const_expr(resident_kg):
                                        mem_copy(
                                            aqk_l1.next_write(),
                                            _full_token_tile(
                                                matrix_source, matrix_row, CHUNK_SIZE
                                            ),
                                        )
                                if (
                                    const_expr(
                                        (
                                            not uniform_segment
                                            and checkpoint_width is None
                                        )
                                        or not pipeline_reverse
                                    )
                                    or not prefetched
                                ):
                                    state_product._issue_matmul(
                                        do_l1.next_read(),
                                        qg_l1.next_read(),
                                    )
                                if const_expr(qterm_ready is not None):
                                    if not qterm_ready:
                                        mem_copy(
                                            self.retained_kg.next_write(),
                                            _full_token_tile(
                                                kg_source, source_row_start, KEY_DIM
                                            ),
                                        )
                                        mem_copy(
                                            weight_slot.next_write(),
                                            _full_token_tile(
                                                w_source, source_row_start, KEY_DIM
                                            ),
                                        )
                                    mem_copy(
                                        product.left_l0a.next_write(),
                                        self.retained_kg.next_read(),
                                    )
                                else:
                                    if const_expr(not resident_kg or private_kg):
                                        mem_copy(
                                            product.token_gm_l1.next_write(),
                                            _full_token_tile(
                                                kg_source, source_row_start, KEY_DIM
                                            ),
                                        )
                                    if const_expr(private_kg):
                                        # QTerm uses slot 0. Retire Kg into L0A slot 1
                                        # before W can reuse the token ring.
                                        mem_copy(
                                            product.left_l0a.next_write(),
                                            product.token_gm_l1.next_read(),
                                        )
                                    if const_expr(resident_kg):
                                        # Warm up the W slot on the first direct step.
                                        # Subsequent split steps already have W in L1.
                                        if (
                                            const_expr(not pipeline_reverse)
                                            or not prefetched
                                        ):
                                            mem_copy(
                                                state_product.token_gm_l1.next_write(),
                                                _full_token_tile(
                                                    w_source, source_row_start, KEY_DIM
                                                ),
                                            )
                    if const_expr(split_product):
                        # Older WTerm exports have their own destination, so we
                        # can release QTerm from L0C before dH is published.
                        mem_copy(
                            output_state_gradient_rows, state_product._read_result()
                        )
                    if const_expr(cube_kg):
                        # Kg occupies L0A slot 1. It needs neither slot 0's
                        # QTerm nor the upcoming dH publication. Release its
                        # L1 slot before waiting for the other owner.
                        mem_copy(product.left_l0a.next_write(), kg_l1.next_read())
                        if direct == 1 and chunk > first:
                            # W and next Qg fit in the two token slots after
                            # this QTerm. Start both large reads while dH is
                            # still independent. dO and Aqk stay live in L1.
                            prior = source_row_start - CHUNK_SIZE
                            qg_source = gm_qg[storage_batch, value_head, None, None]
                            mem_copy(
                                state_product.token_gm_l1.next_write(),
                                _full_token_tile(qg_source, prior, KEY_DIM),
                            )
                            mem_copy(
                                kg_l1.next_write(),
                                _full_token_tile(kg_source, prior, KEY_DIM),
                            )
                    # A prefetched step already has the complete dH/Kg operand
                    # and the FP32 export from the preceding state update.
                    if const_expr(not pipeline_reverse) or not prefetched:
                        packed = state_high_ub.next_write()
                        if const_expr(outgoing is not None):
                            _cast_reverse_state_nz(state_rows, packed, outgoing)
                        else:
                            _cast_reverse_state_nz(state_rows, packed)
                        if const_expr(vector_kg):
                            if const_expr(not private_kg) or not direct:
                                self._pack_reverse_key(
                                    vector.low_window.next_read(), packed
                                )
                    state_l1 = product.operand_l1.next_write()
                    state_nz = state_high_ub.next_read()
                    if const_expr(private_kg) and direct:
                        # Only publish dH. Kg is already in the token ring,
                        # so the uninitialized suffix must not be transferred.
                        mem_copy(
                            state_l1[: self.live_rows, None],
                            state_nz[: self.live_rows, None],
                        )
                    else:
                        mem_copy(state_l1[:packed_rows, None], state_nz)
                    if const_expr(outgoing is not None and checkpoint_width is None):
                        # Release the packed dH to L1 first on MTE3.
                        mem_copy(current_state_tile, outgoing)
                    if const_expr(reorder_full_chunk):
                        if early_qterm:
                            if const_expr(not split_product):
                                mem_copy(
                                    output_state_gradient_rows,
                                    state_product._read_result(),
                                )
                            # QTerm and the packed dH have separate FIXPIPE
                            # and L1 events. Cube can consume BF16 dH while
                            # the vector owner updates the live FP32 state.
                            if const_expr(pipeline_reverse):
                                # The exported FP32 carry is also the input
                                # for this step. Both MTE3 and VF only read it.
                                self.prepare_state_update(outgoing, decays, gate_slot)
                            else:
                                self.prepare_state_update(state_rows)
                else:
                    state_high = tile_slice(
                        gm_state_high, (VALUE_DIM, KEY_DIM), (get_block_idx(), 0)
                    )[: self.live_rows, None]
                    _cast_state_operand_nd(
                        state_rows,
                        state_high_ub.next_write(),
                    )
                    mem_copy(state_high, state_high_ub.next_read())
                    _sync_cube_vector_handoff(0)
                    mem_copy(
                        product.operand_l1.next_write()[: self.live_rows, None],
                        state_high,
                    )
                reverse_l1 = product.operand_l1.next_read()
                if const_expr(vector_kg):
                    if const_expr(not private_kg) or not direct:
                        mem_copy(
                            product.left_l0a.next_write(),
                            reverse_l1[self.live_rows : packed_rows, None],
                        )
                elif const_expr(not cube_kg):
                    if direct == 1:
                        if early_qterm == 0:
                            mem_copy(
                                product.token_gm_l1.next_write(),
                                _full_token_tile(kg_source, source_row_start, KEY_DIM),
                            )
                    else:
                        mem_copy(product.token_gm_l1.next_write(), kg_tile)
                    # The private and unsplit paths retain the two original products.
                    mem_copy(
                        product.left_l0a.next_write(), product.token_gm_l1.next_read()
                    )
                total = product.result_l0c.next_write()
                mem_copy(
                    product.right_l0b.next_write(),
                    tile_slice(reverse_l1, product.operand_shape, (0, 0)),
                )
                matmul(
                    total,
                    product.left_l0a.next_read(),
                    product.right_l0b.next_read(),
                    init=True,
                )
                if direct == 1:
                    if const_expr(not resident_kg):
                        mem_copy(
                            aqk_l1.next_write(),
                            _full_token_tile(matrix_source, matrix_row, CHUNK_SIZE),
                        )
                else:
                    mem_copy(aqk_l1.next_write(), aqk_tile)
                if const_expr(reorder_full_chunk and not resident_kg):
                    if early_qterm:
                        # The unshared token ring also had to load Kg first.
                        mem_copy(
                            state_product.token_gm_l1.next_write(),
                            _full_token_tile(w_source, source_row_start, KEY_DIM),
                        )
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
                if const_expr(pipeline_reverse):
                    # The next lower chunk of a direct tile is also complete.
                    # Stay inside this owner's window, including after a tail.
                    prefetched = dtypes.int64(0)
                    if direct == 1 and chunk > first:
                        prefetched = dtypes.int64(1)
                        prior = source_row_start - CHUNK_SIZE
                        # Queue the next reads while waiting for dR.T @ W.
                        if const_expr(vector_kg):
                            mem_copy(
                                vector.low_window.next_write(),
                                _full_token_tile(kg_source, prior, KEY_DIM),
                            )
                        # dO and Aqk have retired into L0. The separate
                        # Cube Kg path already queued Qg before consuming dH.
                        self._load_full_reverse_do(
                            do_l1, output_source, prior, value_part
                        )
                        if const_expr(not cube_kg):
                            qg_source = gm_qg[storage_batch, value_head, None, None]
                            mem_copy(
                                state_product.token_gm_l1.next_write(),
                                _full_token_tile(qg_source, prior, KEY_DIM),
                            )
                        mem_copy(
                            aqk_l1.next_write(),
                            _full_token_tile(matrix_source, prior, CHUNK_SIZE),
                        )
                summed = product.result_l0c.next_read()
                # The Cube consumer uses BF16 L1. Preserve the original
                # FP32 sum for the diagonal and the second-stage dW operand.
                mem_copy(value_l1.next_write(), summed)
                if const_expr(scan_outputs is not None):
                    mem_copy(
                        scan_outputs[0],
                        summed,
                    )
                elif const_expr(checkpoint_width is None):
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
                            weight_slot.next_write(),
                            _full_token_tile(w_source, source_row_start, KEY_DIM),
                        )
                else:
                    mem_copy(weight_slot.next_write(), w_tile)
                if early_qterm == 0:
                    self.prepare_state_update(state_rows)
                if const_expr(self.direct_reverse):
                    # Single-slot scans retain the QTerm read-completion edge.
                    mem_copy(
                        contribution,
                        state_product._matmul(
                            value_l1.next_read(), weight_slot.next_read()
                        ),
                    )
                    if const_expr(pipeline_reverse) and prefetched:
                        if const_expr(uniform_segment or checkpoint_width is not None):
                            # WTerm has retired to UB. Overlap the following QTerm
                            # with the current dH subtraction, NZ pack and handoff.
                            state_product._issue_matmul(
                                do_l1.next_read(), state_product.token_gm_l1.next_read()
                            )
                        # WTerm retired W into L0B. The two L1 token slots
                        # now hold next Qg and a free W slot. Start the read
                        # before the next QTerm, without crossing a window.
                        mem_copy(
                            state_product.token_gm_l1.next_write(),
                            _full_token_tile(
                                w_source, source_row_start - CHUNK_SIZE, KEY_DIM
                            ),
                        )
                        # The next full step reads outgoing, leaving the
                        # partial sum in state_rows dead. The last step
                        # still finishes in state_rows for dh0/window carry.
                        next_packed = state_high_ub.next_write()
                        _cast_reverse_state_nz(
                            state_rows, next_packed, outgoing, contribution
                        )
                        if const_expr(vector_kg):
                            self._pack_reverse_key(
                                vector.low_window.next_read(), next_packed
                            )
                    elif const_expr(defer_suffix):
                        self.finish_state_update(contribution, defer_suffix=True)
                    else:
                        self.finish_state_update(contribution)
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
                if const_expr(checkpoint_width is not None):
                    # dH after reverse chunk j seeds the segment ending at j.
                    # Segment-major GM layout gives each reader one private
                    # [head, value, key] slice once the grid barrier completes.
                    if chunk % checkpoint_width == 0:
                        slot = (chunk // checkpoint_width - 1) * task_count + value_head
                        boundary = tile_slice(
                            gm_state_gradients,
                            (self.live_rows, KEY_DIM),
                            (slot * self.value_parts + value_tile, 0),
                        )
                        if const_expr(pipeline_reverse) and prefetched:
                            # The fused subtraction went to outgoing. The
                            # accumulator still holds the pre-subtraction sum.
                            mem_copy(boundary, outgoing)
                        else:
                            mem_copy(boundary, state_rows)
            if const_expr(scan_outputs is not None):
                if chunks == 0:
                    mem_copy(self.state_gradient, state_rows)
            # Empty sequences have no following state products.
            if (
                const_expr(checkpoint_width is None)
                and (write_dh0 or first > 0)
                and (
                    const_expr(not (uniform_segment and window is not None))
                    or first == 0
                )
                and (const_expr(not self.defer_export) or chunks == 0)
            ):
                mem_copy(
                    tile_slice(
                        initial_state_gradient,
                        (self.live_rows, KEY_DIM),
                        (value_tile, 0),
                    ),
                    tile_slice(self.state_gradient, (self.live_rows, KEY_DIM), (0, 0)),
                )
            # Reading even the first 33 rows waits for the single WTerm
            # FIXPIPE transfer. No more Cube writes are pending on rewind.
            # For a streaming producer the next active operation on this
            # lane is the grid join, which already drains both engines.
            if const_expr(not (uniform_segment and window is not None)):
                _sync_cube_vector_handoff(3, cube_retired=retained_dr is not None)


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
    coefficient_scale=None,
    staged_slot=None,
    resident_dr_low=None,
    resident_dkg=None,
    resident_aux=None,
    scan_state=None,
    wy_inputs=None,
    prior_ready: dtypes.int64 = 0,
    deferred_state=None,
    initial_output=None,
    reuse_wy: Constexpr[bool] = False,
    keep_wy_value: Constexpr[bool] = False,
    dr_in_l1: Constexpr[bool] = False,
    wy_inverse=None,
    defer_suffix: Constexpr[bool] = False,
    uniform_segment: Constexpr[bool] = False,
    packed_track: Constexpr[bool] = False,
):
    """Finish dH and dR, returning whether the outgoing WY tiles are ready."""

    wy_ready = dtypes.int64(0)
    window_rows = CHUNK_SIZE
    cached_wy_value = None
    if const_expr(reuse_wy or keep_wy_value):
        # Reserve R immediately after the 48-KiB dR/H producer allocation.
        # The same L1 tile feeds dAqk, dKg and the WY lower triangle.
        cached_wy_value = Buffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, VALUE_DIM)),
            data_format="nz",
        )
    saved_output = None
    saved_high = None
    if const_expr(dr_in_l1):
        # The persistent scan rebinds dO from reverse. An early lambda
        # can reuse this slot once the dQg product has consumed dO.
        saved_output = Buffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, VALUE_DIM)),
            data_format="nz",
        )
        # Kg remains part of the NZ column pitch, including on direct chunks.
        reverse_state = Buffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((VALUE_DIM + CHUNK_SIZE, KEY_DIM)),
            data_format="nz",
        )
        saved_high = tile_slice(reverse_state, (VALUE_DIM, KEY_DIM), (0, 0))
    matmul = StateGradientMatmul()
    # Stage and WY rebind the same residual and input windows after the handoff.
    early_state = (
        resident_dr_low is not None and gm_chunk_states.dtype == dtypes.bfloat16
    )
    vector = StateGradientVector(
        window_rows=window_rows,
        prefetch_wy=wy_inputs is not None,
        export_state=deferred_state is not None,
        prefetch_state=staged and early_state,
    )
    # A6's 376-KiB usable UB budget admits 64-row state reductions alongside
    # the four live gradient tiles.
    pre_vector = StateReductionVector(
        rows=64,
        stage_bf16=gm_chunk_states.dtype == dtypes.float32,
        direct_l1=True,
        early_saved=early_state,
        local_state=deferred_state is not None,
        staged_inputs=vector.staged_inputs,
        retained_high=dr_in_l1,
    )
    post_vector = StateReductionResultVector(window_rows)
    output_vector = None
    if const_expr(gm_d_Aqk is not None):
        output_vector = StateOutputVector(window_rows, post_vector.result, resident_aux)
    saved_bf16_cache = None
    if const_expr(gm_chunk_states.dtype == dtypes.bfloat16):
        if const_expr(staged and resident_dkg is not None):
            saved_bf16_cache = from_tensor(
                resident_dkg,
                dtype=dtypes.bfloat16,
                layout=make_layout((VALUE_DIM, KEY_DIM)),
            )
        elif const_expr(scan_state is not None):
            saved_bf16_cache = from_tensor(
                resident_dqg,
                dtype=dtypes.bfloat16,
                layout=make_layout((VALUE_DIM, KEY_DIM)),
            )
        else:
            saved_bf16_cache = Buffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((VALUE_DIM, KEY_DIM))
            )
    saved_state_cast = None
    if const_expr(gm_chunk_states.dtype == dtypes.bfloat16):
        # For strided BF16 state, the identity cast finishes before WY
        # starts. Reuse the low precision copy window and its static lock.
        saved_state_cast = BackwardCastVector(
            KEY_DIM,
            rows=16,
            stage_fp32=False,
            split_output=False,
            staging=vector.low_window.next_write(),
        )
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
        if const_expr(uniform_segment):
            valid_rows = CHUNK_SIZE
        else:
            valid_rows = seq_len - chunk * CHUNK_SIZE
            if valid_rows > CHUNK_SIZE:
                valid_rows = CHUNK_SIZE
        source_row_start = source_token_start + chunk * CHUNK_SIZE
        value_row = gradient_slot * CHUNK_SIZE
        compact_row_start = block_idx * CHUNK_SIZE
        state_slot = 2 * gradient_slot + 1
        if const_expr(staged or scan_state is not None):
            state_slot = gradient_slot
        d_gate_last = tile_slice(d_gate_destination, (1, KEY_DIM), (block_idx, 0))
        if const_expr(resident_aux is not None):
            d_gate_last = tile_slice(resident_aux, (1, KEY_DIM), (CHUNK_SIZE // 2, 0))
        if const_expr(defer_suffix):
            # Before any padded copies or H/WY staging touch these windows,
            # overlap the remaining dH subtraction with the first state MMAs.
            vector.finish_private_update()
        # Keep-index GM slices preserve singleton batch/head axes.
        # The last two dimensions are always token and feature.
        if const_expr(uniform_segment or packed_track):
            direct_gm = 1
        else:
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
        # The reverse step retained its padded dO and dR. A nonempty
        # partial V and inverse can be padded in their actual NZ consumers.
        live_nz = None
        if const_expr(not uniform_segment):
            live_nz = dtypes.int64(CHUNK_SIZE)
        # Only the early-lambda specialization has an inverse. Keep its
        # dynamic selection inside the static guard so the common GM
        # branch never has to merge a missing inverse into its state.
        if const_expr(wy_inverse is not None):
            inverse_source = wy_inverse[0][storage_batch, value_head, None, None]
            inverse_tile = tile_slice(
                wy_inverse[1], (CHUNK_SIZE, CHUNK_SIZE), (block_idx, 0)
            )
            if const_expr(packed_track):
                # Both V and Akk mask the final load in the NZ consumer.
                live_nz = valid_rows
            elif const_expr(not uniform_segment):
                if inverse_source.physical_layout.stride[-1] != 1:
                    direct_gm = 0
                if const_expr(
                    dr_in_l1
                    and resident_dr_low is not None
                    and cached_wy_value is not None
                ):
                    if (
                        valid_rows > 0
                        and valid_rows < CHUNK_SIZE
                        and inverse_source.physical_layout.stride[-1] == 1
                        and v_new_source.physical_layout.stride[-1] == 1
                    ):
                        live_nz = valid_rows
                        direct_gm = 1
            if direct_gm:
                inverse_tile = _full_token_tile(
                    inverse_source, source_row_start, CHUNK_SIZE
                )
            else:
                vector.copy_window(
                    inverse_source,
                    source_row_start,
                    inverse_tile,
                    0,
                    valid_rows,
                    CHUNK_SIZE,
                    False,
                    column_limit=valid_rows,
                )
        else:
            inverse_tile = None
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
            # A private reverse step has just staged this same tail
            # into the core's dO slot. The state handoff published it.
            # Full strided windows and sharded scans still need staging.
            if const_expr(deferred_state is None) or valid_rows == CHUNK_SIZE:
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
        cached_output_l0a = None
        cached_value_l1 = None
        pending_key = None
        if const_expr(gm_d_Aqk is not None):
            cached_output_l0a, cached_value_l1 = matmul.compute_d_Aqk(
                output_tile,
                value_tile,
                output_vector.matrix_destination(),
                saved_value=cached_wy_value,
                saved_output=saved_output,
                live_nz=live_nz,
            )
        if const_expr(dr_in_l1):
            # dAqk has consumed R on B0. The private template elides dW,
            # leaving A1/B1/C1 free while Vector packs H and splits dH.
            pending_key = matmul.begin_private_key(cached_value_l1, saved_high)
        if const_expr(wy_inverse is not None):
            matmul.prefetch_inverse(inverse_tile, live_nz)
        # Keep a private contiguous Cube operand. BF16 also remains in UB
        # for gate reduction; recomputed FP32 retains its original cast.
        saved_state_operand = tile_slice(
            gm_saved_state_high,
            (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
            (block_idx, 0),
        )
        dr_operand = resident_dr_low
        # Both schedules have finished tail staging, and WY has not
        # started prefetching gamma. Borrow its 32 KiB window for H on
        # the private path, or for the first split dH slab otherwise.
        spare = None
        if const_expr(early_state):
            spare = vector.fp_window.next_write()
            # One L1 producer publishes dR first, then saved H. State
            # consumes both, and WY rebinds the leading dR after the join.
            dr_operand = from_tensor(
                resident_dr_low,
                layout=make_layout((CHUNK_SIZE, KEY_DIM)),
                physical_layout=make_layout((KEY_DIM // 16, CHUNK_SIZE // 16, 16, 16)),
                data_format="nz",
            )
        if const_expr(resident_dr_low is not None and scan_state is None):
            if not prior_ready:
                mem_copy(resident_dr, d_value_tile)
        saved_ready = prior_ready
        if const_expr(
            scan_state is not None and gm_chunk_states.dtype == dtypes.bfloat16
        ):
            if (
                gm_chunk_states.physical_layout.stride[-2] == KEY_DIM
                and gm_chunk_states.physical_layout.stride[-1] == 1
            ):
                saved_ready = dtypes.int64(1)
        if not saved_ready:
            _prepare_saved_state_operand(
                saved_state,
                saved_state_operand,
                saved_state_cast,
                saved_bf16_cache,
                publish_private=False,
            )
        if const_expr(resident_dr_low is not None):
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
            # The private full tile reuses FIXPIPE's first BF16 image.
            # Always republish a tail after masking the FP32 rows above.
            if const_expr(not dr_in_l1) or valid_rows < CHUNK_SIZE:
                pre_vector.publish_dr(resident_dr, dr_operand)
        else:
            d_v_new_cast.run(
                d_value_tile,
                tile_slice(gm_d_v_new_low, token_shape, (block_idx, 0)),
                resident_source=resident_dr,
            )
        saved_state_operand = pre_vector.saved_l1
        if const_expr(early_state):
            saved_state_operand = from_tensor(
                resident_dr_low,
                offset=CHUNK_SIZE * KEY_DIM * 2,
                layout=make_layout((VALUE_DIM, KEY_DIM)),
                physical_layout=make_layout((KEY_DIM // 16, VALUE_DIM // 16, 16, 16)),
                data_format="nz",
            )
            if const_expr(dr_in_l1):
                # Keep H separate from the pending residual. The gamma
                # window includes a spare row for the padded NZ pitch.
                saved_nz = from_tensor(
                    spare,
                    dtype=dtypes.bfloat16,
                    layout=make_layout((VALUE_DIM, KEY_DIM)),
                    data_format="nz",
                    physical_layout=make_layout(
                        (KEY_DIM // 16, VALUE_DIM // 16, 16, 16),
                        stride=((VALUE_DIM + 1) * 16, 256, 16, 1),
                    ),
                )
                pre_vector.publish_saved(
                    saved_bf16_cache, saved_nz, saved_state_operand
                )
            else:
                pre_vector.publish_saved(
                    saved_bf16_cache,
                    pre_vector.packed_nz.next_write(),
                    saved_state_operand,
                )
        if const_expr(dr_in_l1):
            if const_expr(wy_inputs is not None):
                if const_expr(packed_track):
                    # Rebind these same three planes after the state handoff.
                    # The tail VF only clears the still-uninitialized suffixes.
                    vector.prefetch_packed_wy(
                        wy_inputs[0],
                        wy_inputs[1],
                        wy_inputs[2],
                        storage_batch,
                        value_head,
                        source_row_start,
                        valid_rows,
                    )
                    wy_ready = dtypes.int64(1)
                else:
                    wy_ready = vector.prefetch_wy_inputs(
                        wy_inputs[0],
                        wy_inputs[1],
                        wy_inputs[2],
                        wy_inputs[3],
                        storage_batch,
                        value_head,
                        source_row_start,
                        valid_rows,
                    )
            pre_vector.prepare_private_residual(
                current_state,
                saved_bf16_cache,
                pre_vector.packed_nz.next_write(),
                pre_vector.low_l1,
                d_gate_last,
            )
        elif const_expr(staged and early_state and resident_aux is not None):
            pre_vector.prepare_staged_state(
                current_state, saved_bf16_cache, d_gate_last, spare, prior_ready
            )
        else:
            pre_vector.prepare_state_operands_l1(
                current_state,
                saved_state,
                pre_vector.high_l1,
                pre_vector.low_l1,
                d_gate_last,
                cached_saved=saved_bf16_cache,
                prepared_saved=saved_state_operand,
                early_saved=early_state,
                local_state=scan_state is not None,
                spare=spare,
                prior_ready=prior_ready,
            )
        if const_expr(
            deferred_state is not None and (defer_suffix or not uniform_segment)
        ):
            # MTE3 sends the split dH to L1 first. Export the FP32
            # carry while Cube processes the independent token products.
            states_out, emit_initial = deferred_state
            # Each value head needs its own GM slot between reverse steps.
            if const_expr(initial_output is not None) and chunk == 0:
                # Only segment zero can reach this public destination.
                if emit_initial:
                    mem_copy(
                        tile_slice(
                            initial_output[seq_idx, value_head, None, None],
                            (VALUE_DIM, KEY_DIM),
                            (0, 0),
                        ),
                        vector.export_state,
                    )
            elif emit_initial or chunk > 0:
                mem_copy(
                    tile_slice(
                        states_out[seq_idx, value_head, None, None],
                        (VALUE_DIM, KEY_DIM),
                        (0, 0),
                    ),
                    vector.export_state,
                )
        if const_expr(wy_inputs is not None and not dr_in_l1):
            # Overlap these reads with the last three state products. The
            # existing handoff drains both pipes before rebinding the slots.
            wy_ready = vector.prefetch_wy_inputs(
                wy_inputs[0],
                wy_inputs[1],
                wy_inputs[2],
                wy_inputs[3],
                storage_batch,
                value_head,
                source_row_start,
                valid_rows,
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
                coefficient_scale,
            )
        # Between dAqk and dQg only the right operand changes. Keep dO in
        # L0A through state preparation and the L0B load of saved H.
        saved_state_l1 = matmul.load_saved_state(saved_state_operand)
        saved_state_l0b = matmul.load_saved_state_right(saved_state_l1, True)
        matmul.compute_token_state(
            output_tile,
            saved_state_operand,
            post_vector.result.next_write(),
            True,
            saved_state_l1=saved_state_l1,
            saved_state_l0b=saved_state_l0b,
            token_l0a=cached_output_l0a,
        )
        post_vector.finish_token_gradient(
            d_qg_tile,
            scale,
            row_part,
            resident=resident_dqg,
            direct_resident=resident_dqg is not None,
        )
        if const_expr(wy_inverse is not None):
            # On this path the FIX ring alternates A, Q, lambda, K.
            # The dAqk mask released slot zero. dH was consumed by the
            # low-plane VF, so its first half is now free for FP32 lambda.
            matmul.compute_private_lambda(
                dr_operand, saved_output, post_vector.result.next_write()
            )
            mem_copy(resident_dw, post_vector.result.next_read())
        if const_expr(not reuse_wy):
            matmul.compute_token_state(
                tile_slice(
                    gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (block_idx, 0)
                ),
                saved_state_operand,
                post_vector.result.next_write(),
                True,
                saved_state_l1=saved_state_l1,
                saved_state_l0b=saved_state_l0b,
                token_l1=dr_operand,
                weight=True,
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
        if const_expr(dr_in_l1):
            matmul.finish_private_key(pending_key, pre_vector.low_l1, d_kg_tile)
        else:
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
    return wy_ready


# Shared state-gradient Vector and Cube operations
# ---------------------------------------------------------------------------


class StateReductionVector:
    """Reduce each AIV's 64 key channels in the original value-row order."""

    def __init__(
        self,
        rows: int = 1,
        stage_bf16: bool = True,
        direct_l1=False,
        early_saved=False,
        local_state=False,
        staged_inputs=None,
        retained_high=False,
    ):
        self.rows = rows
        self.staged_inputs = staged_inputs
        self.state_inputs = staged_inputs
        if direct_l1 and not stage_bf16 and 2 * rows == VALUE_DIM:
            # Give each 64-row dH tile a fixed lock. MTE2 can fetch the
            # second while the first updates the gate in row order.
            if not local_state and staged_inputs is None:
                self.state_inputs = tuple(
                    RingBuffer(
                        MemLoc.UB, dtypes.float32, make_layout((rows, D_HALF)), depth=1
                    )
                    for _ in range(2)
                )
            self.saved_state = None
            gate = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((2, D_HALF)), depth=1
            ).next_write()
            self.gate_accumulator = gate[:1, None]
            self.gate_result = _FixedScratchSlot(gate[1:2, None])
        else:
            storage = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((2 * rows + 2, D_HALF)), depth=1
            ).next_write()
            self.state = _FixedScratchSlot(storage[:rows, None])
            self.saved_state = _FixedScratchSlot(storage[rows : 2 * rows, None])
            self.gate_accumulator = storage[2 * rows : 2 * rows + 1, None]
            self.gate_result = _FixedScratchSlot(
                storage[2 * rows + 1 : 2 * rows + 2, None]
            )
        self.saved_low = None
        if stage_bf16:
            self.saved_low = RingBuffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((rows, D_HALF)), depth=1
            ).next_write()
        self.packed_nz = None
        if direct_l1:
            # One padded NZ window is reused after each UB-to-L1 publication.
            # RingBuffer tracks the producer/consumer dependencies of that slot.
            # H and the private residual both use eight 16-lane planes.
            # One 32-byte pad per plane avoids a 4 KiB scatter pitch.
            pack_rows = VALUE_DIM if early_saved else 3 * rows
            pack_cols = KEY_DIM if early_saved else D_HALF
            self.packed_nz = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((pack_rows, pack_cols)),
                depth=1,
                data_format="nz",
                physical_layout=make_layout(
                    (pack_cols // 16, pack_rows // 16, 16, 16),
                    stride=(pack_rows * 16 + 16, 256, 16, 1),
                ),
            )
            # Private scans republish only the residual. Other schedules
            # publish both components, and optionally the saved state.
            state_count = 1 if retained_high else (2 if early_saved else 3)
            state_size = VALUE_DIM * KEY_DIM * 2
            state_pool = Buffer(
                MemLoc.L1,
                dtypes.uint8,
                make_layout((state_count * state_size,)),
                data_format="nd",
            )
            operands = tuple(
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
                for index in range(state_count)
            )
            self.high_l1 = None if retained_high else operands[0]
            self.low_l1 = operands[0] if retained_high else operands[1]
            self.saved_l1 = None if early_saved else operands[2]

    @jit
    def publish_saved(self, source, target, destination):
        # Fetch the next BF16 pair while scattering the current one.
        # Advance each plane by a full 32-byte block beyond 4 KiB.
        with vf(mode="simd"):
            active, _ = update_mask(KEY_DIM, elem_bits=16)
            first = vload(source, 0)
            second = vload(source, KEY_DIM)
            for pair in drange(0, VALUE_DIM // 2 - 1, 1, unroll=4):
                row = 2 * pair
                vstore_strided(
                    target,
                    row * NZ_BLOCK_WIDTH,
                    first,
                    active,
                    block_stride=VALUE_DIM + 1,
                    repeat_stride=0,
                )
                first = vload(source, (row + 2) * KEY_DIM)
                vstore_strided(
                    target,
                    (row + 1) * NZ_BLOCK_WIDTH,
                    second,
                    active,
                    block_stride=VALUE_DIM + 1,
                    repeat_stride=0,
                )
                second = vload(source, (row + 3) * KEY_DIM)
            vstore_strided(
                target,
                (VALUE_DIM - 2) * NZ_BLOCK_WIDTH,
                first,
                active,
                block_stride=VALUE_DIM + 1,
                repeat_stride=0,
            )
            vstore_strided(
                target,
                (VALUE_DIM - 1) * NZ_BLOCK_WIDTH,
                second,
                active,
                block_stride=VALUE_DIM + 1,
                repeat_stride=0,
            )
            vmem_bar("vst_vld")
        mem_copy(destination, target)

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
    def _paired_state_nz(self, source):
        # Saved H is already in L1. Store dH high and residual side by side
        # in the retired 32 KiB window, with one pad block per NZ plane.
        return from_tensor(
            source,
            dtype=dtypes.bfloat16,
            layout=make_layout((self.rows, 2 * D_HALF)),
            data_format="nz",
            physical_layout=make_layout(
                (2 * D_HALF // 16, self.rows // 16, 16, 16),
                stride=((self.rows + 1) * 16, 256, 16, 1),
            ),
        )

    @jit
    def _read_residual_row(self, current, saved, pos, zeros, full, total0, total1):
        left = vload(current, pos)
        right = vload(current, pos + D_HALF)
        # A BF16 bit pattern is the high halfword of its FP32 value.
        x, y = vinterleave(zeros, vreinterpret(vload(saved, pos), dtypes.uint16))
        h0 = vreinterpret(vreinterpret_lanes(x, dtypes.uint32), dtypes.float32)
        h1 = vreinterpret(vreinterpret_lanes(y, dtypes.uint32), dtypes.float32)
        _, diff0 = _split_bf16_odd(left, full, round_rn=True)
        _, diff1 = _split_bf16_odd(right, full, round_rn=True)
        total0 = vmadd(left, h0, total0, mask=full)
        total1 = vmadd(right, h1, total1, mask=full)
        return total0, total1, diff0, diff1

    @jit
    def _store_residual_row(self, packed, lo0, lo1, row, active):
        pair, _ = vdeinterleave(
            vreinterpret(lo0, dtypes.uint16), vreinterpret(lo1, dtypes.uint16)
        )
        vstore_strided(
            packed,
            row * NZ_BLOCK_WIDTH,
            vreinterpret(pair, dtypes.bfloat16),
            active,
            block_stride=VALUE_DIM + 1,
            repeat_stride=0,
        )

    @jit
    def prepare_private_residual(self, current, saved, packed, low_l1, gate):
        # Reverse retained RN(dH) in L1. The AIV now publishes only the
        # low component and keeps each column's FP32 reduction in order.
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            active, _ = update_mask(KEY_DIM, elem_bits=16)
            zeros = vdups(0, dtypes.uint16, mask=active)
            total0 = vdups(0.0, dtypes.float32, mask=full)
            total1 = vdups(0.0, dtypes.float32, mask=full)
            # Split row i, narrow the residual of i-1 and pack i-2.
            # Consume both unpacked H halves immediately. Only the ordered
            # accumulators and the pending residuals cross iterations.
            total0, total1, diff0, diff1 = self._read_residual_row(
                current, saved, 0, zeros, full, total0, total1
            )
            lo0 = vcast(diff0, dtypes.bfloat16, mask=full)
            lo1 = vcast(diff1, dtypes.bfloat16, mask=full)
            total0, total1, diff0, diff1 = self._read_residual_row(
                current, saved, KEY_DIM, zeros, full, total0, total1
            )
            for row in drange(2, VALUE_DIM, 1, unroll=4):
                self._store_residual_row(packed, lo0, lo1, row - 2, active)
                lo0 = vcast(diff0, dtypes.bfloat16, mask=full)
                lo1 = vcast(diff1, dtypes.bfloat16, mask=full)
                total0, total1, diff0, diff1 = self._read_residual_row(
                    current, saved, row * KEY_DIM, zeros, full, total0, total1
                )
            self._store_residual_row(packed, lo0, lo1, VALUE_DIM - 2, active)
            lo0 = vcast(diff0, dtypes.bfloat16, mask=full)
            lo1 = vcast(diff1, dtypes.bfloat16, mask=full)
            self._store_residual_row(packed, lo0, lo1, VALUE_DIM - 1, active)
            vstore(gate, 0, total0, full)
            vstore(gate, D_HALF, total1, full)
            vmem_bar("vst_vld")
        mem_copy(low_l1, packed)

    @jit
    def _read_staged_row(
        self, left, right, saved, row, offset, zero, full, total0, total1
    ):
        x0 = vload(left, row * D_HALF)
        x1 = vload(right, row * D_HALF)
        saved_row = vload(saved, offset + row * KEY_DIM)
        a, b = vinterleave(zero, vreinterpret(saved_row, dtypes.uint16))
        h0 = vreinterpret(vreinterpret_lanes(a, dtypes.uint32), dtypes.float32)
        h1 = vreinterpret(vreinterpret_lanes(b, dtypes.uint32), dtypes.float32)
        total0 = vmadd(x0, h0, total0, mask=full)
        total1 = vmadd(x1, h1, total1, mask=full)
        high0, diff0 = _split_bf16_odd(x0, full)
        high1, diff1 = _split_bf16_odd(x1, full)
        return total0, total1, high0, high1, diff0, diff1

    @jit
    def _store_staged_row(
        self, high, low, row, high0, high1, diff0, diff1, full, active
    ):
        # Both BF16 casts place the result in the odd halfwords.
        _, hi = vdeinterleave(
            vreinterpret(high0, dtypes.uint16), vreinterpret(high1, dtypes.uint16)
        )
        vstore_strided(
            high,
            row * NZ_BLOCK_WIDTH,
            vreinterpret(hi, dtypes.bfloat16),
            active,
            block_stride=self.rows + 1,
            repeat_stride=0,
        )
        low0 = vcast(diff0, dtypes.bfloat16, mask=full, reg_layout=RegLayout.ONE)
        low1 = vcast(diff1, dtypes.bfloat16, mask=full, reg_layout=RegLayout.ONE)
        _, lo = vdeinterleave(
            vreinterpret(low0, dtypes.uint16), vreinterpret(low1, dtypes.uint16)
        )
        vstore_strided(
            low,
            row * NZ_BLOCK_WIDTH,
            vreinterpret(lo, dtypes.bfloat16),
            active,
            block_stride=self.rows + 1,
            repeat_stride=0,
        )

    @jit
    def prepare_staged_state(self, state, saved, gate, spare, prior_ready):
        # The incoming prefetch covers rows 0:64 of the left dH half.
        # Pair it with the right half so one H load feeds two independent
        # ordered gate sums. Publish whole high and low rows from the two
        # existing padded NZ windows before WY reuses the scratch for gamma.
        left_slot, right_slot = self.staged_inputs
        half = (self.rows, D_HALF)
        shape = (self.rows, KEY_DIM)
        for group in range_constexpr(0, VALUE_DIM // self.rows):
            if const_expr(group != 0) or not prior_ready:
                mem_copy(left_slot.next_write(), tile_slice(state, half, (group, 0)))
            mem_copy(right_slot.next_write(), tile_slice(state, half, (group, 1)))
            left = left_slot.next_read()
            right = right_slot.next_read()
            high = self._paired_state_nz(spare)
            low = self._paired_state_nz(self.packed_nz.next_write())
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                active, _ = update_mask(KEY_DIM, elem_bits=16)
                zero = vdups(0, dtypes.uint16, mask=active)
                total0 = vdups(0.0, dtypes.float32, mask=full)
                total1 = vdups(0.0, dtypes.float32, mask=full)
                if const_expr(group != 0):
                    total0 = vload(gate, 0)
                    total1 = vload(gate, D_HALF)
                # Narrow the previous residual while loading the next state.
                offset = group * self.rows * KEY_DIM
                total0, total1, high0, high1, diff0, diff1 = self._read_staged_row(
                    left, right, saved, 0, offset, zero, full, total0, total1
                )
                for row in drange(1, self.rows, 1, unroll=4):
                    self._store_staged_row(
                        high, low, row - 1, high0, high1, diff0, diff1, full, active
                    )
                    total0, total1, high0, high1, diff0, diff1 = self._read_staged_row(
                        left, right, saved, row, offset, zero, full, total0, total1
                    )
                self._store_staged_row(
                    high, low, self.rows - 1, high0, high1, diff0, diff1, full, active
                )
                vstore(gate, 0, total0, full)
                vstore(gate, D_HALF, total1, full)
                vmem_bar("vst_vld")
            mem_copy(tile_slice(self.high_l1, shape, (group, 0)), high)
            mem_copy(
                tile_slice(self.low_l1, shape, (group, 0)),
                self._paired_state_nz(self.packed_nz.next_read()),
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
        early_saved: Constexpr[bool] = False,
        local_state: Constexpr[bool] = False,
        spare=None,
        prior_ready: dtypes.int64 = 0,
    ):
        """Reduce the gate in row order and publish the remaining NZ operands."""
        block = 2 if early_saved else 1
        for half in range(2):
            for group in range_constexpr(0, VALUE_DIM // self.rows):
                source = tile_slice(gm_d_state, (self.rows, D_HALF), (group, half))
                if const_expr(local_state):
                    current = source
                elif const_expr(self.state_inputs is not None):
                    slab = self.state_inputs[group]
                    if const_expr(self.staged_inputs is not None and group == 0):
                        if half or not prior_ready:
                            mem_copy(slab.next_write(), source)
                    else:
                        mem_copy(slab.next_write(), source)
                    current = slab.next_read()
                else:
                    mem_copy(self.state.next_write(), source)
                    current = self.state.next_read()
                saved = None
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
                    saved = self.saved_state.next_read()
                # Alternate UB producers so MTE3 can publish one dH pair
                # while Vector splits the other and continues the gate sum.
                if const_expr(early_saved):
                    if const_expr(spare is not None and group == 0):
                        packed = self._paired_state_nz(spare)
                    else:
                        packed = self._paired_state_nz(self.packed_nz.next_write())
                elif const_expr(spare is not None and group == 0):
                    packed = from_tensor(
                        spare,
                        dtype=dtypes.bfloat16,
                        layout=make_layout((2 * self.rows, D_HALF)),
                        data_format="nz",
                        physical_layout=make_layout(
                            (D_HALF // 16, 2 * self.rows // 16, 16, 16),
                            stride=(2 * self.rows * 16 + 16, 256, 16, 1),
                        ),
                    )
                else:
                    packed = self.packed_nz.next_write()
                upper = None
                residual = None
                saved_low = None
                if const_expr(not early_saved):
                    upper = tile_slice(packed, (self.rows, D_HALF), (0, 0))
                    residual = tile_slice(packed, (self.rows, D_HALF), (1, 0))
                    saved_low = tile_slice(packed, (self.rows, D_HALF), (2, 0))
                gate_out = self.gate_accumulator
                if const_expr(group + 1 == VALUE_DIM // self.rows):
                    gate_out = self.gate_result.next_write()
                with vf(mode="simd"):
                    full = create_mask(pattern="all")
                    active = full
                    if const_expr(early_saved):
                        active, _ = update_mask(2 * D_HALF, elem_bits=16)
                    total = vdups(0.0, dtypes.float32, mask=full)
                    if const_expr(group != 0):
                        total = vload(self.gate_accumulator, 0)
                    # Split two independent dH rows per iteration. The gate
                    # still sees the original, strictly ordered FP32 FMA chain.
                    for stripe in drange(0, self.rows // block, 1, unroll=4):
                        for lane in range_constexpr(0, block):
                            row = stripe * block + lane
                            value = vload(
                                current, row * current.physical_layout.stride[0]
                            )
                            if const_expr(gm_saved_state.dtype == dtypes.float32):
                                state = vload(
                                    saved, row * saved.physical_layout.stride[0]
                                )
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
                                    cached_tile,
                                    offset,
                                    unpack_mode=UnpackMode.B16_TO_B32,
                                )
                                gate_state = vcast(unpacked, dtypes.float32, mask=full)
                                saved_bits = unpacked
                            total = vmadd(value, gate_state, total, mask=full)
                            if const_expr(early_saved):
                                # Extract odd halfwords for both halves of the
                                # NZ row. Preserve the high-then-low ordering.
                                high, diff = _split_bf16_odd(value, full)
                                low = vcast(
                                    diff,
                                    dtypes.bfloat16,
                                    mask=full,
                                    reg_layout=RegLayout.ONE,
                                )
                                _, pair = vdeinterleave(
                                    vreinterpret(high, dtypes.uint16),
                                    vreinterpret(low, dtypes.uint16),
                                )
                                vstore_strided(
                                    packed,
                                    row * NZ_BLOCK_WIDTH,
                                    vreinterpret(pair, dtypes.bfloat16),
                                    active,
                                    block_stride=self.rows + 1,
                                    repeat_stride=0,
                                )
                            else:
                                high = vcast(value, dtypes.bfloat16, mask=full)
                                low = vcast(
                                    vsub(
                                        value,
                                        vcast(high, dtypes.float32, mask=full),
                                        mask=full,
                                    ),
                                    dtypes.bfloat16,
                                    mask=full,
                                )
                                self._store_state_nz(upper, row, high, True)
                                self._store_state_nz(residual, row, low, True)
                                self._store_state_nz(saved_low, row, saved_bits, True)
                    vstore(gate_out, 0, total, full)
                    vmem_bar("vst_vld")
                if const_expr(spare is not None and group == 0):
                    selected = packed
                elif const_expr(early_saved):
                    selected = self._paired_state_nz(self.packed_nz.next_read())
                else:
                    selected = self.packed_nz.next_read()
                mem_copy(
                    tile_slice(high_l1, (self.rows, D_HALF), (group, half)),
                    tile_slice(selected, (self.rows, D_HALF), (0, 0)),
                )
                residual_index = (0, 1) if early_saved else (1, 0)
                mem_copy(
                    tile_slice(low_l1, (self.rows, D_HALF), (group, half)),
                    tile_slice(selected, (self.rows, D_HALF), residual_index),
                )
                if const_expr(not early_saved):
                    mem_copy(
                        tile_slice(prepared_saved, (self.rows, D_HALF), (group, half)),
                        tile_slice(selected, (self.rows, D_HALF), (2, 0)),
                    )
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
            # Issue the next row's loads before the scaled pair is stored.
            # The in-place path also advances strictly from low to high rows.
            low = vload(result, 0)
            high = vload(result, D_HALF)
            for row in drange(0, self.rows - 1, 1, unroll=4):
                pos = row * KEY_DIM
                scaled0 = vmuls(low, scale, mask=full)
                scaled1 = vmuls(high, scale, mask=full)
                low = vload(result, pos + KEY_DIM)
                high = vload(result, pos + KEY_DIM + D_HALF)
                vstore(target, pos, scaled0, full)
                vstore(target, pos + D_HALF, scaled1, full)
            last = (self.rows - 1) * KEY_DIM
            vstore(target, last, vmuls(low, scale, mask=full), full)
            vstore(target, last + D_HALF, vmuls(high, scale, mask=full), full)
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

    def mask_matrix(self, gm_matrix, valid_rows, subblock_idx, coefficient_scale=None):
        source = from_tensor(
            self.matrix_in.next_read(), layout=make_layout((self.rows, CHUNK_SIZE))
        )
        if self.resident_aux is not None:
            destination = from_tensor(
                self.resident_aux, layout=make_layout((self.rows, CHUNK_SIZE))
            )
            # Overlap the resident tile's only FP32 scale with the token
            # products. GM consumers still expect an unscaled triangle.
            self._mask_matrix(
                source, destination, valid_rows, subblock_idx, coefficient_scale
            )
        else:
            self._mask_matrix(
                source, self.matrix_out.next_write(), valid_rows, subblock_idx
            )
            owned_rows = tile_slice(
                gm_matrix, (self.rows, CHUNK_SIZE), (subblock_idx, 0)
            )
            mem_copy(owned_rows, self.matrix_out.next_read())

    @jit
    def _mask_matrix(
        self, source, destination, valid_rows, subblock_idx, coefficient_scale=None
    ):
        # All subblocks own a contiguous row range. Clip once, preserving
        # the inclusive diagonal and never reading a padded FIXPIPE row.
        first = subblock_idx * self.rows
        live = min(max(valid_rows - first, 0), self.rows)
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for row in drange(0, live, 1, unroll=4):
                causal, _ = update_mask(first + row + 1, elem_bits=32)
                result = vselect(
                    vload(source, row * CHUNK_SIZE), zero, cond_mask=causal
                )
                if const_expr(coefficient_scale is not None):
                    result = vmuls(result, coefficient_scale, mask=full)
                vstore(destination, row * CHUNK_SIZE, result, full)
            for row in range(live, self.rows):
                vstore(destination, row * CHUNK_SIZE, zero, full)


class StateGradientVector:
    """Load tail-safe cache rows and publish compact stage-two gradients."""

    def __init__(
        self,
        double_window=False,
        *,
        window_rows=CHUNK_SIZE // 2,
        prefetch_wy=False,
        export_state=False,
        prefetch_state=False,
    ):
        self.window_rows = window_rows
        self.staged_inputs = None
        if prefetch_state:
            # During dG, the lower residual still holds K. Consume the
            # upper residual first so the first dH reduction starts early.
            lower, upper = tuple(
                RingBuffer(
                    MemLoc.UB,
                    dtypes.float32,
                    make_layout((window_rows, D_HALF)),
                    depth=1,
                )
                for _ in range(2)
            )
            self.staged_inputs = (upper, lower)
        # Only the resident masked pipeline rebinds these windows to the
        # WY V/K pair followed by FP32 gamma. Other users retain one tile.
        # Reserve 512 B before the outgoing carry in both epochs. Reverse
        # pads its BF16 tail buffer, state pads the FP32 gamma window for H.
        low_rows = (2 if prefetch_wy else 1) * window_rows
        fp_rows = window_rows
        if export_state:
            if prefetch_wy:
                fp_rows += 1
            else:
                low_rows += 2
        self.low_window = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((low_rows, KEY_DIM)),
            depth=2 if double_window else 1,
        )
        self.export_state = None
        if export_state and not prefetch_wy:
            self.export_state = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((VALUE_DIM, KEY_DIM))
            )
        self.fp_window = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((fp_rows, KEY_DIM)), depth=1
        )
        if export_state and prefetch_wy:
            self.export_state = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((VALUE_DIM, KEY_DIM))
            )

    @jit
    def finish_private_update(self):
        # Static UB offsets, excluding the common gradient prefix and gate bins:
        # reverse Q/W         0:64 KiB, gate + low staging 64:81, export 81:145
        # state aux           0:16.5, V/K 16.5:48.5, gamma 48.5:81, export 81:145
        # The previous VF read the first 16.5 KiB of the single WTerm FIXPIPE
        # transfer before handoff. Rebind the remaining 47.5 KiB as full FP32
        # rows. No new cross-core producer or global state traffic is needed.
        prefix = CHUNK_SIZE // 2 + 1
        first = from_tensor(
            self.low_window.next_write(),
            dtype=dtypes.float32,
            layout=make_layout((CHUNK_SIZE, KEY_DIM)),
        )
        second = self.fp_window.next_write()
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            self._finish_private_rows(first, prefix, CHUNK_SIZE, full)
            self._finish_private_rows(
                second, prefix + CHUNK_SIZE, VALUE_DIM - prefix - CHUNK_SIZE, full
            )
            vmem_bar("vst_vld")

    @jit
    def _finish_private_rows(
        self, data, first: Constexpr[int], rows: Constexpr[int], full
    ):
        # Two static slices with separate UB ownership. Do not speculate
        # a final row past either window into the adjacent descriptor.
        start = first * KEY_DIM
        out = self.export_state
        x0 = vload(out, start)
        x1 = vload(out, start + D_HALF)
        y0 = vload(data, 0)
        y1 = vload(data, D_HALF)
        for row in drange(0, rows - 1, 1, unroll=4):
            offset = row * KEY_DIM
            pos = start + offset
            lo = vsub(x0, y0, mask=full)
            hi = vsub(x1, y1, mask=full)
            x0 = vload(out, pos + KEY_DIM)
            x1 = vload(out, pos + KEY_DIM + D_HALF)
            y0 = vload(data, offset + KEY_DIM)
            y1 = vload(data, offset + KEY_DIM + D_HALF)
            vstore(out, pos, lo, full)
            vstore(out, pos + D_HALF, hi, full)
        last = (first + rows - 1) * KEY_DIM
        vstore(out, last, vsub(x0, y0, mask=full), full)
        vstore(out, last + D_HALF, vsub(x1, y1, mask=full), full)

    @jit
    def prefetch_packed_wy(self, values, keys, gamma, batch, head, row, length):
        shape = (CHUNK_SIZE, KEY_DIM)
        vk = self.low_window.next_write()
        g = self.fp_window.next_write()
        mem_copy(
            tile_slice(vk, shape, (0, 0))[:length, None],
            _full_token_tile(values[batch, head, None, None], row, KEY_DIM)[
                :length, None
            ],
        )
        mem_copy(
            tile_slice(vk, shape, (1, 0))[:length, None],
            _full_token_tile(keys[batch, head, None, None], row, KEY_DIM)[
                :length, None
            ],
        )
        mem_copy(
            tile_slice(g, shape, (0, 0))[:length, None],
            _full_token_tile(gamma[batch, head, None, None], row, KEY_DIM)[
                :length, None
            ],
        )

    @jit
    def prefetch_wy_inputs(
        self, values, keys, gamma, heads_per_key, batch, head, row, valid_rows
    ):
        """Use the idle tail windows only for full, unit-stride features."""
        ready = dtypes.int64(0)
        if const_expr(
            values.dtype == dtypes.bfloat16
            and keys.dtype == dtypes.bfloat16
            and gamma.dtype == dtypes.float32
        ):
            if (
                valid_rows == CHUNK_SIZE
                and values.physical_layout.stride[-1] == 1
                and keys.physical_layout.stride[-1] == 1
                and gamma.physical_layout.stride[-1] == 1
            ):
                inputs = self.low_window.next_write()
                shape = (CHUNK_SIZE, KEY_DIM)
                value_source = values[batch, head, None, None]
                key_source = keys[batch, head // heads_per_key, None, None]
                gamma_source = gamma[batch, head, None, None]
                mem_copy(
                    tile_slice(inputs, shape, (0, 0)),
                    _full_token_tile(value_source, row, KEY_DIM),
                )
                mem_copy(
                    tile_slice(inputs, shape, (1, 0)),
                    _full_token_tile(key_source, row, KEY_DIM),
                )
                mem_copy(
                    tile_slice(self.fp_window.next_write(), shape, (0, 0)),
                    _full_token_tile(gamma_source, row, KEY_DIM),
                )
                ready = dtypes.int64(1)
        return ready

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


@jit
def _copy_live_nz(dst, source, live_nz, width: Constexpr[int]):
    if live_nz < CHUNK_SIZE:
        cube_fill_l1_zero(dst, blk_num=CHUNK_SIZE * width // 16)
        cube_sync_pipe(PIPE.MTE2)
        if const_expr(width == CHUNK_SIZE):
            mem_copy(dst[:live_nz, :live_nz], source[:live_nz, :live_nz])
        else:
            mem_copy(dst[:live_nz, None], source[:live_nz, None])
    else:
        mem_copy(dst, source)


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
        # dQ and dW share saved H on L0B. Keep their other operands
        # independent, and pre-load the high dH tile in the second L0B.
        self.dw_l0a = _cube_ring(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, VALUE_DIM)),
            depth=1,
            _slot=1,
        )
        self.high_l0b = _cube_ring(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((VALUE_DIM, KEY_DIM)),
            depth=1,
            _slot=1,
        )
        self.dw_l0c = _cube_ring(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((CHUNK_SIZE, KEY_DIM)),
            depth=1,
            _slot=1,
        )

    def compute_d_Aqk(
        self,
        gm_d_output,
        gm_v_new,
        ub_result,
        saved_value=None,
        saved_output=None,
        live_nz=None,
    ):
        if saved_output is None:
            mem_copy(self.token_left_l1.next_write(), gm_d_output)
        right = saved_value
        if right is None:
            mem_copy(self.token_right_l1.next_write(), gm_v_new)
            right = self.token_right_l1.next_read()
        else:
            if live_nz is None:
                mem_copy(right, gm_v_new)
            else:
                _copy_live_nz(right, gm_v_new, live_nz, VALUE_DIM)
        left = saved_output
        if left is None:
            left = self.token_left_l1.next_read()
        mem_copy(self.token_l0a.next_write(), left)
        mem_copy(self.token_l0b.next_write(), right)
        output_l0a = self.token_l0a.next_read()
        matmul(
            self.matrix_result_l0c.next_write(),
            output_l0a,
            self.token_l0b.next_read(),
            init=True,
        )
        mem_copy(ub_result, self.matrix_result_l0c.next_read())
        return output_l0a, right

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
        token_l0a=None,
        weight: Constexpr[bool] = False,
    ):
        if token_l0a is None and token_l1 is None:
            mem_copy(self.token_left_l1.next_write(), gm_token)
            token_l1 = self.token_left_l1.next_read()
        right = saved_state_l0b
        if right is None:
            state = saved_state_l1
            if state is None:
                state = self.load_saved_state(gm_state_high)
            right = self.load_saved_state_right(state, transpose_state)
        result_slot = self.dw_l0c if weight else self.token_result_l0c
        if token_l0a is None:
            left = self.dw_l0a if weight else self.token_l0a
            mem_copy(left.next_write(), token_l1)
            token_l0a = left.next_read()
        matmul(result_slot.next_write(), token_l0a, right, init=True)
        mem_copy(gm_result, result_slot.next_read())

    def prefetch_inverse(self, inverse, live_nz=None):
        # Retained dO has its own L1 prefix slot. Its otherwise unused
        # input ring can stage a compact 64x64 BF16 inverse.
        slot = _MatrixSlotView(self.token_left_l1, (CHUNK_SIZE, CHUNK_SIZE))
        dst = slot.next_write()
        if live_nz is None:
            mem_copy(dst, inverse)
        else:
            _copy_live_nz(dst, inverse, live_nz, CHUNK_SIZE)

    def compute_private_lambda(self, dr_l1, lambda_l1, destination):
        # Slot one keeps the high dKg accumulator. Slot zero has finished
        # dQg. Keep the original WY order and cast only the L1 copy.
        shape = (CHUNK_SIZE, CHUNK_SIZE)
        inverse = _MatrixSlotView(self.token_left_l1, shape).next_read()
        left = _MatrixSlotView(self.token_l0a, shape)
        mem_copy(left.next_write(), inverse.permute((1, 0)))
        mem_copy(self.token_transposed_l0b.next_write(), dr_l1.permute((1, 0)))
        matmul(
            self.token_result_l0c.next_write(),
            left.next_read(),
            self.token_transposed_l0b.next_read(),
            init=True,
        )
        result = self.token_result_l0c.next_read()
        mem_copy(destination, result)
        mem_copy(lambda_l1, result)

    def begin_private_key(self, token_l1, high_l1):
        # Keep the partial sum in FP32. dAqk and dQg use only slot zero.
        mem_copy(self.dw_l0a.next_write(), token_l1)
        mem_copy(self.high_l0b.next_write(), high_l1.permute((1, 0)))
        token = self.dw_l0a.next_read()
        result = self.dw_l0c.next_write()
        matmul(result, token, self.high_l0b.next_read(), init=True)
        return token, result

    def finish_private_key(self, pending, low_l1, destination):
        token, result = pending
        mem_copy(self.high_l0b.next_write(), low_l1.permute((1, 0)))
        matmul(result, token, self.high_l0b.next_read(), init=False)
        mem_copy(destination, self.dw_l0c.next_read())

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
        mem_copy(self.high_l0b.next_write(), high.permute((1, 0)))
        token_left = self.token_l0a.next_read()
        matmul(result, token_left, self.high_l0b.next_read(), init=True)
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
def _read_reverse_row(source, row, full, outgoing=None, contribution=None):
    pos = row * source.physical_layout.stride[0]
    left = vload(source, pos)
    right = vload(source, pos + D_HALF)
    if const_expr(contribution is not None):
        offset = row * contribution.physical_layout.stride[0]
        left = vsub(left, vload(contribution, offset), mask=full)
        right = vsub(right, vload(contribution, offset + D_HALF), mask=full)
    if const_expr(outgoing is not None):
        out = row * source.shape[1]
        vstore(outgoing, out, left, full)
        vstore(outgoing, out + D_HALF, right, full)
    lo = vcast(left, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN)
    hi = vcast(right, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN)
    return lo, hi


@jit
def _store_reverse_row(destination, row, lo, hi, active):
    packed, _ = vdeinterleave(
        vreinterpret(lo, dtypes.uint16), vreinterpret(hi, dtypes.uint16)
    )
    vstore_strided(
        destination,
        row * NZ_BLOCK_WIDTH,
        vreinterpret(packed, dtypes.bfloat16),
        active,
        block_stride=destination.physical_layout.stride[0] // NZ_BLOCK_WIDTH,
        repeat_stride=0,
    )


@jit
def _cast_reverse_state_nz(source, destination, outgoing=None, contribution=None):
    """Round to NZ and optionally export the updated FP32 carry in outgoing."""
    rows = source.shape[0]
    with vf(mode="simd"):
        full = create_mask(pattern="all")
        active, _ = update_mask(2 * D_HALF, elem_bits=16)
        if const_expr(outgoing is None and contribution is None):
            # All source tiles have complete 16-row groups. The next pair
            # starts narrowing while the previous pair drains to the NZ tile.
            a0, b0 = _read_reverse_row(source, 0, full)
            a1, b1 = _read_reverse_row(source, 1, full)
            for pair in drange(0, rows // 2 - 1, 1, unroll=4):
                row = 2 * pair
                _store_reverse_row(destination, row, a0, b0, active)
                a0, b0 = _read_reverse_row(source, row + 2, full)
                _store_reverse_row(destination, row + 1, a1, b1, active)
                a1, b1 = _read_reverse_row(source, row + 3, full)
            _store_reverse_row(destination, rows - 2, a0, b0, active)
            _store_reverse_row(destination, rows - 1, a1, b1, active)
        else:
            # Staged shards are whole 16-row groups. Subtract and export
            # the carry while the next three BF16 casts are in flight.
            for group in drange(0, rows // 4, 1, unroll=2):
                row = 4 * group
                a0, b0 = _read_reverse_row(source, row, full, outgoing, contribution)
                a1, b1 = _read_reverse_row(
                    source, row + 1, full, outgoing, contribution
                )
                a2, b2 = _read_reverse_row(
                    source, row + 2, full, outgoing, contribution
                )
                a3, b3 = _read_reverse_row(
                    source, row + 3, full, outgoing, contribution
                )
                _store_reverse_row(destination, row, a0, b0, active)
                _store_reverse_row(destination, row + 1, a1, b1, active)
                _store_reverse_row(destination, row + 2, a2, b2, active)
                _store_reverse_row(destination, row + 3, a3, b3, active)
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
        slot = 1 if value_product else 0
        self.left_l0a = _cube_ring(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout(
                (CHUNK_SIZE, KEY_DIM) if value_product else (value_rows, CHUNK_SIZE)
            ),
            depth=1,
            _slot=slot,
        )
        self.right_l0b = _cube_ring(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout(self.operand_shape if value_product else (KEY_DIM, CHUNK_SIZE)),
            depth=1,
            _slot=slot,
        )
        self.result_l0c = _cube_ring(
            MemLoc.L0C,
            dtypes.float32,
            make_layout(self.result_shape),
            depth=1,
            _slot=slot,
        )

    @jit
    def _matmul(self, operand, token):
        self._issue_matmul(operand, token)
        return self._read_result()

    @jit
    def _issue_matmul(self, operand, token):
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

    @jit
    def _read_result(self):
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
