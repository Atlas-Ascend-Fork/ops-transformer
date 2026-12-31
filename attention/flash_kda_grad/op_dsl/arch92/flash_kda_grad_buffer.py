# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared GM/UB/L1/L0 buffers, layouts and synchronization primitives."""

from __future__ import annotations
from cannbotdsl import (
    Buffer,
    Constexpr,
    MemLoc,
    PIPE,
    RoundingMode,
    const_expr,
    dtypes,
    from_tensor,
    make_layout,
)
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import (
    get_block_idx,
)
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    RegLayout,
    update_mask,
    vcast,
    vdups,
    vmem_bar,
    vreinterpret,
    vreinterpret_lanes,
    vstore,
    vstore_pack,
    vsub,
)
from cannbotdsl.ops.sync import (
    cube_sync_all,
    cube_sync_block_arrive,
    cube_sync_block_wait,
    cube_sync_intra_arrive,
    cube_sync_intra_wait,
    onchip_rewind,
    vec_sync_all,
    vec_sync_block_arrive,
    vec_sync_block_wait,
    vec_sync_intra_arrive,
    vec_sync_intra_wait,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import tile_slice
from contextvars import ContextVar

if __package__:
    from .flash_kda_grad_metadata import (
        CHUNK_SIZE,
        SUPPORTED_HEAD_DIM,
    )
    from . import flash_kda_grad_metadata as _metadata
else:
    from flash_kda_grad_metadata import (
        CHUNK_SIZE,
        SUPPORTED_HEAD_DIM,
    )
    import flash_kda_grad_metadata as _metadata

KEY_DIM = VALUE_DIM = SUPPORTED_HEAD_DIM
LANES = D_HALF = 64
CAUSAL_BATCH_ROWS = 8
GATE_BATCH_ROWS = 64


FP32_ELEMENT_BYTES = 4


BF16_ELEMENT_BYTES = 2
CUBE_TILE_ROWS = 16
NZ_BLOCK_WIDTH = 16
GATE_SCALAR_TRANSFER_WIDTH = 8


@jit
def _token_rows_tile(
    source, row, rows: Constexpr[int], width: Constexpr[int], column=0
):
    """Keep packed token offsets and physical strides for a full row window."""
    row_end = min(row + rows, source.shape[-2])
    window = source[None, None, row:row_end, None]
    return tile_slice(window, (rows, width), (0, column))


@jit
def _tnd_chunk_index(
    token_start: dtypes.int64,
    sequence: dtypes.int64,
    chunk: dtypes.int64,
):
    """Locate a chunk in the current TND forward's reserved storage."""
    return token_start // CHUNK_SIZE + sequence + chunk


@jit
def _full_token_tile(source, row, width: Constexpr[int]):
    """A full 64-token GM window at an arbitrary packed sequence origin."""
    row_end = min(row + CHUNK_SIZE, source.shape[-2])
    window = source[None, None, row:row_end, None]
    return tile_slice(window, (CHUNK_SIZE, width), (0, 0))


# Explicit intra endpoints reserve these IDs against automatic RingBuffer counters.
_STAGE_READY = 0
_STAGE_RELEASE = 4


def _prime_stage_barriers():
    cube_sync_intra_arrive(PIPE.FIXPIPE, _STAGE_READY)
    vec_sync_intra_arrive(PIPE.V, _STAGE_RELEASE)


def _drain_stage_barriers():
    vec_sync_intra_wait(PIPE.V, _STAGE_READY)
    cube_sync_intra_wait(PIPE.FIXPIPE, _STAGE_RELEASE)
    cube_sync_all()
    vec_sync_all()


def _rewind_grad_buffers(reset_sync_id):
    # The arch92 staged forward keeps one counter epoch between prime and drain.
    onchip_rewind(reset_sync_id=False)


def _sync_cube_vector_handoff(
    flag_id: int,
    grid: bool = False,
    reset_sync_id: bool = False,
    cube_retired: bool = False,
):
    if cube_retired and not grid:
        # The final FIXPIPE result is already consumed on this AIV. Only
        # its local stores must retire before Cube reuses the L1/UB epoch.
        _publish_after_cube_read()
        return
    cube_sync_all()
    vec_sync_all()
    # FlashKDA arch92 pair/global boundary. Only a uniform stage
    # boundary may request the two mode-0 grid operations.
    vec_sync_intra_wait(PIPE.V, _STAGE_READY)
    vec_sync_intra_arrive(PIPE.V, _STAGE_READY)
    cube_sync_intra_wait(PIPE.FIXPIPE, _STAGE_READY)
    if grid:
        cube_sync_block_arrive(PIPE.FIXPIPE, flag_id + 4, mode=0)
        cube_sync_block_wait(PIPE.S, flag_id + 4, mode=0)
        vec_sync_block_arrive(PIPE.MTE3, flag_id + 4, mode=0)
        vec_sync_block_wait(PIPE.S, flag_id + 4, mode=0)
    cube_sync_intra_arrive(PIPE.FIXPIPE, _STAGE_READY)
    cube_sync_intra_wait(PIPE.FIXPIPE, _STAGE_RELEASE)
    cube_sync_intra_arrive(PIPE.FIXPIPE, _STAGE_RELEASE)
    vec_sync_intra_wait(PIPE.V, _STAGE_RELEASE)
    vec_sync_intra_arrive(PIPE.V, _STAGE_RELEASE)
    cube_sync_all()
    vec_sync_all()
    _rewind_grad_buffers(reset_sync_id)


def _sync_causal_decision():
    """Publish one resident AIV decision to both scalar readers."""
    # The preceding WY products have already been consumed by this AIV.
    _publish_after_cube_read()


def _publish_after_cube_read():
    # Drain MTE3 before signalling on V or loading locally. The corresponding
    # FIXPIPE wait orders Cube against the AIV. AIV can enter the next epoch
    # without waiting for a second acknowledgement on RELEASE.
    vec_sync_all()
    vec_sync_intra_wait(PIPE.V, _STAGE_READY)
    vec_sync_intra_arrive(PIPE.V, _STAGE_READY)
    cube_sync_intra_wait(PIPE.FIXPIPE, _STAGE_READY)
    cube_sync_intra_arrive(PIPE.FIXPIPE, _STAGE_READY)
    # Keep RELEASE primed for the next two-way handoff. In particular
    # the chunk exit still protects the GM decision slot on panel rejection.
    cube_sync_all()
    _rewind_grad_buffers(False)


def _sync_completed_cube_epilogue(flag_id: int, reset_sync_id: bool = False):
    """Publish local AIV writes after the caller has retired all Cube work.

    A6 has one AIV per Cube: this interval has no paired-AIV consumer. The
    caller must retain the next Cube handoff before shared scratch is reused.
    """
    vec_sync_all()
    _rewind_grad_buffers(reset_sync_id)


def _sync_vector_partials(flag_id):
    vec_sync_all()


def _finish_aligned_chunk_handoff():
    _sync_cube_vector_handoff(1, reset_sync_id=True)


def _grad_gm_to_ub_options():
    """Use ordinary strided DMA on A6."""

    return copy_options(engine="auto")


@jit
def _split_bf16_odd(value, full, round_rn: Constexpr[bool] = False):
    # Narrow into the odd halfwords. VCAST clears the even halfwords,
    # so each pair already contains the exact FP32 expansion of RN(x).
    # Preserve the caller's rounding mode and subtract in FP32.
    if const_expr(round_rn):
        high = vcast(
            value,
            dtypes.bfloat16,
            mask=full,
            rounding=RoundingMode.RN,
            reg_layout=RegLayout.ONE,
        )
    else:
        high = vcast(value, dtypes.bfloat16, mask=full, reg_layout=RegLayout.ONE)
    words = vreinterpret_lanes(vreinterpret(high, dtypes.uint16), dtypes.uint32)
    return high, vsub(value, vreinterpret(words, dtypes.float32), mask=full)


@jit
def _load_zero_padded(destination, source):
    """Initialize a full ND tile, then load only its valid GM rectangle.

    Explicit VF fill avoids a dynamic NDDMA padding-width requirement. Keep
    the same selected RingBuffer slot for the fill, DMA and later consumer.
    """
    rows, columns = destination.shape
    row_stride = destination.physical_layout.stride[0]
    with vf(mode="simd"):
        for row in range(rows):
            for column in range(0, columns, LANES):
                mask, _ = update_mask(min(LANES, columns - column), elem_bits=32)
                zero = vdups(0.0, dtypes.float32, mask=mask)
                if const_expr(destination.dtype == dtypes.bfloat16):
                    low = vcast(zero, dtypes.bfloat16, mask=mask)
                    vstore_pack(
                        destination,
                        row * row_stride + column,
                        low,
                        mask,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                else:
                    vstore(destination, row * row_stride + column, zero, mask)
        vmem_bar("vst_vld")
    if source.shape[0] > 0 and source.shape[1] > 0:
        mem_copy(
            destination[: source.shape[0], : source.shape[1]],
            source,
            options=_grad_gm_to_ub_options(),
        )


_CUBE_SCRATCH_SCOPE = ContextVar("kdag_cube_scratch", default=None)


_CHUNK_SCRATCH_SCOPE = ContextVar("kdag_stage_one_scratch", default=None)


def _shared_cube_slot(mem_loc, dtype, columns):
    """Allocate one shared NZ slot with the same row capacity and depth."""
    rows = SUPPORTED_HEAD_DIM
    return RingBuffer(
        mem_loc,
        dtype,
        make_layout((rows, columns)),
        depth=1,
        data_format="nz",
        physical_layout=make_layout((columns // 16, rows // 16, 16, 16)),
    ).next_write()


class _SharedCubeScope:
    def __enter__(self):
        maximum = SUPPORTED_HEAD_DIM
        # Separate depth-one slots give MTE1 and the current MMAD
        # independent locks. At 128x128, each BF16 pair occupies 64 KiB.
        resources = {
            loc: tuple(_shared_cube_slot(loc, dtype, maximum) for _ in range(2))
            for loc, dtype in (
                (MemLoc.L0A, dtypes.bfloat16),
                (MemLoc.L0B, dtypes.bfloat16),
                (MemLoc.L0C, dtypes.float32),
            )
        }
        self.token = _CUBE_SCRATCH_SCOPE.set(resources)

    def __exit__(self, *_):
        _CUBE_SCRATCH_SCOPE.reset(self.token)


class _FixedScratchSlot:
    def __init__(self, tensor):
        self.tensor = tensor

    def next_write(self):
        return self.tensor

    def next_read(self):
        return self.tensor


def _allocate_chunk_gradients(
    rows, keep_aux=False, restore_state=False, early_state=False
):
    """Reserve the FP32 gradient prefix in UB and the first dR operand in L1."""
    # A private reverse step placed dR in slot 1 and dH in slots 2-3.
    # dW and dKg are produced only after all dH consumers have finished.
    gradients = tuple(
        Buffer(MemLoc.UB, dtypes.float32, make_layout((rows, KEY_DIM)))
        for _ in range(2 if restore_state else 4)
    )
    if restore_state:
        state = Buffer(MemLoc.UB, dtypes.float32, make_layout((2 * rows, KEY_DIM)))
        gradients += tuple(tile_slice(state, (rows, KEY_DIM), (i, 0)) for i in range(2))
    # The producer and its WY consumer both bind the same leading L1 slot.
    # No other L1 allocation may precede this reservation after a rewind.
    l1_rows = rows + (VALUE_DIM if early_state else 0)
    low = Buffer(
        MemLoc.L1, dtypes.bfloat16, make_layout((l1_rows, KEY_DIM)), data_format="nz"
    )
    # Store the masked attention gradient followed by the terminal gate
    # vector. The dedicated full-chunk path still uses the GM operands.
    aux = None
    if keep_aux:
        aux = Buffer(MemLoc.UB, dtypes.float32, make_layout((rows // 2 + 1, KEY_DIM)))
    if restore_state:
        return (*gradients, low, aux, state)
    return (*gradients, low, aux)


class _ChunkScratchScope:
    """Allocate shared full/tail temporaries after Stage 2 has retired."""

    def __init__(
        self,
        resident_dr=None,
        resident_dw=None,
        resident_dqg=None,
        keep_aux=False,
        prefetch_state=False,
        reuse_wy=False,
        early_lambda=False,
    ):
        # Both schedules rebind the NZ operands at the producer's addresses.
        if early_lambda and not reuse_wy:
            raise ValueError("An early lambda tile requires saved WY inputs")
        self.early_lambda = early_lambda
        self.saved_lambda = None
        if reuse_wy and (resident_dqg is None or not keep_aux):
            raise ValueError(
                "WY reuse requires resident gradients and gate auxiliary storage"
            )
        self.reuse_wy = reuse_wy
        self.wy_sources = None
        self.keep_aux = keep_aux
        self.prefetch_state = prefetch_state
        self.resident_aux = None
        self.has_resident_gradients = resident_dqg is not None
        self.resident_dqg = resident_dqg
        self.resident_dr = resident_dr
        self.resident_dw = resident_dw
        self.resident_dr_low = None
        self.resident_dkg = None
        half = CHUNK_SIZE // 2
        self.split_residual = resident_dr is None and resident_dw is None
        self.fp32_rows = 15 + 2 * half
        # Two missing half tiles form one independent Qg/Kg buffer.
        if not self.split_residual and (resident_dr is None or resident_dw is None):
            self.fp32_rows += half
        # Four 32-row FP32 head-gradient planes. Normalization scalars
        # reuse row temporaries after the gate epilogue.
        self.head_scratch_rows = 2 * CHUNK_SIZE

    def __enter__(self):
        half = CHUNK_SIZE // 2
        if self.has_resident_gradients:
            # The Stage 2 handoff rewinds address allocation, including live
            # plain Buffer reservations. Re-declare the four FP32 tiles in
            # the new epoch before allocating any other Stage 1 scratch.
            # Keep their order identical to the producer's reservations.
            (
                self.resident_dqg,
                self.resident_dr,
                self.resident_dw,
                self.resident_dkg,
                self.resident_dr_low,
                self.resident_aux,
            ) = _allocate_chunk_gradients(CHUNK_SIZE, self.keep_aux)
            if self.reuse_wy:
                # Match the producer's compact NZ prefix after rewind.
                # dR occupies [0,16) KiB, H [16,48), and v_new [48,64).
                self.wy_sources = (
                    Buffer(
                        MemLoc.L1,
                        dtypes.bfloat16,
                        make_layout((VALUE_DIM, KEY_DIM)),
                        data_format="nz",
                    ),
                    Buffer(
                        MemLoc.L1,
                        dtypes.bfloat16,
                        make_layout((CHUNK_SIZE, VALUE_DIM)),
                        data_format="nz",
                    ),
                )
                if self.early_lambda:
                    # Lambda replaced dO in [64,80) KiB after the dQg product.
                    self.saved_lambda = Buffer(
                        MemLoc.L1,
                        dtypes.bfloat16,
                        make_layout((CHUNK_SIZE, VALUE_DIM)),
                        data_format="nz",
                    )
        # Staged BF16 states keep the two WY residuals at the offset
        # of the two dH inputs. The upper half can feed the next chunk.
        residual = None
        if self.split_residual and self.prefetch_state:
            residual = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM))
            )
        # Preserve the state pass offsets across rewind. Give the 32 KiB
        # V/K prefix its own Buffer identity so its conditional DMA does
        # not share a completion path with scalar reads of the FP32 flags.
        output_shape = (2 * CHUNK_SIZE, VALUE_DIM)
        value_output = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout(output_shape), depth=1
        ).next_write()
        fields = [
            ("fp32", dtypes.float32, (self.fp32_rows, SUPPORTED_HEAD_DIM)),
            ("bf16", dtypes.bfloat16, (8, SUPPORTED_HEAD_DIM)),
            ("terminal", dtypes.float32, (1, SUPPORTED_HEAD_DIM)),
            ("batch_scalar", dtypes.float32, (1, half)),
            ("scalars", dtypes.float32, (1, 5 * CHUNK_SIZE + 16 + 592)),
            ("low_scalars", dtypes.bfloat16, (1, CHUNK_SIZE)),
        ]
        windows = []
        capacity = 0
        for name, dtype, shape in fields:
            offset = (capacity + 31) // 32 * 32
            windows.append((name, dtype, shape, offset))
            capacity = offset + shape[0] * shape[1] * (
                4 if dtype == dtypes.float32 else 2
            )
        storage = RingBuffer(
            MemLoc.UB, dtypes.uint8, make_layout((capacity,)), depth=1
        ).next_write()
        pool = {
            (name, dtype, shape): from_tensor(
                storage, dtype=dtype, layout=make_layout(shape), offset=offset
            )
            for name, dtype, shape, offset in windows
        }
        pool[("value_output", dtypes.bfloat16, output_shape)] = value_output
        # Causal packing and the first gradient half retire in turn. Reserve
        # one 32-byte pad for each of the eight NZ planes before the gradient
        # view. The last packed byte precedes the still-live FP32 gate.
        gradient_shape = (
            max(3 * half, 12 * CAUSAL_BATCH_ROWS, self.head_scratch_rows),
            VALUE_DIM,
        )
        if self.has_resident_gradients and self.keep_aux:
            prefix = VALUE_DIM * 2
            size = prefix + gradient_shape[0] * gradient_shape[1] * 4
            ring = RingBuffer(
                MemLoc.UB, dtypes.uint8, make_layout((size,)), depth=1
            ).next_write()
            gradient = from_tensor(
                ring,
                dtype=dtypes.float32,
                layout=make_layout(gradient_shape),
                offset=prefix,
            )
            pack_shape = (2 * CHUNK_SIZE + 1, CHUNK_SIZE)
            pool[("causal_pack", dtypes.float32, pack_shape)] = from_tensor(
                ring, dtype=dtypes.float32, layout=make_layout(pack_shape), offset=0
            )
        else:
            gradient = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout(gradient_shape), depth=1
            ).next_write()
        pool[("value_gradient", dtypes.float32, gradient_shape)] = gradient
        if self.split_residual:
            shape = (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
            if residual is None:
                residual = Buffer(MemLoc.UB, dtypes.float32, make_layout(shape))
            pool[("residual", dtypes.float32, shape)] = residual
        if self.has_resident_gradients:
            pool[("batch", dtypes.float32, (CHUNK_SIZE, SUPPORTED_HEAD_DIM))] = (
                self.resident_dkg
            )
        self.token = _CHUNK_SCRATCH_SCOPE.set(pool)
        return self

    def __exit__(self, *_):
        _CHUNK_SCRATCH_SCOPE.reset(self.token)


def _chunk_scratch(name, dtype, shape):
    """Reuse matching Stage 1 storage across mutually exclusive chunk branches."""
    key = (name, dtype, tuple(shape))
    pool = _CHUNK_SCRATCH_SCOPE.get()
    if pool is not None and key in pool:
        return pool[key]
    tensor = RingBuffer(MemLoc.UB, dtype, make_layout(shape), depth=1).next_write()
    if pool is not None:
        pool[key] = tensor
    return tensor


def _cube_scratch_view(mem_loc, dtype, layout, physical_layout, data_format, slot):
    resources = _CUBE_SCRATCH_SCOPE.get()
    if resources is None:
        return None
    maximum = SUPPORTED_HEAD_DIM
    shape = layout.shape
    extent = maximum
    elements = maximum * extent
    if (
        len(shape) != 2
        or any(not 0 < width <= extent for width in shape)
        or shape[0] * shape[1] > elements
    ):
        raise ValueError(
            f"Shared scratch view exceeds the {elements}-element {mem_loc} slot: "
            f"got {tuple(shape)}"
        )
    expected_dtype = dtypes.float32 if mem_loc == MemLoc.L0C else dtypes.bfloat16
    # The resident causal products reinterpret a depth-one BF16 operand
    # slot as FP16. The two formats have the same byte width and NZ pitch.
    if dtype != expected_dtype and not (
        mem_loc in (MemLoc.L0A, MemLoc.L0B) and dtype == dtypes.float16
    ):
        raise ValueError(
            f"Shared scratch view at {mem_loc} requires {expected_dtype}, got {dtype}"
        )
    if slot not in (0, 1):
        raise ValueError(f"Shared {mem_loc} scratch has two slots, got {slot}")
    tensor = resources[mem_loc][slot]
    return from_tensor(
        tensor,
        dtype=dtype,
        layout=layout,
        physical_layout=physical_layout
        or make_layout(((shape[1] + 15) // 16, (shape[0] + 15) // 16, 16, 16)),
        data_format=data_format or "nz",
    )


def _cube_buffer(
    mem_loc, dtype, layout, *, physical_layout=None, data_format=None, _slot=0
):
    tensor = _cube_scratch_view(
        mem_loc, dtype, layout, physical_layout, data_format, _slot
    )
    if tensor is not None:
        return tensor
    return Buffer(
        mem_loc, dtype, layout, physical_layout=physical_layout, data_format=data_format
    )


def _cube_ring(
    mem_loc, dtype, layout, *, depth, physical_layout=None, data_format=None, _slot=0
):
    tensor = _cube_scratch_view(
        mem_loc, dtype, layout, physical_layout, data_format, _slot
    )
    if tensor is not None:
        if depth != 1:
            raise ValueError("Shared L0 scratch requires a depth-one producer/consumer")
        return _FixedScratchSlot(tensor)
    return RingBuffer(
        mem_loc,
        dtype,
        layout,
        depth=depth,
        physical_layout=physical_layout,
        data_format=data_format,
    )


class _MatrixSlotView:
    """Expose a compact matrix over shared sequential on-chip storage."""

    def __init__(self, storage, shape):
        self.storage = storage
        self.layout = make_layout(shape)
        self.physical_layout = make_layout(
            ((shape[1] + 15) // 16, (shape[0] + 15) // 16, 16, 16)
        )

    def _view(self, tensor):
        return from_tensor(
            tensor,
            layout=self.layout,
            physical_layout=self.physical_layout,
            data_format="nz",
        )

    def next_write(self):
        return self._view(self.storage.next_write())

    def next_read(self):
        return self._view(self.storage.next_read())


class StateMatmulResources:
    """Share state publication and result handoff across reverse products."""

    def __init__(self, value_rows, *, operand_l1=None):
        capacity_rows = max(value_rows, CHUNK_SIZE)
        self.operand_l1 = operand_l1
        if operand_l1 is None:
            self.operand_l1 = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((capacity_rows, KEY_DIM)),
                # A6 retires this state operand at every local handoff. One slot
                # also avoids allocating an unused cross-core synchronization ID.
                depth=1,
            )
        self.token_gm_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, KEY_DIM)), depth=2
        )


class ChunkWorkspace:
    """Shared chunk buffers and compile-time modes; contains no gradient formulas."""

    def __init__(
        self,
        batch_rows: bool = False,
        cube_operands=False,
        fuse_base=False,
        resident_dr=None,
        resident_dw=None,
        prefetch_norm=False,
    ):
        self.fuse_base = fuse_base
        if fuse_base:
            self.fused_terminal = _chunk_scratch(
                "terminal", dtypes.float32, (1, SUPPORTED_HEAD_DIM)
            )
        # One AIV processes two 32-row groups per head.
        self.head_batch_rows = 32
        self.causal_l1 = None
        if cube_operands:
            # Explicit chunk handoffs protect these persistent shared L1 tiles.
            # The producer publishes both disjoint 32-row intervals.
            operand_pool = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((8 * CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
                depth=1,
            ).next_write()
            self.causal_l1 = tuple(
                tile_slice(operand_pool, (CHUNK_SIZE, width), (index, 0))
                for index, width in enumerate((128, 128, 128, 128, 128, 128, 64, 64))
            )
        self.batch_rows = batch_rows
        self.cache_causal_inputs = False
        self.correct_wy_diagonal = batch_rows
        batch_height = CHUNK_SIZE // 2
        fp32_capacity = 15 + (2 * batch_height if batch_rows else 0)
        if self.correct_wy_diagonal and (resident_dr is None) != (resident_dw is None):
            fp32_capacity += batch_height
        bf16_capacity = 8
        fp32_storage = _chunk_scratch(
            "fp32", dtypes.float32, (fp32_capacity, SUPPORTED_HEAD_DIM)
        )
        bf16_storage = _chunk_scratch(
            "bf16", dtypes.bfloat16, (bf16_capacity, SUPPORTED_HEAD_DIM)
        )
        # Keep the prefetched gamma tile before row temporaries and
        # diagonal residuals. The non-batched route has only row storage.
        row_start = CHUNK_SIZE if batch_rows else 0
        fp32_row_pool = fp32_storage[row_start : row_start + 15, None]
        # Resident gate and the two normalization reads overlap. Keep
        # the incoming scales off the channel that supplies the bias.
        if prefetch_norm:
            self.head_rstd = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((2 * CHUNK_SIZE, 8))
            )
        else:
            self.head_rstd = fp32_row_pool[6:14, None]
        bf16_row_pool = bf16_storage[:8, None]
        residual_storage = fp32_storage
        offset = row_start + 15
        self.wy_dkbeta = None
        if self.correct_wy_diagonal:
            if resident_dr is None and resident_dw is None:
                # On the resident path these bytes hold BF16 Qg and Kg.
                # Otherwise WY keeps its FP32 dBetaK in this same allocation.
                # Both uses retire before causal rebinds the two half tiles.
                self.wy_dkbeta = _chunk_scratch(
                    "residual", dtypes.float32, (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
                )
                residual_storage = self.wy_dkbeta
                offset = 0
            residual_v = resident_dr
            if resident_dr is None:
                residual_v = residual_storage[offset : offset + batch_height, None]
                offset += batch_height
            residual_w = resident_dw
            if resident_dw is None:
                residual_w = residual_storage[offset : offset + batch_height, None]
                offset += batch_height
            self.wy_diagonal_residual = (residual_v, residual_w)
        if batch_rows:
            # Resident WY uses dedicated caches even on padded rows. The
            # 32 KiB dKg tile stays live until Base, then becomes the causal
            # lower and coefficient planes. Other routes use it as two batches.
            batch = _chunk_scratch(
                "batch", dtypes.float32, (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
            )
            self.wy_gamma = fp32_storage[:CHUNK_SIZE, None]
            self.batch_fp32 = (
                batch[:batch_height, None],
                self.wy_gamma[:batch_height, None],
                self.wy_gamma[batch_height:CHUNK_SIZE, None],
            )
            low_batch = from_tensor(
                batch,
                dtype=dtypes.bfloat16,
                offset=batch_height * SUPPORTED_HEAD_DIM * FP32_ELEMENT_BYTES,
                layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            )
            self.batch_bf16 = tuple(
                low_batch[i * batch_height : (i + 1) * batch_height, None]
                for i in range(2)
            )
            self.batch_scalar = _chunk_scratch(
                "batch_scalar", dtypes.float32, (1, batch_height)
            ).view(batch_height)
        self.bf16_rows = tuple(
            tile_slice(bf16_row_pool, (1, SUPPORTED_HEAD_DIM), (index, 0))
            for index in range(8)
        )
        self.fp32_rows = tuple(
            tile_slice(fp32_row_pool, (1, SUPPORTED_HEAD_DIM), (index, 0))
            for index in range(15)
        )
        scalar_storage = _chunk_scratch(
            "scalars", dtypes.float32, (1, 5 * CHUNK_SIZE + 16 + 592)
        )
        beta_storage = scalar_storage[None, : 5 * CHUNK_SIZE + 16]
        # After the base gradients, staged causal owns these two adjacent
        # slots. Activated beta stays in the separate beta_tile until writeback.
        self.beta_panels = beta_storage[None, : 2 * CHUNK_SIZE]
        self.beta_values = _FixedScratchSlot(
            beta_storage[None, :CHUNK_SIZE].view(CHUNK_SIZE)
        )
        self.beta_tile = beta_storage[None, 2 * CHUNK_SIZE : 3 * CHUNK_SIZE].view(
            CHUNK_SIZE
        )
        self.beta_gradient = _FixedScratchSlot(
            beta_storage[None, CHUNK_SIZE : 2 * CHUNK_SIZE].view(CHUNK_SIZE)
        )
        self.fp32_scalars = tuple(
            _FixedScratchSlot(
                beta_storage[
                    None, 3 * CHUNK_SIZE + 8 * i : 3 * CHUNK_SIZE + 8 * i + 1
                ].view(1)
            )
            for i in range(2)
        )
        self.beta_gradient_sum = beta_storage[
            None, 3 * CHUNK_SIZE + 16 : 4 * CHUNK_SIZE + 16
        ].view(CHUNK_SIZE)
        self.partial_beta = beta_storage[
            None, 4 * CHUNK_SIZE + 16 : 5 * CHUNK_SIZE + 16
        ]
        self.bf16_scalars = _FixedScratchSlot(
            _chunk_scratch("low_scalars", dtypes.bfloat16, (1, CHUNK_SIZE)).view(
                CHUNK_SIZE
            )
        )
        # FP32 gate processing needs three 64x64 planes (48 KiB), including
        # the direct Cube result path. Causal batches can require more space.
        # Feature stride stays 128.
        # Each use completes its logical batch before the next slot selection.
        # One slot keeps Channel cursor analysis small; automatic buffer sync
        # orders DMA/VF reuse. Runtime overlap may differ from depth=2.
        self.value_gradient = _FixedScratchSlot(
            _chunk_scratch(
                "value_gradient",
                dtypes.float32,
                (
                    max(
                        3 * CHUNK_SIZE // 2,
                        12 * CAUSAL_BATCH_ROWS,
                        2 * CHUNK_SIZE,
                    ),
                    VALUE_DIM,
                ),
            )
        )
        # The padded pack is an alias of this same ring, never a new channel.
        pool = _CHUNK_SCRATCH_SCOPE.get()
        self.causal_pack = None
        if pool is not None:
            self.causal_pack = pool.get(
                ("causal_pack", dtypes.float32, (2 * CHUNK_SIZE + 1, CHUNK_SIZE))
            )
        output_rows = 2 * CHUNK_SIZE
        self.value_output = _FixedScratchSlot(
            _chunk_scratch(
                "value_output", dtypes.bfloat16, (2 * CHUNK_SIZE, VALUE_DIM)
            )[:output_rows, None]
        )
        if batch_rows:
            # Causal reuses both retired BF16 batches for the coefficient
            # matrix and the old V/K cache for two contiguous FP32 panels.
            self.causal_coeff = from_tensor(
                batch,
                dtype=dtypes.float32,
                offset=batch_height * SUPPORTED_HEAD_DIM * FP32_ELEMENT_BYTES,
                layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)),
            )
            self.causal_gates = from_tensor(
                self.value_output.next_write(),
                dtype=dtypes.float32,
                layout=make_layout((2 * CHUNK_SIZE, D_HALF)),
            )
        # Scalar accumulators are disjoint views of one fixed slot. This keeps
        # their full byte capacity while sharing one Vector Buffer ID.
        accumulator_fields = (
            ("terminal_sum", LANES),
            ("gate_running", D_HALF),
            ("gate_bias_sum", D_HALF),
            ("gate_alog_sum", GATE_SCALAR_TRANSFER_WIDTH),
            ("gate_task_bias_sum", SUPPORTED_HEAD_DIM),
            ("gate_task_alog_sum", GATE_SCALAR_TRANSFER_WIDTH),
            ("head_query_sum", SUPPORTED_HEAD_DIM),
            ("head_key_sum", SUPPORTED_HEAD_DIM),
        )
        accumulator_pool = scalar_storage[None, 5 * CHUNK_SIZE + 16 :]
        offset = 0
        for name, width in accumulator_fields:
            setattr(self, name, accumulator_pool[None, offset : offset + width])
            offset += width


@jit
def _gradient_slot(metadata, gm_sequence_lengths, task, chunk, staged: Constexpr[bool]):
    """Per-core persistent storage or a disjoint global task/chunk slot."""
    slot = get_block_idx()
    if const_expr(staged):
        (
            sequence,
            token_start,
            first_chunk,
            chunks,
            length,
            head,
            flat_chunk_start,
        ) = _metadata._task_info(metadata, gm_sequence_lengths, task)
        slot = flat_chunk_start + task + chunk
    return slot
