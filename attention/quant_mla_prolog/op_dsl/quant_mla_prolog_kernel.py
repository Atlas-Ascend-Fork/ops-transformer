# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


import inspect as _inspect
import reprlib as _reprlib
from dataclasses import dataclass as _dataclass
from dataclasses import replace as _replace
from enum import Enum as _Enum
from typing import Optional as _Optional
import cannbotdsl as dsl
import torch as _torch
from cannbotdsl import (
    MemLoc,
    ProfileSpec,
    Tensor,
    cv_valid_extent,
    dtypes,
    from_tensor,
    jit,
    kernel,
    vf,
)
from cannbotdsl import dtypes as _dtypes
from cannbotdsl.buffer import Buffer as _DslBuffer
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops import sync as _sync_ops
from cannbotdsl.ops.arch import (
    get_block_idx,
    get_block_num,
    get_ctrl,
    get_subblock_id,
    is_aic,
    is_aiv,
    set_ctrl,
)
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options as _copy_options
from cannbotdsl.ops.memcpy import mem_copy as _dsl_mem_copy
from cannbotdsl.ops.reg import RegLayout
from cannbotdsl.ops.sync import (
    cube_sync_block_arrive,
    onchip_rewind,
    vec_sync_all,
    vec_sync_block_arrive,
    vec_sync_block_wait,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import make_layout, tile_slice

STRIPE_PARTS = 6
COLUMNS_PER_PART = 128
STRIPE_COLUMNS = STRIPE_PARTS * COLUMNS_PER_PART
REDUCTION_PANEL = 256
MX_GROUP = 32
SCALE_PAIR = 2
NZ_COLUMNS = 16
PROJECTION_ROWS = 16
PROJECTION_COLUMNS = 64
PROJECTION_REDUCTION = 128
QA_PROJECTION_COLUMNS = 128
QA_PROJECTION_REDUCTION = 256
KVA_PROJECTION_COLUMNS = 64
KVA_PROJECTION_REDUCTION = 256
KVA_L1_REDUCTION = 4 * KVA_PROJECTION_REDUCTION
WQB_PROJECTION_REDUCTION = 256
WQB_L0_REDUCTION = 128
WQB_WIDE_COLUMNS = 512
WQB_WIDE_MAX_ROWS = 32
WQB_WIDE_MIN_COLUMN_TASKS = 32
WQB_HEAD_L1_REDUCTION = 512
WQB_TAIL_HEAD_ROWS = 80
WQB_LARGE_HEAD_ROWS = 128
WQB_MEDIUM_HEAD_ROWS = WQB_LARGE_HEAD_ROWS // 2
WQB_SMALL_HEAD_ROWS = WQB_MEDIUM_HEAD_ROWS // 2
WQB_SINGLE_TAIL_ROWS = 144
MX_GROUP_ELEMENTS = 32
MAX_REDUCTION_ELEMENTS = 8192
MX_SCALE_PAIR = 2
NZ_SCALE_COLUMNS = 16
VECTOR_FLOAT_ELEMENTS = 64
VECTOR_SUBBLOCKS = 2
HEAD_READY_EVENT = 3
HEAD_CONSUMED_EVENT = 4
PREPARE_READY_EVENT = 5
HEAD_PIPELINE_DEPTH = 2
COMPACT_HANDOFF_MAX_ROWS = 128
COMPACT_HANDOFF_MAX_SLOTS = 8
COMPACT_BOUNDARY_REDUCTION_PANEL = 128
CROSS_CORE_EVENT_COUNT = 16
MIX_JOIN_INPUT_EVENT = 0
MIX_JOIN_GRID_EVENT = 1
MIX_JOIN_OUTPUT_EVENT = 2
KVA_READY_GRID_EVENT = 6
KVA_READY_VECTOR_EVENT = 7
QR_READY_CUBE_EVENT = 8
QR_SCALE_READY_VECTOR_EVENT = 9
FP32_EXPONENT_SHIFT = 23
FP32_EXPONENT_MASK = 255
E4M3_EXPONENT_HEADROOM = 8
E4M3_MAX_VALUE = 448.0
HIF8_MAX_VALUE = 32768.0
GLOBAL_SATURATION_CTRL = 1 << 60
FLOAT_NON_SATURATION_CTRL = 1 << 48
MAXIMUM_PARTIAL_ELEMENTS = 8
MAXIMUM_PARALLEL_ROWS = 16
HIF_QR_RESIDENT_ROWS = 2
HIF_QR_EXTENDED_ROWS = 4
HIF_PREPARE_BATCH_ROWS = 8
HIF_WQB_L1_REDUCTION = 512
WKB_WEIGHT_L2_CACHE_CTL = 4
MX_NOPE_L1_HANDOFF = True
HIF_QR_ROWS_PER_VECTOR = 8
BF16_RNA_BIAS = 32768
BF16_FP32_MASK = 4294901760
BF16_ABSOLUTE_MASK = 0x7FFF
BF16_MAX_VALUE = 3.3895313892515355e38
WKB_C2V_MIN_ROWS = 16
WKB_C2V_MAX_ROWS = 64
WKB_DIRECT_MAX_ROWS = 96
WKB_C2V_COLUMNS = 256
WKB_C2V_REDUCTION = 64
LATENT = 512
VECTOR = 64
E4_MAX = 448.0
KV_ELEMENTS = 512
GROUP_ELEMENTS = 128
GROUP_COUNT = KV_ELEMENTS // GROUP_ELEMENTS
FLOAT_BYTES = 4
BF16_BYTES = 2
FRACTAL_BYTES = 32
VECTOR_ELEMENTS = 64
E4M3_MAX = 448.0
CACHE_AMAX_FLOOR = 0.0001
QA_PIPELINE_COLUMNS = 128
QA_PIPELINE_REDUCTION = 256
QA_BALANCED_COLUMNS = 96
QA_BALANCED_MAX_ROWS = 32
QA_SHORT_SPLITS = 2
QA_BALANCED_L1_REDUCTION = 512
QA_L1_REDUCTION = 1024
_DENSE_PROJECTION_RATIO = 4
MM34_SHARED_COLUMNS = 256
_TAIL_PIPELINE_ROW_CHOICES = (4, 8)
_TAIL_HEAD_ROW_CHOICES = (32, 64)
_SCRATCH_BURST_ALIGNMENT = 512
_MX_SCRATCH_TOKEN_CAPACITY = 1024
_SCRATCH_MIN_CHUNK_ROWS = 128
_SCRATCH_TARGET_BYTES = 32 * 1024 * 1024
_HIF8_Q_TAIL_TARGET_BYTES = 96 * 1024 * 1024
_MX_PREFILL_MIN_TOKENS = 1024
_MX_ONCHIP_MIN_TOKENS = 256
_MX_PREFILL_MAX_MERGED_ROWS = 2048
_MX_PREFILL_KV_ALIGNMENT = 128
_MX_PREFILL_MIN_FRONT_ROWS = 128
_MX_PREFILL_FRONT_ROW_ALIGNMENT = 32
_MX_PREFILL_MMAD_ROW_ALIGNMENT = 16
_MX_PREFILL_NZ_WEIGHT_COLUMN_ALIGNMENT = 2 * FRACTAL_BYTES


def packed_strides(shape):
    strides = [1] * len(shape)
    for index in range(len(shape) - 2, -1, -1):
        strides[index] = strides[index + 1] * shape[index + 1]
    return tuple(strides)


def buffer(mem_loc, shape, dtype, *, capacity=None, data_format=None):
    physical_layout = make_layout(capacity) if capacity is not None else None
    layout = make_layout(
        shape, stride=packed_strides(capacity) if capacity is not None else None
    )
    return _DslBuffer(
        mem_loc, dtype, layout, physical_layout=physical_layout, data_format=data_format
    )


def ring_buffer(
    mem_loc,
    shape,
    dtype,
    *,
    depth,
    capacity=None,
    data_format=None,
    cross_core=False,
    raw_bytes=False,
    transpose_storage=False,
):
    if transpose_storage:
        ring = ring_buffer(
            mem_loc, shape[::-1], dtype, depth=depth, data_format=data_format
        )
        return _TransposedWeightRing(ring)
    logical_shape = shape
    view_format = data_format
    if data_format == "zn":
        if mem_loc == MemLoc.L0B:
            shape = (shape[1], shape[0])
            if capacity is not None:
                capacity = (capacity[1], capacity[0])
            data_format = None
            view_format = None
        else:
            data_format = "nz"
    if not isinstance(cross_core, bool):
        raise TypeError("cross_core must be a compile-time bool")
    packed_mx_scale = view_format == "zn" or (raw_bytes and view_format == "nz")
    if packed_mx_scale and dtype == dtypes.float8_e8m0 and mem_loc == MemLoc.L1:
        storage_shape = capacity if capacity is not None else logical_shape
        ring = ring_buffer_prepare_ring(
            view_format, storage_shape, dtype, mem_loc, depth
        )
        return _RingBufferView(ring, logical_shape, dtype, view_format)
    ring = _make_ring_storage(shape, capacity, data_format, mem_loc, dtype, depth)
    return ring


def ring_buffer_prepare_ring(view_format, storage_shape, dtype, mem_loc, depth):
    if view_format == "zn":
        storage_elements = (
            ((storage_shape[0] + 15) // 16) * ((storage_shape[1] + 1) // 2) * 32
        )
    else:
        storage_elements = (
            ((storage_shape[1] + 15) // 16) * ((storage_shape[0] + 1) // 2) * 32
        )
    storage_bytes = storage_elements * (dtype.width // 8)
    ring = RingBuffer(
        mem_loc,
        dtypes.uint8,
        make_layout((storage_bytes,)),
        depth=depth,
        data_format="nd",
    )
    return ring


def _make_ring_storage(shape, capacity, data_format, mem_loc, dtype, depth):
    physical_layout = None
    layout = make_layout(shape)
    if capacity is not None:
        if data_format == "nd" or (data_format is None and mem_loc == MemLoc.UB):
            physical_layout = make_layout(capacity)
            layout = make_layout(shape, stride=packed_strides(capacity))
        else:
            shape = capacity
            layout = make_layout(shape)
    ring = RingBuffer(
        mem_loc,
        dtype,
        layout,
        depth=depth,
        physical_layout=physical_layout,
        data_format=data_format,
    )
    return ring


class _TransposedWeightRing:
    def __init__(self, ring):
        self._ring = ring

    def next_write(self):
        return self._ring.next_write().permute(1, 0)

    def next_read(self):
        return self._ring.next_read().permute(1, 0)


class _RingBufferView:
    def __init__(self, ring, shape, dtype, data_format):
        self._ring = ring
        self._shape = shape
        self._dtype = dtype
        self._data_format = data_format

    def next_write(self):
        return make_tensor_view(
            self._ring.next_write(),
            dtype=self._dtype,
            shape=self._shape,
            data_format=self._data_format,
        )

    def next_read(self):
        return make_tensor_view(
            self._ring.next_read(),
            dtype=self._dtype,
            shape=self._shape,
            data_format=self._data_format,
        )

    def next_write_raw(self):
        return self._ring.next_write()


class _CubeOperandRings:
    def __init__(self, activation, weight):
        self.activation = activation
        self.weight = weight


class _MxWqbBuffers:
    def __init__(self, activation_l1, weight_l1, cached_weight, operands):
        self.activation_l1 = activation_l1
        self.weight_l1 = weight_l1
        self.cached_weight = cached_weight
        self.operands = operands


class _WkbTileGeometry:
    def __init__(self, rows, reduction, columns, row_alignment=WQB_SMALL_HEAD_ROWS):
        self.rows = rows
        self.reduction = reduction
        self.columns = columns
        self.row_alignment = row_alignment


class _RopeInputs:
    def __init__(self, sin, cos, mode):
        self.sin = sin
        self.cos = cos
        self.mode = mode


def permute(value, dims):
    return value.permute(dims)


def make_tensor_view(
    value,
    dtype=None,
    shape=None,
    *,
    layout=None,
    physical_layout=None,
    offset=0,
    data_format=None,
):
    if data_format == "zn" and value.memloc == MemLoc.L0B:
        if shape is None:
            raise ValueError("ZN migration requires an explicit shape")
        shape = (shape[1], shape[0])
        data_format = "nz"
    if shape is not None:
        if layout is not None:
            raise ValueError("shape and layout are mutually exclusive")
        layout = make_layout(shape)
    return from_tensor(
        value,
        dtype=dtype,
        layout=layout,
        physical_layout=physical_layout,
        offset=offset,
        data_format=data_format,
    )


def copy_plan(*, format_transform=None, split_axis=None):
    if format_transform not in (
        None,
        "identity",
        "nz_weight",
        "nd2nz",
        "mx_scale_and",
        "mx_scale_bdn",
    ):
        raise ValueError(f"unsupported copy transform: {_dfx_text(format_transform)}")
    if split_axis not in (None, 0, 1):
        raise ValueError(
            f"The operator selected split_axis={_dfx_text(split_axis)} for an internal copy. "
            "Valid settings are 0 (rows), 1 (columns), and None (no split)"
        )
    return format_transform, split_axis


def accumulator(ring, rows, columns):
    view = make_tensor_view(ring.next_write(), shape=(rows, columns))
    return view, view


def copy(
    destination,
    source,
    *,
    plan=None,
    transpose=False,
    mx_scale=None,
    l2_cache_ctl=None,
    actual_shape=None,
    part_id=None,
    dst_subblock=None,
    unit_flag=None,
):
    if transpose:
        source = source.permute(1, 0)
    if plan is not None:
        transform, split_axis = plan
        if transform == "nz_weight":
            destination = destination.permute(1, 0)
        if transform == "mx_scale_and":
            source = source.flatten(1, 2)
        elif transform == "mx_scale_bdn":
            source = source.permute(1, 2, 0).flatten(0, 1)
        if actual_shape is not None:
            source = make_tensor_view(source, shape=actual_shape)
        if split_axis is not None:
            if part_id is None:
                source = source.partition(dim=split_axis)
            else:
                destination = destination.partition(dim=split_axis, part_id=part_id)
    copy_prepare_buffers(
        source, destination, mx_scale, l2_cache_ctl, dst_subblock, unit_flag
    )


def copy_prepare_buffers(
    source, destination, mx_scale, l2_cache_ctl, dst_subblock, unit_flag
):
    if source.memloc == MemLoc.L0C and destination.memloc == MemLoc.GM:
        # DSL 0.8 FIXPIPE uses the source domain. Clip to the GM tile's
        # valid extent without changing the accumulator's physical pitch.
        source = make_tensor_view(
            source, shape=destination.shape, physical_layout=source.physical_layout
        )
    if source.memloc == MemLoc.UB and destination.memloc == MemLoc.GM:
        if source.rank == destination.rank:
            source = make_tensor_view(
                source,
                layout=make_layout(destination.shape, stride=source.stride),
                physical_layout=source.physical_layout,
            )
    options = None
    if any(
        value is not None for value in (mx_scale, l2_cache_ctl, dst_subblock, unit_flag)
    ):
        option_values = {
            "mx_scale": mx_scale,
            "l2_cache_ctl": l2_cache_ctl,
            "dst_subblock": dst_subblock,
            "unit_flag": unit_flag,
        }
        options = _copy_options(
            **{
                name: value
                for name, value in option_values.items()
                if value is not None
            }
        )
    _dsl_mem_copy(destination, source, options=options)


@jit
def zero_packed_nope_tail(target, valid_rows, vector_rows, nope_columns, fractal_lanes):
    packed_mask = rr.update_mask(VECTOR_FLOAT_ELEMENTS, elem_bits=16)[0]
    zero = rr.vdups(0, dtypes.uint16, mask=packed_mask)
    for row in range(valid_rows, vector_rows):
        for offset in range(0, nope_columns, VECTOR_FLOAT_ELEMENTS):
            rr.vstore_strided(
                target,
                offset // fractal_lanes * vector_rows * fractal_lanes
                + row * fractal_lanes,
                rr.vreinterpret(zero, dtypes.bfloat16),
                packed_mask,
                block_stride=vector_rows,
            )
    return packed_mask, zero


@jit
def load_bf16_encoded(source, offset, mask):
    value = rr.vload(source, offset)
    encoded = rr.vcast(
        value,
        dtypes.bfloat16,
        mask=mask,
        rounding=rr.RoundingMode.RN,
        reg_layout=RegLayout.ZERO,
    )
    return value, encoded


@jit
def row_rms_denominator(values, width, width_fp32, norm_eps, mask):
    squared_sum = rr.vdups(0.0, dtypes.float32, mask=mask)
    for offset in range(0, width, VECTOR_FLOAT_ELEMENTS):
        value = rr.vload(values, offset)
        squared_sum = rr.vadd(
            squared_sum,
            rr.vreduce_sum(rr.vmul(value, value, mask=mask), mask=mask),
            mask=mask,
        )
    total = rr.vdup(squared_sum, mask=mask)
    mean_square = rr.vdiv(
        total,
        rr.vdups(width_fp32, dtypes.float32, mask=mask),
        mask=mask,
        precision_mode=True,
    )
    denominator = rr.vsqrt(rr.vadds(mean_square, norm_eps, mask=mask), mask=mask)
    return denominator


@jit
def store_packed_nope(
    nope_encoded,
    nope_output,
    packed_mask,
    vector_rows,
    fractal_lanes,
    row,
    offset,
    head,
    nope_width,
):
    packed = rr.vpack(
        rr.vreinterpret_lanes(nope_encoded, dtypes.uint32), dtypes.uint16, part="lower"
    )
    rr.vstore_strided(
        nope_output,
        (head * nope_width + offset) // fractal_lanes * vector_rows * fractal_lanes
        + row * fractal_lanes,
        rr.vreinterpret(packed, dtypes.bfloat16),
        packed_mask,
        block_stride=vector_rows,
    )
    return packed


@jit
def store_bf16_rounded_zero_layout(target, offset, value, cast_mask, store_mask):
    encoded = rr.vcast(
        value,
        dtypes.bfloat16,
        mask=cast_mask,
        rounding=rr.RoundingMode.RN,
        reg_layout=RegLayout.ZERO,
    )
    rr.vstore_pack(
        target, offset, encoded, store_mask, pack_mode=rr.PackMode.B32_TO_B16
    )
    return encoded


@jit
def weight_tile(weight, shape, coord, nz, reduction_alignment=None):
    if dsl.const_expr(nz):
        tiler = (shape[1], shape[0])
        if dsl.const_expr(reduction_alignment is not None):
            tiler = dsl.make_tiler(tiler, alignment=(reduction_alignment, shape[0]))
        return tile_slice(weight, tiler, (coord[1], coord[0]))
    if dsl.const_expr(reduction_alignment is not None):
        shape = dsl.make_tiler(shape, alignment=(shape[0], reduction_alignment))
    return tile_slice(weight, shape, coord)


def row_chunk_view(value, rows, columns, row_tile):
    return tile_slice(
        value, dsl.make_tiler((rows, columns), alignment=(1, 1)), (row_tile, 0)
    )


@jit
def prefill_tail_row_tiles(rows, tile_rows):
    return (rows + tile_rows - 1) // tile_rows


@jit
def prefill_tail_tile_rows(rows, heads, cores):
    full_tasks = prefill_tail_row_tiles(rows, WQB_LARGE_HEAD_ROWS) * heads
    selected = WQB_LARGE_HEAD_ROWS
    if full_tasks < cores and rows > WQB_SMALL_HEAD_ROWS:
        medium_tasks = prefill_tail_row_tiles(rows, WQB_MEDIUM_HEAD_ROWS) * heads
        small_tasks = prefill_tail_row_tiles(rows, WQB_SMALL_HEAD_ROWS) * heads
        medium_rows_per_core = (
            (medium_tasks + cores - 1) // cores
        ) * WQB_MEDIUM_HEAD_ROWS
        small_rows_per_core = ((small_tasks + cores - 1) // cores) * WQB_SMALL_HEAD_ROWS
        if small_rows_per_core < min(medium_rows_per_core, WQB_LARGE_HEAD_ROWS):
            selected = WQB_SMALL_HEAD_ROWS
        elif rows > WQB_MEDIUM_HEAD_ROWS and medium_rows_per_core < WQB_LARGE_HEAD_ROWS:
            selected = WQB_MEDIUM_HEAD_ROWS
    return selected


@jit
def prefill_head_task_range(core, cores, heads, row_tiles):
    tasks = heads * row_tiles
    return tasks * core // cores, tasks * (core + 1) // cores


@jit
def prefill_wkb_has_reuse(rows, heads, cores):
    full_tiles = rows // WQB_LARGE_HEAD_ROWS
    return (
        dtypes.int32(full_tiles >= 2) * dtypes.int32(full_tiles * heads >= 2 * cores)
    ) != 0


@jit
def mx_scale_rings(rows, max_rows, columns, groups, max_groups, weight_is_nz):
    activation = ring_buffer(
        MemLoc.L1,
        (rows, groups),
        dtypes.float8_e8m0,
        depth=1,
        capacity=(max_rows, max_groups),
        data_format="zn",
    )
    weight = ring_buffer(
        MemLoc.L1,
        (groups, columns),
        dtypes.float8_e8m0,
        depth=1,
        capacity=(max_groups, columns),
        data_format="nz",
        raw_bytes=weight_is_nz,
    )
    return activation, weight


def prefill_mm34_l1_bytes(tile_rows, columns, reduction_tile, scale_width, nope_width):
    wqb_extent = tile_rows + columns
    wqb_bytes = 2 * wqb_extent * reduction_tile
    scale_bytes = wqb_extent * scale_width // MX_GROUP_ELEMENTS
    nope_and_wkb_bytes = (tile_rows + KV_ELEMENTS) * nope_width * BF16_BYTES
    return wqb_bytes + scale_bytes + nope_and_wkb_bytes


@jit
def mix_join(wait_vectors: bool = True):
    # The initial projection has no preceding Vector writes to join.
    _sync_ops.cube_sync_all()
    if dsl.const_expr(wait_vectors):
        vec_sync_all()
        vec_sync_block_arrive(_sync_ops.PIPE.MTE3, MIX_JOIN_INPUT_EVENT, mode=2)
        _sync_ops.cube_sync_block_wait(_sync_ops.PIPE.S, MIX_JOIN_INPUT_EVENT, mode=2)
    cube_sync_block_arrive(_sync_ops.PIPE.FIXPIPE, MIX_JOIN_GRID_EVENT, mode=0)
    _sync_ops.cube_sync_block_wait(_sync_ops.PIPE.S, MIX_JOIN_GRID_EVENT, mode=0)
    cube_sync_block_arrive(_sync_ops.PIPE.MTE3, MIX_JOIN_OUTPUT_EVENT, mode=2)
    vec_sync_block_wait(_sync_ops.PIPE.S, MIX_JOIN_OUTPUT_EVENT, mode=2)


@jit
def publish_kva_and_qr():
    _sync_ops.cube_sync_all()
    cube_sync_block_arrive(_sync_ops.PIPE.FIXPIPE, KVA_READY_GRID_EVENT, mode=0)
    # CANN 9.2.1 omits AIC MTE3 waits; use S to retain the FIXPIPE dependency.
    _sync_ops.cube_sync_block_wait(_sync_ops.PIPE.S, KVA_READY_GRID_EVENT, mode=0)
    cube_sync_block_arrive(_sync_ops.PIPE.MTE3, KVA_READY_VECTOR_EVENT, mode=2)
    vec_sync_all()
    vec_sync_block_arrive(_sync_ops.PIPE.MTE3, QR_READY_CUBE_EVENT, mode=2)
    vec_sync_block_wait(_sync_ops.PIPE.S, KVA_READY_VECTOR_EVENT, mode=2)


@jit
def wait_qr_for_wqb():
    _sync_ops.cube_sync_block_wait(_sync_ops.PIPE.S, QR_READY_CUBE_EVENT, mode=2)
    cube_sync_block_arrive(_sync_ops.PIPE.FIXPIPE, MIX_JOIN_GRID_EVENT, mode=0)
    _sync_ops.cube_sync_block_wait(_sync_ops.PIPE.S, MIX_JOIN_GRID_EVENT, mode=0)


@jit
def select_cube_saturation(hif8_inputs):
    ctrl = get_ctrl()
    if is_aic():
        _sync_ops.cube_sync_all()
        if dsl.const_expr(hif8_inputs):
            set_ctrl((ctrl | GLOBAL_SATURATION_CTRL) & ~FLOAT_NON_SATURATION_CTRL)
        else:
            # BF16 WKB and its Fixpipe use instruction-level NO_SAT.
            set_ctrl(ctrl & ~GLOBAL_SATURATION_CTRL)
    return ctrl


@jit
def restore_cube_ctrl(ctrl):
    if is_aic():
        _sync_ops.cube_sync_all()
        set_ctrl(ctrl)


@jit
def quantize_cast(value, mask, hif, mx_group=False):
    dtype = dtypes.float8_e4m3fn
    rounding = rr.RoundingMode.RN
    if dsl.const_expr(hif):
        dtype = dtypes.hifloat8
        rounding = rr.RoundingMode.RNA
    if dsl.const_expr(mx_group):
        # MX CQ explicitly clips the scaled elements before its SAT cast.
        zero = rr.vdups(0.0, dtypes.float32, mask=mask)
        value = rr.vselect(value, zero, cond_mask=rr.veq(value, value, mask=mask))
        value = rr.vmins(
            rr.vmaxs(value, -E4M3_MAX_VALUE, mask=mask), E4M3_MAX_VALUE, mask=mask
        )
    return rr.vcast(
        value,
        dtype,
        mask=mask,
        rounding=rounding,
        saturate=True,
        reg_layout=RegLayout.ZERO,
    )


@_dataclass(frozen=True)
class _ReductionConfig:
    small_token_l1_tile: int
    token_capacity: _Optional[int] = None


@_dataclass(frozen=True)
class _TokenProfile:
    capacity: int
    hif_c2v: bool
    large_m: bool
    split_l0_tail: bool


@_dataclass(frozen=True)
class _QaTile:
    rows: int
    splits: int
    columns: int


class _QaScaleTransfer:
    @jit
    def make_qa_scale_rings(self):
        sa = ring_buffer(
            MemLoc.L1,
            (self.bm, MAX_REDUCTION_ELEMENTS // 32),
            dtypes.float8_e8m0,
            depth=1,
            data_format="zn",
        )
        sb = ring_buffer(
            MemLoc.L1,
            (MAX_REDUCTION_ELEMENTS // 32, self.columns),
            dtypes.float8_e8m0,
            depth=1,
            data_format="nz",
            raw_bytes=self.nz,
        )
        return sa, sb

    @jit
    def load_weight_scale(
        self,
        weight_scale,
        weight_scale_l1,
        weight_copy_plan,
        output_columns,
        reduction,
        column_tile,
    ):
        if dsl.const_expr(self.nz):
            self.load_weight_scale_prepare_buffers(
                reduction, weight_scale, output_columns, weight_scale_l1, column_tile
            )
        else:
            copy(
                weight_scale_l1.next_write(),
                tile_slice(
                    weight_scale,
                    dsl.make_tiler(
                        (self.columns, reduction // 64, 2),
                        alignment=(self.columns, 2, 2),
                    ),
                    (column_tile, 0, 0),
                ),
                plan=weight_copy_plan,
            )

    @jit
    def load_weight_scale_prepare_buffers(
        self, reduction, weight_scale, output_columns, weight_scale_l1, column_tile
    ):
        packed_scale_width = reduction // 64 * 16 * 2
        packed = weight_scale.view((output_columns // 16, packed_scale_width))
        copy(
            make_tensor_view(
                weight_scale_l1.next_write_raw(),
                shape=(self.columns // 16, packed_scale_width),
                data_format="nd",
            ),
            tile_slice(
                packed,
                dsl.make_tiler(
                    (self.columns // 16, packed_scale_width),
                    alignment=(1, NZ_SCALE_COLUMNS * MX_SCALE_PAIR),
                ),
                (column_tile, 0),
            ),
        )

    @jit
    def load_scales(
        self,
        activation_scale: Tensor,
        weight_scale: Tensor,
        activation_scale_l1,
        weight_scale_l1,
        activation_copy_plan,
        weight_copy_plan,
        output_columns,
        reduction,
        valid_rows,
        row_tile,
        column_tile,
        tile_rows=None,
    ):
        self.load_scales_prepare_buffers(
            tile_rows,
            activation_scale_l1,
            valid_rows,
            reduction,
            activation_scale,
            row_tile,
            activation_copy_plan,
        )
        self.load_weight_scale(
            weight_scale,
            weight_scale_l1,
            weight_copy_plan,
            output_columns,
            reduction,
            column_tile,
        )
        activation_scale_view = (
            make_tensor_view(
                activation_scale_l1.next_read(), shape=(valid_rows, reduction // 32)
            )
            if self.nz
            else activation_scale_l1.next_read()[0:valid_rows, None]
        )
        weight_scale_view = (
            make_tensor_view(
                weight_scale_l1.next_read(), shape=(reduction // 32, self.columns)
            )
            if self.nz
            else weight_scale_l1.next_read()
        )
        return activation_scale_view, weight_scale_view

    @jit
    def load_scales_prepare_buffers(
        self,
        tile_rows,
        activation_scale_l1,
        valid_rows,
        reduction,
        activation_scale,
        row_tile,
        activation_copy_plan,
    ):
        row_alignment = 32
        if dsl.const_expr(tile_rows is None):
            tile_rows = self.bm
            row_alignment = self.bm
        # Each pipeline owns its rings. Consume each written slot once before reusing it.
        copy(
            (
                make_tensor_view(
                    activation_scale_l1.next_write(),
                    shape=(valid_rows, reduction // 32),
                )
                if self.nz
                else activation_scale_l1.next_write()[0:valid_rows, 0 : reduction // 32]
            ),
            tile_slice(
                activation_scale,
                dsl.make_tiler(
                    (tile_rows, reduction // 64, 2), alignment=(row_alignment, 2, 2)
                ),
                (row_tile, 0, 0),
            ),
            plan=activation_copy_plan,
        )


class QaRowPipeline(_QaScaleTransfer):
    def __init__(
        self,
        width,
        mode,
        nz,
        bm,
        splits,
        row_major=False,
        columns=QA_PIPELINE_COLUMNS,
        dynamic_width=False,
        saturate_hif8_locally=False,
    ):
        self.dynamic_width = dynamic_width
        self.width = width
        self.mode = mode
        self.saturate_hif8_locally = saturate_hif8_locally
        self.nz = nz
        self.bm = bm
        self.splits = splits
        self.row_major = row_major
        self.columns = columns
        self.nc = width // self.columns
        self.l1_reduction = QA_PIPELINE_REDUCTION

    @jit
    def project(
        self,
        x: Tensor,
        weight: Tensor,
        descale_activation: Tensor,
        descale_weight: Tensor,
        partial: Tensor,
    ):
        if dsl.const_expr(self.saturate_hif8_locally):
            ctrl = select_cube_saturation(True)
        width = self.width
        column_tiles = self.nc
        if dsl.const_expr(self.dynamic_width):
            width = weight.shape[1] if self.nz else weight.shape[0]
            column_tiles = width // self.columns
        dtype = dtypes.float8_e4m3fn
        cube_dtype = dtypes.float8_e4m3fn
        if dsl.const_expr(self.mode == 2):
            dtype = dtypes.uint8
            cube_dtype = dtypes.hifloat8
        a1 = ring_buffer(
            MemLoc.L1, (self.bm, self.l1_reduction), dtype, depth=2, data_format="nz"
        )
        a0, b0, b1 = self.allocate_qa_row_cube_buffers(dtype, cube_dtype)
        c0 = ring_buffer(MemLoc.L0C, (self.bm, self.columns), dtypes.float32, depth=1)
        ae = copy_plan(format_transform="nd2nz")
        be = copy_plan(format_transform="nd2nz")
        if dsl.const_expr(self.nz):
            be = copy_plan(format_transform="nz_weight")
        if dsl.const_expr(self.mode == 1):
            sa, sb = self.make_qa_scale_rings()
            sae = copy_plan(format_transform="mx_scale_and")
            sbe = copy_plan(format_transform="mx_scale_bdn")
        rows = x.shape[0]
        row_tiles = (rows + self.bm - 1) // self.bm
        task_count = row_tiles * column_tiles * self.splits
        # Small-T: fixed K+N owner per core, M tiles advance locally.
        task_start = get_block_idx()
        task_stride = get_block_num()
        for task in range(task_start, task_count, task_stride):
            split = task % self.splits
            tile = task // self.splits
            mt = tile // column_tiles
            nt = tile % column_tiles
            valid_rows = min(self.bm, rows - mt * self.bm)
            acc_slot, acc = accumulator(c0, valid_rows, self.columns)
            sa_full = None
            sb_full = None
            if dsl.const_expr(self.mode == 1):
                sa_full, sb_full = self.load_scales(
                    descale_activation,
                    descale_weight,
                    sa,
                    sb,
                    sae,
                    sbe,
                    width,
                    x.shape[1],
                    valid_rows,
                    mt,
                    nt,
                )
            start = split * (x.shape[1] // self.l1_reduction) // self.splits
            stop = (split + 1) * (x.shape[1] // self.l1_reduction) // self.splits
            for kt in range(start, stop + 1):
                if kt < stop:
                    copy(
                        make_tensor_view(
                            a1.next_write(), shape=(valid_rows, self.l1_reduction)
                        ),
                        tile_slice(x, (self.bm, self.l1_reduction), (mt, kt)),
                        plan=ae,
                    )
                    copy(
                        b1.next_write(),
                        weight_tile(
                            weight, (self.columns, self.l1_reduction), (nt, kt), self.nz
                        ),
                        plan=be,
                    )
                if kt > start:
                    av = a1.next_read()
                    bv = b1.next_read()
                    if dsl.const_expr(self.l1_reduction > QA_PIPELINE_REDUCTION):
                        for inner in range(self.l1_reduction // QA_PIPELINE_REDUCTION):
                            scale_tile = self.project_prepare_scale_tile(
                                kt, inner, a0, valid_rows, av, sa_full
                            )
                            copy(
                                b0.next_write(),
                                tile_slice(
                                    bv,
                                    (self.columns, QA_PIPELINE_REDUCTION),
                                    (0, inner),
                                ),
                                mx_scale=tile_slice(
                                    sb_full,
                                    (QA_PIPELINE_REDUCTION // 32, self.columns),
                                    (scale_tile, 0),
                                ),
                            )
                            matmul(
                                acc_slot,
                                make_tensor_view(
                                    a0.next_read(),
                                    shape=(valid_rows, QA_PIPELINE_REDUCTION),
                                ),
                                b0.next_read(),
                                init=(kt == start + 1 and inner == 0),
                                mx_mode=True,
                            )
                    elif dsl.const_expr(self.mode == 1):
                        self.load_mx_projection_operands(
                            a0, valid_rows, av, sa_full, kt, b0, bv, sb_full
                        )
                    else:
                        self.load_hif8_projection_operands(a0, valid_rows, av, b0, bv)
                    if dsl.const_expr(self.l1_reduction == QA_PIPELINE_REDUCTION):
                        matmul(
                            acc_slot,
                            make_tensor_view(
                                a0.next_read(),
                                shape=(valid_rows, QA_PIPELINE_REDUCTION),
                            ),
                            b0.next_read(),
                            init=kt == start + 1,
                            mx_mode=self.mode == 1,
                        )
            dest = self.project_prepare_dest(
                partial, row_tiles, width, split, mt, nt, task
            )
            c0.next_read()
            copy(dest[0:valid_rows, None], acc)
        if dsl.const_expr(self.saturate_hif8_locally):
            restore_cube_ctrl(ctrl)

    @jit
    def load_mx_projection_operands(
        self, a0, valid_rows, av, sa_full, kt, b0, bv, sb_full
    ):
        copy(
            make_tensor_view(
                a0.next_write(), shape=(valid_rows, QA_PIPELINE_REDUCTION)
            ),
            make_tensor_view(av, shape=(valid_rows, QA_PIPELINE_REDUCTION)),
            mx_scale=tile_slice(
                sa_full, (self.bm, QA_PIPELINE_REDUCTION // 32), (0, kt - 1)
            ),
        )
        copy(
            b0.next_write(),
            bv,
            mx_scale=tile_slice(
                sb_full, (QA_PIPELINE_REDUCTION // 32, self.columns), (kt - 1, 0)
            ),
        )

    @jit
    def allocate_qa_row_cube_buffers(self, dtype, cube_dtype):
        b1 = ring_buffer(
            MemLoc.L1,
            (self.columns, self.l1_reduction),
            dtype,
            depth=2,
            data_format="nz",
            transpose_storage=self.nz,
        )
        a0 = ring_buffer(
            MemLoc.L0A,
            (self.bm, QA_PIPELINE_REDUCTION),
            cube_dtype,
            depth=2,
            data_format="nz",
        )
        b0 = ring_buffer(
            MemLoc.L0B,
            (self.columns, QA_PIPELINE_REDUCTION),
            cube_dtype,
            depth=2,
            data_format="nz",
        )
        return a0, b0, b1

    @jit
    def project_prepare_scale_tile(self, kt, inner, a0, valid_rows, av, sa_full):
        scale_tile = (kt - 1) * (self.l1_reduction // QA_PIPELINE_REDUCTION) + inner
        copy(
            make_tensor_view(
                a0.next_write(), shape=(valid_rows, QA_PIPELINE_REDUCTION)
            ),
            make_tensor_view(
                tile_slice(av, (self.bm, QA_PIPELINE_REDUCTION), (0, inner)),
                shape=(valid_rows, QA_PIPELINE_REDUCTION),
            ),
            mx_scale=tile_slice(
                sa_full, (self.bm, QA_PIPELINE_REDUCTION // 32), (0, scale_tile)
            ),
        )
        return scale_tile

    @jit
    def project_prepare_dest(self, partial, row_tiles, width, split, mt, nt, task):
        if dsl.const_expr(self.row_major):
            row_major_output = partial
            if dsl.const_expr(self.splits > 1):
                row_major_output = partial.view(
                    (self.splits * row_tiles * self.bm, width)
                )
            dest = tile_slice(
                row_major_output, (self.bm, self.columns), (split * row_tiles + mt, nt)
            )
        else:
            dest = tile_slice(partial, (1, self.bm * self.columns), (task, 0)).view(
                (self.bm, self.columns)
            )
        return dest

    @jit
    def load_hif8_projection_operands(self, a0, valid_rows, av, b0, bv):
        copy(
            make_tensor_view(
                a0.next_write(), shape=(valid_rows, QA_PIPELINE_REDUCTION)
            ),
            make_tensor_view(
                make_tensor_view(av, dtype=dtypes.hifloat8),
                shape=(valid_rows, QA_PIPELINE_REDUCTION),
            ),
        )
        copy(b0.next_write(), make_tensor_view(bv, dtype=dtypes.hifloat8))


class _WkbProjection:
    @jit
    def head_weight_and_output(
        self, wkb, q, head, N, rows, reduction, publish_heads, token_major_output
    ):
        head_weight = wkb[head, None, None].view((reduction, KV_ELEMENTS))
        if dsl.const_expr(publish_heads and not token_major_output):
            output_heads = q.view((N, rows, KV_ELEMENTS))
        else:
            output_heads = permute(q.view((rows, N, q.shape[1])), (1, 0, 2))
        # Keep the token stride, including other heads and the RoPE tail.
        head_output = output_heads[head, None, 0:KV_ELEMENTS]
        return head_weight, head_output

    @jit
    def wait_head_credit(
        self, publish_heads, input_prepared, published_heads, task, N, row_tiles
    ):
        if dsl.const_expr(publish_heads):
            if published_heads >= HEAD_PIPELINE_DEPTH:
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                )
            if dsl.const_expr(not input_prepared):
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, PREPARE_READY_EVENT, mode=2
                )
        else:
            if task + HEAD_PIPELINE_DEPTH * get_block_num() >= N * row_tiles:
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                )

    @jit
    def multiply_direct_wkb_tile(
        self, a_l1, a_l0, output_tile, b_l0, b_l1, acc_slot, k_tile
    ):
        copy(
            make_tensor_view(
                a_l0.next_write(), shape=(output_tile.shape[0], WKB_C2V_REDUCTION)
            ),
            a_l1.next_read(),
        )
        copy(b_l0.next_write(), b_l1.next_read(), transpose=True)
        self.multiply_resident_b_tile(acc_slot, a_l0, output_tile, b_l0, k_tile)

    @jit
    def multiply_resident_b_tile(self, acc_slot, a_l0, output_tile, b_l0, k_tile):
        matmul(
            acc_slot,
            make_tensor_view(
                a_l0.next_read(), shape=(output_tile.shape[0], WKB_C2V_REDUCTION)
            ),
            b_l0.next_read(),
            init=k_tile == 0,
        )

    @jit
    def make_direct_buffers(self, weight_reduction):
        a_l1 = ring_buffer(
            MemLoc.L1, (self.tile_rows, WKB_C2V_REDUCTION), dtypes.bfloat16, depth=2
        )
        b_l1 = ring_buffer(
            MemLoc.L1, (weight_reduction, self.tile_columns), dtypes.bfloat16, depth=2
        )
        a_l0 = ring_buffer(
            MemLoc.L0A, (self.tile_rows, WKB_C2V_REDUCTION), dtypes.bfloat16, depth=2
        )
        b_l0 = ring_buffer(
            MemLoc.L0B,
            (WKB_C2V_REDUCTION, self.tile_columns),
            dtypes.bfloat16,
            depth=2,
            data_format="zn",
        )
        c_l0 = ring_buffer(
            MemLoc.L0C,
            (self.tile_rows, self.tile_columns),
            dtypes.float32,
            depth=2 if self.tile_rows <= WKB_C2V_MAX_ROWS else 1,
        )
        return a_l1, b_l1, a_l0, b_l0, c_l0

    @jit
    def load_wkb_activation_tile(
        self, a_l1, input_tokens, row_tile, head, reduction, k_tile, load_engine
    ):
        copy(
            a_l1.next_write(),
            tile_slice(
                input_tokens,
                (self.tile_rows, WKB_C2V_REDUCTION),
                (row_tile, head * (reduction // WKB_C2V_REDUCTION) + k_tile),
            ),
            plan=load_engine,
        )

    def __init__(self, tile_rows, reduction, suspend_hif8_saturation=False):
        self.reduction = reduction
        self.suspend_hif8_saturation = suspend_hif8_saturation
        self.tile_rows = tile_rows
        self.tile_columns = (
            128 if tile_rows == WQB_SINGLE_TAIL_ROWS else WKB_C2V_COLUMNS
        )
        self.vector_rows = tile_rows // VECTOR_SUBBLOCKS

    @jit
    def run_direct(
        self,
        q_nope: Tensor,
        wkb: Tensor,
        q: Tensor,
        publish_heads: bool = False,
        coalesce_b: bool = False,
        token_major_output: bool = False,
        input_prepared: bool = False,
        head_group: int = 1,
        shared_l1_b=None,
        shared_l0_b=None,
        shared_l0_c=None,
        nope_l1=None,
        reserve_input_l1=True,
    ):
        if dsl.const_expr(shared_l1_b is None):
            self.run_direct_original(
                q_nope,
                wkb,
                q,
                publish_heads,
                coalesce_b,
                token_major_output,
                input_prepared,
                head_group,
            )
            return
        N = wkb.shape[0]
        reduction = self.reduction
        rows = q_nope.shape[0] // N
        row_tiles = (rows + self.tile_rows - 1) // self.tile_rows
        a_l1 = None
        if dsl.const_expr(nope_l1 is None or reserve_input_l1):
            a_l1 = ring_buffer(
                MemLoc.L1, (self.tile_rows, WKB_C2V_REDUCTION), dtypes.bfloat16, depth=2
            )
        b_l1 = shared_l1_b
        a_l0, b_l0, c_l0 = self.run_direct_prepare_a_l0(shared_l0_b, shared_l0_c)
        load_engine = copy_plan(format_transform="nd2nz")
        input_tokens = q_nope.view((rows, N * reduction))
        published_heads = 0
        for group_task in range(
            get_block_idx(), N // head_group * row_tiles, get_block_num()
        ):
            group_nope = None
            if dsl.const_expr(nope_l1 is not None):
                group_nope = make_tensor_view(
                    nope_l1.next_read(),
                    shape=(self.tile_rows, head_group * reduction),
                    data_format="nz",
                )
            for local_head in range(head_group):
                task = group_task * head_group + local_head
                row_tile = task // N
                head = task % N
                # Earlier Cast completions were consumed by the WQB credit window.
                self.run_direct_get_block_num(
                    publish_heads, published_heads, input_prepared, task, N, row_tiles
                )
                head_weight, head_output = self.head_weight_and_output(
                    wkb, q, head, N, rows, reduction, publish_heads, token_major_output
                )
                copy(
                    make_tensor_view(
                        b_l1.next_write(),
                        dtype=dtypes.bfloat16,
                        shape=(reduction, self.tile_columns),
                        data_format="nz",
                    ),
                    tile_slice(head_weight, (reduction, self.tile_columns), (0, 0)),
                    plan=load_engine,
                    l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL,
                )
                for column_tile in range(KV_ELEMENTS // self.tile_columns):
                    acc, acc_slot, output_tile = self.direct_output_accumulator(
                        head_output, row_tile, column_tile, c_l0
                    )
                    resident_b = self.prepare_direct_resident_weight(
                        column_tile, b_l1, reduction, head_weight, load_engine
                    )
                    for k_tile in range(reduction // WKB_C2V_REDUCTION):
                        if dsl.const_expr(nope_l1 is None):
                            self.load_direct_activation_tile(
                                a_l1,
                                input_tokens,
                                row_tile,
                                head,
                                reduction,
                                k_tile,
                                load_engine,
                            )
                        a_write = make_tensor_view(
                            a_l0.next_write(),
                            shape=(output_tile.shape[0], WKB_C2V_REDUCTION),
                        )
                        if dsl.const_expr(nope_l1 is None):
                            copy(a_write, a_l1.next_read())
                        else:
                            copy(
                                a_write,
                                tile_slice(
                                    group_nope,
                                    (self.tile_rows, WKB_C2V_REDUCTION),
                                    (
                                        0,
                                        local_head * (reduction // WKB_C2V_REDUCTION)
                                        + k_tile,
                                    ),
                                ),
                            )
                        self.reduce_direct_wkb_parts(
                            b_l0, resident_b, k_tile, acc_slot, a_l0, output_tile
                        )
                    c_l0.next_read()
                    copy(output_tile, acc)
                if dsl.const_expr(publish_heads):
                    cube_sync_block_arrive(
                        _sync_ops.PIPE.FIXPIPE, HEAD_READY_EVENT, mode=2
                    )
                    published_heads += 1
        if dsl.const_expr(publish_heads):
            for _ in range(min(published_heads, HEAD_PIPELINE_DEPTH)):
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                )

    @jit
    def reduce_direct_wkb_parts(
        self, b_l0, resident_b, k_tile, acc_slot, a_l0, output_tile
    ):
        copy(
            make_tensor_view(
                b_l0.next_write(),
                dtype=dtypes.bfloat16,
                shape=(WKB_C2V_REDUCTION, self.tile_columns),
                data_format="zn",
            ),
            tile_slice(resident_b, (WKB_C2V_REDUCTION, self.tile_columns), (k_tile, 0)),
            transpose=True,
        )
        matmul(
            acc_slot,
            make_tensor_view(
                a_l0.next_read(), shape=(output_tile.shape[0], WKB_C2V_REDUCTION)
            ),
            make_tensor_view(
                b_l0.next_read(),
                dtype=dtypes.bfloat16,
                shape=(WKB_C2V_REDUCTION, self.tile_columns),
                data_format="zn",
            ),
            init=k_tile == 0,
        )

    @jit
    def prepare_direct_resident_weight(
        self, column_tile, b_l1, reduction, head_weight, load_engine
    ):
        if column_tile + 1 < KV_ELEMENTS // self.tile_columns:
            copy(
                make_tensor_view(
                    b_l1.next_write(),
                    dtype=dtypes.bfloat16,
                    shape=(reduction, self.tile_columns),
                    data_format="nz",
                ),
                tile_slice(
                    head_weight, (reduction, self.tile_columns), (0, column_tile + 1)
                ),
                plan=load_engine,
                l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL,
            )
        resident_b = make_tensor_view(
            b_l1.next_read(),
            dtype=dtypes.bfloat16,
            shape=(reduction, self.tile_columns),
            data_format="nz",
        )
        return resident_b

    @jit
    def run_direct_prepare_a_l0(self, shared_l0_b, shared_l0_c):
        a_l0 = ring_buffer(
            MemLoc.L0A, (self.tile_rows, WKB_C2V_REDUCTION), dtypes.bfloat16, depth=2
        )
        b_l0 = shared_l0_b
        if dsl.const_expr(shared_l0_b is None):
            b_l0 = ring_buffer(
                MemLoc.L0B,
                (WKB_C2V_REDUCTION, self.tile_columns),
                dtypes.bfloat16,
                depth=2,
                data_format="zn",
            )
        c_l0 = shared_l0_c
        if dsl.const_expr(shared_l0_c is None):
            c_l0 = ring_buffer(
                MemLoc.L0C,
                (self.tile_rows, self.tile_columns),
                dtypes.float32,
                depth=2 if self.tile_rows <= WKB_C2V_MAX_ROWS else 1,
            )
        return a_l0, b_l0, c_l0

    @jit
    def run_direct_get_block_num(
        self, publish_heads, published_heads, input_prepared, task, N, row_tiles
    ):
        if dsl.const_expr(publish_heads):
            if published_heads >= HEAD_PIPELINE_DEPTH:
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                )
            if dsl.const_expr(not input_prepared):
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, PREPARE_READY_EVENT, mode=2
                )
        elif dsl.const_expr(not input_prepared):
            if task + HEAD_PIPELINE_DEPTH * get_block_num() >= N * row_tiles:
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                )

    @jit
    def direct_output_accumulator(self, head_output, row_tile, column_tile, c_l0):
        output_tile = tile_slice(
            head_output, (self.tile_rows, self.tile_columns), (row_tile, column_tile)
        )
        # MMAD and Fixpipe must share the tail's packed NZ row stride.
        acc_slot, acc = accumulator(c_l0, output_tile.shape[0], self.tile_columns)
        return acc, acc_slot, output_tile

    @jit
    def load_direct_activation_tile(
        self, a_l1, input_tokens, row_tile, head, reduction, k_tile, load_engine
    ):
        self.load_wkb_activation_tile(
            a_l1, input_tokens, row_tile, head, reduction, k_tile, load_engine
        )

    @jit
    def run_direct_original(
        self,
        q_nope: Tensor,
        wkb: Tensor,
        q: Tensor,
        publish_heads: bool = False,
        coalesce_b: bool = False,
        token_major_output: bool = False,
        input_prepared: bool = False,
        head_group: int = 1,
    ):
        if dsl.const_expr(coalesce_b):
            self.run_direct_resident_b(
                q_nope, wkb, q, publish_heads, input_prepared, head_group
            )
            return
        if dsl.const_expr(self.suspend_hif8_saturation):
            ctrl = select_cube_saturation(False)
        N = wkb.shape[0]
        reduction = self.reduction
        rows = q_nope.shape[0] // N
        row_tiles = (rows + self.tile_rows - 1) // self.tile_rows
        a_l1, b_l1, a_l0, b_l0, c_l0 = self.make_direct_buffers(WKB_C2V_REDUCTION)
        load_engine = copy_plan(format_transform="nd2nz")
        input_tokens = q_nope.view((rows, N * reduction))
        published_heads = 0
        for group_task in range(
            get_block_idx(), N // head_group * row_tiles, get_block_num()
        ):
            for local_head in range(head_group):
                task = group_task * head_group + local_head
                row_tile = task // N
                head = task % N
                # Earlier Cast completions were consumed by the WQB credit window.
                self.wait_head_credit(
                    publish_heads, input_prepared, published_heads, task, N, row_tiles
                )
                head_weight, head_output = self.head_weight_and_output(
                    wkb, q, head, N, rows, reduction, publish_heads, token_major_output
                )
                for column_tile in range(KV_ELEMENTS // self.tile_columns):
                    acc, acc_slot, output_tile = self.direct_output_accumulator(
                        head_output, row_tile, column_tile, c_l0
                    )
                    for k_tile in range(reduction // WKB_C2V_REDUCTION):
                        self.load_direct_activation_tile(
                            a_l1,
                            input_tokens,
                            row_tile,
                            head,
                            reduction,
                            k_tile,
                            load_engine,
                        )
                        copy(
                            b_l1.next_write(),
                            tile_slice(
                                head_weight,
                                (WKB_C2V_REDUCTION, self.tile_columns),
                                (k_tile, column_tile),
                            ),
                            plan=load_engine,
                            l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL,
                        )
                        self.multiply_direct_wkb_tile(
                            a_l1, a_l0, output_tile, b_l0, b_l1, acc_slot, k_tile
                        )
                    c_l0.next_read()
                    copy(output_tile, acc)
                if dsl.const_expr(publish_heads):
                    cube_sync_block_arrive(
                        _sync_ops.PIPE.FIXPIPE, HEAD_READY_EVENT, mode=2
                    )
                    published_heads += 1
        if dsl.const_expr(publish_heads):
            for _ in range(min(published_heads, HEAD_PIPELINE_DEPTH)):
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                )
        if dsl.const_expr(self.suspend_hif8_saturation):
            restore_cube_ctrl(ctrl)

    @jit
    def run_direct_resident_b(
        self,
        q_nope: Tensor,
        wkb: Tensor,
        q: Tensor,
        publish_heads: bool = False,
        input_prepared: bool = False,
        head_group: int = 1,
    ):
        if dsl.const_expr(self.suspend_hif8_saturation):
            ctrl = select_cube_saturation(False)
        N = wkb.shape[0]
        reduction = self.reduction
        rows = q_nope.shape[0] // N
        row_tiles = (rows + self.tile_rows - 1) // self.tile_rows
        a_l1, b_l1, a_l0, b_l0, c_l0 = self.make_direct_buffers(reduction)
        load_engine = copy_plan(format_transform="nd2nz")
        input_tokens = q_nope.view((rows, N * reduction))
        published_heads = 0
        for group_task in range(
            get_block_idx(), N // head_group * row_tiles, get_block_num()
        ):
            for local_head in range(head_group):
                task = group_task * head_group + local_head
                row_tile = task // N
                head = task % N
                # Earlier Cast completions were consumed by the WQB credit window.
                self.wait_head_credit(
                    publish_heads, input_prepared, published_heads, task, N, row_tiles
                )
                head_weight = wkb[head, None, None].view((reduction, KV_ELEMENTS))
                if dsl.const_expr(publish_heads):
                    output_heads = q.view((N, rows, KV_ELEMENTS))
                else:
                    output_heads = permute(q.view((rows, N, q.shape[1])), (1, 0, 2))
                # Keep the token stride, including other heads and the RoPE tail.
                head_output = output_heads[head, None, 0:KV_ELEMENTS]
                for column_tile in range(KV_ELEMENTS // self.tile_columns):
                    acc, acc_slot, output_tile = self.direct_output_accumulator(
                        head_output, row_tile, column_tile, c_l0
                    )
                    # Coalesce the full Dn panel; keep the original L0 K64 order.
                    copy(
                        b_l1.next_write(),
                        tile_slice(
                            head_weight,
                            (reduction, self.tile_columns),
                            (0, column_tile),
                        ),
                        plan=load_engine,
                        l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL,
                    )
                    resident_b = b_l1.next_read()
                    for k_tile in range(reduction // WKB_C2V_REDUCTION):
                        self.load_direct_activation_tile(
                            a_l1,
                            input_tokens,
                            row_tile,
                            head,
                            reduction,
                            k_tile,
                            load_engine,
                        )
                        copy(
                            make_tensor_view(
                                a_l0.next_write(),
                                shape=(output_tile.shape[0], WKB_C2V_REDUCTION),
                            ),
                            a_l1.next_read(),
                        )
                        copy(
                            b_l0.next_write(),
                            tile_slice(
                                resident_b,
                                (WKB_C2V_REDUCTION, self.tile_columns),
                                (k_tile, 0),
                            ),
                            transpose=True,
                        )
                        self.multiply_resident_b_tile(
                            acc_slot, a_l0, output_tile, b_l0, k_tile
                        )
                    c_l0.next_read()
                    copy(output_tile, acc)
                if dsl.const_expr(publish_heads):
                    cube_sync_block_arrive(
                        _sync_ops.PIPE.FIXPIPE, HEAD_READY_EVENT, mode=2
                    )
                    published_heads += 1
        if dsl.const_expr(publish_heads):
            for _ in range(min(published_heads, HEAD_PIPELINE_DEPTH)):
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                )
        if dsl.const_expr(self.suspend_hif8_saturation):
            restore_cube_ctrl(ctrl)

    @jit
    def run(self, q_nope: Tensor, wkb: Tensor, output: Tensor):
        if dsl.const_expr(self.suspend_hif8_saturation):
            ctrl = select_cube_saturation(False)
        N = wkb.shape[0]
        reduction = self.reduction
        rows = q_nope.shape[0] // N
        row_tiles = (rows + self.tile_rows - 1) // self.tile_rows
        a_l1 = ring_buffer(
            MemLoc.L1, (self.tile_rows, WKB_C2V_REDUCTION), dtypes.bfloat16, depth=2
        )
        b_l1 = ring_buffer(
            MemLoc.L1, (WKB_C2V_REDUCTION, WKB_C2V_COLUMNS), dtypes.bfloat16, depth=2
        )
        a_l0 = ring_buffer(
            MemLoc.L0A, (self.tile_rows, WKB_C2V_REDUCTION), dtypes.bfloat16, depth=2
        )
        b_l0, c_l0, c_to_v = self.run_prepare_b_l0()
        load_engine = copy_plan(format_transform="nd2nz")
        split_engine = copy_plan(split_axis=0)
        result = buffer(MemLoc.UB, (self.vector_rows, WKB_C2V_COLUMNS), dtypes.bfloat16)
        input_tokens = q_nope.view((rows, N * reduction))
        output_heads = output.view((N, rows, 512))
        for task in range(get_block_idx(), N * row_tiles * 2, get_block_num()):
            column_tile = task % 2
            row_tile = (task // 2) % row_tiles
            head = task // (2 * row_tiles)
            head_weight = wkb[head, None, None].view((reduction, 512))
            head_output = output_heads[head, None, None].view((rows, 512))
            output_tile = tile_slice(
                head_output, (self.tile_rows, WKB_C2V_COLUMNS), (row_tile, column_tile)
            )
            acc_slot, acc = accumulator(c_l0, output_tile.shape[0], WKB_C2V_COLUMNS)
            for k_tile in range(reduction // WKB_C2V_REDUCTION):
                self.load_direct_activation_tile(
                    a_l1, input_tokens, row_tile, head, reduction, k_tile, load_engine
                )
                copy(
                    b_l1.next_write(),
                    tile_slice(
                        head_weight,
                        (WKB_C2V_REDUCTION, WKB_C2V_COLUMNS),
                        (k_tile, column_tile),
                    ),
                    plan=load_engine,
                    l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL,
                )
                self.multiply_direct_wkb_tile(
                    a_l1, a_l0, output_tile, b_l0, b_l1, acc_slot, k_tile
                )
            c_l0.next_read()
            copy(c_to_v.next_write(), acc, plan=split_engine)
            self.run_prepare_buffers(c_to_v, output_tile, result)
            copy(output_tile, result, plan=split_engine, part_id=get_subblock_id())
        if dsl.const_expr(self.suspend_hif8_saturation):
            restore_cube_ctrl(ctrl)

    @jit
    def run_prepare_b_l0(self):
        b_l0 = ring_buffer(
            MemLoc.L0B,
            (WKB_C2V_REDUCTION, WKB_C2V_COLUMNS),
            dtypes.bfloat16,
            depth=2,
            data_format="zn",
        )
        c_l0 = ring_buffer(
            MemLoc.L0C, (self.tile_rows, WKB_C2V_COLUMNS), dtypes.float32, depth=1
        )
        c_to_v = ring_buffer(
            MemLoc.UB,
            (self.vector_rows, WKB_C2V_COLUMNS),
            dtypes.float32,
            depth=2,
            cross_core=True,
        )
        return b_l0, c_l0, c_to_v

    @jit
    def run_prepare_buffers(self, c_to_v, output_tile, result):
        values = c_to_v.next_read()
        vector_rows = cv_valid_extent(output_tile, axis=0, part_id=get_subblock_id())
        with vf(mode="simd"):
            cast_mask = rr.full_mask()
            for offset in range(
                0, vector_rows * WKB_C2V_COLUMNS, VECTOR_FLOAT_ELEMENTS
            ):
                __encoded = store_bf16_rounded_zero_layout(
                    result, offset, rr.vload(values, offset), cast_mask, cast_mask
                )


class WqbStripeProjection:
    @jit
    def load_packed_stripe_scale(self, sb_l1, packed_width, packed_scales, stripe):
        scale_target = make_tensor_view(
            sb_l1.next_write_raw(),
            shape=(STRIPE_COLUMNS // NZ_COLUMNS, packed_width),
            data_format="nd",
        )
        copy(
            scale_target,
            tile_slice(
                packed_scales,
                dsl.make_tiler(
                    (STRIPE_COLUMNS // NZ_COLUMNS, packed_width),
                    alignment=(1, NZ_SCALE_COLUMNS * MX_SCALE_PAIR),
                ),
                (stripe, 0),
            ),
        )
        return scale_target

    def __init__(self, tile_rows, ready_event, grid_event):
        self.tile_rows = tile_rows
        self.ready_event = ready_event
        self.grid_event = grid_event
        self.head_pipeline = False

    @jit
    def run(
        self,
        activation: Tensor,
        weight: Tensor,
        activation_scale: Tensor,
        weight_scale: Tensor,
        output: Tensor,
        c_to_v=None,
        shared_l1_b=None,
        shared_l0_b=None,
        shared_l0_c=None,
    ):
        rows = activation.shape[0]
        reduction = activation.shape[1]
        stripes_per_row = weight.shape[1] // STRIPE_COLUMNS
        task_count = ((rows + self.tile_rows - 1) // self.tile_rows) * stripes_per_row
        panels = reduction // REDUCTION_PANEL
        a_l1, b_l1, a_l0, b_l0, c_l0 = self.allocate_stripe_cube_rings(
            shared_l1_b, shared_l0_b, shared_l0_c
        )
        sa_l1, sb_l1 = self.allocate_stripe_scale_rings(reduction)
        nd_engine = copy_plan(format_transform="nd2nz")
        weight_engine = copy_plan(format_transform="nz_weight")
        scale_engine = copy_plan(format_transform="mx_scale_and")
        packed_width = reduction // (MX_GROUP * SCALE_PAIR) * NZ_COLUMNS * SCALE_PAIR
        packed_scales = weight_scale.view((weight.shape[1] // NZ_COLUMNS, packed_width))

        if get_block_idx() < task_count:
            stripe = get_block_idx() % stripes_per_row
            copy(
                b_l1.next_write(),
                weight_tile(
                    weight, (STRIPE_COLUMNS, REDUCTION_PANEL), (stripe, 0), True
                ),
                plan=weight_engine,
            )
            _scale_target = self.load_packed_stripe_scale(
                sb_l1, packed_width, packed_scales, stripe
            )
        # All launch blocks must participate, including blocks with no stripes.
        _sync_ops.cube_sync_block_wait(_sync_ops.PIPE.S, self.ready_event, mode=2)
        _sync_ops.cube_sync_block_arrive(
            _sync_ops.PIPE.FIXPIPE, self.grid_event, mode=0
        )
        _sync_ops.cube_sync_block_wait(_sync_ops.PIPE.S, self.grid_event, mode=0)

        if dsl.const_expr(self.head_pipeline):
            split_engine = copy_plan(split_axis=0)
        published_groups = 0
        for task in range(get_block_idx(), task_count, get_block_num()):
            if dsl.const_expr(self.head_pipeline):
                if published_groups >= HEAD_PIPELINE_DEPTH:
                    _sync_ops.cube_sync_block_wait(
                        _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                    )
            row_tile = task // stripes_per_row
            stripe = task % stripes_per_row
            if dsl.const_expr(shared_l0_c is None):
                acc_first = c_l0.next_write()
                acc_second = c_l0.next_write()
                acc_third = c_l0.next_write()
                acc_fourth = c_l0.next_write()
                acc_fifth = c_l0.next_write()
                acc_sixth = c_l0.next_write()
            else:
                valid_m = self.tile_rows
                stripe_acc = make_tensor_view(
                    c_l0.next_write(), shape=(valid_m, STRIPE_COLUMNS)
                )
                acc_first = tile_slice(
                    stripe_acc, (self.tile_rows, COLUMNS_PER_PART), (0, 0)
                )
                acc_second = tile_slice(
                    stripe_acc, (self.tile_rows, COLUMNS_PER_PART), (0, 1)
                )
                acc_third = tile_slice(
                    stripe_acc, (self.tile_rows, COLUMNS_PER_PART), (0, 2)
                )
                acc_fourth = tile_slice(
                    stripe_acc, (self.tile_rows, COLUMNS_PER_PART), (0, 3)
                )
                acc_fifth = tile_slice(
                    stripe_acc, (self.tile_rows, COLUMNS_PER_PART), (0, 4)
                )
                acc_sixth = tile_slice(
                    stripe_acc, (self.tile_rows, COLUMNS_PER_PART), (0, 5)
                )
            copy(
                sa_l1.next_write(),
                tile_slice(
                    activation_scale,
                    dsl.make_tiler(
                        (
                            self.tile_rows,
                            reduction // (MX_GROUP * SCALE_PAIR),
                            SCALE_PAIR,
                        ),
                        alignment=(self.tile_rows, SCALE_PAIR, SCALE_PAIR),
                    ),
                    (row_tile, 0, 0),
                ),
                plan=scale_engine,
            )
            if task != get_block_idx():
                _scale_target = self.load_packed_stripe_scale(
                    sb_l1, packed_width, packed_scales, stripe
                )
            sa_full = sa_l1.next_read()
            sb_full = sb_l1.next_read()
            for panel in range(panels + 1):
                if panel < panels:
                    copy(
                        a_l1.next_write(),
                        tile_slice(
                            activation,
                            (self.tile_rows, REDUCTION_PANEL),
                            (row_tile, panel),
                        ),
                        plan=nd_engine,
                    )
                    if task != get_block_idx() or panel != 0:
                        copy(
                            b_l1.next_write(),
                            weight_tile(
                                weight,
                                (STRIPE_COLUMNS, REDUCTION_PANEL),
                                (stripe, panel),
                                True,
                            ),
                            plan=weight_engine,
                        )
                if panel > 0:
                    a = a_l1.next_read()
                    b = b_l1.next_read()
                    copy(
                        a_l0.next_write(),
                        a,
                        mx_scale=tile_slice(
                            sa_full,
                            (self.tile_rows, REDUCTION_PANEL // MX_GROUP),
                            (0, panel - 1),
                        ),
                    )
                    a_local = a_l0.next_read()
                    self.multiply_stripe_part(
                        b_l0, b, sb_full, panel, a_local, acc_first, 0
                    )
                    self.multiply_stripe_part(
                        b_l0, b, sb_full, panel, a_local, acc_second, 1
                    )
                    self.multiply_stripe_part(
                        b_l0, b, sb_full, panel, a_local, acc_third, 2
                    )
                    self.multiply_stripe_part(
                        b_l0, b, sb_full, panel, a_local, acc_fourth, 3
                    )
                    self.multiply_stripe_part(
                        b_l0, b, sb_full, panel, a_local, acc_fifth, 4
                    )
                    self.multiply_stripe_part(
                        b_l0, b, sb_full, panel, a_local, acc_sixth, 5
                    )
            if dsl.const_expr(self.head_pipeline):
                if published_groups == 0:
                    _sync_ops.cube_sync_block_wait(
                        _sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2
                    )
                stripe_values = c_to_v.next_write()
                if dsl.const_expr(shared_l0_c is None):
                    for part in range(STRIPE_PARTS):
                        copy(
                            tile_slice(
                                stripe_values,
                                (self.tile_rows // VECTOR_SUBBLOCKS, COLUMNS_PER_PART),
                                (0, part),
                            ),
                            c_l0.next_read(),
                            plan=split_engine,
                            actual_shape=(self.tile_rows, COLUMNS_PER_PART),
                        )
                else:
                    stripe_result = make_tensor_view(
                        c_l0.next_read(), shape=(valid_m, STRIPE_COLUMNS)
                    )
                    for part in range(STRIPE_PARTS):
                        copy(
                            tile_slice(
                                stripe_values,
                                (self.tile_rows // VECTOR_SUBBLOCKS, COLUMNS_PER_PART),
                                (0, part),
                            ),
                            tile_slice(
                                stripe_result,
                                (self.tile_rows, COLUMNS_PER_PART),
                                (0, part),
                            ),
                            plan=split_engine,
                            actual_shape=(valid_m, COLUMNS_PER_PART),
                        )
                published_groups += 1
            else:
                self.store_stripe_output(output, row_tile, stripe, c_l0)
        self.release_stripe_handoff(published_groups)

    @jit
    def store_stripe_output(self, output, row_tile, stripe, c_l0):
        self.store_stripe_part(output, row_tile, stripe * STRIPE_PARTS, c_l0)
        self.store_stripe_part(output, row_tile, stripe * STRIPE_PARTS + 1, c_l0)
        self.store_stripe_part(output, row_tile, stripe * STRIPE_PARTS + 2, c_l0)
        self.store_stripe_part(output, row_tile, stripe * STRIPE_PARTS + 3, c_l0)
        self.store_stripe_part(output, row_tile, stripe * STRIPE_PARTS + 4, c_l0)
        self.store_stripe_part(output, row_tile, stripe * STRIPE_PARTS + 5, c_l0)

    @jit
    def store_stripe_part(self, output, row_tile, column_part, c_l0):
        copy(
            tile_slice(
                output, (self.tile_rows, COLUMNS_PER_PART), (row_tile, column_part)
            ),
            c_l0.next_read(),
        )

    @jit
    def multiply_stripe_part(self, b_l0, b, sb_full, panel, a_local, acc, part):
        copy(
            b_l0.next_write(),
            tile_slice(b, (COLUMNS_PER_PART, REDUCTION_PANEL), (part, 0)),
            mx_scale=tile_slice(
                sb_full,
                (REDUCTION_PANEL // MX_GROUP, COLUMNS_PER_PART),
                (panel - 1, part),
            ),
        )
        matmul(acc, a_local, b_l0.next_read(), init=panel == 1, mx_mode=True)

    @jit
    def allocate_stripe_cube_rings(self, shared_l1_b, shared_l0_b, shared_l0_c):
        a_l1 = ring_buffer(
            MemLoc.L1,
            (self.tile_rows, REDUCTION_PANEL),
            dtypes.float8_e4m3fn,
            depth=2,
            data_format="nz",
        )
        b_l1 = shared_l1_b
        if dsl.const_expr(shared_l1_b is None):
            b_l1 = ring_buffer(
                MemLoc.L1,
                (STRIPE_COLUMNS, REDUCTION_PANEL),
                dtypes.float8_e4m3fn,
                depth=2,
                data_format="nz",
                transpose_storage=True,
            )
        a_l0 = ring_buffer(
            MemLoc.L0A,
            (self.tile_rows, REDUCTION_PANEL),
            dtypes.float8_e4m3fn,
            depth=2,
            data_format="nz",
        )
        b_l0 = shared_l0_b
        if dsl.const_expr(shared_l0_b is None):
            b_l0 = ring_buffer(
                MemLoc.L0B,
                (COLUMNS_PER_PART, REDUCTION_PANEL),
                dtypes.float8_e4m3fn,
                depth=2,
                data_format="nz",
            )
        c_l0 = shared_l0_c
        if dsl.const_expr(shared_l0_c is None):
            c_l0 = ring_buffer(
                MemLoc.L0C,
                (self.tile_rows, COLUMNS_PER_PART),
                dtypes.float32,
                depth=STRIPE_PARTS,
            )
        return a_l1, b_l1, a_l0, b_l0, c_l0

    @jit
    def allocate_stripe_scale_rings(self, reduction):
        sa_l1 = ring_buffer(
            MemLoc.L1,
            (self.tile_rows, reduction // MX_GROUP),
            dtypes.float8_e8m0,
            depth=1,
            data_format="zn",
        )
        sb_l1 = ring_buffer(
            MemLoc.L1,
            (reduction // MX_GROUP, STRIPE_COLUMNS),
            dtypes.float8_e8m0,
            depth=1,
            data_format="nz",
            raw_bytes=True,
        )
        return sa_l1, sb_l1

    @jit
    def release_stripe_handoff(self, published_groups):
        if dsl.const_expr(self.head_pipeline):
            if published_groups == 0:
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2
                )
            for _ in range(min(published_groups, HEAD_PIPELINE_DEPTH)):
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                )
            _sync_ops.cube_sync_all()


class WqbCompactHeadProjection(WqbStripeProjection):
    @jit
    def load_stripe_weight_scale(
        self,
        sb_l1,
        packed_scales,
        weight_scale,
        stripe,
        packed_width,
        reduction,
        weight_scale_engine,
    ):
        if dsl.const_expr(self.weight_is_nz):
            self.load_stripe_weight_scale_prepare_buffers(
                sb_l1, packed_width, packed_scales, stripe
            )
        else:
            copy(
                scale_width_view(
                    sb_l1.next_write(),
                    reduction // MX_GROUP,
                    self.scale_capacity,
                    False,
                ),
                tile_slice(
                    weight_scale,
                    dsl.make_tiler(
                        (
                            self.stripe_columns,
                            reduction // (MX_GROUP * SCALE_PAIR),
                            SCALE_PAIR,
                        ),
                        alignment=(self.stripe_columns, SCALE_PAIR, SCALE_PAIR),
                    ),
                    (stripe, 0, 0),
                ),
                plan=weight_scale_engine,
            )

    @jit
    def load_stripe_weight_scale_prepare_buffers(
        self, sb_l1, packed_width, packed_scales, stripe
    ):
        scale_target = make_tensor_view(
            sb_l1.next_write_raw(),
            shape=(self.stripe_columns // NZ_COLUMNS, packed_width),
            data_format="nd",
        )
        copy(
            scale_target,
            tile_slice(
                packed_scales,
                dsl.make_tiler(
                    (self.stripe_columns // NZ_COLUMNS, packed_width),
                    alignment=(1, NZ_SCALE_COLUMNS * MX_SCALE_PAIR),
                ),
                (stripe, 0),
            ),
        )

    def __init__(
        self,
        tile_rows,
        ready_event,
        grid_event,
        head_group,
        head_width,
        weight_is_nz,
        reduction_panel=REDUCTION_PANEL,
        scale_capacity=0,
        resident_reduction=0,
        l1_reduction_panel=0,
        activation_depth=2,
    ):
        super().__init__(tile_rows, ready_event, grid_event)
        self.scale_capacity = scale_capacity
        self.resident_reduction = resident_reduction
        self.reduction_panel = reduction_panel
        self.l1_reduction_panel = l1_reduction_panel or reduction_panel
        self.activation_depth = activation_depth
        self.stripe_columns = head_group * head_width
        self.part_columns = (
            COLUMNS_PER_PART
            if self.stripe_columns % COLUMNS_PER_PART == 0
            else VECTOR_FLOAT_ELEMENTS
        )
        self.weight_is_nz = weight_is_nz
        self.stripe_parts = self.stripe_columns // self.part_columns

    @jit
    def run(
        self,
        activation: Tensor,
        weight: Tensor,
        activation_scale: Tensor,
        weight_scale: Tensor,
        output: Tensor,
        c_to_v=None,
        shared_l1_b=None,
        shared_l0_b=None,
        shared_l0_c=None,
    ):
        rows = activation.shape[0]
        reduction = activation.shape[1]
        stripes_per_row = (
            weight.shape[1] if self.weight_is_nz else weight.shape[0]
        ) // self.stripe_columns
        task_count = ((rows + self.tile_rows - 1) // self.tile_rows) * stripes_per_row
        panels = reduction // self.l1_reduction_panel
        resident_a = None
        a_l1 = None
        if dsl.const_expr(self.resident_reduction):
            resident_a = buffer(
                MemLoc.L1,
                (self.tile_rows, self.resident_reduction),
                dtypes.float8_e4m3fn,
                data_format="nz",
            )
        else:
            a_l1 = ring_buffer(
                MemLoc.L1,
                (self.tile_rows, self.l1_reduction_panel),
                dtypes.float8_e4m3fn,
                depth=self.activation_depth,
                data_format="nz",
            )
        b_l1 = shared_l1_b
        a_l0 = ring_buffer(
            MemLoc.L0A,
            (self.tile_rows, self.reduction_panel),
            dtypes.float8_e4m3fn,
            depth=2,
            data_format="nz",
        )
        b_l0 = shared_l0_b
        c_l0 = shared_l0_c
        scale_groups = reduction // MX_GROUP
        if dsl.const_expr(self.scale_capacity > 0):
            scale_groups = self.scale_capacity // MX_GROUP
        sa_l1 = ring_buffer(
            MemLoc.L1,
            (self.tile_rows, scale_groups),
            dtypes.float8_e8m0,
            depth=1,
            data_format="zn",
        )
        sb_l1 = ring_buffer(
            MemLoc.L1,
            (scale_groups, self.stripe_columns),
            dtypes.float8_e8m0,
            depth=1,
            data_format="nz",
            raw_bytes=self.weight_is_nz,
        )
        nd_engine = copy_plan(format_transform="nd2nz")
        weight_engine = copy_plan(format_transform="nd2nz")
        if dsl.const_expr(self.weight_is_nz):
            weight_engine = copy_plan(format_transform="nz_weight")
        weight_scale_engine = copy_plan(format_transform="mx_scale_bdn")
        scale_engine = copy_plan(format_transform="mx_scale_and")
        packed_width = reduction // (MX_GROUP * SCALE_PAIR) * NZ_COLUMNS * SCALE_PAIR
        packed_scales = None
        if dsl.const_expr(self.weight_is_nz):
            packed_scales = weight_scale.view(
                (
                    (weight.shape[1] if self.weight_is_nz else weight.shape[0])
                    // NZ_COLUMNS,
                    packed_width,
                )
            )

        if get_block_idx() < task_count:
            stripe = get_block_idx() % stripes_per_row
            copy(
                make_tensor_view(
                    b_l1.next_write(),
                    shape=(self.stripe_columns, self.l1_reduction_panel),
                ),
                weight_tile(
                    weight,
                    (self.stripe_columns, self.l1_reduction_panel),
                    (stripe, 0),
                    self.weight_is_nz,
                ),
                plan=weight_engine,
            )
            self.load_compact_stripe_weight_scale(
                sb_l1,
                packed_scales,
                weight_scale,
                stripe,
                packed_width,
                reduction,
                weight_scale_engine,
            )
        # All launch blocks must participate, including blocks with no stripes.
        _sync_ops.cube_sync_block_wait(_sync_ops.PIPE.S, self.ready_event, mode=2)
        _sync_ops.cube_sync_block_arrive(
            _sync_ops.PIPE.FIXPIPE, self.grid_event, mode=0
        )
        _sync_ops.cube_sync_block_wait(_sync_ops.PIPE.S, self.grid_event, mode=0)

        if dsl.const_expr(self.head_pipeline):
            split_engine = copy_plan(split_axis=0)
        published_groups = 0
        resident_row = -1
        for task in range(get_block_idx(), task_count, get_block_num()):
            if dsl.const_expr(self.head_pipeline):
                if published_groups >= HEAD_PIPELINE_DEPTH:
                    _sync_ops.cube_sync_block_wait(
                        _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                    )
            row_tile = task // stripes_per_row
            stripe = task % stripes_per_row
            valid_m = self.tile_rows
            stripe_acc = make_tensor_view(
                c_l0.next_write(), shape=(valid_m, self.stripe_columns)
            )
            self.stage_compact_head_inputs(
                row_tile,
                resident_row,
                resident_a,
                reduction,
                activation,
                nd_engine,
                sa_l1,
                activation_scale,
                scale_engine,
            )
            resident_row = row_tile
            if task != get_block_idx():
                self.load_compact_stripe_weight_scale(
                    sb_l1,
                    packed_scales,
                    weight_scale,
                    stripe,
                    packed_width,
                    reduction,
                    weight_scale_engine,
                )
            sa_full = sa_l1.next_read()
            sb_full = sb_l1.next_read()
            for panel in range(panels + 1):
                if dsl.const_expr(
                    not self.resident_reduction and self.activation_depth == 1
                ):
                    if panel > 0:
                        copy(
                            a_l1.next_write(),
                            tile_slice(
                                activation,
                                (self.tile_rows, self.l1_reduction_panel),
                                (row_tile, panel - 1),
                            ),
                            plan=nd_engine,
                        )
                if panel < panels:
                    if dsl.const_expr(
                        not self.resident_reduction and self.activation_depth == 2
                    ):
                        copy(
                            a_l1.next_write(),
                            tile_slice(
                                activation,
                                (self.tile_rows, self.l1_reduction_panel),
                                (row_tile, panel),
                            ),
                            plan=nd_engine,
                        )
                    if task != get_block_idx() or panel != 0:
                        copy(
                            make_tensor_view(
                                b_l1.next_write(),
                                shape=(self.stripe_columns, self.l1_reduction_panel),
                            ),
                            weight_tile(
                                weight,
                                (self.stripe_columns, self.l1_reduction_panel),
                                (stripe, panel),
                                self.weight_is_nz,
                            ),
                            plan=weight_engine,
                        )
                if panel > 0:
                    self.multiply_compact_panel(
                        resident_a,
                        panel,
                        a_l1,
                        b_l1,
                        a_l0,
                        sa_full,
                        b_l0,
                        sb_full,
                        stripe_acc,
                    )
            if dsl.const_expr(self.head_pipeline):
                if published_groups == 0:
                    _sync_ops.cube_sync_block_wait(
                        _sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2
                    )
                stripe_values = c_to_v.next_write()
                stripe_result = make_tensor_view(
                    c_l0.next_read(), shape=(valid_m, self.stripe_columns)
                )
                for part in range(self.stripe_parts):
                    copy(
                        tile_slice(
                            stripe_values,
                            (self.tile_rows // VECTOR_SUBBLOCKS, self.part_columns),
                            (0, part),
                        ),
                        tile_slice(
                            stripe_result,
                            (self.tile_rows, self.part_columns),
                            (0, part),
                        ),
                        plan=split_engine,
                        actual_shape=(valid_m, self.part_columns),
                    )
                published_groups += 1
        if dsl.const_expr(self.head_pipeline):
            if published_groups == 0:
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2
                )
            for _ in range(min(published_groups, HEAD_PIPELINE_DEPTH)):
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                )
            _sync_ops.cube_sync_all()

    @jit
    def multiply_compact_panel(
        self, resident_a, panel, a_l1, b_l1, a_l0, sa_full, b_l0, sb_full, stripe_acc
    ):
        if dsl.const_expr(self.resident_reduction):
            a = tile_slice(
                resident_a, (self.tile_rows, self.l1_reduction_panel), (0, panel - 1)
            )
        else:
            a = a_l1.next_read()
        b = make_tensor_view(
            b_l1.next_read(), shape=(self.stripe_columns, self.l1_reduction_panel)
        )
        if dsl.const_expr(self.l1_reduction_panel == self.reduction_panel):
            copy(
                a_l0.next_write(),
                a,
                mx_scale=tile_slice(
                    sa_full,
                    (self.tile_rows, self.reduction_panel // MX_GROUP),
                    (0, panel - 1),
                ),
            )
            a_local = a_l0.next_read()
            for part in range(self.stripe_parts):
                copy(
                    make_tensor_view(
                        b_l0.next_write(),
                        shape=(self.part_columns, self.reduction_panel),
                    ),
                    tile_slice(b, (self.part_columns, self.reduction_panel), (part, 0)),
                    mx_scale=tile_slice(
                        sb_full,
                        (self.reduction_panel // MX_GROUP, self.part_columns),
                        (panel - 1, part),
                    ),
                )
                matmul(
                    tile_slice(
                        stripe_acc, (self.tile_rows, self.part_columns), (0, part)
                    ),
                    a_local,
                    make_tensor_view(
                        b_l0.next_read(),
                        shape=(self.part_columns, self.reduction_panel),
                    ),
                    init=panel == 1,
                    mx_mode=True,
                )
        else:
            for inner in range(self.l1_reduction_panel // self.reduction_panel):
                scale_panel = (panel - 1) * (
                    self.l1_reduction_panel // self.reduction_panel
                ) + inner
                copy(
                    a_l0.next_write(),
                    tile_slice(a, (self.tile_rows, self.reduction_panel), (0, inner)),
                    mx_scale=tile_slice(
                        sa_full,
                        (self.tile_rows, self.reduction_panel // MX_GROUP),
                        (0, scale_panel),
                    ),
                )
                a_local = a_l0.next_read()
                for part in range(self.stripe_parts):
                    copy(
                        make_tensor_view(
                            b_l0.next_write(),
                            shape=(self.part_columns, self.reduction_panel),
                        ),
                        tile_slice(
                            b, (self.part_columns, self.reduction_panel), (part, inner)
                        ),
                        mx_scale=tile_slice(
                            sb_full,
                            (self.reduction_panel // MX_GROUP, self.part_columns),
                            (scale_panel, part),
                        ),
                    )
                    matmul(
                        tile_slice(
                            stripe_acc, (self.tile_rows, self.part_columns), (0, part)
                        ),
                        a_local,
                        make_tensor_view(
                            b_l0.next_read(),
                            shape=(self.part_columns, self.reduction_panel),
                        ),
                        init=panel == 1 and inner == 0,
                        mx_mode=True,
                    )

    @jit
    def stage_compact_head_inputs(
        self,
        row_tile,
        resident_row,
        resident_a,
        reduction,
        activation,
        nd_engine,
        sa_l1,
        activation_scale,
        scale_engine,
    ):
        load_activation = True
        if dsl.const_expr(self.resident_reduction):
            load_activation = row_tile != resident_row
            if load_activation:
                copy(
                    resident_a[None, 0:reduction],
                    tile_slice(
                        activation,
                        dsl.make_tiler(
                            (self.tile_rows, reduction),
                            alignment=(self.tile_rows, self.reduction_panel),
                        ),
                        (row_tile, 0),
                    ),
                    plan=nd_engine,
                )
        if load_activation:
            copy(
                scale_width_view(
                    sa_l1.next_write(), reduction // MX_GROUP, self.scale_capacity, True
                ),
                tile_slice(
                    activation_scale,
                    dsl.make_tiler(
                        (
                            self.tile_rows,
                            reduction // (MX_GROUP * SCALE_PAIR),
                            SCALE_PAIR,
                        ),
                        alignment=(self.tile_rows, SCALE_PAIR, SCALE_PAIR),
                    ),
                    (row_tile, 0, 0),
                ),
                plan=scale_engine,
            )

    @jit
    def load_compact_stripe_weight_scale(
        self,
        sb_l1,
        packed_scales,
        weight_scale,
        stripe,
        packed_width,
        reduction,
        weight_scale_engine,
    ):
        self.load_stripe_weight_scale(
            sb_l1,
            packed_scales,
            weight_scale,
            stripe,
            packed_width,
            reduction,
            weight_scale_engine,
        )


class _ProjectionGeometry:
    @jit
    def make_activation_l1_ring(self, dtype):
        a_l1 = ring_buffer(
            MemLoc.L1,
            (self.tile_rows, self.tile_reduction),
            dtype,
            depth=2,
            data_format="nz",
        )
        return a_l1

    @jit
    def make_weight_l1_ring(self, dtype):
        b_l1 = ring_buffer(
            MemLoc.L1,
            (self.tile_columns, self.tile_reduction),
            dtype,
            depth=3 if self.weight_lookahead else 2,
            data_format="nz",
            transpose_storage=self.weight_is_nz,
        )
        return b_l1

    @jit
    def make_projection_cube_rings(self, cube_dtype, activation_depth):
        a_l0 = ring_buffer(
            MemLoc.L0A,
            (self.tile_rows, self.l0_reduction),
            cube_dtype,
            depth=activation_depth,
            data_format="nz",
        )
        b_l0_depth = 1 if self.tile_columns * self.l0_reduction > 32768 else 2
        b_l0 = ring_buffer(
            MemLoc.L0B,
            (self.tile_columns, self.l0_reduction),
            cube_dtype,
            depth=b_l0_depth,
            data_format="nz",
        )
        c_l0 = ring_buffer(
            MemLoc.L0C, (self.tile_rows, self.tile_columns), dtypes.float32, depth=1
        )
        return a_l0, b_l0, c_l0

    @jit
    def load_activation_scale_tile(
        self, scale_ring, scales, rows, row_alignment, reduction, row_tile, engine
    ):
        copy(
            scale_ring.next_write()[None, 0 : reduction // MX_GROUP_ELEMENTS],
            tile_slice(
                scales,
                dsl.make_tiler(
                    (rows, reduction // 64, MX_SCALE_PAIR),
                    alignment=(row_alignment, MX_SCALE_PAIR, MX_SCALE_PAIR),
                ),
                (row_tile, 0, 0),
            ),
            plan=engine,
        )

    @jit
    def load_hif_activation_tile(self, a_l0, a, l0_tile):
        copy(
            a_l0.next_write(),
            tile_slice(
                make_tensor_view(a, dtype=dtypes.hifloat8),
                (self.tile_rows, self.l0_reduction),
                (0, l0_tile),
            ),
        )

    @jit
    def load_hif_weight_tile(self, b_l0, b, l0_tile):
        copy(
            make_tensor_view(
                b_l0.next_write(),
                shape=(self.tile_columns, self.l0_reduction),
                data_format="nz",
            ),
            tile_slice(
                make_tensor_view(b, dtype=dtypes.hifloat8),
                (self.tile_columns, self.l0_reduction),
                (0, l0_tile),
            ),
        )

    @jit
    def prefetch_deferred_qr_weights(
        self,
        defer_qr,
        core_begin,
        task_count,
        tasks_per_row,
        b_l1,
        weight_input,
        b_engine,
    ):
        if defer_qr:
            if get_block_idx() - core_begin < task_count:
                first_col = (get_block_idx() - core_begin) % tasks_per_row
                copy(
                    b_l1.next_write(),
                    weight_tile(
                        weight_input,
                        (self.tile_columns, self.tile_reduction),
                        (first_col, 0),
                        self.weight_is_nz,
                    ),
                    plan=b_engine,
                )
            wait_qr_for_wqb()

    @jit
    def prefetch_mx_weights_before_join(
        self,
        task_count,
        tasks_per_row,
        b_l1,
        weight_input,
        b_engine,
        sb_l1,
        descale_weight,
        reduction,
        columns,
        sb_engine,
    ):
        if dsl.const_expr(self.join_after_prefetch):
            if get_block_idx() < task_count:
                col_tile = get_block_idx() % tasks_per_row
                copy(
                    b_l1.next_write(),
                    weight_tile(
                        weight_input,
                        (self.tile_columns, self.tile_reduction),
                        (col_tile, 0),
                        self.weight_is_nz,
                    ),
                    plan=b_engine,
                )
                self.load_weight_descale(
                    sb_l1, descale_weight, reduction, columns, col_tile, sb_engine
                )
            wait_qr_for_wqb()

    @jit
    def multiply_projection_tile(self, acc, a_l0, b_l0, initialize):
        matmul(
            acc,
            a_l0.next_read(),
            make_tensor_view(
                b_l0.next_read(),
                shape=(self.tile_columns, self.l0_reduction),
                data_format="nz",
            ),
            init=initialize,
            mx_mode=self.w_qr_quant_mode == 1,
        )

    @jit
    def make_mx_scale_rings(self, reduction):
        groups = MAX_REDUCTION_ELEMENTS // MX_GROUP_ELEMENTS
        max_groups = groups
        if dsl.const_expr(self.weight_is_nz):
            groups = reduction // MX_GROUP_ELEMENTS
            max_groups = (self.reduction or MAX_REDUCTION_ELEMENTS) // MX_GROUP_ELEMENTS
        return mx_scale_rings(
            self.tile_rows,
            self.tile_rows,
            self.tile_columns,
            groups,
            max_groups,
            self.weight_is_nz,
        )

    @jit
    def multiply_wkb_bf16_tile(self, wkb_acc_slot, a_l0, valid_rows, b_l0, k_tile):
        matmul(
            wkb_acc_slot,
            make_tensor_view(
                make_tensor_view(
                    a_l0.next_read(),
                    dtype=dtypes.bfloat16,
                    shape=(self.tile_rows, WKB_C2V_REDUCTION),
                    data_format="nd",
                ),
                shape=(valid_rows, WKB_C2V_REDUCTION),
                data_format="nz",
            ),
            make_tensor_view(
                b_l0.next_read(),
                dtype=dtypes.bfloat16,
                shape=(WKB_C2V_REDUCTION, WKB_C2V_COLUMNS),
                data_format="zn",
            ),
            init=k_tile == 0,
        )

    @jit
    def prefetch_weight_panel(
        self,
        defer_qr,
        task,
        core_begin,
        reduction_tile,
        b_l1,
        weight_input,
        col_tile,
        b_engine,
    ):
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            if (
                not defer_qr
                or task != get_block_idx() - core_begin
                or reduction_tile != 0
            ):
                self.copy_weight_tile(
                    b_l1, weight_input, col_tile, reduction_tile, b_engine
                )
        else:
            if (
                not self.join_after_prefetch
                or task != get_block_idx()
                or reduction_tile != 0
            ):
                self.copy_weight_tile(
                    b_l1, weight_input, col_tile, reduction_tile, b_engine
                )

    @jit
    def copy_weight_tile(self, b_l1, weight_input, col_tile, reduction_tile, b_engine):
        copy(
            b_l1.next_write(),
            weight_tile(
                weight_input,
                (self.tile_columns, self.tile_reduction),
                (col_tile, reduction_tile),
                self.weight_is_nz,
            ),
            plan=b_engine,
        )

    @jit
    def load_mx_weight_panel_operand(self, b_l0, b, sb_full, reduction_tile):
        copy(
            make_tensor_view(
                b_l0.next_write(),
                shape=(self.tile_columns, self.l0_reduction),
                data_format="nz",
            ),
            b,
            mx_scale=tile_slice(
                sb_full,
                (self.tile_reduction // MX_GROUP_ELEMENTS, self.tile_columns),
                (reduction_tile - 1, 0),
            ),
        )

    @jit
    def load_mx_weight_operand(self, b_l0, b, l0_tile, sb_full, scale_tile):
        copy(
            make_tensor_view(
                b_l0.next_write(),
                shape=(self.tile_columns, self.l0_reduction),
                data_format="nz",
            ),
            tile_slice(b, (self.tile_columns, self.l0_reduction), (0, l0_tile)),
            mx_scale=tile_slice(
                sb_full,
                (self.l0_reduction // MX_GROUP_ELEMENTS, self.tile_columns),
                (scale_tile, 0),
            ),
        )

    @jit
    def load_mx_activation_operand(self, a_l0, a, l0_tile, sa_full, scale_tile):
        copy(
            a_l0.next_write(),
            tile_slice(a, (self.tile_rows, self.l0_reduction), (0, l0_tile)),
            mx_scale=tile_slice(
                sa_full,
                (self.tile_rows, self.l0_reduction // MX_GROUP_ELEMENTS),
                (0, scale_tile),
            ),
        )

    @jit
    def load_weight_descale(
        self, sb_l1, descale_weight, reduction, columns, col_tile, sb_engine
    ):
        if dsl.const_expr(self.descale_weight_is_nz):
            self.load_weight_descale_prepare_buffers(
                reduction, descale_weight, columns, col_tile, sb_l1
            )
        else:
            copy(
                sb_l1.next_write()[0 : reduction // MX_GROUP_ELEMENTS, None],
                tile_slice(
                    descale_weight,
                    dsl.make_tiler(
                        (self.tile_columns, reduction // 64, MX_SCALE_PAIR),
                        alignment=(self.tile_columns, MX_SCALE_PAIR, MX_SCALE_PAIR),
                    ),
                    (col_tile, 0, 0),
                ),
                plan=sb_engine,
            )

    @jit
    def load_weight_descale_prepare_buffers(
        self, reduction, descale_weight, columns, col_tile, sb_l1
    ):
        packed_width = reduction // 64 * NZ_SCALE_COLUMNS * MX_SCALE_PAIR
        packed_rows = descale_weight.view((columns // NZ_SCALE_COLUMNS, packed_width))
        packed = tile_slice(
            packed_rows,
            dsl.make_tiler(
                (self.tile_columns // NZ_SCALE_COLUMNS, packed_width),
                alignment=(1, NZ_SCALE_COLUMNS * MX_SCALE_PAIR),
            ),
            (col_tile, 0),
        )
        raw_scale_tile = make_tensor_view(
            sb_l1.next_write_raw(),
            shape=(self.tile_columns // NZ_SCALE_COLUMNS, packed_width),
            data_format="nd",
        )
        copy(raw_scale_tile, packed.view(dtype=dtypes.uint8))

    def __init__(
        self,
        columns,
        reduction,
        w_qr_quant_mode,
        weight_is_nz,
        descale_weight_is_nz,
        tile_rows=PROJECTION_ROWS,
        tile_columns=PROJECTION_COLUMNS,
        tile_reduction=PROJECTION_REDUCTION,
        head_pipeline=False,
        join_after_prefetch=False,
        force_split_l0=False,
        hif_c2v=False,
        hif_split_l0=False,
        drain_handoff=False,
        nope_width=0,
        saturate_hif8_locally=False,
    ):
        self.nope_width = nope_width
        self.saturate_hif8_locally = saturate_hif8_locally
        self.drain_handoff = drain_handoff
        self.columns = columns
        self.reduction = reduction
        self.w_qr_quant_mode = w_qr_quant_mode
        self.weight_is_nz = weight_is_nz
        self.descale_weight_is_nz = descale_weight_is_nz
        self.tile_rows = tile_rows
        self.tile_columns = tile_columns
        self.tile_reduction = tile_reduction
        self.split_l0 = (
            head_pipeline
            and (tile_rows >= 128 or force_split_l0)
            and w_qr_quant_mode == 1
        )
        if w_qr_quant_mode == 2 and hif_split_l0:
            self.split_l0 = True
        self.l0_reduction = (
            min(tile_reduction, WQB_L0_REDUCTION) if self.split_l0 else tile_reduction
        )
        self.head_pipeline = head_pipeline
        self.join_after_prefetch = join_after_prefetch
        self.hif_c2v = hif_c2v
        self.weight_lookahead = False
        self.resident_qr_width = 0
        self.adaptive_l1_reduction = False


class _Projection(_ProjectionGeometry):
    @jit
    def prefetch_first_weight_panel(
        self, first_head, weight_input, b_engine, b_l1, k_l1
    ):
        col_tile = first_head
        copy(
            b_l1.next_write(),
            weight_tile(
                weight_input,
                (self.tile_columns, k_l1),
                (col_tile, 0),
                self.weight_is_nz,
            ),
            plan=b_engine,
        )
        return col_tile

    @jit
    def load_hif_operands(self, a, a_l0, b, b_l0):
        copy(a_l0.next_write(), make_tensor_view(a, dtype=dtypes.hifloat8))
        copy(
            make_tensor_view(
                b_l0.next_write(),
                shape=(self.tile_columns, self.l0_reduction),
                data_format="nz",
            ),
            make_tensor_view(b, dtype=dtypes.hifloat8),
        )

    @jit
    def run(
        self,
        activation: Tensor,
        weight_input: Tensor,
        descale_activation: Tensor,
        descale_weight: Tensor,
        projection_fp32: Tensor,
        core_begin: int = 0,
        core_count: int = 0,
        defer_qr: bool = False,
        c_to_v=None,
    ):
        if dsl.const_expr(self.saturate_hif8_locally):
            ctrl = select_cube_saturation(True)
        rows = activation.shape[0]
        columns = weight_input.shape[1] if self.weight_is_nz else weight_input.shape[0]
        reduction = activation.shape[1]
        panel_k = self.tile_reduction
        alignment = None
        if dsl.const_expr(self.adaptive_l1_reduction):
            alignment = self.l0_reduction
            if reduction % self.tile_reduction != 0:
                panel_k = self.l0_reduction
        a_panel = (self.tile_rows, panel_k)
        b_panel = (self.tile_columns, panel_k)
        if dsl.const_expr(self.adaptive_l1_reduction):
            a_panel = dsl.make_tiler(a_panel, alignment=(self.tile_rows, alignment))
        a_l1, b_l1, cube_dtype, resident_qr = self.allocate_projection_cube_inputs()
        a_l0, b_l0, c_l0 = self.make_projection_cube_rings(cube_dtype, 2)
        sa_l1, sb_l1 = self.make_mx_scale_rings(reduction)
        sa_engine = copy_plan(format_transform="mx_scale_and")
        sb_engine = copy_plan(format_transform="mx_scale_bdn")
        nd_engine = copy_plan(format_transform="nd2nz")
        b_engine = copy_plan(format_transform="nd2nz")
        if dsl.const_expr(self.weight_is_nz):
            b_engine = copy_plan(format_transform="nz_weight")
        tasks_per_row = columns // self.tile_columns
        task_count = (rows + self.tile_rows - 1) // self.tile_rows * tasks_per_row
        task_stride = get_block_num()
        if core_count > 0:
            task_stride = core_count
        if defer_qr:
            if get_block_idx() - core_begin < task_count:
                first_col = (get_block_idx() - core_begin) % tasks_per_row
                copy(
                    b_l1.next_write(),
                    weight_tile(
                        weight_input,
                        b_panel,
                        (first_col, 0),
                        self.weight_is_nz,
                        reduction_alignment=alignment,
                    ),
                    plan=b_engine,
                )
            wait_qr_for_wqb()
        if dsl.const_expr(self.join_after_prefetch):
            if get_block_idx() < task_count:
                col_tile = get_block_idx() % tasks_per_row
                self.copy_weight_panel_to_l1(
                    b_l1, weight_input, b_panel, col_tile, alignment, b_engine
                )
                self.load_weight_descale(
                    sb_l1, descale_weight, reduction, columns, col_tile, sb_engine
                )
            wait_qr_for_wqb()
        if dsl.const_expr(self.hif_c2v):
            split_engine = copy_plan(split_axis=0)
        published_heads = 0
        resident_row = -1
        for task in range(get_block_idx() - core_begin, task_count, task_stride):
            if dsl.const_expr(self.head_pipeline):
                if published_heads >= HEAD_PIPELINE_DEPTH:
                    _sync_ops.cube_sync_block_wait(
                        _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                    )
            row_tile = task // tasks_per_row
            col_tile = task % tasks_per_row
            if dsl.const_expr(self.resident_qr_width):
                if row_tile != resident_row:
                    copy(
                        resident_qr[None, 0:reduction],
                        tile_slice(
                            activation,
                            dsl.make_tiler(
                                (self.tile_rows, reduction),
                                alignment=(self.tile_rows, self.tile_reduction),
                            ),
                            (row_tile, 0),
                        ),
                        plan=nd_engine,
                    )
                resident_row = row_tile
            acc = c_l0.next_write()
            if dsl.const_expr(self.w_qr_quant_mode == 1):
                self.load_activation_scale_tile(
                    sa_l1,
                    descale_activation,
                    self.tile_rows,
                    self.tile_rows,
                    reduction,
                    row_tile,
                    sa_engine,
                )
                if not self.join_after_prefetch or task != get_block_idx():
                    self.load_weight_descale(
                        sb_l1, descale_weight, reduction, columns, col_tile, sb_engine
                    )
                sa_full = sa_l1.next_read()
                sb_full = sb_l1.next_read()
            if dsl.const_expr(self.weight_lookahead):
                if (not self.join_after_prefetch or task != get_block_idx()) and (
                    not defer_qr or task != get_block_idx() - core_begin
                ):
                    self.copy_weight_panel_to_l1(
                        b_l1, weight_input, b_panel, col_tile, alignment, b_engine
                    )
            for reduction_tile in range(reduction // panel_k + 1):
                self.prefetch_projection_panel(
                    reduction_tile,
                    reduction,
                    panel_k,
                    a_l1,
                    a_panel,
                    activation,
                    row_tile,
                    nd_engine,
                    b_l1,
                    weight_input,
                    b_panel,
                    col_tile,
                    alignment,
                    b_engine,
                    task,
                    defer_qr,
                    core_begin,
                )
                if reduction_tile > 0:
                    if dsl.const_expr(self.resident_qr_width):
                        a = tile_slice(
                            resident_qr,
                            (self.tile_rows, self.tile_reduction),
                            (0, reduction_tile - 1),
                        )
                    else:
                        a = a_l1.next_read()
                    b = b_l1.next_read()
                    if dsl.const_expr(self.split_l0):
                        for l0_tile in range(panel_k // self.l0_reduction):
                            scale_tile = (reduction_tile - 1) * (
                                panel_k // self.l0_reduction
                            ) + l0_tile
                            if dsl.const_expr(self.w_qr_quant_mode == 1):
                                self.load_mx_activation_operand(
                                    a_l0, a, l0_tile, sa_full, scale_tile
                                )
                                copy(
                                    b_l0.next_write(),
                                    tile_slice(
                                        b,
                                        (self.tile_columns, self.l0_reduction),
                                        (0, l0_tile),
                                    ),
                                    mx_scale=tile_slice(
                                        sb_full,
                                        (
                                            self.l0_reduction // MX_GROUP_ELEMENTS,
                                            self.tile_columns,
                                        ),
                                        (scale_tile, 0),
                                    ),
                                )
                            else:
                                self.load_hif_activation_tile(a_l0, a, l0_tile)
                                copy(
                                    b_l0.next_write(),
                                    tile_slice(
                                        make_tensor_view(b, dtype=dtypes.hifloat8),
                                        (self.tile_columns, self.l0_reduction),
                                        (0, l0_tile),
                                    ),
                                )
                            matmul(
                                acc,
                                a_l0.next_read(),
                                b_l0.next_read(),
                                init=scale_tile == 0,
                                mx_mode=self.w_qr_quant_mode == 1,
                            )
                    else:
                        if dsl.const_expr(self.w_qr_quant_mode == 1):
                            copy(
                                a_l0.next_write(),
                                a,
                                mx_scale=tile_slice(
                                    sa_full,
                                    (
                                        self.tile_rows,
                                        self.tile_reduction // MX_GROUP_ELEMENTS,
                                    ),
                                    (0, reduction_tile - 1),
                                ),
                            )
                            copy(
                                b_l0.next_write(),
                                b,
                                mx_scale=tile_slice(
                                    sb_full,
                                    (
                                        self.tile_reduction // MX_GROUP_ELEMENTS,
                                        self.tile_columns,
                                    ),
                                    (reduction_tile - 1, 0),
                                ),
                            )
                        else:
                            copy(
                                a_l0.next_write(),
                                make_tensor_view(a, dtype=dtypes.hifloat8),
                            )
                            copy(
                                b_l0.next_write(),
                                make_tensor_view(b, dtype=dtypes.hifloat8),
                            )
                        matmul(
                            acc,
                            a_l0.next_read(),
                            b_l0.next_read(),
                            init=reduction_tile == 1,
                            mx_mode=self.w_qr_quant_mode == 1,
                        )
            if dsl.const_expr(self.drain_handoff and self.hif_c2v):
                if published_heads == 0:
                    _sync_ops.cube_sync_block_wait(
                        _sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2
                    )
            if dsl.const_expr(self.hif_c2v):
                c_l0.next_read()
                copy(
                    c_to_v.next_write(),
                    acc,
                    plan=split_engine,
                    actual_shape=(self.tile_rows, self.tile_columns),
                )
            else:
                c_l0.next_read()
                copy(
                    tile_slice(
                        projection_fp32,
                        (self.tile_rows, self.tile_columns),
                        (row_tile, col_tile),
                    ),
                    acc,
                )
            if dsl.const_expr(self.head_pipeline):
                if dsl.const_expr(not self.hif_c2v):
                    cube_sync_block_arrive(
                        _sync_ops.PIPE.FIXPIPE, HEAD_READY_EVENT, mode=2
                    )
                published_heads += 1
        self.finish_projection_pipeline(published_heads)
        if dsl.const_expr(self.saturate_hif8_locally):
            restore_cube_ctrl(ctrl)

    @jit
    def prefetch_projection_panel(
        self,
        reduction_tile,
        reduction,
        panel_k,
        a_l1,
        a_panel,
        activation,
        row_tile,
        nd_engine,
        b_l1,
        weight_input,
        b_panel,
        col_tile,
        alignment,
        b_engine,
        task,
        defer_qr,
        core_begin,
    ):
        if reduction_tile < reduction // panel_k:
            if dsl.const_expr(not self.resident_qr_width):
                a_dst = a_l1.next_write()
                if dsl.const_expr(self.adaptive_l1_reduction):
                    a_dst = tile_slice(a_dst, a_panel, (0, 0))
                copy(
                    a_dst,
                    tile_slice(activation, a_panel, (row_tile, reduction_tile)),
                    plan=nd_engine,
                )
            if dsl.const_expr(self.weight_lookahead):
                if reduction_tile + 1 < reduction // panel_k:
                    copy(
                        b_l1.next_write(),
                        weight_tile(
                            weight_input,
                            b_panel,
                            (col_tile, reduction_tile + 1),
                            self.weight_is_nz,
                            reduction_alignment=alignment,
                        ),
                        plan=b_engine,
                    )
            else:
                if (
                    not self.join_after_prefetch
                    or task != get_block_idx()
                    or reduction_tile != 0
                ) and (
                    not defer_qr
                    or task != get_block_idx() - core_begin
                    or reduction_tile != 0
                ):
                    b_dst = b_l1.next_write()
                    if dsl.const_expr(self.adaptive_l1_reduction):
                        b_dst = tile_slice(
                            b_dst,
                            dsl.make_tiler(
                                b_panel, alignment=(self.tile_columns, alignment)
                            ),
                            (0, 0),
                        )
                    copy(
                        b_dst,
                        weight_tile(
                            weight_input,
                            b_panel,
                            (col_tile, reduction_tile),
                            self.weight_is_nz,
                            reduction_alignment=alignment,
                        ),
                        plan=b_engine,
                    )

    @jit
    def finish_projection_pipeline(self, published_heads):
        if dsl.const_expr(self.drain_handoff):
            if dsl.const_expr(self.hif_c2v):
                if published_heads == 0:
                    _sync_ops.cube_sync_block_wait(
                        _sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2
                    )
            for _ in range(min(published_heads, HEAD_PIPELINE_DEPTH)):
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                )
        if dsl.const_expr(self.head_pipeline):
            # Complete Cube accesses before WKB reuses its on-chip storage.
            _sync_ops.cube_sync_all()

    @jit
    def allocate_projection_cube_inputs(self):
        dtype = dtypes.float8_e4m3fn
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            dtype = dtypes.uint8
        a_l1 = None
        resident_qr = None
        if dsl.const_expr(self.resident_qr_width):
            resident_qr = buffer(
                MemLoc.L1,
                (self.tile_rows, self.resident_qr_width),
                dtype,
                data_format="nz",
            )
        else:
            a_l1 = self.make_activation_l1_ring(dtype)
        b_l1 = self.make_weight_l1_ring(dtype)
        cube_dtype = dtypes.float8_e4m3fn
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            cube_dtype = dtypes.hifloat8
        return a_l1, b_l1, cube_dtype, resident_qr

    @jit
    def copy_weight_panel_to_l1(
        self, b_l1, weight_input, b_panel, col_tile, alignment, b_engine
    ):
        copy(
            b_l1.next_write(),
            weight_tile(
                weight_input,
                b_panel,
                (col_tile, 0),
                self.weight_is_nz,
                reduction_alignment=alignment,
            ),
            plan=b_engine,
        )

    @jit
    def run_hif_prefill_paired(self, activation, weight, projection):
        ctrl = select_cube_saturation(True)
        rows = (activation.shape[0] + self.tile_rows - 1) // self.tile_rows
        columns = projection.shape[1] // self.tile_columns
        panels = activation.shape[1] // self.tile_reduction
        pairs = (rows + 1) // 2
        qr_shape = (self.tile_rows, self.tile_reduction)
        weight_shape = (self.tile_columns, self.tile_reduction)
        a_l1 = ring_buffer(MemLoc.L1, qr_shape, dtypes.uint8, depth=2, data_format="nz")
        b_l1, partner_l1 = self.run_hif_prefill_paired_prepare_b_l1(
            qr_shape, weight_shape
        )
        qr_l0_shape = (self.tile_rows, self.l0_reduction)
        weight_l0_shape = (self.tile_columns, self.l0_reduction)
        a_l0, b_l0 = self.run_hif_prefill_paired_prepare_a_l0(
            qr_l0_shape, weight_l0_shape
        )
        output_shape = (self.tile_rows, self.tile_columns)
        c_l0 = ring_buffer(MemLoc.L0C, output_shape, dtypes.float32, depth=2)
        nd_engine = copy_plan(format_transform="nd2nz")
        weight_engine = (
            copy_plan(format_transform="nz_weight") if self.weight_is_nz else nd_engine
        )
        steps = self.tile_reduction // self.l0_reduction
        for task in range(get_block_idx(), pairs * columns, get_block_num()):
            row = 2 * (task // columns)
            column = task % columns
            has_partner = row + 1 < rows
            left = c_l0.next_write()
            right = c_l0.next_write()
            for panel in range(panels + 1):
                if panel < panels:
                    copy(
                        a_l1.next_write(),
                        tile_slice(activation, qr_shape, (row, panel)),
                        plan=nd_engine,
                    )
                    if has_partner:
                        copy(
                            partner_l1.next_write(),
                            tile_slice(activation, qr_shape, (row + 1, panel)),
                            plan=nd_engine,
                        )
                    copy(
                        b_l1.next_write(),
                        weight_tile(
                            weight, weight_shape, (column, panel), self.weight_is_nz
                        ),
                        plan=weight_engine,
                    )
                if panel > 0:
                    a = make_tensor_view(a_l1.next_read(), dtype=dtypes.hifloat8)
                    partner = make_tensor_view(
                        partner_l1.next_read(), dtype=dtypes.hifloat8
                    )
                    b = make_tensor_view(b_l1.next_read(), dtype=dtypes.hifloat8)
                    for k in range(steps):
                        first = (panel - 1) * steps + k == 0
                        copy(b_l0.next_write(), tile_slice(b, weight_l0_shape, (0, k)))
                        panel_b = b_l0.next_read()
                        copy(a_l0.next_write(), tile_slice(a, qr_l0_shape, (0, k)))
                        matmul(left, a_l0.next_read(), panel_b, init=first)
                        if has_partner:
                            copy(
                                a_l0.next_write(),
                                tile_slice(partner, qr_l0_shape, (0, k)),
                            )
                            matmul(right, a_l0.next_read(), panel_b, init=first)
            copy(tile_slice(projection, output_shape, (row, column)), c_l0.next_read())
            right_result = c_l0.next_read()
            if has_partner:
                copy(
                    tile_slice(projection, output_shape, (row + 1, column)),
                    right_result,
                )
        restore_cube_ctrl(ctrl)

    @jit
    def run_hif_prefill_paired_prepare_a_l0(self, qr_l0_shape, weight_l0_shape):
        a_l0 = ring_buffer(
            MemLoc.L0A, qr_l0_shape, dtypes.hifloat8, depth=2, data_format="nz"
        )
        b_l0 = ring_buffer(
            MemLoc.L0B, weight_l0_shape, dtypes.hifloat8, depth=2, data_format="nz"
        )
        return a_l0, b_l0

    @jit
    def run_hif_prefill_paired_prepare_b_l1(self, qr_shape, weight_shape):
        partner_l1 = ring_buffer(
            MemLoc.L1, qr_shape, dtypes.uint8, depth=2, data_format="nz"
        )
        b_l1 = ring_buffer(
            MemLoc.L1,
            weight_shape,
            dtypes.uint8,
            depth=2,
            data_format="nz",
            transpose_storage=self.weight_is_nz,
        )
        return b_l1, partner_l1

    @jit
    def run_mm34(
        self,
        activation: Tensor,
        weight_input: Tensor,
        descale_activation: Tensor,
        descale_weight: Tensor,
        projection_fp32: Tensor,
        q_nope: Tensor,
        wkb: Tensor,
        q: Tensor,
        core_begin: int = 0,
        core_count: int = 0,
        defer_qr: bool = False,
    ):
        rows = activation.shape[0]
        columns = weight_input.shape[1] if self.weight_is_nz else weight_input.shape[0]
        reduction = activation.shape[1]
        dtype = dtypes.float8_e4m3fn
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            dtype = dtypes.uint8
        a_l1 = ring_buffer(
            MemLoc.L1,
            (self.tile_rows, self.tile_reduction),
            dtype,
            depth=2,
            data_format="nz",
        )
        b_l1, cube_dtype = self.allocate_projection_weight_ring(dtype)
        a_l0 = ring_buffer(
            MemLoc.L0A,
            (self.tile_rows, self.l0_reduction),
            cube_dtype,
            depth=2,
            data_format="nz",
        )
        b_l0 = ring_buffer(
            MemLoc.L0B,
            (MM34_SHARED_COLUMNS, self.l0_reduction),
            cube_dtype,
            depth=2,
            data_format="nz",
        )
        c_l0 = ring_buffer(
            MemLoc.L0C, (self.tile_rows, MM34_SHARED_COLUMNS), dtypes.float32, depth=2
        )
        (
            wkb_a_l1,
            wkb_b_l1,
            wkb_load_engine,
            head_count,
            wkb_reduction,
            input_tokens,
            output_heads,
        ) = self.allocate_mm34_wkb_buffers(wkb, q_nope, rows, q)
        if dsl.const_expr(self.w_qr_quant_mode == 1):
            sa_l1, sb_l1 = self.make_mx_scale_rings(reduction)
            sa_engine = copy_plan(format_transform="mx_scale_and")
            sb_engine = copy_plan(format_transform="mx_scale_bdn")
        nd_engine = copy_plan(format_transform="nd2nz")
        b_engine = copy_plan(format_transform="nd2nz")
        if dsl.const_expr(self.weight_is_nz):
            b_engine = copy_plan(format_transform="nz_weight")
        tasks_per_row = columns // self.tile_columns
        task_count = (rows + self.tile_rows - 1) // self.tile_rows * tasks_per_row
        task_stride = get_block_num()
        if core_count > 0:
            task_stride = core_count
        if dsl.const_expr(self.w_qr_quant_mode == 1):
            self.prefetch_mx_weights_before_join(
                task_count,
                tasks_per_row,
                b_l1,
                weight_input,
                b_engine,
                sb_l1,
                descale_weight,
                reduction,
                columns,
                sb_engine,
            )
        self.prefetch_deferred_qr_weights(
            defer_qr,
            core_begin,
            task_count,
            tasks_per_row,
            b_l1,
            weight_input,
            b_engine,
        )
        published_heads = 0
        for task in range(get_block_idx() - core_begin, task_count, task_stride):
            if dsl.const_expr(self.head_pipeline):
                if published_heads >= HEAD_PIPELINE_DEPTH:
                    _sync_ops.cube_sync_block_wait(
                        _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                    )
            row_tile = task // tasks_per_row
            col_tile = task % tasks_per_row
            acc = make_tensor_view(
                c_l0.next_write(), shape=(self.tile_rows, self.tile_columns)
            )
            if dsl.const_expr(self.w_qr_quant_mode == 1):
                self.load_activation_scale_tile(
                    sa_l1,
                    descale_activation,
                    self.tile_rows,
                    self.tile_rows,
                    reduction,
                    row_tile,
                    sa_engine,
                )
                if not self.join_after_prefetch or task != get_block_idx():
                    self.load_weight_descale(
                        sb_l1, descale_weight, reduction, columns, col_tile, sb_engine
                    )
                sa_full = sa_l1.next_read()
                sb_full = sb_l1.next_read()
            for reduction_tile in range(reduction // self.tile_reduction + 1):
                if reduction_tile < reduction // self.tile_reduction:
                    copy(
                        a_l1.next_write(),
                        tile_slice(
                            activation,
                            (self.tile_rows, self.tile_reduction),
                            (row_tile, reduction_tile),
                        ),
                        plan=nd_engine,
                    )
                    self.prefetch_next_projection_weight(
                        defer_qr,
                        task,
                        core_begin,
                        reduction_tile,
                        b_l1,
                        weight_input,
                        col_tile,
                        b_engine,
                    )
                if reduction_tile > 0:
                    a = a_l1.next_read()
                    b = b_l1.next_read()
                    if dsl.const_expr(self.split_l0):
                        for l0_tile in range(self.tile_reduction // self.l0_reduction):
                            scale_tile = (reduction_tile - 1) * (
                                self.tile_reduction // self.l0_reduction
                            ) + l0_tile
                            if dsl.const_expr(self.w_qr_quant_mode == 1):
                                self.load_mx_activation_operand(
                                    a_l0, a, l0_tile, sa_full, scale_tile
                                )
                                self.load_mx_weight_operand(
                                    b_l0, b, l0_tile, sb_full, scale_tile
                                )
                            else:
                                self.load_hif_activation_tile(a_l0, a, l0_tile)
                                self.load_hif_weight_tile(b_l0, b, l0_tile)
                            self.multiply_projection_tile(
                                acc, a_l0, b_l0, scale_tile == 0
                            )
                    else:
                        if dsl.const_expr(self.w_qr_quant_mode == 1):
                            copy(
                                a_l0.next_write(),
                                a,
                                mx_scale=tile_slice(
                                    sa_full,
                                    (
                                        self.tile_rows,
                                        self.tile_reduction // MX_GROUP_ELEMENTS,
                                    ),
                                    (0, reduction_tile - 1),
                                ),
                            )
                            self.load_mx_weight_panel_operand(
                                b_l0, b, sb_full, reduction_tile
                            )
                        else:
                            self.load_hif_operands(a, a_l0, b, b_l0)
                        self.multiply_projection_tile(
                            acc, a_l0, b_l0, reduction_tile == 1
                        )
            copy(
                tile_slice(
                    projection_fp32,
                    (self.tile_rows, self.tile_columns),
                    (row_tile, col_tile),
                ),
                make_tensor_view(
                    c_l0.next_read(), shape=(self.tile_rows, self.tile_columns)
                ),
            )
            if dsl.const_expr(self.head_pipeline):
                cube_sync_block_arrive(_sync_ops.PIPE.FIXPIPE, HEAD_READY_EVENT, mode=2)
                published_heads += 1
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            ctrl = select_cube_saturation(False)
        self.project_shared_wkb(
            core_begin,
            task_count,
            task_stride,
            head_count,
            wkb,
            wkb_reduction,
            output_heads,
            rows,
            c_l0,
            wkb_a_l1,
            input_tokens,
            wkb_load_engine,
            wkb_b_l1,
            a_l0,
            b_l0,
        )
        _sync_ops.cube_sync_all()
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            restore_cube_ctrl(ctrl)

    @jit
    def project_shared_wkb(
        self,
        core_begin,
        task_count,
        task_stride,
        head_count,
        wkb,
        wkb_reduction,
        output_heads,
        rows,
        c_l0,
        wkb_a_l1,
        input_tokens,
        wkb_load_engine,
        wkb_b_l1,
        a_l0,
        b_l0,
    ):
        for task in range(get_block_idx() - core_begin, task_count, task_stride):
            row_tile = task // head_count
            head = task % head_count
            if task + HEAD_PIPELINE_DEPTH * task_stride >= task_count:
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                )
            head_weight = wkb[head, None, None].view((wkb_reduction, KV_ELEMENTS))
            head_output = output_heads[head, None, 0:KV_ELEMENTS]
            valid_rows = min(self.tile_rows, rows - row_tile * self.tile_rows)
            for column_tile in range(KV_ELEMENTS // WKB_C2V_COLUMNS):
                output_tile = tile_slice(
                    head_output,
                    (self.tile_rows, WKB_C2V_COLUMNS),
                    (row_tile, column_tile),
                )
                wkb_acc_slot, wkb_acc = accumulator(c_l0, valid_rows, WKB_C2V_COLUMNS)
                if dsl.const_expr(self.w_qr_quant_mode == 2):
                    copy(
                        make_tensor_view(
                            wkb_a_l1.next_write(), shape=(valid_rows, wkb_reduction)
                        ),
                        tile_slice(
                            input_tokens,
                            (self.tile_rows, wkb_reduction),
                            (row_tile, head),
                        ),
                        plan=wkb_load_engine,
                    )
                    a_full = make_tensor_view(
                        wkb_a_l1.next_read(), shape=(valid_rows, wkb_reduction)
                    )
                    copy(
                        wkb_b_l1.next_write(),
                        tile_slice(
                            head_weight,
                            (wkb_reduction, WKB_C2V_COLUMNS),
                            (0, column_tile),
                        ),
                        plan=wkb_load_engine,
                        l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL,
                    )
                    b_full = wkb_b_l1.next_read()
                    for k_tile in range(wkb_reduction // WKB_C2V_REDUCTION):
                        copy(
                            make_tensor_view(
                                make_tensor_view(
                                    a_l0.next_write(),
                                    dtype=dtypes.bfloat16,
                                    shape=(self.tile_rows, WKB_C2V_REDUCTION),
                                    data_format="nd",
                                ),
                                shape=(valid_rows, WKB_C2V_REDUCTION),
                                data_format="nz",
                            ),
                            tile_slice(
                                a_full, (self.tile_rows, WKB_C2V_REDUCTION), (0, k_tile)
                            ),
                        )
                        copy(
                            make_tensor_view(
                                b_l0.next_write(),
                                dtype=dtypes.bfloat16,
                                shape=(WKB_C2V_REDUCTION, WKB_C2V_COLUMNS),
                                data_format="zn",
                            ),
                            tile_slice(
                                b_full,
                                (WKB_C2V_REDUCTION, WKB_C2V_COLUMNS),
                                (k_tile, 0),
                            ),
                            transpose=True,
                        )
                        self.multiply_wkb_bf16_tile(
                            wkb_acc_slot, a_l0, valid_rows, b_l0, k_tile
                        )
                else:
                    for k_tile in range(wkb_reduction // WKB_C2V_REDUCTION):
                        copy(
                            wkb_a_l1.next_write(),
                            tile_slice(
                                input_tokens,
                                (self.tile_rows, WKB_C2V_REDUCTION),
                                (
                                    row_tile,
                                    head * (wkb_reduction // WKB_C2V_REDUCTION)
                                    + k_tile,
                                ),
                            ),
                            plan=wkb_load_engine,
                        )
                        copy(
                            wkb_b_l1.next_write(),
                            tile_slice(
                                head_weight,
                                (WKB_C2V_REDUCTION, WKB_C2V_COLUMNS),
                                (k_tile, column_tile),
                            ),
                            plan=wkb_load_engine,
                            l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL,
                        )
                        copy(
                            make_tensor_view(
                                make_tensor_view(
                                    a_l0.next_write(),
                                    dtype=dtypes.bfloat16,
                                    shape=(self.tile_rows, WKB_C2V_REDUCTION),
                                    data_format="nd",
                                ),
                                shape=(valid_rows, WKB_C2V_REDUCTION),
                                data_format="nz",
                            ),
                            wkb_a_l1.next_read(),
                        )
                        copy(
                            make_tensor_view(
                                b_l0.next_write(),
                                dtype=dtypes.bfloat16,
                                shape=(WKB_C2V_REDUCTION, WKB_C2V_COLUMNS),
                                data_format="zn",
                            ),
                            wkb_b_l1.next_read(),
                            transpose=True,
                        )
                        self.multiply_wkb_bf16_tile(
                            wkb_acc_slot, a_l0, valid_rows, b_l0, k_tile
                        )
                c_l0.next_read()
                copy(output_tile, wkb_acc)

    @jit
    def allocate_mm34_wkb_buffers(self, wkb, q_nope, rows, q):
        wkb_l1_reduction = WKB_C2V_REDUCTION
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            wkb_l1_reduction = self.nope_width
        wkb_a_l1 = ring_buffer(
            MemLoc.L1, (self.tile_rows, wkb_l1_reduction), dtypes.bfloat16, depth=2
        )
        wkb_b_l1 = ring_buffer(
            MemLoc.L1, (wkb_l1_reduction, WKB_C2V_COLUMNS), dtypes.bfloat16, depth=2
        )
        wkb_load_engine = copy_plan(format_transform="nd2nz")
        head_count = wkb.shape[0]
        wkb_reduction = self.nope_width
        input_tokens = q_nope.view((rows, head_count * wkb_reduction))
        output_heads = permute(q.view((rows, head_count, q.shape[1])), (1, 0, 2))
        return (
            wkb_a_l1,
            wkb_b_l1,
            wkb_load_engine,
            head_count,
            wkb_reduction,
            input_tokens,
            output_heads,
        )

    @jit
    def prefetch_next_projection_weight(
        self,
        defer_qr,
        task,
        core_begin,
        reduction_tile,
        b_l1,
        weight_input,
        col_tile,
        b_engine,
    ):
        self.prefetch_weight_panel(
            defer_qr,
            task,
            core_begin,
            reduction_tile,
            b_l1,
            weight_input,
            col_tile,
            b_engine,
        )

    @jit
    def allocate_projection_weight_ring(self, dtype):
        b_l1 = ring_buffer(
            MemLoc.L1,
            (self.tile_columns, self.tile_reduction),
            dtype,
            depth=2,
            data_format="nz",
            transpose_storage=self.weight_is_nz,
        )
        cube_dtype = dtypes.float8_e4m3fn
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            cube_dtype = dtypes.hifloat8
        return b_l1, cube_dtype

    @jit
    def run_onchip_resident(
        self,
        activation: Tensor,
        weight_input: Tensor,
        descale_activation: Tensor,
        descale_weight: Tensor,
        projection_fp32: Tensor,
        q_nope: Tensor,
        wkb: Tensor,
        q: Tensor,
        rope_handoff,
        k_l1: int,
        core_begin: int = 0,
        core_count: int = 0,
        defer_qr: bool = False,
    ):
        rows = activation.shape[0]
        columns = weight_input.shape[1] if self.weight_is_nz else weight_input.shape[0]
        reduction = activation.shape[1]
        a_l1, b_l1, a_l0, b_l0, c_l0, wqb_prefix, borrow_wkb_slot, cache_half = (
            self.allocate_resident_cube_rings(k_l1)
        )
        nope_local = buffer(
            MemLoc.L1, (128, self.nope_width), dtypes.bfloat16, data_format="nz"
        )
        if dsl.const_expr(borrow_wkb_slot):
            # The inactive WKB slot holds the WQB prefix until the last row tile
            # has read it. Keep the two physical slots independently tracked.
            resident_wkb_slots = ring_buffer(
                MemLoc.L1,
                (self.nope_width * KV_ELEMENTS * BF16_BYTES,),
                dtypes.uint8,
                depth=2,
                data_format="nd",
            )
        else:
            resident_wkb_slots = ring_buffer(
                MemLoc.L1,
                (self.nope_width, KV_ELEMENTS),
                dtypes.bfloat16,
                depth=self.resident_wkb_depth,
                data_format="nz",
            )
        standalone_prefix = None
        if dsl.const_expr(wqb_prefix is not None and not borrow_wkb_slot):
            standalone_prefix = buffer(
                MemLoc.L1, (wqb_prefix.cached_bytes,), dtypes.uint8, data_format="nd"
            )
        wkb_load_engine = copy_plan(format_transform="nd2nz")
        head_count = wkb.shape[0]
        wkb_reduction = self.nope_width
        output_heads = permute(q.view((rows, head_count, q.shape[1])), (1, 0, 2))
        sa_l1, sb_l1, sa_engine, sb_engine = self.make_resident_mx_scale_buffers(
            reduction
        )
        nd_engine = copy_plan(format_transform="nd2nz")
        b_engine = copy_plan(format_transform="nd2nz")
        if dsl.const_expr(self.weight_is_nz):
            b_engine = copy_plan(format_transform="nz_weight")
        tasks_per_row = columns // self.tile_columns
        row_tiles = prefill_tail_row_tiles(rows, WQB_LARGE_HEAD_ROWS)
        cores = get_block_num()
        if core_count > 0:
            cores = core_count
        core = get_block_idx() - core_begin
        task_start, task_stop = prefill_head_task_range(
            core, cores, tasks_per_row, row_tiles
        )
        first_head = task_start // row_tiles
        has_tiles = task_start < task_stop
        self.prime_resident_weights_and_join(
            has_tiles,
            wkb,
            first_head,
            wkb_reduction,
            resident_wkb_slots,
            borrow_wkb_slot,
            wkb_load_engine,
            wqb_prefix,
            weight_input,
            b_engine,
            b_l1,
            k_l1,
            sb_l1,
            descale_weight,
            reduction,
            columns,
            sb_engine,
            defer_qr,
            rope_handoff,
        )
        head_stop = (
            (task_stop + row_tiles - 1) // row_tiles if has_tiles else first_head
        )
        for col_tile in range(first_head, head_stop):
            head_tasks = col_tile * row_tiles
            row_start = max(0, task_start - head_tasks)
            row_stop = min(row_tiles, task_stop - head_tasks)
            resident_wkb, cache_slot, sb_full = self.prepare_resident_head(
                col_tile,
                first_head,
                wkb,
                wkb_reduction,
                resident_wkb_slots,
                wkb_load_engine,
                standalone_prefix,
                borrow_wkb_slot,
                wqb_prefix,
                weight_input,
                cache_half,
                b_l1,
                sb_l1,
                descale_weight,
                reduction,
                columns,
                sb_engine,
            )
            for row_tile in range(row_start, row_stop):
                first_tile = head_tasks + row_tile == task_start
                acc = make_tensor_view(
                    c_l0.next_write(), shape=(128, self.tile_columns)
                )
                self.run_onchip_resident_load_activation_scale_tile(
                    sa_l1, descale_activation, reduction, row_tile, sa_engine
                )
                # The resident Prefill caller always uses MXFP8 descale.
                sa_full = sa_l1.next_read()
                if dsl.const_expr(wqb_prefix is not None):
                    self.run_onchip_resident_prepare_buffers(
                        first_tile,
                        wqb_prefix,
                        activation,
                        row_tile,
                        a_l1,
                        weight_input,
                        col_tile,
                        b_l1,
                    )
                    wqb_prefix.project_wqb(
                        activation,
                        row_tile,
                        weight_input,
                        col_tile,
                        reduction,
                        sa_full,
                        sb_full,
                        acc,
                        128,
                        _MxWqbBuffers(
                            a_l1, b_l1, cache_slot, _CubeOperandRings(a_l0, b_l0)
                        ),
                    )
                else:
                    for reduction_tile in range(reduction // k_l1 + 1):
                        if reduction_tile < reduction // k_l1:
                            if (
                                not self.join_after_prefetch
                                or reduction_tile != 0
                                or first_tile
                            ):
                                copy(
                                    a_l1.next_write(),
                                    tile_slice(
                                        activation,
                                        (128, k_l1),
                                        (row_tile, reduction_tile),
                                    ),
                                    plan=nd_engine,
                                )
                            if dsl.const_expr(self.w_qr_quant_mode == 2):
                                if (
                                    not defer_qr
                                    or not first_tile
                                    or reduction_tile != 0
                                ):
                                    self.copy_resident_activation_panel(
                                        b_l1,
                                        weight_input,
                                        k_l1,
                                        col_tile,
                                        reduction_tile,
                                        b_engine,
                                    )
                            else:
                                if not self.join_after_prefetch or reduction_tile != 0:
                                    self.copy_resident_activation_panel(
                                        b_l1,
                                        weight_input,
                                        k_l1,
                                        col_tile,
                                        reduction_tile,
                                        b_engine,
                                    )
                        if reduction_tile > 0:
                            a = a_l1.next_read()
                            b = b_l1.next_read()
                            if dsl.const_expr(self.split_l0):
                                self.multiply_resident_reduction_tiles(
                                    k_l1,
                                    reduction_tile,
                                    a_l0,
                                    a,
                                    sa_full,
                                    b_l0,
                                    b,
                                    sb_full,
                                    acc,
                                )
                            else:
                                self.load_resident_wqb_operands(
                                    a_l0,
                                    a,
                                    sa_full,
                                    k_l1,
                                    reduction_tile,
                                    b_l0,
                                    b,
                                    sb_full,
                                )
                                self.multiply_projection_tile(
                                    acc, a_l0, b_l0, reduction_tile == 1
                                )
                self.finish_resident_row(
                    c_l0,
                    nope_local,
                    rope_handoff,
                    first_tile,
                    row_tile,
                    col_tile,
                    row_stop,
                    head_stop,
                    a_l1,
                    activation,
                    k_l1,
                    nd_engine,
                    cache_half,
                    wqb_prefix,
                    weight_input,
                    b_l1,
                    b_engine,
                    wkb,
                    wkb_reduction,
                    borrow_wkb_slot,
                    cache_slot,
                    resident_wkb_slots,
                    wkb_load_engine,
                    output_heads,
                    rows,
                    resident_wkb,
                    a_l0,
                    b_l0,
                )
        _sync_ops.cube_sync_all()

    @jit
    def multiply_resident_reduction_tiles(
        self, k_l1, reduction_tile, a_l0, a, sa_full, b_l0, b, sb_full, acc
    ):
        for l0_tile in range(k_l1 // self.l0_reduction):
            scale_tile = (reduction_tile - 1) * (k_l1 // self.l0_reduction) + l0_tile
            if dsl.const_expr(self.w_qr_quant_mode == 1):
                copy(
                    a_l0.next_write(),
                    tile_slice(a, (128, self.l0_reduction), (0, l0_tile)),
                    mx_scale=tile_slice(
                        sa_full,
                        (128, self.l0_reduction // MX_GROUP_ELEMENTS),
                        (0, scale_tile),
                    ),
                )
                self.load_mx_weight_operand(b_l0, b, l0_tile, sb_full, scale_tile)
            else:
                copy(
                    a_l0.next_write(),
                    tile_slice(
                        make_tensor_view(a, dtype=dtypes.hifloat8),
                        (128, self.l0_reduction),
                        (0, l0_tile),
                    ),
                )
                self.load_hif_weight_tile(b_l0, b, l0_tile)
            self.multiply_projection_tile(acc, a_l0, b_l0, scale_tile == 0)

    @jit
    def load_resident_wqb_operands(
        self, a_l0, a, sa_full, k_l1, reduction_tile, b_l0, b, sb_full
    ):
        if dsl.const_expr(self.w_qr_quant_mode == 1):
            copy(
                a_l0.next_write(),
                a,
                mx_scale=tile_slice(
                    sa_full, (128, k_l1 // MX_GROUP_ELEMENTS), (0, reduction_tile - 1)
                ),
            )
            copy(
                make_tensor_view(
                    b_l0.next_write(),
                    shape=(self.tile_columns, self.l0_reduction),
                    data_format="nz",
                ),
                b,
                mx_scale=tile_slice(
                    sb_full,
                    (k_l1 // MX_GROUP_ELEMENTS, self.tile_columns),
                    (reduction_tile - 1, 0),
                ),
            )
        else:
            self.load_hif_operands(a, a_l0, b, b_l0)

    @jit
    def allocate_resident_cube_rings(self, k_l1):
        dtype = dtypes.float8_e4m3fn
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            dtype = dtypes.uint8
        a_l1 = ring_buffer(MemLoc.L1, (128, k_l1), dtype, depth=2, data_format="nz")
        wqb_prefix = self.resident_wqb_prefix
        borrow_wkb_slot = wqb_prefix is not None and self.resident_wkb_depth == 2
        cache_half = wqb_prefix is not None and wqb_prefix.wqb_cache_half_panel
        if dsl.const_expr(cache_half):
            b_l1 = ring_buffer(
                MemLoc.L1,
                (self.tile_columns * k_l1,),
                dtypes.uint8,
                depth=2,
                data_format="nd",
            )
        else:
            b_l1 = ring_buffer(
                MemLoc.L1,
                (self.tile_columns, k_l1),
                dtype,
                depth=2,
                data_format="nz",
                transpose_storage=self.weight_is_nz,
            )
        cube_dtype = dtypes.float8_e4m3fn
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            cube_dtype = dtypes.hifloat8
        a_l0 = ring_buffer(
            MemLoc.L0A, (128, self.l0_reduction), cube_dtype, depth=2, data_format="nz"
        )
        b_l0 = ring_buffer(
            MemLoc.L0B,
            (MM34_SHARED_COLUMNS, self.l0_reduction),
            cube_dtype,
            depth=2,
            data_format="nz",
        )
        c_l0 = ring_buffer(
            MemLoc.L0C, (128, MM34_SHARED_COLUMNS), dtypes.float32, depth=2
        )
        return a_l1, b_l1, a_l0, b_l0, c_l0, wqb_prefix, borrow_wkb_slot, cache_half

    @jit
    def prime_resident_weights_and_join(
        self,
        has_tiles,
        wkb,
        first_head,
        wkb_reduction,
        resident_wkb_slots,
        borrow_wkb_slot,
        wkb_load_engine,
        wqb_prefix,
        weight_input,
        b_engine,
        b_l1,
        k_l1,
        sb_l1,
        descale_weight,
        reduction,
        columns,
        sb_engine,
        defer_qr,
        rope_handoff,
    ):
        if has_tiles:
            fixed_weight = wkb[first_head, None, None].view(
                (wkb_reduction, KV_ELEMENTS)
            )
            initial_wkb = resident_wkb_slots.next_write()
            if dsl.const_expr(borrow_wkb_slot):
                initial_wkb = make_tensor_view(
                    initial_wkb,
                    dtype=dtypes.bfloat16,
                    shape=(self.nope_width, KV_ELEMENTS),
                    data_format="nz",
                )
            copy(
                initial_wkb,
                fixed_weight,
                plan=wkb_load_engine,
                l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL,
            )
        if dsl.const_expr(self.w_qr_quant_mode == 1):
            if dsl.const_expr(self.join_after_prefetch):
                if dsl.const_expr(wqb_prefix is not None):
                    if not has_tiles:
                        wait_qr_for_wqb()
                else:
                    if has_tiles:
                        col_tile = self.prefetch_first_weight_panel(
                            first_head, weight_input, b_engine, b_l1, k_l1
                        )
                        self.load_weight_descale(
                            sb_l1,
                            descale_weight,
                            reduction,
                            columns,
                            col_tile,
                            sb_engine,
                        )
                    wait_qr_for_wqb()
        if defer_qr:
            if has_tiles:
                _first_col = self.prefetch_first_weight_panel(
                    first_head, weight_input, b_engine, b_l1, k_l1
                )
            wait_qr_for_wqb()
        if dsl.const_expr(rope_handoff is not None):
            if not has_tiles:
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2
                )

    @jit
    def prepare_resident_head(
        self,
        col_tile,
        first_head,
        wkb,
        wkb_reduction,
        resident_wkb_slots,
        wkb_load_engine,
        standalone_prefix,
        borrow_wkb_slot,
        wqb_prefix,
        weight_input,
        cache_half,
        b_l1,
        sb_l1,
        descale_weight,
        reduction,
        columns,
        sb_engine,
    ):
        if dsl.const_expr(self.resident_wkb_depth == 1):
            if col_tile != first_head:
                next_weight = wkb[col_tile, None, None].view(
                    (wkb_reduction, KV_ELEMENTS)
                )
                copy(
                    resident_wkb_slots.next_write(),
                    next_weight,
                    plan=wkb_load_engine,
                    l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL,
                )
        resident_wkb = resident_wkb_slots.next_read()
        cache_slot = standalone_prefix
        if dsl.const_expr(borrow_wkb_slot):
            resident_wkb = make_tensor_view(
                resident_wkb,
                dtype=dtypes.bfloat16,
                shape=(self.nope_width, KV_ELEMENTS),
                data_format="nz",
            )
            cache_slot = resident_wkb_slots.next_write()
        if dsl.const_expr(wqb_prefix is not None):
            wqb_prefix.load_wqb_prefix(weight_input, col_tile, cache_slot)
            if dsl.const_expr(self.join_after_prefetch):
                if col_tile == first_head:
                    if dsl.const_expr(cache_half):
                        wqb_prefix.prefetch_wqb_second_half(
                            weight_input, col_tile, b_l1
                        )
                    wait_qr_for_wqb()
        # Keep the WQB weight scale until the next head.
        if dsl.const_expr(self.w_qr_quant_mode == 1):
            load_scale = col_tile != first_head
            if dsl.const_expr(wqb_prefix is not None or not self.join_after_prefetch):
                load_scale = True
            if load_scale:
                self.load_weight_descale(
                    sb_l1, descale_weight, reduction, columns, col_tile, sb_engine
                )
        sb_full = sb_l1.next_read()
        return resident_wkb, cache_slot, sb_full

    @jit
    def finish_resident_row(
        self,
        c_l0,
        nope_local,
        rope_handoff,
        first_tile,
        row_tile,
        col_tile,
        row_stop,
        head_stop,
        a_l1,
        activation,
        k_l1,
        nd_engine,
        cache_half,
        wqb_prefix,
        weight_input,
        b_l1,
        b_engine,
        wkb,
        wkb_reduction,
        borrow_wkb_slot,
        cache_slot,
        resident_wkb_slots,
        wkb_load_engine,
        output_heads,
        rows,
        resident_wkb,
        a_l0,
        b_l0,
    ):
        result = c_l0.next_read()
        _dsl_mem_copy(
            nope_local, result[None, 0 : self.nope_width].convert(dtype=dtypes.bfloat16)
        )
        if dsl.const_expr(rope_handoff is not None):
            rope_src = result[None, self.nope_width : self.tile_columns]
            if first_tile:
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2
                )
            _dsl_mem_copy(rope_handoff.next_write(), rope_src.partition(dim=0))
        if dsl.const_expr(self.join_after_prefetch):
            next_row = row_tile + 1
            next_head = col_tile
            if next_row >= row_stop:
                next_row = 0
                next_head = col_tile + 1
            if next_head < head_stop:
                copy(
                    a_l1.next_write(),
                    tile_slice(activation, (128, k_l1), (next_row, 0)),
                    plan=nd_engine,
                )
                if dsl.const_expr(cache_half):
                    wqb_prefix.prefetch_wqb_second_half(weight_input, next_head, b_l1)
                elif dsl.const_expr(wqb_prefix is None):
                    copy(
                        b_l1.next_write(),
                        weight_tile(
                            weight_input,
                            (self.tile_columns, k_l1),
                            (next_head, 0),
                            self.weight_is_nz,
                        ),
                        plan=b_engine,
                    )
        if dsl.const_expr(self.resident_wkb_depth == 2):
            if row_tile + 1 == row_stop and col_tile + 1 < head_stop:
                future_head = col_tile + 1
                future_weight = wkb[future_head, None, None].view(
                    (wkb_reduction, KV_ELEMENTS)
                )
                if dsl.const_expr(borrow_wkb_slot):
                    future_wkb = make_tensor_view(
                        cache_slot,
                        dtype=dtypes.bfloat16,
                        shape=(self.nope_width, KV_ELEMENTS),
                        data_format="nz",
                    )
                else:
                    future_wkb = resident_wkb_slots.next_write()
                copy(
                    future_wkb,
                    future_weight,
                    plan=wkb_load_engine,
                    l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL,
                )
        head_output = output_heads[col_tile, None, 0:KV_ELEMENTS]
        valid_rows = min(128, rows - row_tile * 128)
        self.run_onchip_wkb(
            nope_local,
            resident_wkb,
            head_output,
            _CubeOperandRings(a_l0, b_l0),
            c_l0,
            row_tile,
            128,
            valid_rows,
        )

    @jit
    def run_onchip_resident_prepare_buffers(
        self,
        first_tile,
        wqb_prefix,
        activation,
        row_tile,
        a_l1,
        weight_input,
        col_tile,
        b_l1,
    ):
        if dsl.const_expr(self.join_after_prefetch):
            if first_tile:
                wqb_prefix.load_wqb_activation(activation, row_tile, 0, a_l1, 128)
        else:
            wqb_prefix.load_wqb_first_panel(
                activation, row_tile, weight_input, col_tile, a_l1, b_l1, 128
            )

    @jit
    def make_resident_mx_scale_buffers(self, reduction):
        max_groups = 2048 // MX_GROUP_ELEMENTS
        groups = max_groups
        if dsl.const_expr(self.weight_is_nz):
            groups = reduction // MX_GROUP_ELEMENTS
            max_groups = (self.reduction or MAX_REDUCTION_ELEMENTS) // MX_GROUP_ELEMENTS
        sa_l1, sb_l1 = mx_scale_rings(
            WQB_LARGE_HEAD_ROWS,
            WQB_LARGE_HEAD_ROWS,
            self.tile_columns,
            groups,
            max_groups,
            self.weight_is_nz,
        )
        sa_engine = copy_plan(format_transform="mx_scale_and")
        sb_engine = copy_plan(format_transform="mx_scale_bdn")
        return sa_l1, sb_l1, sa_engine, sb_engine

    @jit
    def run_onchip_resident_load_activation_scale_tile(
        self, sa_l1, descale_activation, reduction, row_tile, sa_engine
    ):
        if dsl.const_expr(self.w_qr_quant_mode == 1):
            self.load_activation_scale_tile(
                sa_l1, descale_activation, 128, 128, reduction, row_tile, sa_engine
            )

    @jit
    def copy_resident_activation_panel(
        self, b_l1, weight_input, k_l1, col_tile, reduction_tile, b_engine
    ):
        copy(
            b_l1.next_write(),
            weight_tile(
                weight_input,
                (self.tile_columns, k_l1),
                (col_tile, reduction_tile),
                self.weight_is_nz,
            ),
            plan=b_engine,
        )

    @jit
    def run_onchip(
        self,
        activation: Tensor,
        weight_input: Tensor,
        descale_activation: Tensor,
        descale_weight: Tensor,
        _projection_fp32: Tensor,
        q_nope: Tensor,
        wkb: Tensor,
        q: Tensor,
        rope_handoff,
        tile_rows: int,
        core_begin: int = 0,
        core_count: int = 0,
        defer_qr: bool = False,
    ):
        rows = activation.shape[0]
        columns = weight_input.shape[1] if self.weight_is_nz else weight_input.shape[0]
        reduction = activation.shape[1]
        dtype = dtypes.float8_e4m3fn
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            dtype = dtypes.uint8
        a_l1 = _RingBufferView(
            ring_buffer(
                MemLoc.L1,
                (WQB_LARGE_HEAD_ROWS, self.tile_reduction),
                dtype,
                depth=2,
                data_format="nz",
            ),
            (tile_rows, self.tile_reduction),
            dtype,
            "nz",
        )
        b_l1, cube_dtype = self.allocate_projection_weight_ring(dtype)
        a_l0 = _RingBufferView(
            ring_buffer(
                MemLoc.L0A,
                (WQB_LARGE_HEAD_ROWS, self.l0_reduction),
                cube_dtype,
                depth=2,
                data_format="nz",
            ),
            (tile_rows, self.l0_reduction),
            cube_dtype,
            "nz",
        )
        b_l0 = ring_buffer(
            MemLoc.L0B,
            (MM34_SHARED_COLUMNS, self.l0_reduction),
            cube_dtype,
            depth=2,
            data_format="nz",
        )
        c_l0 = ring_buffer(
            MemLoc.L0C,
            (WQB_LARGE_HEAD_ROWS, MM34_SHARED_COLUMNS),
            dtypes.float32,
            depth=2,
        )
        nope_local, wkb_b_l1, wkb_load_engine, wkb_reduction, output_heads = (
            self.allocate_onchip_wkb_buffers(tile_rows, wkb, q, rows)
        )
        if dsl.const_expr(self.w_qr_quant_mode == 1):
            sa_l1, sb_l1, sa_engine, sb_engine = self.make_onchip_mx_scale_buffers(
                reduction, tile_rows
            )
        nd_engine = copy_plan(format_transform="nd2nz")
        b_engine = copy_plan(format_transform="nd2nz")
        if dsl.const_expr(self.weight_is_nz):
            b_engine = copy_plan(format_transform="nz_weight")
        tasks_per_row = columns // self.tile_columns
        task_count = prefill_tail_row_tiles(rows, tile_rows) * tasks_per_row
        task_stride = get_block_num()
        if core_count > 0:
            task_stride = core_count
        if dsl.const_expr(self.w_qr_quant_mode == 1):
            self.prefetch_mx_weights_before_join(
                task_count,
                tasks_per_row,
                b_l1,
                weight_input,
                b_engine,
                sb_l1,
                descale_weight,
                reduction,
                columns,
                sb_engine,
            )
        self.prefetch_deferred_qr_weights(
            defer_qr,
            core_begin,
            task_count,
            tasks_per_row,
            b_l1,
            weight_input,
            b_engine,
        )
        if dsl.const_expr(rope_handoff is not None):
            if get_block_idx() - core_begin >= task_count:
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2
                )
        activation_tile, scale_l0_tile, scale_l1_tile = self.make_onchip_scale_tiles(
            tile_rows
        )
        for task in range(get_block_idx() - core_begin, task_count, task_stride):
            row_tile = task // tasks_per_row
            col_tile = task % tasks_per_row
            acc = make_tensor_view(
                c_l0.next_write(), shape=(tile_rows, self.tile_columns)
            )
            if dsl.const_expr(self.w_qr_quant_mode == 1):
                self.load_activation_scale_tile(
                    sa_l1,
                    descale_activation,
                    tile_rows,
                    WQB_SMALL_HEAD_ROWS,
                    reduction,
                    row_tile,
                    sa_engine,
                )
                if not self.join_after_prefetch or task != get_block_idx():
                    self.load_weight_descale(
                        sb_l1, descale_weight, reduction, columns, col_tile, sb_engine
                    )
                sa_full = sa_l1.next_read()
                sb_full = sb_l1.next_read()
            for reduction_tile in range(reduction // self.tile_reduction + 1):
                if reduction_tile < reduction // self.tile_reduction:
                    copy(
                        a_l1.next_write(),
                        tile_slice(
                            activation,
                            dsl.make_tiler(
                                (tile_rows, self.tile_reduction),
                                alignment=(WQB_SMALL_HEAD_ROWS, self.tile_reduction),
                            ),
                            (row_tile, reduction_tile),
                        ),
                        plan=nd_engine,
                    )
                    self.prefetch_next_projection_weight(
                        defer_qr,
                        task,
                        core_begin,
                        reduction_tile,
                        b_l1,
                        weight_input,
                        col_tile,
                        b_engine,
                    )
                if reduction_tile > 0:
                    a = a_l1.next_read()
                    b = b_l1.next_read()
                    if dsl.const_expr(self.split_l0):
                        for l0_tile in range(self.tile_reduction // self.l0_reduction):
                            scale_tile = (reduction_tile - 1) * (
                                self.tile_reduction // self.l0_reduction
                            ) + l0_tile
                            if dsl.const_expr(self.w_qr_quant_mode == 1):
                                copy(
                                    a_l0.next_write(),
                                    tile_slice(a, activation_tile, (0, l0_tile)),
                                    mx_scale=tile_slice(
                                        sa_full, scale_l0_tile, (0, scale_tile)
                                    ),
                                )
                                self.load_mx_weight_operand(
                                    b_l0, b, l0_tile, sb_full, scale_tile
                                )
                            else:
                                copy(
                                    a_l0.next_write(),
                                    tile_slice(
                                        make_tensor_view(a, dtype=dtypes.hifloat8),
                                        activation_tile,
                                        (0, l0_tile),
                                    ),
                                )
                                self.load_hif_weight_tile(b_l0, b, l0_tile)
                            self.multiply_projection_tile(
                                acc, a_l0, b_l0, scale_tile == 0
                            )
                    else:
                        if dsl.const_expr(self.w_qr_quant_mode == 1):
                            copy(
                                a_l0.next_write(),
                                a,
                                mx_scale=tile_slice(
                                    sa_full, scale_l1_tile, (0, reduction_tile - 1)
                                ),
                            )
                            self.load_mx_weight_panel_operand(
                                b_l0, b, sb_full, reduction_tile
                            )
                        else:
                            self.load_hif_operands(a, a_l0, b, b_l0)
                        self.multiply_projection_tile(
                            acc, a_l0, b_l0, reduction_tile == 1
                        )
            self.store_onchip_projection(
                c_l0,
                tile_rows,
                nope_local,
                rope_handoff,
                task,
                core_begin,
                col_tile,
                wkb,
                wkb_reduction,
                output_heads,
                rows,
                row_tile,
                a_l0,
                b_l0,
                wkb_b_l1,
                wkb_load_engine,
            )
        _sync_ops.cube_sync_all()

    @jit
    def store_onchip_projection(
        self,
        c_l0,
        tile_rows,
        nope_local,
        rope_handoff,
        task,
        core_begin,
        col_tile,
        wkb,
        wkb_reduction,
        output_heads,
        rows,
        row_tile,
        a_l0,
        b_l0,
        wkb_b_l1,
        wkb_load_engine,
    ):
        result = make_tensor_view(
            c_l0.next_read(), shape=(tile_rows, self.tile_columns)
        )
        _dsl_mem_copy(
            nope_local, result[None, 0 : self.nope_width].convert(dtype=dtypes.bfloat16)
        )
        if dsl.const_expr(rope_handoff is not None):
            rope_src = result[None, self.nope_width : self.tile_columns]
            if task == get_block_idx() - core_begin:
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2
                )
            _dsl_mem_copy(rope_handoff.next_write(), rope_src.partition(dim=0))
        head = col_tile
        head_weight = wkb[head, None, None].view((wkb_reduction, KV_ELEMENTS))
        head_output = output_heads[head, None, 0:KV_ELEMENTS]
        valid_rows = min(tile_rows, rows - row_tile * tile_rows)
        self.run_onchip_wkb(
            nope_local,
            head_weight,
            head_output,
            _CubeOperandRings(a_l0, b_l0),
            c_l0,
            row_tile,
            tile_rows,
            valid_rows,
            wkb_b_l1,
            wkb_load_engine,
        )

    @jit
    def allocate_onchip_wkb_buffers(self, tile_rows, wkb, q, rows):
        wkb_l1_reduction = WKB_C2V_REDUCTION
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            wkb_l1_reduction = self.nope_width
        nope_storage = buffer(
            MemLoc.L1,
            (WQB_LARGE_HEAD_ROWS, self.nope_width),
            dtypes.bfloat16,
            data_format="nz",
        )
        nope_local = make_tensor_view(
            nope_storage, shape=(tile_rows, self.nope_width), data_format="nz"
        )
        wkb_b_l1 = ring_buffer(
            MemLoc.L1, (wkb_l1_reduction, WKB_C2V_COLUMNS), dtypes.bfloat16, depth=2
        )
        wkb_load_engine = copy_plan(format_transform="nd2nz")
        head_count = wkb.shape[0]
        wkb_reduction = self.nope_width
        output_heads = permute(q.view((rows, head_count, q.shape[1])), (1, 0, 2))
        return nope_local, wkb_b_l1, wkb_load_engine, wkb_reduction, output_heads

    @jit
    def make_onchip_scale_tiles(self, tile_rows):
        activation_tile = dsl.make_tiler(
            (tile_rows, self.l0_reduction),
            alignment=(WQB_SMALL_HEAD_ROWS, self.l0_reduction),
        )
        scale_l0_groups = self.l0_reduction // MX_GROUP_ELEMENTS
        scale_l1_groups = self.tile_reduction // MX_GROUP_ELEMENTS
        scale_l0_tile = dsl.make_tiler(
            (tile_rows, scale_l0_groups),
            alignment=(WQB_SMALL_HEAD_ROWS, scale_l0_groups),
        )
        scale_l1_tile = dsl.make_tiler(
            (tile_rows, scale_l1_groups),
            alignment=(WQB_SMALL_HEAD_ROWS, scale_l1_groups),
        )
        return activation_tile, scale_l0_tile, scale_l1_tile

    @jit
    def make_onchip_mx_scale_buffers(self, reduction, tile_rows):
        max_groups = MAX_REDUCTION_ELEMENTS // MX_GROUP_ELEMENTS
        groups = max_groups
        if dsl.const_expr(self.weight_is_nz):
            groups = reduction // MX_GROUP_ELEMENTS
            max_groups = (self.reduction or MAX_REDUCTION_ELEMENTS) // MX_GROUP_ELEMENTS
        sa_l1, sb_l1 = mx_scale_rings(
            tile_rows,
            WQB_LARGE_HEAD_ROWS,
            self.tile_columns,
            groups,
            max_groups,
            self.weight_is_nz,
        )
        sa_engine = copy_plan(format_transform="mx_scale_and")
        sb_engine = copy_plan(format_transform="mx_scale_bdn")
        return sa_l1, sb_l1, sa_engine, sb_engine

    @jit
    def run_onchip_wkb(
        self,
        nope_l1,
        weight,
        output,
        operands,
        c_l0,
        row_tile,
        tile_rows,
        valid_rows,
        weight_l1=None,
        weight_plan=None,
    ):
        left, right = self.multiply_onchip_wkb_halves(
            operands,
            c_l0,
            valid_rows,
            tile_rows,
            nope_l1,
            weight,
            weight_l1,
            weight_plan,
        )
        out_tile = dsl.make_tiler(
            (tile_rows, WKB_C2V_COLUMNS),
            alignment=(WQB_SMALL_HEAD_ROWS, WKB_C2V_COLUMNS),
        )
        c_l0.next_read()
        copy(tile_slice(output, out_tile, (row_tile, 0)), left)
        c_l0.next_read()
        copy(tile_slice(output, out_tile, (row_tile, 1)), right)

    @jit
    def multiply_onchip_wkb_halves(
        self,
        operands,
        c_l0,
        valid_rows,
        tile_rows,
        nope_l1,
        weight,
        weight_l1,
        weight_plan,
    ):
        a_l0, b_l0 = operands.activation, operands.weight
        left, _ = accumulator(c_l0, valid_rows, WKB_C2V_COLUMNS)
        right, _ = accumulator(c_l0, valid_rows, WKB_C2V_COLUMNS)
        a_shape = (tile_rows, WKB_C2V_REDUCTION)
        a_tile = dsl.make_tiler(
            a_shape, alignment=(WQB_SMALL_HEAD_ROWS, WKB_C2V_REDUCTION)
        )
        active_shape = (valid_rows, WKB_C2V_REDUCTION)
        for k_tile in range(self.nope_width // WKB_C2V_REDUCTION):
            a_write = make_tensor_view(
                make_tensor_view(
                    a_l0.next_write(),
                    dtype=dtypes.bfloat16,
                    shape=a_shape,
                    data_format="nd",
                ),
                shape=active_shape,
                data_format="nz",
            )
            copy(a_write, tile_slice(nope_l1, a_tile, (0, k_tile)))
            a_read = make_tensor_view(
                make_tensor_view(
                    a_l0.next_read(),
                    dtype=dtypes.bfloat16,
                    shape=a_shape,
                    data_format="nd",
                ),
                shape=active_shape,
                data_format="nz",
            )
            self.multiply_onchip_wkb_part(
                left, a_read, weight, b_l0, k_tile, 0, weight_l1, weight_plan
            )
            self.multiply_onchip_wkb_part(
                right, a_read, weight, b_l0, k_tile, 1, weight_l1, weight_plan
            )
        return left, right

    @jit
    def multiply_onchip_wkb_part(
        self,
        accumulation,
        activation,
        weight,
        b_l0,
        k_tile,
        column_tile,
        weight_l1,
        weight_plan,
    ):
        shape = (WKB_C2V_REDUCTION, WKB_C2V_COLUMNS)
        panel = tile_slice(weight, shape, (k_tile, column_tile))
        if dsl.const_expr(weight_l1 is not None):
            copy(
                weight_l1.next_write(),
                panel,
                plan=weight_plan,
                l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL,
            )
            panel = weight_l1.next_read()
        self.multiply_onchip_wkb_part_prepare_buffers(
            b_l0, shape, panel, accumulation, activation, k_tile
        )

    @jit
    def multiply_onchip_wkb_part_prepare_buffers(
        self, b_l0, shape, panel, accumulation, activation, k_tile
    ):
        copy(
            make_tensor_view(
                b_l0.next_write(), dtype=dtypes.bfloat16, shape=shape, data_format="zn"
            ),
            panel,
            transpose=True,
        )
        matmul(
            accumulation,
            activation,
            make_tensor_view(
                b_l0.next_read(), dtype=dtypes.bfloat16, shape=shape, data_format="zn"
            ),
            init=k_tile == 0,
        )


def scale_width_view(value, groups, capacity, is_a):
    if not capacity:
        return value
    return value[None, 0:groups] if is_a else value[0:groups, None]


def width_view(value, width, dynamic):
    return value[None, 0:width] if dynamic else value


def width_tile(width, dynamic, alignment):
    return (
        dsl.make_tiler((1, width), alignment=(1, alignment)) if dynamic else (1, width)
    )


@jit
def maximum_scratch_view(scratch, width):
    return scratch.view((scratch.shape[0] * scratch.shape[1] // width, width))


@jit
def normalize_fp32_row(
    values,
    normalized,
    norm_weight_buffer,
    width,
    norm_eps,
    post_norm_scale,
    inplace=False,
):
    with vf(mode="simd"):
        mask = rr.full_mask()
        rr.vmem_bar("vst_vld")
        denominator = row_rms_denominator(values, width, float(width), norm_eps, mask)
        for offset in range(0, width, VECTOR_FLOAT_ELEMENTS):
            value = rr.vdiv(
                rr.vload(values, offset), denominator, mask=mask, precision_mode=True
            )
            value = rr.vmul(value, rr.vload(norm_weight_buffer, offset), mask=mask)
            value = rr.vmuls(value, post_norm_scale, mask=mask)
            rr.vstore(normalized, offset, value, mask)
        if dsl.const_expr(inplace):
            rr.vmem_bar("vst_vld")


class _Normalize:
    @jit
    def update_maximum_and_nan(
        self, row_maximum, norm_value, norm_mask, row_nan, one, zero
    ):
        row_maximum = rr.vmax(
            row_maximum, rr.vabs(norm_value, mask=norm_mask), mask=norm_mask
        )
        row_nan = rr.vmax(
            row_nan,
            rr.vselect(
                one, zero, cond_mask=rr.vne(norm_value, norm_value, mask=norm_mask)
            ),
            mask=norm_mask,
        )
        return row_maximum, row_nan

    @jit
    def reduce_maximum_and_nan(self, scale_mask, reduction):
        rr.vmem_bar("vst_vld")
        maximum = rr.vdup(
            rr.vreduce_max(rr.vload(reduction, 0), mask=scale_mask), mask=scale_mask
        )
        has_nan = rr.vdup(
            rr.vreduce_max(rr.vload(reduction, VECTOR_FLOAT_ELEMENTS), mask=scale_mask),
            mask=scale_mask,
        )
        return maximum, has_nan

    @jit
    def merge_partial_row(
        self, input_rows, incoming_rows, partial_view, row, partial_rows
    ):
        copy(
            input_rows.next_write(), tile_slice(partial_view, (1, self.width), (row, 0))
        )
        copy(
            incoming_rows.next_write(),
            tile_slice(partial_view, (1, self.width), (partial_rows + row, 0)),
        )
        values = input_rows.next_read()
        incoming = incoming_rows.next_read()
        with vf(mode="simd"):
            merge_mask = rr.full_mask()
            for offset in range(0, self.width, VECTOR_FLOAT_ELEMENTS):
                merged = rr.vadd(
                    rr.vload(values, offset),
                    rr.vload(incoming, offset),
                    mask=merge_mask,
                )
                rr.vstore(values, offset, merged, merge_mask)
            rr.vmem_bar("vst_vld")
        return values

    def __init__(
        self,
        width,
        w_qr_quant_mode,
        partial_bm=0,
        hif_resident_rows=HIF_QR_RESIDENT_ROWS,
        dynamic_width=False,
    ):
        self.width = width
        self.dynamic_width = dynamic_width
        self.w_qr_quant_mode = w_qr_quant_mode
        self.partial_bm = partial_bm
        self.hif_resident_rows = hif_resident_rows
        self.compact_mx_staging = False
        self.maximum = _GlobalMaximum(width)

    @jit
    def run_hif_quantized(
        self,
        projection_fp32: Tensor,
        norm_weight: Tensor,
        descale_activation: Tensor,
        descale_weight: Tensor,
        qr: Tensor,
        descale_qr: Tensor,
        norm_eps: float,
        post_norm_scale: float,
        max_scratch: Tensor,
        distributed: bool = False,
    ):
        # The caller's resident/distributed/fallback branches are exclusive.
        # Give each branch its own 0.8 allocation epoch.
        onchip_rewind(reset_sync_id=False)
        resident_rows = self.hif_resident_rows
        worker = 0
        worker_count = 1
        if dsl.const_expr(distributed):
            resident_rows = HIF_QR_ROWS_PER_VECTOR
            worker = get_block_idx() * VECTOR_SUBBLOCKS + get_subblock_id()
            worker_count = get_block_num() * VECTOR_SUBBLOCKS
        input_rows = ring_buffer(MemLoc.UB, (1, self.width), dtypes.float32, depth=2)
        if dsl.const_expr(self.partial_bm > 0):
            incoming_rows = ring_buffer(
                MemLoc.UB, (1, self.width), dtypes.float32, depth=2
            )
            partial_rows = (
                (qr.shape[0] + self.partial_bm - 1) // self.partial_bm * self.partial_bm
            )
            partial_view = projection_fp32.view((2 * partial_rows, self.width))
        normalized_rows = buffer(MemLoc.UB, (resident_rows, self.width), dtypes.float32)
        norm_weight_buffer = buffer(MemLoc.UB, (1, self.width), dtypes.float32)
        weight_scale_buffer = buffer(MemLoc.UB, (1, self.width), dtypes.float32)
        reduction = buffer(MemLoc.UB, (2 * VECTOR_FLOAT_ELEMENTS,), dtypes.float32)
        scalar = buffer(MemLoc.UB, (1,), dtypes.float32)
        encoded_rows = ring_buffer(MemLoc.UB, (1, self.width), dtypes.uint8, depth=2)
        copy(norm_weight_buffer, norm_weight)
        copy(weight_scale_buffer, tile_slice(descale_weight, (1, self.width), (0, 0)))
        activation_scale = descale_activation[0]
        with vf(mode="simd"):
            initial_mask = rr.full_mask()
            initial_zero = rr.vdups(0.0, dtypes.float32, mask=initial_mask)
            rr.vstore(reduction, 0, initial_zero, initial_mask)
            rr.vstore(reduction, VECTOR_FLOAT_ELEMENTS, initial_zero, initial_mask)
        for row in range(worker, qr.shape[0], worker_count):
            if dsl.const_expr(self.partial_bm > 0):
                values = self.merge_partial_row(
                    input_rows, incoming_rows, partial_view, row, partial_rows
                )
            else:
                copy(
                    input_rows.next_write(),
                    tile_slice(projection_fp32, (1, self.width), (row, 0)),
                )
                values = input_rows.next_read()
            normalized = tile_slice(
                normalized_rows, (1, self.width), ((row - worker) // worker_count, 0)
            )
            self.normalize_hif_input_rows(
                values,
                weight_scale_buffer,
                activation_scale,
                norm_eps,
                reduction,
                norm_weight_buffer,
                post_norm_scale,
                normalized,
            )
        if dsl.const_expr(not distributed):
            with vf(mode="simd"):
                scale_mask = rr.full_mask()
                maximum, has_nan = self.reduce_maximum_and_nan(scale_mask, reduction)
                scale_value = rr.vdiv(
                    maximum,
                    rr.vdups(HIF8_MAX_VALUE, dtypes.float32, mask=scale_mask),
                    mask=scale_mask,
                    precision_mode=True,
                )
                nan_value = rr.vreinterpret(
                    rr.vdups(2143289344, dtypes.uint32, mask=scale_mask), dtypes.float32
                )
                scale_value = rr.vselect(
                    nan_value,
                    scale_value,
                    cond_mask=rr.vgts(has_nan, 0.0, mask=scale_mask),
                )
                rr.vstore_first(scalar, 0, scale_value)
        if dsl.const_expr(distributed):
            partial, partials = self.prepare_normalization_partials(max_scratch)
            with vf(mode="simd"):
                partial_mask = rr.update_mask(MAXIMUM_PARTIAL_ELEMENTS, elem_bits=32)[0]
                full_mask = rr.full_mask()
                rr.vstore(
                    partial,
                    0,
                    rr.vdups(0.0, dtypes.float32, mask=partial_mask),
                    partial_mask,
                )
                maximum, has_nan = self.reduce_maximum_and_nan(full_mask, reduction)
                rr.vstore_first(partial, 0, maximum)
                rr.vstore_first(partial, 1, has_nan)
            copy(
                tile_slice(partials, (1, MAXIMUM_PARTIAL_ELEMENTS), (worker, 0)),
                partial,
            )
            # All workers, including empty ones, publish before reduction.
            # Do not rewind: normalized_rows remains live across this join.
            mix_join()
            self.maximum.reduce_partials(
                max_scratch,
                scalar,
                worker_count,
                self.width // MAXIMUM_PARTIAL_ELEMENTS,
            )
        if worker == 0:
            copy(descale_qr, scalar)
        for row in range(worker, qr.shape[0], worker_count):
            quant_input = tile_slice(
                normalized_rows, (1, self.width), ((row - worker) // worker_count, 0)
            )
            self.encode_hif_quantized_rows(encoded_rows, scalar, quant_input)
            copy(tile_slice(qr, (1, self.width), (row, 0)), encoded_rows.next_read())

    @jit
    def normalize_hif_input_rows(
        self,
        values,
        weight_scale_buffer,
        activation_scale,
        norm_eps,
        reduction,
        norm_weight_buffer,
        post_norm_scale,
        normalized,
    ):
        with vf(mode="simd"):
            norm_mask = rr.full_mask()
            squared_sum = rr.vdups(0.0, dtypes.float32, mask=norm_mask)
            for offset in range(0, self.width, VECTOR_FLOAT_ELEMENTS):
                raw_value = rr.vload(values, offset)
                raw_value = rr.vmul(
                    raw_value, rr.vload(weight_scale_buffer, offset), mask=norm_mask
                )
                raw_value = rr.vmuls(raw_value, activation_scale, mask=norm_mask)
                rr.vstore(values, offset, raw_value, norm_mask)
                squared_sum = rr.vadd(
                    squared_sum,
                    rr.vreduce_sum(
                        rr.vmul(raw_value, raw_value, mask=norm_mask), mask=norm_mask
                    ),
                    mask=norm_mask,
                )
            rr.vmem_bar("vst_vld")
            total = rr.vdup(squared_sum, mask=norm_mask)
            mean_square = rr.vdiv(
                total,
                rr.vdups(float(self.width), dtypes.float32, mask=norm_mask),
                mask=norm_mask,
                precision_mode=True,
            )
            norm_denominator = rr.vsqrt(
                rr.vadds(mean_square, norm_eps, mask=norm_mask), mask=norm_mask
            )
            row_maximum = rr.vload(reduction, 0)
            row_nan = rr.vload(reduction, VECTOR_FLOAT_ELEMENTS)
            one = rr.vdups(1.0, dtypes.float32, mask=norm_mask)
            zero = rr.vdups(0.0, dtypes.float32, mask=norm_mask)
            for offset in range(0, self.width, VECTOR_FLOAT_ELEMENTS):
                norm_value = rr.vdiv(
                    rr.vload(values, offset),
                    norm_denominator,
                    mask=norm_mask,
                    precision_mode=True,
                )
                norm_value = rr.vmul(
                    norm_value, rr.vload(norm_weight_buffer, offset), mask=norm_mask
                )
                norm_value = rr.vmuls(norm_value, post_norm_scale, mask=norm_mask)
                rr.vstore(normalized, offset, norm_value, norm_mask)
                row_maximum, row_nan = self.update_maximum_and_nan(
                    row_maximum, norm_value, norm_mask, row_nan, one, zero
                )
            rr.vstore(reduction, 0, row_maximum, norm_mask)
            rr.vstore(reduction, VECTOR_FLOAT_ELEMENTS, row_nan, norm_mask)

    @jit
    def encode_hif_quantized_rows(self, encoded_rows, scalar, quant_input):
        payload = encoded_rows.next_write()
        with vf(mode="simd"):
            quant_mask = rr.full_mask()
            rr.vmem_bar("vst_vld")
            qr_descale_value = rr.vload_broadcast(scalar, 0)
            zero_scale = rr.veqs(qr_descale_value, 0.0, mask=quant_mask)
            quant_denominator = rr.vselect(
                rr.vdups(1.0, dtypes.float32, mask=quant_mask),
                qr_descale_value,
                cond_mask=zero_scale,
            )
            for offset in range(0, self.width, VECTOR_FLOAT_ELEMENTS):
                quant_value = rr.vdiv(
                    rr.vload(quant_input, offset),
                    quant_denominator,
                    mask=quant_mask,
                    precision_mode=True,
                )
                quant_value = rr.vselect(
                    rr.vdups(0.0, dtypes.float32, mask=quant_mask),
                    quant_value,
                    cond_mask=zero_scale,
                )
                encoded = quantize_cast(quant_value, quant_mask, True)
                rr.vstore_pack(
                    payload,
                    offset,
                    rr.vreinterpret(encoded, dtypes.float8_e4m3fn),
                    quant_mask,
                    pack_mode=rr.PackMode.B32_TO_B8,
                )

    @jit
    def prepare_normalization_partials(self, max_scratch):
        partials = max_scratch.view(
            (
                max_scratch.shape[0] * max_scratch.shape[1] // MAXIMUM_PARTIAL_ELEMENTS,
                MAXIMUM_PARTIAL_ELEMENTS,
            )
        )
        partial = buffer(MemLoc.UB, (1, MAXIMUM_PARTIAL_ELEMENTS), dtypes.float32)
        return partial, partials

    @jit
    def run(
        self,
        projection_fp32: Tensor,
        norm_weight: Tensor,
        descale_activation: Tensor,
        descale_weight: Tensor,
        normalized_fp32: Tensor,
        norm_eps: float,
        post_norm_scale: float,
        max_scratch: Tensor,
        collect_max: bool = False,
    ):
        onchip_rewind(reset_sync_id=False)
        input_rows = ring_buffer(MemLoc.UB, (1, self.width), dtypes.float32, depth=2)
        output_rows = ring_buffer(MemLoc.UB, (1, self.width), dtypes.float32, depth=2)
        norm_weight_buffer = buffer(MemLoc.UB, (1, self.width), dtypes.float32)
        copy(norm_weight_buffer, norm_weight)
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            weight_scale_buf = buffer(MemLoc.UB, (1, self.width), dtypes.float32)
            copy(weight_scale_buf, tile_slice(descale_weight, (1, self.width), (0, 0)))
            activation_scale = descale_activation[0]
        worker = get_block_idx() * VECTOR_SUBBLOCKS + get_subblock_id()
        worker_count = get_block_num() * VECTOR_SUBBLOCKS
        reduction = norm_weight_buffer
        if dsl.const_expr(collect_max):
            reduction = buffer(MemLoc.UB, (2 * VECTOR_FLOAT_ELEMENTS,), dtypes.float32)
            with vf(mode="simd"):
                initial_mask = rr.full_mask()
                initial_zero = rr.vdups(0.0, dtypes.float32, mask=initial_mask)
                rr.vstore(reduction, 0, initial_zero, initial_mask)
                rr.vstore(reduction, VECTOR_FLOAT_ELEMENTS, initial_zero, initial_mask)
        if dsl.const_expr(self.partial_bm > 0):
            incoming_rows = ring_buffer(
                MemLoc.UB, (1, self.width), dtypes.float32, depth=2
            )
            partial_rows = (
                (normalized_fp32.shape[0] + self.partial_bm - 1)
                // self.partial_bm
                * self.partial_bm
            )
            partial_view = projection_fp32.view((2 * partial_rows, self.width))
        for row in range(worker, normalized_fp32.shape[0], worker_count):
            if dsl.const_expr(self.partial_bm > 0):
                values = self.merge_partial_row(
                    input_rows, incoming_rows, partial_view, row, partial_rows
                )
            else:
                copy(
                    input_rows.next_write(),
                    tile_slice(projection_fp32, (1, self.width), (row, 0)),
                )
                values = input_rows.next_read()
            normalized = output_rows.next_write()
            if dsl.const_expr(self.w_qr_quant_mode == 2):
                with vf(mode="simd"):
                    mask = rr.full_mask()
                    for offset in range(0, self.width, VECTOR_FLOAT_ELEMENTS):
                        value = rr.vload(values, offset)
                        value = rr.vmul(
                            value, rr.vload(weight_scale_buf, offset), mask=mask
                        )
                        value = rr.vmuls(value, activation_scale, mask=mask)
                        rr.vstore(values, offset, value, mask)
            self.run_normalize_fp32_row(
                values,
                normalized,
                norm_weight_buffer,
                norm_eps,
                post_norm_scale,
                collect_max,
                reduction,
            )
            copy(
                tile_slice(normalized_fp32, (1, self.width), (row, 0)),
                output_rows.next_read(),
            )
        if dsl.const_expr(collect_max):
            partial, partials = self.prepare_normalization_partials(max_scratch)
            with vf(mode="simd"):
                final_mask = rr.full_mask()
                partial_mask = rr.update_mask(MAXIMUM_PARTIAL_ELEMENTS, elem_bits=32)[0]
                rr.vstore(
                    partial,
                    0,
                    rr.vdups(0.0, dtypes.float32, mask=partial_mask),
                    partial_mask,
                )
                maximum, has_nan = self.reduce_maximum_and_nan(final_mask, reduction)
                rr.vstore_first(partial, 0, maximum)
                rr.vstore_first(partial, 1, has_nan)
            copy(
                tile_slice(partials, (1, MAXIMUM_PARTIAL_ELEMENTS), (worker, 0)),
                partial,
            )

    @jit
    def run_normalize_fp32_row(
        self,
        values,
        normalized,
        norm_weight_buffer,
        norm_eps,
        post_norm_scale,
        collect_max,
        reduction,
    ):
        normalize_fp32_row(
            values,
            normalized,
            norm_weight_buffer,
            self.width,
            norm_eps,
            post_norm_scale,
        )
        if dsl.const_expr(collect_max):
            with vf(mode="simd"):
                maximum_mask = rr.full_mask()
                rr.vmem_bar("vst_vld")
                row_maximum = rr.vload(reduction, 0)
                row_nan = rr.vload(reduction, VECTOR_FLOAT_ELEMENTS)
                one = rr.vdups(1.0, dtypes.float32, mask=maximum_mask)
                zero = rr.vdups(0.0, dtypes.float32, mask=maximum_mask)
                for offset in range(0, self.width, VECTOR_FLOAT_ELEMENTS):
                    norm_value = rr.vload(normalized, offset)
                    row_maximum, row_nan = self.update_maximum_and_nan(
                        row_maximum, norm_value, maximum_mask, row_nan, one, zero
                    )
                rr.vstore(reduction, 0, row_maximum, maximum_mask)
                rr.vstore(reduction, VECTOR_FLOAT_ELEMENTS, row_nan, maximum_mask)

    @jit
    def run_mx_quantized(
        self,
        projection_fp32: Tensor,
        norm_weight: Tensor,
        qr: Tensor,
        descale_qr: Tensor,
        norm_eps: float,
        post_norm_scale: float,
    ):
        width = self.width
        width_fp32 = float(self.width)
        if dsl.const_expr(self.dynamic_width):
            width = norm_weight.shape[1]
            width_fp32 = dtypes.float32(width)
        group_count = width // MX_GROUP_ELEMENTS
        padded_groups = (
            (group_count + VECTOR_FLOAT_ELEMENTS - 1)
            // VECTOR_FLOAT_ELEMENTS
            * VECTOR_FLOAT_ELEMENTS
        )
        input_rows = ring_buffer(MemLoc.UB, (1, self.width), dtypes.float32, depth=2)
        if dsl.const_expr(self.partial_bm > 0):
            merged_rows = ring_buffer(
                MemLoc.UB, (1, self.width), dtypes.float32, depth=2
            )
            incoming_rows = ring_buffer(
                MemLoc.UB, (1, self.width), dtypes.float32, depth=2
            )
            partial_rows = (
                (qr.shape[0] + self.partial_bm - 1) // self.partial_bm * self.partial_bm
            )
            partial_view = projection_fp32.view((2 * partial_rows, width))
        exponent_buffer, norm_weight_buffer, normalized_rows, output_rows, scales = (
            self.run_mx_quantized_prepare_exponent_buffer()
        )
        copy(width_view(norm_weight_buffer, width, self.dynamic_width), norm_weight)
        worker = get_block_idx() * VECTOR_SUBBLOCKS + get_subblock_id()
        worker_count = get_block_num() * VECTOR_SUBBLOCKS
        for row in range(worker, qr.shape[0], worker_count):
            if dsl.const_expr(self.partial_bm > 0):
                copy(
                    width_view(merged_rows.next_write(), width, self.dynamic_width),
                    tile_slice(
                        partial_view,
                        width_tile(width, self.dynamic_width, 64),
                        (row, 0),
                    ),
                )
                copy(
                    width_view(incoming_rows.next_write(), width, self.dynamic_width),
                    tile_slice(
                        partial_view,
                        width_tile(width, self.dynamic_width, 64),
                        (partial_rows + row, 0),
                    ),
                )
                merged_row = merged_rows.next_read()
                incoming_row = incoming_rows.next_read()
                with vf(mode="simd"):
                    merge_mask = rr.full_mask()
                    for offset in range(0, width, VECTOR_FLOAT_ELEMENTS):
                        merged = rr.vadd(
                            rr.vload(merged_row, offset),
                            rr.vload(incoming_row, offset),
                            mask=merge_mask,
                        )
                        rr.vstore(merged_row, offset, merged, merge_mask)
                values = merged_row
            else:
                copy(
                    width_view(input_rows.next_write(), width, self.dynamic_width),
                    tile_slice(
                        projection_fp32,
                        width_tile(width, self.dynamic_width, 64),
                        (row, 0),
                    ),
                )
                values = input_rows.next_read()
            self.normalize_mx_row_values(
                normalized_rows,
                values,
                width,
                width_fp32,
                norm_eps,
                norm_weight_buffer,
                post_norm_scale,
            )
            normalized_values = normalized_rows.next_read()
            payload = output_rows.next_write()
            scale = scales.next_write()
            self.encode_mx_groups(
                group_count, normalized_values, exponent_buffer, payload
            )
            with vf(mode="simd"):
                rr.vmem_bar("vst_vld")
                for offset in range(0, padded_groups, VECTOR_FLOAT_ELEMENTS):
                    mask = rr.update_mask(
                        min(VECTOR_FLOAT_ELEMENTS, group_count - offset), elem_bits=32
                    )[0]
                    rr.vstore_pack(
                        scale,
                        offset,
                        rr.vload(exponent_buffer, offset),
                        mask,
                        pack_mode=rr.PackMode.B32_TO_B8,
                    )
            copy(
                tile_slice(qr, width_tile(width, self.dynamic_width, 64), (row, 0)),
                output_rows.next_read(),
            )
            copy(
                tile_slice(
                    descale_qr,
                    width_tile(group_count, self.dynamic_width, 16),
                    (row, 0),
                ),
                scales.next_read(),
            )

    @jit
    def encode_mx_groups(
        self, group_count, normalized_values, exponent_buffer, payload
    ):
        with vf(mode="simd"):
            rr.vmem_bar("vst_vld")
            mask = rr.update_mask(MX_GROUP_ELEMENTS, elem_bits=32)[0]
            zero = rr.vdups(0.0, dtypes.float32, mask=mask)
            nan = rr.vreinterpret(
                rr.vdups(2143289344, dtypes.uint32, mask=mask), dtypes.float32
            )
            for group in range(group_count):
                if dsl.const_expr(self.compact_mx_staging):
                    rounded = rr.vload_unpack(
                        normalized_values,
                        group * MX_GROUP_ELEMENTS,
                        unpack_mode=rr.UnpackMode.UNPACK2,
                    )
                    value = rr.vcast(rounded, dtypes.float32, mask=mask)
                else:
                    value = rr.vload(normalized_values, group * MX_GROUP_ELEMENTS)
                    # Local SAT+ROUND semantics; vcast saturation changes kernel CTRL.
                    value = rr.vselect(
                        value, zero, cond_mask=rr.veq(value, value, mask=mask)
                    )
                    value = rr.vmins(
                        rr.vmaxs(value, -BF16_MAX_VALUE, mask=mask),
                        BF16_MAX_VALUE,
                        mask=mask,
                    )
                    rounded = rr.vcast(
                        value,
                        dtypes.bfloat16,
                        mask=mask,
                        rounding=rr.RoundingMode.RNA,
                        reg_layout=RegLayout.ZERO,
                    )
                    value = rr.vcast(rounded, dtypes.float32, mask=mask)
                bits = rr.vreinterpret(value, dtypes.uint32)
                field = rr.vbitwise_and(
                    rr.vshr(bits, FP32_EXPONENT_SHIFT, mask=mask),
                    rr.vdups(FP32_EXPONENT_MASK, dtypes.uint32, mask=mask),
                    mask=mask,
                )
                field = rr.vdup(
                    rr.vreduce_max(rr.vreinterpret(field, dtypes.int32), mask=mask),
                    mask=mask,
                )
                if dsl.const_expr(self.compact_mx_staging):
                    raw_field = rr.vmaxs(
                        rr.vadds(field, -E4M3_EXPONENT_HEADROOM, mask=mask),
                        0,
                        mask=mask,
                    )
                    special = rr.veqs(field, 255, mask=mask)
                    inverse_field = rr.vsub(
                        rr.vdups(254, dtypes.int32, mask=mask), raw_field, mask=mask
                    )
                    inverse = rr.vreinterpret(
                        rr.vshl(inverse_field, FP32_EXPONENT_SHIFT, mask=mask),
                        dtypes.float32,
                    )
                    inverse = rr.vselect(
                        zero, inverse, cond_mask=rr.veqs(field, 0, mask=mask)
                    )
                    inverse = rr.vselect(nan, inverse, cond_mask=special)
                    raw_field = rr.vselect(
                        rr.vdups(255, dtypes.int32, mask=mask),
                        raw_field,
                        cond_mask=special,
                    )
                    raw = rr.vreinterpret(raw_field, dtypes.uint32)
                else:
                    field_fp = rr.vcast(field, dtypes.float32, mask=mask)
                    raw_fp = rr.vmins(
                        rr.vmaxs(
                            rr.vadds(field_fp, -E4M3_EXPONENT_HEADROOM, mask=mask),
                            0.0,
                            mask=mask,
                        ),
                        254.0,
                        mask=mask,
                    )
                    special = rr.veqs(field_fp, 255.0, mask=mask)
                    zero_exponent = rr.veqs(field_fp, 0.0, mask=mask)
                    inverse_field = rr.vreinterpret(
                        rr.vcast(
                            rr.vsub(
                                rr.vdups(254.0, dtypes.float32, mask=mask),
                                raw_fp,
                                mask=mask,
                            ),
                            dtypes.int32,
                            mask=mask,
                        ),
                        dtypes.uint32,
                    )
                    inverse = rr.vreinterpret(
                        rr.vshl(inverse_field, FP32_EXPONENT_SHIFT, mask=mask),
                        dtypes.float32,
                    )
                    inverse = rr.vselect(zero, inverse, cond_mask=zero_exponent)
                    inverse = rr.vselect(nan, inverse, cond_mask=special)
                    raw_fp = rr.vselect(zero, raw_fp, cond_mask=zero_exponent)
                    raw_fp = rr.vselect(
                        rr.vdups(255.0, dtypes.float32, mask=mask),
                        raw_fp,
                        cond_mask=special,
                    )
                    raw = rr.vreinterpret(
                        rr.vcast(raw_fp, dtypes.int32, mask=mask), dtypes.uint32
                    )
                rr.vstore_first(exponent_buffer, group, raw)
                quant_value = rr.vmul(value, inverse, mask=mask)
                rounded = rr.vcast(
                    quant_value,
                    dtypes.bfloat16,
                    mask=mask,
                    rounding=rr.RoundingMode.RN,
                    reg_layout=RegLayout.ZERO,
                )
                quant_value = rr.vcast(rounded, dtypes.float32, mask=mask)
                encoded = quantize_cast(quant_value, mask, False, mx_group=True)
                rr.vstore_pack(
                    payload,
                    group * MX_GROUP_ELEMENTS,
                    encoded,
                    mask,
                    pack_mode=rr.PackMode.B32_TO_B8,
                )

    @jit
    def normalize_mx_row_values(
        self,
        normalized_rows,
        values,
        width,
        width_fp32,
        norm_eps,
        norm_weight_buffer,
        post_norm_scale,
    ):
        normalized = normalized_rows.next_write()
        with vf(mode="simd"):
            mask = rr.full_mask()
            rr.vmem_bar("vst_vld")
            denominator = row_rms_denominator(values, width, width_fp32, norm_eps, mask)
            for offset in range(0, width, VECTOR_FLOAT_ELEMENTS):
                value = rr.vdiv(
                    rr.vload(values, offset),
                    denominator,
                    mask=mask,
                    precision_mode=True,
                )
                value = rr.vmul(value, rr.vload(norm_weight_buffer, offset), mask=mask)
                value = rr.vmuls(value, post_norm_scale, mask=mask)
                if dsl.const_expr(self.compact_mx_staging):
                    # Move the existing BF16 rounding before the temporary store.
                    # Each 64-lane round covers two 32-element MX groups.
                    rounded = rr.vcast(
                        bf16_sat_input(value, mask),
                        dtypes.bfloat16,
                        mask=mask,
                        rounding=rr.RoundingMode.RNA,
                        reg_layout=RegLayout.ZERO,
                    )
                    rr.vstore_pack(
                        normalized,
                        offset,
                        rounded,
                        mask,
                        pack_mode=rr.PackMode.B32_TO_B16,
                    )
                else:
                    rr.vstore(normalized, offset, value, mask)

    @jit
    def run_mx_quantized_prepare_exponent_buffer(self):
        normalized_dtype = (
            dtypes.bfloat16 if self.compact_mx_staging else dtypes.float32
        )
        normalized_rows = ring_buffer(
            MemLoc.UB,
            (1, self.width),
            normalized_dtype,
            depth=2,
            capacity=(1, self.width + VECTOR_FLOAT_ELEMENTS),
        )
        output_rows = ring_buffer(
            MemLoc.UB, (1, self.width), dtypes.float8_e4m3fn, depth=2
        )
        scales = ring_buffer(
            MemLoc.UB, (1, self.width // MX_GROUP_ELEMENTS), dtypes.float8_e8m0, depth=2
        )
        norm_weight_buffer = buffer(MemLoc.UB, (1, self.width), dtypes.float32)
        exponent_buffer = buffer(
            MemLoc.UB,
            (
                (
                    (self.width // MX_GROUP_ELEMENTS + VECTOR_FLOAT_ELEMENTS - 1)
                    // VECTOR_FLOAT_ELEMENTS
                    * VECTOR_FLOAT_ELEMENTS
                ),
            ),
            dtypes.uint32,
        )
        return exponent_buffer, norm_weight_buffer, normalized_rows, output_rows, scales


class _Float32Storage:
    dtype = dtypes.float32

    @jit
    def load(self, values, offset):
        return rr.vload(values, offset)


class _Bfloat16Storage:
    dtype = dtypes.bfloat16

    @jit
    def load(self, values, offset):
        return rr.vcast(
            rr.vload_unpack(values, offset, unpack_mode=rr.UnpackMode.UNPACK2),
            dtypes.float32,
            mask=rr.full_mask(),
        )


class _GlobalMaximum:
    @jit
    def accumulate_row_maximum(self, values, reduction):
        with vf(mode="simd"):
            row_mask = rr.full_mask()
            rr.vmem_bar("vst_vld")
            row_maximum = rr.vload(reduction, 0)
            row_nan = rr.vload(reduction, VECTOR_FLOAT_ELEMENTS)
            row_one = rr.vdups(1.0, dtypes.float32, mask=row_mask)
            row_zero = rr.vdups(0.0, dtypes.float32, mask=row_mask)
            for offset in range(0, self.width, VECTOR_FLOAT_ELEMENTS):
                row_value = self.storage.load(values, offset)
                row_maximum = rr.vmax(
                    row_maximum, rr.vabs(row_value, mask=row_mask), mask=row_mask
                )
                row_nan_value = rr.vselect(
                    row_one,
                    row_zero,
                    cond_mask=rr.vne(row_value, row_value, mask=row_mask),
                )
                row_nan = rr.vmax(row_nan, row_nan_value, mask=row_mask)
            rr.vstore(reduction, 0, row_maximum, row_mask)
            rr.vstore(reduction, VECTOR_FLOAT_ELEMENTS, row_nan, row_mask)

    @jit
    def store_global_descale(self, final_maximum, final_mask, final_nan, scalar):
        final_scale = rr.vdiv(
            final_maximum,
            rr.vdups(HIF8_MAX_VALUE, dtypes.float32, mask=final_mask),
            mask=final_mask,
            precision_mode=True,
        )
        nan_value = rr.vreinterpret(
            rr.vdups(2143289344, dtypes.uint32, mask=final_mask), dtypes.float32
        )
        final_scale = rr.vselect(
            nan_value, final_scale, cond_mask=rr.vgts(final_nan, 0.0, mask=final_mask)
        )
        rr.vstore_first(scalar, 0, final_scale)
        return final_scale, nan_value

    def __init__(self, width, storage=None):
        self.width = width
        self.storage = storage if storage is not None else _Float32Storage()

    @jit
    def run(self, source_values: Tensor, descale_output: Tensor):
        input_rows = ring_buffer(
            MemLoc.UB, (1, self.width), self.storage.dtype, depth=2
        )
        reduction = buffer(MemLoc.UB, (2 * VECTOR_FLOAT_ELEMENTS,), dtypes.float32)
        scalar = buffer(MemLoc.UB, (1,), dtypes.float32)
        with vf(mode="simd"):
            init_mask = rr.full_mask()
            init_zero = rr.vdups(0.0, dtypes.float32, mask=init_mask)
            rr.vstore(reduction, 0, init_zero, init_mask)
            rr.vstore(reduction, VECTOR_FLOAT_ELEMENTS, init_zero, init_mask)
        self.run_accumulate_row_maximum(source_values, input_rows, reduction, scalar)
        copy(descale_output, scalar)

    @jit
    def run_accumulate_row_maximum(self, source_values, input_rows, reduction, scalar):
        for row in range(source_values.shape[0]):
            copy(
                input_rows.next_write(),
                tile_slice(source_values, (1, self.width), (row, 0)),
            )
            values = input_rows.next_read()
            self.accumulate_row_maximum(values, reduction)
        with vf(mode="simd"):
            final_mask = rr.full_mask()
            rr.vmem_bar("vst_vld")
            final_maximum = rr.vdup(
                rr.vreduce_max(rr.vload(reduction, 0), mask=final_mask), mask=final_mask
            )
            final_nan = rr.vdup(
                rr.vreduce_max(
                    rr.vload(reduction, VECTOR_FLOAT_ELEMENTS), mask=final_mask
                ),
                mask=final_mask,
            )
            final_scale, nan_value = self.store_global_descale(
                final_maximum, final_mask, final_nan, scalar
            )

    @jit
    def run_parallel(
        self,
        source_values: Tensor,
        descale_output: Tensor,
        scratch_fp32: Tensor,
        partial_capacity: int,
    ):
        worker = get_block_idx() * VECTOR_SUBBLOCKS + get_subblock_id()
        partial_count = get_block_num() * VECTOR_SUBBLOCKS
        if partial_count > source_values.shape[0]:
            partial_count = source_values.shape[0]
        if partial_count > partial_capacity:
            partial_count = partial_capacity
        partials = _maximum_partial_tiles(scratch_fp32)
        input_rows = ring_buffer(
            MemLoc.UB, (1, self.width), self.storage.dtype, depth=2
        )
        reduction = buffer(MemLoc.UB, (2 * VECTOR_FLOAT_ELEMENTS,), dtypes.float32)
        partial = buffer(MemLoc.UB, (1, MAXIMUM_PARTIAL_ELEMENTS), dtypes.float32)
        if worker < partial_count:
            self.accumulate_parallel_maximum(
                reduction, worker, source_values, partial_count, input_rows, partial
            )
            copy(
                tile_slice(partials, (1, MAXIMUM_PARTIAL_ELEMENTS), (worker, 0)),
                partial,
            )
        # Every active Vector publishes a disjoint 32-byte slot.  QA Matmul
        # storage is reused only after all QA normalization readers finish.
        mix_join()
        onchip_rewind()
        self.finish_partials(
            scratch_fp32, descale_output, partial_count, partial_capacity
        )

    @jit
    def accumulate_parallel_maximum(
        self, reduction, worker, source_values, partial_count, input_rows, partial
    ):
        with vf(mode="simd"):
            init_mask = rr.full_mask()
            init_zero = rr.vdups(0.0, dtypes.float32, mask=init_mask)
            rr.vstore(reduction, 0, init_zero, init_mask)
            rr.vstore(reduction, VECTOR_FLOAT_ELEMENTS, init_zero, init_mask)
        for row in range(worker, source_values.shape[0], partial_count):
            copy(
                input_rows.next_write(),
                tile_slice(source_values, (1, self.width), (row, 0)),
            )
            values = input_rows.next_read()
            self.accumulate_row_maximum(values, reduction)
        with vf(mode="simd"):
            reduce_mask = rr.full_mask()
            partial_mask = rr.update_mask(MAXIMUM_PARTIAL_ELEMENTS, elem_bits=32)[0]
            rr.vstore(
                partial,
                0,
                rr.vdups(0.0, dtypes.float32, mask=partial_mask),
                partial_mask,
            )
            rr.vmem_bar("vst_vld")
            partial_maximum = rr.vdup(
                rr.vreduce_max(rr.vload(reduction, 0), mask=reduce_mask),
                mask=reduce_mask,
            )
            partial_nan = rr.vdup(
                rr.vreduce_max(
                    rr.vload(reduction, VECTOR_FLOAT_ELEMENTS), mask=reduce_mask
                ),
                mask=reduce_mask,
            )
            rr.vstore_first(partial, 0, partial_maximum)
            rr.vstore_first(partial, 1, partial_nan)

    @jit
    def finish_partials(
        self,
        scratch_fp32: Tensor,
        descale_output: Tensor,
        partial_count: int,
        partial_capacity: int,
    ):
        worker = get_block_idx() * VECTOR_SUBBLOCKS + get_subblock_id()
        if worker == 0:
            scalar = buffer(MemLoc.UB, (1,), dtypes.float32)
            self.reduce_partials(scratch_fp32, scalar, partial_count, partial_capacity)
            copy(descale_output, scalar)

    @jit
    def reduce_partials(
        self,
        scratch_fp32: Tensor,
        scalar: Tensor,
        partial_count: int,
        partial_capacity: int,
    ):
        partials = _maximum_partial_tiles(scratch_fp32)
        inputs = buffer(
            MemLoc.UB,
            (partial_count, MAXIMUM_PARTIAL_ELEMENTS),
            dtypes.float32,
            capacity=(partial_capacity, MAXIMUM_PARTIAL_ELEMENTS),
        )
        self.reduce_partial_maximum(inputs, partials, partial_count, scalar)

    @jit
    def reduce_partial_maximum(self, inputs, partials, partial_count, scalar):
        copy(
            inputs,
            tile_slice(
                partials,
                dsl.make_tiler(
                    (partial_count, MAXIMUM_PARTIAL_ELEMENTS),
                    alignment=(1, MAXIMUM_PARTIAL_ELEMENTS),
                ),
                (0, 0),
            ),
        )
        with vf(mode="simd"):
            final_mask = rr.full_mask()
            final_maximum = rr.vdups(0.0, dtypes.float32, mask=final_mask)
            final_nan = rr.vdups(0.0, dtypes.float32, mask=final_mask)
            for partial_index in range(partial_count):
                final_maximum = rr.vmax(
                    final_maximum,
                    rr.vload_broadcast(
                        inputs, partial_index * MAXIMUM_PARTIAL_ELEMENTS
                    ),
                    mask=final_mask,
                )
                final_nan = rr.vmax(
                    final_nan,
                    rr.vload_broadcast(
                        inputs, partial_index * MAXIMUM_PARTIAL_ELEMENTS + 1
                    ),
                    mask=final_mask,
                )
            scale, nan_value = self.store_global_descale(
                final_maximum, final_mask, final_nan, scalar
            )


@jit
def _maximum_partial_tiles(scratch_fp32):
    partials = scratch_fp32.view(
        (
            scratch_fp32.shape[0] * scratch_fp32.shape[1] // MAXIMUM_PARTIAL_ELEMENTS,
            MAXIMUM_PARTIAL_ELEMENTS,
        )
    )
    return partials


class _Hif8Quantize:
    def __init__(self, width, precision_mode=True, storage=None):
        self.width = width
        self.precision_mode = precision_mode
        self.storage = storage if storage is not None else _Float32Storage()

    @jit
    def run(
        self, source_values: Tensor, quantized_values: Tensor, descale_output: Tensor
    ):
        scalar = buffer(MemLoc.UB, (1,), dtypes.float32)
        copy(scalar, descale_output)
        self.run_with_scale(source_values, quantized_values, scalar)

    @jit
    def run_with_scale(
        self, source_values: Tensor, quantized_values: Tensor, scalar: Tensor
    ):
        input_rows = ring_buffer(
            MemLoc.UB, (1, self.width), self.storage.dtype, depth=2
        )
        output_rows = ring_buffer(MemLoc.UB, (1, self.width), dtypes.uint8, depth=2)
        worker = get_block_idx() * VECTOR_SUBBLOCKS + get_subblock_id()
        worker_count = get_block_num() * VECTOR_SUBBLOCKS
        for row in range(worker, source_values.shape[0], worker_count):
            copy(
                input_rows.next_write(),
                tile_slice(source_values, (1, self.width), (row, 0)),
            )
            self.encode_hif_rows_with_scale(input_rows, output_rows, scalar)
            copy(
                tile_slice(quantized_values, (1, self.width), (row, 0)),
                output_rows.next_read(),
            )

    @jit
    def encode_hif_rows_with_scale(self, input_rows, output_rows, scalar):
        values = input_rows.next_read()
        payload = output_rows.next_write()
        with vf(mode="simd"):
            mask = rr.full_mask()
            rr.vmem_bar("vst_vld")
            scale = rr.vload_broadcast(scalar, 0)
            zero_scale = rr.veqs(scale, 0.0, mask=mask)
            denominator = rr.vselect(
                rr.vdups(1.0, dtypes.float32, mask=mask), scale, cond_mask=zero_scale
            )
            for offset in range(0, self.width, VECTOR_FLOAT_ELEMENTS):
                value = rr.vdiv(
                    self.storage.load(values, offset),
                    denominator,
                    mask=mask,
                    precision_mode=self.precision_mode,
                )
                value = rr.vselect(
                    rr.vdups(0.0, dtypes.float32, mask=mask),
                    value,
                    cond_mask=zero_scale,
                )
                encoded = quantize_cast(value, mask, True)
                rr.vstore_pack(
                    payload,
                    offset,
                    rr.vreinterpret(encoded, dtypes.float8_e4m3fn),
                    mask,
                    pack_mode=rr.PackMode.B32_TO_B8,
                )


@jit
def bf16_sat_input(value, mask):
    zero = rr.vdups(0.0, dtypes.float32, mask=mask)
    value = rr.vselect(value, zero, cond_mask=rr.veq(value, value, mask=mask))
    return rr.vmins(
        rr.vmaxs(value, -BF16_MAX_VALUE, mask=mask), BF16_MAX_VALUE, mask=mask
    )


@jit
def rope_row(
    rope_fp32, offset, rope_sin, rope_cos, rope_bf16, rope_mode, cache_sat=False
):
    if rope_mode == 0:
        with vf(mode="simd"):
            mask = rr.full_mask()
            value = rr.vload(rope_fp32, offset)
            encoded = rr.vcast(
                value,
                dtypes.bfloat16,
                mask=mask,
                rounding=rr.RoundingMode.RN,
                saturate=cache_sat,
                reg_layout=RegLayout.ZERO,
            )
            rr.vstore_pack(
                rope_bf16, 0, encoded, mask, pack_mode=rr.PackMode.B32_TO_B16
            )
    else:
        rope_row_prepare_buffers(
            rope_mode, rope_fp32, offset, rope_sin, rope_cos, cache_sat, rope_bf16
        )


@jit
def rope_row_prepare_buffers(
    rope_mode, rope_fp32, offset, rope_sin, rope_cos, cache_sat, rope_bf16
):
    even_step = 1
    odd_start = VECTOR_FLOAT_ELEMENTS // 2
    if rope_mode == 1:
        even_step = 2
        odd_start = 1
    with vf(mode="simd"):
        full = rr.full_mask()
        half = rr.update_mask(VECTOR_FLOAT_ELEMENTS // 2, elem_bits=32)[0]
        values = rr.vload(rope_fp32, offset)
        positions = rr.varange(0, dtypes.uint32)
        first_idx = rr.vmuls(positions, even_step, mask=full)
        second_idx = rr.vadds(first_idx, odd_start, mask=full)
        first = rr.vgather_reg(values, first_idx)
        second = rr.vgather_reg(values, second_idx)
        sin_values = rr.vcast(
            rr.vload_unpack(rope_sin, 0, unpack_mode=rr.UnpackMode.UNPACK2),
            dtypes.float32,
            mask=full,
        )
        cos_values = rr.vcast(
            rr.vload_unpack(rope_cos, 0, unpack_mode=rr.UnpackMode.UNPACK2),
            dtypes.float32,
            mask=full,
        )
        upper_idx = rr.vadds(positions, VECTOR_FLOAT_ELEMENTS // 2, mask=full)
        sin_upper = rr.vgather_reg(sin_values, upper_idx)
        cos_upper = rr.vgather_reg(cos_values, upper_idx)
        lower = rr.vsub(
            rr.vmul(first, cos_values, mask=half),
            rr.vmul(second, sin_values, mask=half),
            mask=half,
        )
        upper = rr.vadd(
            rr.vmul(first, sin_upper, mask=half),
            rr.vmul(second, cos_upper, mask=half),
            mask=half,
        )
        lower_bf16 = rr.vcast(
            lower,
            dtypes.bfloat16,
            mask=half,
            rounding=rr.RoundingMode.RN,
            saturate=cache_sat,
            reg_layout=RegLayout.ZERO,
        )
        upper_bf16 = rr.vcast(
            upper,
            dtypes.bfloat16,
            mask=half,
            rounding=rr.RoundingMode.RN,
            saturate=cache_sat,
            reg_layout=RegLayout.ZERO,
        )
        rr.vstore_pack(rope_bf16, 0, lower_bf16, half, pack_mode=rr.PackMode.B32_TO_B16)
        rr.vstore_pack(
            rope_bf16,
            VECTOR_FLOAT_ELEMENTS // 2,
            upper_bf16,
            half,
            pack_mode=rr.PackMode.B32_TO_B16,
        )


@jit
def rope_group(
    rope_mode: int,
    values: Tensor,
    rope_sin: Tensor,
    rope_cos: Tensor,
    output: Tensor,
    nope_output: Tensor,
    vector_rows: int,
    packed_nope: bool,
    valid_rows: int,
    head_group: int,
    nope_width: int,
    rope_width: int,
):
    width = nope_width + rope_width
    columns = head_group * width
    rope_columns = head_group * rope_width
    nope_columns = head_group * nope_width
    fractal_lanes = FRACTAL_BYTES // BF16_BYTES
    even_step = 1
    odd_start = VECTOR_FLOAT_ELEMENTS // 2
    if rope_mode == 1:
        even_step = 2
        odd_start = 1
    if rope_mode == 0:
        with vf(mode="simd"):
            full = rr.full_mask()
            if dsl.const_expr(packed_nope):
                packed_mask, zero = zero_packed_nope_tail(
                    nope_output, valid_rows, vector_rows, nope_columns, fractal_lanes
                )
            for row in range(valid_rows):
                for head in range(head_group):
                    for offset in range(0, nope_width, VECTOR_FLOAT_ELEMENTS):
                        nope_value, nope_encoded = load_bf16_encoded(
                            values, row * columns + head * width + offset, full
                        )
                        if dsl.const_expr(packed_nope):
                            _packed = store_packed_nope(
                                nope_encoded,
                                nope_output,
                                packed_mask,
                                vector_rows,
                                fractal_lanes,
                                row,
                                offset,
                                head,
                                nope_width,
                            )
                        else:
                            rr.vstore_pack(
                                nope_output,
                                row * nope_columns + head * nope_width + offset,
                                nope_encoded,
                                full,
                                pack_mode=rr.PackMode.B32_TO_B16,
                            )
                    __encoded = store_bf16_rounded_zero_layout(
                        output,
                        row * rope_columns + head * rope_width,
                        rr.vload(values, row * columns + head * width + nope_width),
                        full,
                        full,
                    )
    else:
        with vf(mode="simd"):
            full = rr.full_mask()
            half = rr.update_mask(VECTOR_FLOAT_ELEMENTS // 2, elem_bits=32)[0]
            positions = rr.varange(0, dtypes.uint32)
            first_idx = rr.vmuls(positions, even_step, mask=full)
            second_idx = rr.vadds(first_idx, odd_start, mask=full)
            upper_idx = rr.vadds(positions, VECTOR_FLOAT_ELEMENTS // 2, mask=full)
            if dsl.const_expr(packed_nope):
                packed_mask, zero = zero_packed_nope_tail(
                    nope_output, valid_rows, vector_rows, nope_columns, fractal_lanes
                )
            for row in range(valid_rows):
                sin_row = rr.vcast(
                    rr.vload_unpack(
                        rope_sin, row * rope_width, unpack_mode=rr.UnpackMode.UNPACK2
                    ),
                    dtypes.float32,
                    mask=full,
                )
                cos_row = rr.vcast(
                    rr.vload_unpack(
                        rope_cos, row * rope_width, unpack_mode=rr.UnpackMode.UNPACK2
                    ),
                    dtypes.float32,
                    mask=full,
                )
                sin_upper = rr.vgather_reg(sin_row, upper_idx)
                cos_upper = rr.vgather_reg(cos_row, upper_idx)
                for head in range(head_group):
                    for offset in range(0, nope_width, VECTOR_FLOAT_ELEMENTS):
                        nope_value, nope_encoded = load_bf16_encoded(
                            values, row * columns + head * width + offset, full
                        )
                        if dsl.const_expr(packed_nope):
                            _packed = store_packed_nope(
                                nope_encoded,
                                nope_output,
                                packed_mask,
                                vector_rows,
                                fractal_lanes,
                                row,
                                offset,
                                head,
                                nope_width,
                            )
                        else:
                            rr.vstore_pack(
                                nope_output,
                                row * nope_columns + head * nope_width + offset,
                                nope_encoded,
                                full,
                                pack_mode=rr.PackMode.B32_TO_B16,
                            )
                    value = rr.vload(values, row * columns + head * width + nope_width)
                    first = rr.vgather_reg(value, first_idx)
                    second = rr.vgather_reg(value, second_idx)
                    lower = rr.vsub(
                        rr.vmul(first, cos_row, mask=half),
                        rr.vmul(second, sin_row, mask=half),
                        mask=half,
                    )
                    upper = rr.vadd(
                        rr.vmul(first, sin_upper, mask=half),
                        rr.vmul(second, cos_upper, mask=half),
                        mask=half,
                    )
                    lower_bf16 = rr.vcast(
                        lower,
                        dtypes.bfloat16,
                        mask=half,
                        rounding=rr.RoundingMode.RN,
                        reg_layout=RegLayout.ZERO,
                    )
                    upper_bf16 = rr.vcast(
                        upper,
                        dtypes.bfloat16,
                        mask=half,
                        rounding=rr.RoundingMode.RN,
                        reg_layout=RegLayout.ZERO,
                    )
                    rr.vstore_pack(
                        output,
                        row * rope_columns + head * rope_width,
                        lower_bf16,
                        half,
                        pack_mode=rr.PackMode.B32_TO_B16,
                    )
                    rr.vstore_pack(
                        output,
                        row * rope_columns
                        + head * rope_width
                        + VECTOR_FLOAT_ELEMENTS // 2,
                        upper_bf16,
                        half,
                        pack_mode=rr.PackMode.B32_TO_B16,
                    )


class _QueryPrepare:
    @jit
    def rotate_mx_rows(
        self, values, width, sin_buffer, cos_buffer, rope_values, rope_mode, valid_rows
    ):
        for row in range(valid_rows):
            rope_row(
                values,
                row * width + self.Dn,
                tile_slice(sin_buffer, (1, self.Dr), (row, 0)),
                tile_slice(cos_buffer, (1, self.Dr), (row, 0)),
                tile_slice(rope_values, (1, self.Dr), (row, 0)),
                rope_mode,
            )

    def __init__(self, N, Dn, Dr, w_qr_quant_mode, mx_token_batch_rows=1):
        self.batch_heads = w_qr_quant_mode == 1 and N % 8 == 0
        self.Dn = Dn
        self.Dr = Dr
        self.w_qr_quant_mode = w_qr_quant_mode
        self.mx_token_batch_rows = mx_token_batch_rows

    @jit
    def run(
        self,
        heads: int,
        rope_mode: int,
        wqb_matmul_fp32: Tensor,
        descale_qr: Tensor,
        descale_wqb: Tensor,
        rope_sin: Tensor,
        rope_cos: Tensor,
        q_nope_bf16: Tensor,
        q_rope_bf16: Tensor,
        selected_head: int = -1,
        token_begin: int = 0,
        token_end: int = -1,
        token_step: int = 1,
        selected_tile: bool = False,
        resident_head: bool = False,
        cast_nope: bool = True,
        apply_rope: bool = True,
    ):
        if dsl.const_expr(
            self.w_qr_quant_mode == 1 and self.batch_heads and not selected_tile
        ):
            self.run_mx_batch8(
                heads,
                rope_mode,
                wqb_matmul_fp32,
                rope_sin,
                rope_cos,
                q_nope_bf16,
                q_rope_bf16,
            )
            return
        width = self.Dn + self.Dr
        rows = wqb_matmul_fp32.shape[0]
        input_rows = ring_buffer(MemLoc.UB, (1, width), dtypes.float32, depth=2)
        if dsl.const_expr(cast_nope):
            nope_rows = ring_buffer(MemLoc.UB, (1, self.Dn), dtypes.bfloat16, depth=2)
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            if dsl.const_expr(resident_head):
                head_scales = buffer(MemLoc.UB, (1, width), dtypes.float32)
                copy(
                    head_scales, tile_slice(descale_wqb, (1, width), (0, selected_head))
                )
            else:
                descale_wqb_rows = ring_buffer(
                    MemLoc.UB, (1, width), dtypes.float32, depth=2
                )
            activation_scale = descale_qr[0]
        if dsl.const_expr(self.Dr != 0 and apply_rope):
            rope_rows = ring_buffer(MemLoc.UB, (1, self.Dr), dtypes.bfloat16, depth=2)
            rope_sin_buffer = buffer(MemLoc.UB, (1, self.Dr), dtypes.bfloat16)
            rope_cos_buffer = buffer(MemLoc.UB, (1, self.Dr), dtypes.bfloat16)
            if dsl.const_expr(self.w_qr_quant_mode == 2):
                scaled_rope = buffer(MemLoc.UB, (1, self.Dr), dtypes.float32)
        task_begin, task_end, task_step = self.query_task_range(
            rows, heads, selected_head, token_begin, token_end, token_step
        )
        for task in range(task_begin, task_end, task_step):
            row = task // heads
            head = task % heads
            copy(
                input_rows.next_write(),
                tile_slice(wqb_matmul_fp32, (1, width), (row, head)),
            )
            values = input_rows.next_read()
            if dsl.const_expr(self.w_qr_quant_mode == 2):
                if dsl.const_expr(resident_head):
                    channel_scales = head_scales
                else:
                    copy(
                        descale_wqb_rows.next_write(),
                        tile_slice(descale_wqb, (1, width), (0, head)),
                    )
                    channel_scales = descale_wqb_rows.next_read()
            if dsl.const_expr(cast_nope):
                nope_values = nope_rows.next_write()
                if dsl.const_expr(self.w_qr_quant_mode == 2):
                    with vf(mode="simd"):
                        mask = rr.full_mask()
                        for offset in range(0, self.Dn, VECTOR_FLOAT_ELEMENTS):
                            value = rr.vmul(
                                rr.vload(values, offset),
                                rr.vload(channel_scales, offset),
                                mask=mask,
                            )
                            value = rr.vmuls(value, activation_scale, mask=mask)
                            __encoded = store_bf16_rounded_zero_layout(
                                nope_values, offset, value, mask, mask
                            )
                else:
                    self.cast_query_nope_lanes(nope_values, values)
                copy(
                    tile_slice(q_nope_bf16, (1, self.Dn), (task, 0)),
                    nope_rows.next_read(),
                )
            if dsl.const_expr(self.Dr != 0 and apply_rope):
                sin_values = rope_sin_buffer
                cos_values = rope_cos_buffer
                if rope_mode != 0:
                    if dsl.const_expr(resident_head):
                        sin_values = tile_slice(rope_sin, (1, self.Dr), (row, 0))
                        cos_values = tile_slice(rope_cos, (1, self.Dr), (row, 0))
                    else:
                        copy(
                            rope_sin_buffer,
                            tile_slice(rope_sin, (1, self.Dr), (row, 0)),
                        )
                        copy(
                            rope_cos_buffer,
                            tile_slice(rope_cos, (1, self.Dr), (row, 0)),
                        )
                rope_values = rope_rows.next_write()
                if dsl.const_expr(self.w_qr_quant_mode == 2):
                    with vf(mode="simd"):
                        mask = rr.full_mask()
                        value = rr.vmul(
                            rr.vload(values, self.Dn),
                            rr.vload(channel_scales, self.Dn),
                            mask=mask,
                        )
                        value = rr.vmuls(value, activation_scale, mask=mask)
                        rr.vstore(scaled_rope, 0, value, mask)
                    rope_row(
                        scaled_rope, 0, sin_values, cos_values, rope_values, rope_mode
                    )
                else:
                    rope_row(
                        values, self.Dn, sin_values, cos_values, rope_values, rope_mode
                    )
                copy(
                    tile_slice(q_rope_bf16, (1, self.Dr), (task, 0)),
                    rope_rows.next_read(),
                )

    @jit
    def cast_query_nope_lanes(self, nope_values, values):
        with vf(mode="simd"):
            mask = rr.full_mask()
            for offset in range(0, self.Dn, VECTOR_FLOAT_ELEMENTS):
                __encoded = store_bf16_rounded_zero_layout(
                    nope_values, offset, rr.vload(values, offset), mask, mask
                )

    @jit
    def query_task_range(
        self, rows, heads, selected_head, token_begin, token_end, token_step
    ):
        worker = get_block_idx() * VECTOR_SUBBLOCKS + get_subblock_id()
        worker_count = get_block_num() * VECTOR_SUBBLOCKS
        task_count = rows * heads
        tasks_per_worker = (task_count + worker_count - 1) // worker_count
        task_begin = worker * tasks_per_worker
        task_end = task_begin + tasks_per_worker
        if task_end > task_count:
            task_end = task_count
        task_step = 1
        if selected_head >= 0:
            task_begin = token_begin * heads + selected_head
            task_end = task_count
            if token_end >= 0:
                task_end = token_end * heads + selected_head
            task_step = heads * token_step
        return task_begin, task_end, task_step

    @jit
    def prepare_wkb_tile(
        self,
        heads: int,
        rope_mode: int,
        wqb_matmul_fp32: Tensor,
        descale_qr: Tensor,
        descale_wqb: Tensor,
        rope_sin: Tensor,
        rope_cos: Tensor,
        q_nope_bf16: Tensor,
        q_rope_bf16: Tensor,
        task: int,
        tile_rows: int,
    ):
        token_start = task // heads * tile_rows
        token_stop = min(token_start + tile_rows, wqb_matmul_fp32.shape[0])
        token_middle = token_start + (token_stop - token_start) // VECTOR_SUBBLOCKS
        token_begin = token_start
        token_end = token_middle
        if get_subblock_id() == 1:
            token_begin = token_middle
            token_end = token_stop
        if dsl.const_expr(
            self.w_qr_quant_mode == 2 and tile_rows % HIF_PREPARE_BATCH_ROWS == 0
        ):
            self.run_hif_token_batch(
                heads,
                rope_mode,
                wqb_matmul_fp32,
                descale_qr,
                descale_wqb,
                rope_sin,
                rope_cos,
                q_nope_bf16,
                q_rope_bf16,
                task % heads,
                token_start,
                token_stop,
            )
        elif dsl.const_expr(self.mx_token_batch_rows > 1):
            self.run_mx_token_batch(
                heads,
                rope_mode,
                wqb_matmul_fp32,
                rope_sin,
                rope_cos,
                q_nope_bf16,
                q_rope_bf16,
                task % heads,
                token_start,
                token_stop,
            )
        else:
            if token_begin < token_end:
                self.run(
                    heads,
                    rope_mode,
                    wqb_matmul_fp32,
                    descale_qr,
                    descale_wqb,
                    rope_sin,
                    rope_cos,
                    q_nope_bf16,
                    q_rope_bf16,
                    selected_head=task % heads,
                    token_begin=token_begin,
                    token_end=token_end,
                    selected_tile=True,
                )
        # Both Vector roles publish, including an empty tail partition.
        vec_sync_block_arrive(_sync_ops.PIPE.MTE3, PREPARE_READY_EVENT, mode=2)

    @jit
    def cast_hif_nope(
        self, values, head_scales, activation_scale, nope_values, rows, scalar_scale
    ):
        width = self.Dn + self.Dr
        with vf(mode="simd"):
            mask = rr.full_mask()
            for row in range(rows):
                for offset in range(0, self.Dn, VECTOR_FLOAT_ELEMENTS):
                    value = rr.vmul(
                        rr.vload(values, row * width + offset),
                        rr.vload(head_scales, offset),
                        mask=mask,
                    )
                    if dsl.const_expr(scalar_scale):
                        value = rr.vmuls(value, activation_scale, mask=mask)
                    else:
                        value = rr.vmul(
                            value, rr.vload_broadcast(activation_scale, 0), mask=mask
                        )
                    __encoded = store_bf16_rounded_zero_layout(
                        nope_values, row * self.Dn + offset, value, mask, mask
                    )

    @jit
    def scale_hif_rope(
        self, values, head_scales, activation_scale, scaled_rope, rows, scalar_scale
    ):
        width = self.Dn + self.Dr
        with vf(mode="simd"):
            mask = rr.full_mask()
            for row in range(rows):
                value = rr.vmul(
                    rr.vload(values, row * width + self.Dn),
                    rr.vload(head_scales, self.Dn),
                    mask=mask,
                )
                if dsl.const_expr(scalar_scale):
                    value = rr.vmuls(value, activation_scale, mask=mask)
                else:
                    value = rr.vmul(
                        value, rr.vload_broadcast(activation_scale, 0), mask=mask
                    )
                rr.vstore(scaled_rope, row * self.Dr, value, mask)

    @jit
    def run_hif_prepare(
        self,
        heads: int,
        wqb_matmul_fp32: Tensor,
        descale_qr: Tensor,
        descale_wqb: Tensor,
        rope,
        q_nope_bf16: Tensor,
        q: Tensor,
        tile_rows: int,
        packed_output: bool = True,
        c_to_v=None,
    ):
        rope_mode = rope.mode
        rope_sin, rope_cos = rope.sin, rope.cos
        if dsl.const_expr(c_to_v is not None):
            rows = q_nope_bf16.shape[0] // heads
        else:
            rows = wqb_matmul_fp32.shape[0]
        row_tiles = prefill_tail_row_tiles(rows, tile_rows)
        vector_rows = tile_rows // VECTOR_SUBBLOCKS
        width = self.Dn + self.Dr
        gm_values = None
        if dsl.const_expr(c_to_v is None):
            gm_values = buffer(MemLoc.UB, (vector_rows, width), dtypes.float32)
        head_scales = buffer(MemLoc.UB, (1, width), dtypes.float32)
        nope_values = buffer(MemLoc.UB, (vector_rows, self.Dn), dtypes.bfloat16)
        nope_tokens = q_nope_bf16.view((rows, heads * self.Dn))
        activation_scale = buffer(MemLoc.UB, (1,), dtypes.float32)
        if dsl.const_expr(self.Dr != 0):
            sin_buffer = buffer(MemLoc.UB, (vector_rows, self.Dr), dtypes.bfloat16)
            cos_buffer = buffer(MemLoc.UB, (vector_rows, self.Dr), dtypes.bfloat16)
            rope_values = buffer(MemLoc.UB, (vector_rows, self.Dr), dtypes.bfloat16)
            scaled_rope = buffer(MemLoc.UB, (vector_rows, self.Dr), dtypes.float32)
            output_heads = permute(q.view((rows, heads, q.shape[1])), (1, 0, 2))
        for task in range(get_block_idx(), row_tiles * heads, get_block_num()):
            head = task % heads
            batch = task // heads * VECTOR_SUBBLOCKS + get_subblock_id()
            valid_rows = min(vector_rows, max(0, rows - batch * vector_rows))
            values = self.run_hif_prepare_vec_sync_block_wait(
                c_to_v,
                gm_values,
                activation_scale,
                descale_qr,
                head_scales,
                descale_wqb,
                width,
                head,
                nope_values,
                vector_rows,
                valid_rows,
                wqb_matmul_fp32,
                batch,
                nope_tokens,
            )
            if dsl.const_expr(self.Dr != 0):
                if valid_rows > 0:
                    if rope_mode != 0:
                        copy(
                            sin_buffer,
                            tile_slice(rope_sin, (vector_rows, self.Dr), (batch, 0)),
                        )
                        copy(
                            cos_buffer,
                            tile_slice(rope_cos, (vector_rows, self.Dr), (batch, 0)),
                        )
                    self.scale_hif_rope(
                        values,
                        head_scales,
                        activation_scale,
                        scaled_rope,
                        valid_rows,
                        False,
                    )
                    for row in range(valid_rows):
                        rope_row(
                            scaled_rope,
                            row * self.Dr,
                            tile_slice(sin_buffer, (1, self.Dr), (row, 0)),
                            tile_slice(cos_buffer, (1, self.Dr), (row, 0)),
                            tile_slice(rope_values, (1, self.Dr), (row, 0)),
                            rope_mode,
                        )
                    rope_offset = KV_ELEMENTS if packed_output else 0
                    head_rope = output_heads[
                        head, None, rope_offset : rope_offset + self.Dr
                    ]
                    copy(
                        tile_slice(head_rope, (vector_rows, self.Dr), (batch, 0)),
                        rope_values,
                    )

    @jit
    def run_hif_prepare_vec_sync_block_wait(
        self,
        c_to_v,
        gm_values,
        activation_scale,
        descale_qr,
        head_scales,
        descale_wqb,
        width,
        head,
        nope_values,
        vector_rows,
        valid_rows,
        wqb_matmul_fp32,
        batch,
        nope_tokens,
    ):
        if dsl.const_expr(c_to_v is not None):
            values = c_to_v.next_read()
        else:
            values = gm_values
            vec_sync_block_wait(_sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2)
        copy(activation_scale, descale_qr)
        if dsl.const_expr(c_to_v is not None):
            copy(head_scales, tile_slice(descale_wqb, (1, width), (0, head)))
            self.cast_hif_nope(
                values, head_scales, activation_scale, nope_values, vector_rows, False
            )
        if valid_rows > 0:
            if dsl.const_expr(c_to_v is None):
                copy(
                    values,
                    tile_slice(wqb_matmul_fp32, (vector_rows, width), (batch, head)),
                )
                copy(head_scales, tile_slice(descale_wqb, (1, width), (0, head)))
                self.cast_hif_nope(
                    values,
                    head_scales,
                    activation_scale,
                    nope_values,
                    valid_rows,
                    False,
                )
            copy(
                tile_slice(nope_tokens, (vector_rows, self.Dn), (batch, head)),
                nope_values,
            )
        vec_sync_block_arrive(_sync_ops.PIPE.MTE3, HEAD_CONSUMED_EVENT, mode=2)
        return values

    @jit
    def run_hif_token_batch(
        self,
        heads: int,
        rope_mode: int,
        wqb_matmul_fp32: Tensor,
        descale_qr: Tensor,
        descale_wqb: Tensor,
        rope_sin: Tensor,
        rope_cos: Tensor,
        q_nope_bf16: Tensor,
        q_rope_bf16: Tensor,
        head: int,
        token_begin: int,
        token_end: int,
    ):
        batch_rows = HIF_PREPARE_BATCH_ROWS
        width = self.Dn + self.Dr
        rows = wqb_matmul_fp32.shape[0]
        first_batch = token_begin // batch_rows + get_subblock_id()
        stop_batch = (token_end + batch_rows - 1) // batch_rows
        nope_tokens = q_nope_bf16.view((rows, heads * self.Dn))
        inputs = ring_buffer(MemLoc.UB, (batch_rows, width), dtypes.float32, depth=2)
        nope_outputs = ring_buffer(
            MemLoc.UB, (batch_rows, self.Dn), dtypes.bfloat16, depth=2
        )
        head_scales = buffer(MemLoc.UB, (1, width), dtypes.float32)
        if dsl.const_expr(self.Dr != 0):
            rope_tokens = q_rope_bf16.view((rows, heads * self.Dr))
            rope_outputs = ring_buffer(
                MemLoc.UB, (batch_rows, self.Dr), dtypes.bfloat16, depth=2
            )
            sin_buffer = buffer(MemLoc.UB, (batch_rows, self.Dr), dtypes.bfloat16)
            cos_buffer = buffer(MemLoc.UB, (batch_rows, self.Dr), dtypes.bfloat16)
            scaled_rope = buffer(MemLoc.UB, (batch_rows, self.Dr), dtypes.float32)
        if first_batch < stop_batch:
            copy(head_scales, tile_slice(descale_wqb, (1, width), (0, head)))
            activation_scale = descale_qr[0]
            for batch in range(first_batch, stop_batch, VECTOR_SUBBLOCKS):
                valid_rows = min(batch_rows, token_end - batch * batch_rows)
                copy(
                    inputs.next_write(),
                    tile_slice(wqb_matmul_fp32, (batch_rows, width), (batch, head)),
                )
                values = inputs.next_read()
                nope_values = nope_outputs.next_write()
                self.cast_hif_nope(
                    values, head_scales, activation_scale, nope_values, valid_rows, True
                )
                copy(
                    tile_slice(nope_tokens, (batch_rows, self.Dn), (batch, head)),
                    nope_outputs.next_read(),
                )
                if dsl.const_expr(self.Dr != 0):
                    if rope_mode != 0:
                        copy(
                            sin_buffer,
                            tile_slice(rope_sin, (batch_rows, self.Dr), (batch, 0)),
                        )
                        copy(
                            cos_buffer,
                            tile_slice(rope_cos, (batch_rows, self.Dr), (batch, 0)),
                        )
                    self.scale_hif_rope(
                        values,
                        head_scales,
                        activation_scale,
                        scaled_rope,
                        valid_rows,
                        True,
                    )
                    rope_values = rope_outputs.next_write()
                    for row in range(valid_rows):
                        rope_row(
                            scaled_rope,
                            row * self.Dr,
                            tile_slice(sin_buffer, (1, self.Dr), (row, 0)),
                            tile_slice(cos_buffer, (1, self.Dr), (row, 0)),
                            tile_slice(rope_values, (1, self.Dr), (row, 0)),
                            rope_mode,
                        )
                    copy(
                        tile_slice(rope_tokens, (batch_rows, self.Dr), (batch, head)),
                        rope_outputs.next_read(),
                    )

    @jit
    def run_mx_token_batch(
        self,
        heads: int,
        rope_mode: int,
        wqb_matmul_fp32: Tensor,
        rope_sin: Tensor,
        rope_cos: Tensor,
        q_nope_bf16: Tensor,
        q_rope_bf16: Tensor,
        head: int,
        token_begin: int,
        token_end: int,
    ):
        batch_rows = self.mx_token_batch_rows
        width = self.Dn + self.Dr
        rows = wqb_matmul_fp32.shape[0]
        nope_tokens = q_nope_bf16.view((rows, heads * self.Dn))
        inputs = ring_buffer(MemLoc.UB, (batch_rows, width), dtypes.float32, depth=2)
        nope_outputs = ring_buffer(
            MemLoc.UB, (batch_rows, self.Dn), dtypes.bfloat16, depth=2
        )
        if dsl.const_expr(self.Dr != 0):
            rope_tokens = q_rope_bf16.view((rows, heads * self.Dr))
            rope_outputs = ring_buffer(
                MemLoc.UB, (batch_rows, self.Dr), dtypes.bfloat16, depth=2
            )
            sin_buffer = buffer(MemLoc.UB, (batch_rows, self.Dr), dtypes.bfloat16)
            cos_buffer = buffer(MemLoc.UB, (batch_rows, self.Dr), dtypes.bfloat16)
        for batch in range(
            token_begin // batch_rows + get_subblock_id(),
            (token_end + batch_rows - 1) // batch_rows,
            VECTOR_SUBBLOCKS,
        ):
            valid_rows = min(batch_rows, token_end - batch * batch_rows)
            copy(
                inputs.next_write(),
                tile_slice(wqb_matmul_fp32, (batch_rows, width), (batch, head)),
            )
            values = inputs.next_read()
            self.run_mx_token_batch_prepare_buffers(
                nope_outputs, valid_rows, values, width
            )
            copy(
                tile_slice(nope_tokens, (batch_rows, self.Dn), (batch, head)),
                nope_outputs.next_read(),
            )
            if dsl.const_expr(self.Dr != 0):
                if rope_mode != 0:
                    copy(
                        sin_buffer,
                        tile_slice(rope_sin, (batch_rows, self.Dr), (batch, 0)),
                    )
                    copy(
                        cos_buffer,
                        tile_slice(rope_cos, (batch_rows, self.Dr), (batch, 0)),
                    )
                rope_values = rope_outputs.next_write()
                self.rotate_mx_rows(
                    values,
                    width,
                    sin_buffer,
                    cos_buffer,
                    rope_values,
                    rope_mode,
                    valid_rows,
                )
                copy(
                    tile_slice(rope_tokens, (batch_rows, self.Dr), (batch, head)),
                    rope_outputs.next_read(),
                )

    @jit
    def run_mx_token_batch_prepare_buffers(
        self, nope_outputs, valid_rows, values, width
    ):
        nope_values = nope_outputs.next_write()
        with vf(mode="simd"):
            mask = rr.full_mask()
            for row in range(valid_rows):
                for offset in range(0, self.Dn, VECTOR_FLOAT_ELEMENTS):
                    _encoded_nope = store_bf16_rounded_zero_layout(
                        nope_values,
                        row * self.Dn + offset,
                        rr.vload(values, row * width + offset),
                        mask,
                        mask,
                    )

    @jit
    def run_pipeline(
        self,
        heads: int,
        rope_mode: int,
        wqb_matmul_fp32: Tensor,
        descale_qr: Tensor,
        descale_wqb: Tensor,
        rope_sin: Tensor,
        rope_cos: Tensor,
        q_nope_bf16: Tensor,
        q: Tensor,
        tile_rows: int,
    ):
        if dsl.const_expr(self.w_qr_quant_mode == 1):
            self.run_mx_resident_pipeline(
                heads,
                rope_mode,
                wqb_matmul_fp32,
                rope_sin,
                rope_cos,
                q_nope_bf16,
                q,
                tile_rows,
            )
            return
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            self.run_hif_prepare(
                heads,
                wqb_matmul_fp32,
                descale_qr,
                descale_wqb,
                _RopeInputs(rope_sin, rope_cos, rope_mode),
                q_nope_bf16,
                q,
                tile_rows,
            )
            return
        self.run_pipeline_prepare_buffers(
            wqb_matmul_fp32,
            tile_rows,
            q_nope_bf16,
            q,
            heads,
            rope_mode,
            descale_qr,
            descale_wqb,
            rope_sin,
            rope_cos,
        )

    @jit
    def run_pipeline_prepare_buffers(
        self,
        wqb_matmul_fp32,
        tile_rows,
        q_nope_bf16,
        q,
        heads,
        rope_mode,
        descale_qr,
        descale_wqb,
        rope_sin,
        rope_cos,
    ):
        rows = wqb_matmul_fp32.shape[0]
        row_tiles = (rows + tile_rows - 1) // tile_rows
        q_rope = q_nope_bf16
        if dsl.const_expr(self.Dr != 0):
            q_rope = q[None, KV_ELEMENTS : KV_ELEMENTS + self.Dr]
        for task in range(get_block_idx(), row_tiles * heads, get_block_num()):
            token_start = (task // heads) * tile_rows
            token_stop = min(token_start + tile_rows, rows)
            token_middle = token_start + (token_stop - token_start) // VECTOR_SUBBLOCKS
            token_begin = token_start
            token_end = token_middle
            if get_subblock_id() == 1:
                token_begin = token_middle
                token_end = token_stop
            vec_sync_block_wait(_sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2)
            if token_begin < token_end:
                self.run(
                    heads,
                    rope_mode,
                    wqb_matmul_fp32,
                    descale_qr,
                    descale_wqb,
                    rope_sin,
                    rope_cos,
                    q_nope_bf16,
                    q_rope,
                    selected_head=task % heads,
                    token_begin=token_begin,
                    token_end=token_end,
                    selected_tile=True,
                    apply_rope=False,
                )
            # Empty Vector partitions must also release the paired Cube wait.
            vec_sync_block_arrive(_sync_ops.PIPE.MTE3, HEAD_CONSUMED_EVENT, mode=2)
            if dsl.const_expr(self.Dr != 0):
                if token_begin < token_end:
                    self.run(
                        heads,
                        rope_mode,
                        wqb_matmul_fp32,
                        descale_qr,
                        descale_wqb,
                        rope_sin,
                        rope_cos,
                        q_nope_bf16,
                        q_rope,
                        selected_head=task % heads,
                        token_begin=token_begin,
                        token_end=token_end,
                        selected_tile=True,
                        cast_nope=False,
                    )

    @jit
    def run_mx_handoff(
        self,
        heads: int,
        rope_mode: int,
        projection: Tensor,
        c_to_v,
        rope_sin: Tensor,
        rope_cos: Tensor,
        q_nope: Tensor,
        q_rope: Tensor,
        tile_rows: int,
        head_group: int,
        direct_ub: bool,
        nope_l1=None,
        packed_output: bool = False,
    ):
        rows = projection.shape[0]
        width = self.Dn + self.Dr
        columns = head_group * width
        vector_rows = tile_rows // VECTOR_SUBBLOCKS
        groups = heads // head_group
        row_tiles = (rows + tile_rows - 1) // tile_rows
        gm_inputs = None
        if dsl.const_expr(not direct_ub):
            gm_inputs = ring_buffer(
                MemLoc.UB, (vector_rows, columns), dtypes.float32, depth=2
            )
        for task in range(get_block_idx(), row_tiles * groups, get_block_num()):
            group = task % groups
            batch = task // groups * VECTOR_SUBBLOCKS + get_subblock_id()
            valid_rows = min(vector_rows, max(0, rows - batch * vector_rows))
            if dsl.const_expr(direct_ub):
                values = c_to_v.next_read()
                self.run_mx_handoff_convert_mx_handoff(
                    nope_l1,
                    heads,
                    rope_mode,
                    values,
                    rope_sin,
                    rope_cos,
                    q_nope,
                    q_rope,
                    batch,
                    group,
                    head_group,
                    vector_rows,
                    valid_rows,
                    packed_output,
                )
            else:
                vec_sync_block_wait(_sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2)
                values = gm_inputs.next_write()
                if valid_rows > 0:
                    copy(
                        values,
                        tile_slice(projection, (vector_rows, columns), (batch, group)),
                    )
                values = gm_inputs.next_read()
                if valid_rows > 0:
                    self.convert_mx_handoff(
                        heads,
                        rope_mode,
                        values,
                        rope_sin,
                        rope_cos,
                        q_nope,
                        q_rope,
                        batch,
                        group,
                        head_group,
                        vector_rows,
                        valid_rows,
                    )
            # Acknowledge only after both QNope and QRoPE consumers release the slot.
            vec_sync_block_arrive(_sync_ops.PIPE.MTE3, HEAD_CONSUMED_EVENT, mode=2)

    @jit
    def run_mx_handoff_convert_mx_handoff(
        self,
        nope_l1,
        heads,
        rope_mode,
        values,
        rope_sin,
        rope_cos,
        q_nope,
        q_rope,
        batch,
        group,
        head_group,
        vector_rows,
        valid_rows,
        packed_output,
    ):
        if dsl.const_expr(nope_l1 is None):
            self.convert_mx_handoff(
                heads,
                rope_mode,
                values,
                rope_sin,
                rope_cos,
                q_nope,
                q_rope,
                batch,
                group,
                head_group,
                vector_rows,
                valid_rows,
            )
        else:
            self.convert_mx_group_l1(
                heads,
                rope_mode,
                values,
                rope_sin,
                rope_cos,
                q_rope,
                batch,
                group,
                head_group,
                vector_rows,
                valid_rows,
                nope_l1.next_write(),
                packed_output,
            )

    @jit
    def convert_mx_handoff(
        self,
        heads: int,
        rope_mode: int,
        values: Tensor,
        rope_sin: Tensor,
        rope_cos: Tensor,
        q_nope: Tensor,
        q_rope: Tensor,
        batch: int,
        group: int,
        head_group: int,
        vector_rows: int,
        valid_rows: int,
    ):
        if dsl.const_expr(self.Dn == 192 and self.Dr == 64 and head_group == 2):
            self.convert_mx_group(
                heads,
                rope_mode,
                values,
                rope_sin,
                rope_cos,
                q_nope,
                q_rope,
                batch,
                group,
                head_group,
                vector_rows,
                valid_rows,
            )
            return
        self.convert_mx_handoff_prepare_buffers(
            q_nope,
            heads,
            head_group,
            vector_rows,
            q_rope,
            valid_rows,
            rope_mode,
            rope_sin,
            batch,
            rope_cos,
            group,
            values,
        )

    @jit
    def convert_mx_handoff_prepare_buffers(
        self,
        q_nope,
        heads,
        head_group,
        vector_rows,
        q_rope,
        valid_rows,
        rope_mode,
        rope_sin,
        batch,
        rope_cos,
        group,
        values,
    ):
        rows = q_nope.shape[0] // heads
        width = self.Dn + self.Dr
        columns = head_group * width
        nope_values = buffer(MemLoc.UB, (vector_rows, self.Dn), dtypes.bfloat16)
        nope_tokens = q_nope.view((rows, heads * self.Dn))
        rope_tokens = q_rope.view((rows, heads * self.Dr))
        rope_values = buffer(MemLoc.UB, (vector_rows, self.Dr), dtypes.bfloat16)
        sin_values = buffer(MemLoc.UB, (vector_rows, self.Dr), dtypes.bfloat16)
        cos_values = buffer(MemLoc.UB, (vector_rows, self.Dr), dtypes.bfloat16)
        if valid_rows > 0:
            if rope_mode != 0:
                copy(
                    sin_values, tile_slice(rope_sin, (vector_rows, self.Dr), (batch, 0))
                )
                copy(
                    cos_values, tile_slice(rope_cos, (vector_rows, self.Dr), (batch, 0))
                )
        for local_head in range(head_group):
            head = group * head_group + local_head
            # Empty Vector partitions still acquire and release the CrossCore slot.
            with vf(mode="simd"):
                mask = rr.full_mask()
                for row in range(valid_rows):
                    for offset in range(0, self.Dn, VECTOR_FLOAT_ELEMENTS):
                        value = rr.vload(
                            values, row * columns + local_head * width + offset
                        )
                        __encoded = store_bf16_rounded_zero_layout(
                            nope_values, row * self.Dn + offset, value, mask, mask
                        )
            if valid_rows > 0:
                copy(
                    tile_slice(nope_tokens, (vector_rows, self.Dn), (batch, head)),
                    nope_values,
                )
            for row in range(valid_rows):
                rope_row(
                    values,
                    row * columns + local_head * width + self.Dn,
                    tile_slice(sin_values, (1, self.Dr), (row, 0)),
                    tile_slice(cos_values, (1, self.Dr), (row, 0)),
                    tile_slice(rope_values, (1, self.Dr), (row, 0)),
                    rope_mode,
                )
            if valid_rows > 0:
                copy(
                    tile_slice(rope_tokens, (vector_rows, self.Dr), (batch, head)),
                    rope_values,
                )

    @jit
    def convert_mx_group(
        self,
        heads: int,
        rope_mode: int,
        values: Tensor,
        rope_sin: Tensor,
        rope_cos: Tensor,
        q_nope: Tensor,
        q_rope: Tensor,
        batch: int,
        group: int,
        head_group: int,
        vector_rows: int,
        valid_rows: int,
    ):
        rows = q_nope.shape[0] // heads
        width = self.Dn + self.Dr
        columns = head_group * width
        nope_columns = head_group * self.Dn
        rope_columns = head_group * self.Dr
        nope_values = buffer(MemLoc.UB, (vector_rows, nope_columns), dtypes.bfloat16)
        rope_values = buffer(MemLoc.UB, (vector_rows, rope_columns), dtypes.bfloat16)
        sin_values = buffer(MemLoc.UB, (vector_rows, self.Dr), dtypes.bfloat16)
        cos_values = buffer(MemLoc.UB, (vector_rows, self.Dr), dtypes.bfloat16)
        nope_tokens = q_nope.view((rows, heads * self.Dn))
        rope_tokens = q_rope.view((rows, heads * self.Dr))
        if valid_rows > 0 and rope_mode != 0:
            copy(sin_values, tile_slice(rope_sin, (vector_rows, self.Dr), (batch, 0)))
            copy(cos_values, tile_slice(rope_cos, (vector_rows, self.Dr), (batch, 0)))
        if dsl.const_expr(self.Dr == 0):
            self.convert_mx_group_vf(
                valid_rows,
                head_group,
                values,
                columns,
                width,
                nope_values,
                nope_columns,
            )
        else:
            rope_group(
                rope_mode,
                values,
                sin_values,
                cos_values,
                rope_values,
                nope_values,
                vector_rows,
                False,
                valid_rows,
                head_group,
                self.Dn,
                self.Dr,
            )
        if valid_rows > 0:
            copy(
                tile_slice(nope_tokens, (vector_rows, nope_columns), (batch, group)),
                nope_values,
            )
            copy(
                tile_slice(rope_tokens, (vector_rows, rope_columns), (batch, group)),
                rope_values,
            )

    @jit
    def convert_mx_group_vf(
        self, valid_rows, head_group, values, columns, width, nope_values, nope_columns
    ):
        with vf(mode="simd"):
            full = rr.full_mask()
            for row in range(valid_rows):
                for local_head in range(head_group):
                    for offset in range(0, self.Dn, VECTOR_FLOAT_ELEMENTS):
                        value = rr.vload(
                            values, row * columns + local_head * width + offset
                        )
                        __encoded = store_bf16_rounded_zero_layout(
                            nope_values,
                            row * nope_columns + local_head * self.Dn + offset,
                            value,
                            full,
                            full,
                        )

    @jit
    def convert_mx_group_l1(
        self,
        heads: int,
        rope_mode: int,
        values: Tensor,
        rope_sin: Tensor,
        rope_cos: Tensor,
        q_rope: Tensor,
        batch: int,
        group: int,
        head_group: int,
        vector_rows: int,
        valid_rows: int,
        destination: Tensor,
        packed_output: bool = False,
    ):
        width = self.Dn + self.Dr
        columns = head_group * width
        nope_columns = head_group * self.Dn
        rope_columns = head_group * self.Dr
        fractal_lanes = FRACTAL_BYTES // BF16_BYTES
        nope_values = buffer(
            MemLoc.UB,
            (nope_columns // fractal_lanes, vector_rows * fractal_lanes),
            dtypes.bfloat16,
        )
        if dsl.const_expr(self.Dr != 0):
            rope_values = buffer(
                MemLoc.UB, (vector_rows, rope_columns), dtypes.bfloat16
            )
            sin_values = buffer(MemLoc.UB, (vector_rows, self.Dr), dtypes.bfloat16)
            cos_values = buffer(MemLoc.UB, (vector_rows, self.Dr), dtypes.bfloat16)
            rows = q_rope.shape[0] // heads
            if dsl.const_expr(packed_output):
                output_heads = permute(
                    q_rope.view((rows, heads, q_rope.shape[1])), (1, 0, 2)
                )
            else:
                rope_tokens = q_rope.view((rows, heads * self.Dr))
            if valid_rows > 0 and rope_mode != 0:
                copy(
                    sin_values, tile_slice(rope_sin, (vector_rows, self.Dr), (batch, 0))
                )
                copy(
                    cos_values, tile_slice(rope_cos, (vector_rows, self.Dr), (batch, 0))
                )
        if dsl.const_expr(self.Dr == 0):
            self.convert_mx_group_nope_lanes(
                nope_values,
                valid_rows,
                vector_rows,
                nope_columns,
                fractal_lanes,
                head_group,
                values,
                columns,
                width,
            )
        else:
            rope_group(
                rope_mode,
                values,
                sin_values,
                cos_values,
                rope_values,
                nope_values,
                vector_rows,
                True,
                valid_rows,
                head_group,
                self.Dn,
                self.Dr,
            )
        copy(
            tile_slice(
                destination,
                (nope_columns // fractal_lanes, vector_rows * fractal_lanes),
                (0, get_subblock_id()),
            ),
            nope_values,
        )
        if dsl.const_expr(self.Dr != 0):
            if valid_rows > 0:
                if dsl.const_expr(packed_output):
                    for local_head in range(head_group):
                        head_rope = output_heads[
                            group * head_group + local_head,
                            None,
                            KV_ELEMENTS : KV_ELEMENTS + self.Dr,
                        ]
                        # Bound the UB source too: the strided GM view does not
                        # truncate the 0.8 copy to the final token tail.
                        copy(
                            tile_slice(head_rope, (vector_rows, self.Dr), (batch, 0)),
                            tile_slice(
                                rope_values, (vector_rows, self.Dr), (0, local_head)
                            )[0:valid_rows, None],
                        )
                else:
                    copy(
                        tile_slice(
                            rope_tokens, (vector_rows, rope_columns), (batch, group)
                        ),
                        rope_values,
                    )

    @jit
    def convert_mx_group_nope_lanes(
        self,
        nope_values,
        valid_rows,
        vector_rows,
        nope_columns,
        fractal_lanes,
        head_group,
        values,
        columns,
        width,
    ):
        with vf(mode="simd"):
            full = rr.full_mask()
            packed_mask, zero = zero_packed_nope_tail(
                nope_values, valid_rows, vector_rows, nope_columns, fractal_lanes
            )
            for row in range(valid_rows):
                for local_head in range(head_group):
                    for offset in range(0, self.Dn, VECTOR_FLOAT_ELEMENTS):
                        value, encoded = load_bf16_encoded(
                            values, row * columns + local_head * width + offset, full
                        )
                        packed = rr.vpack(
                            rr.vreinterpret_lanes(encoded, dtypes.uint32),
                            dtypes.uint16,
                            part="lower",
                        )
                        rr.vstore_strided(
                            nope_values,
                            (local_head * self.Dn + offset)
                            // fractal_lanes
                            * vector_rows
                            * fractal_lanes
                            + row * fractal_lanes,
                            rr.vreinterpret(packed, dtypes.bfloat16),
                            packed_mask,
                            block_stride=vector_rows,
                        )

    @jit
    def run_mx_resident_pipeline(
        self,
        heads: int,
        rope_mode: int,
        wqb_matmul_fp32: Tensor,
        rope_sin: Tensor,
        rope_cos: Tensor,
        q_nope_bf16: Tensor,
        q: Tensor,
        tile_rows: int,
        packed_output: bool = True,
        paired_rows: bool = False,
    ):
        rows = wqb_matmul_fp32.shape[0]
        row_tiles = (rows + tile_rows - 1) // tile_rows
        vector_rows = tile_rows // VECTOR_SUBBLOCKS
        width = self.Dn + self.Dr
        values = buffer(MemLoc.UB, (vector_rows, width), dtypes.float32)
        nope_values = buffer(MemLoc.UB, (vector_rows, self.Dn), dtypes.bfloat16)
        nope_tokens = q_nope_bf16.view((rows, heads * self.Dn))
        if dsl.const_expr(self.Dr != 0):
            sin_buffer = buffer(MemLoc.UB, (vector_rows, self.Dr), dtypes.bfloat16)
            cos_buffer = buffer(MemLoc.UB, (vector_rows, self.Dr), dtypes.bfloat16)
            rope_values = buffer(MemLoc.UB, (vector_rows, self.Dr), dtypes.bfloat16)
            output_heads = permute(q.view((rows, heads, q.shape[1])), (1, 0, 2))
        for task in range(get_block_idx(), row_tiles * heads, get_block_num()):
            row_tile = task // heads
            head = task % heads
            if paired_rows:
                wave = (task - get_block_idx()) // get_block_num()
                row_tile = wave % 2
                head = get_block_idx() + wave // 2 * get_block_num()
            batch = row_tile * VECTOR_SUBBLOCKS + get_subblock_id()
            valid_rows = min(vector_rows, max(0, rows - batch * vector_rows))
            vec_sync_block_wait(_sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2)
            if valid_rows > 0:
                copy(
                    values,
                    tile_slice(wqb_matmul_fp32, (vector_rows, width), (batch, head)),
                )
                self.run_mx_resident_pipeline_vf(valid_rows, nope_values, values, width)
                copy(
                    tile_slice(nope_tokens, (vector_rows, self.Dn), (batch, head)),
                    nope_values,
                )
            # Release Cube after NoPE; retain values until RoPE has consumed them.
            vec_sync_block_arrive(_sync_ops.PIPE.MTE3, HEAD_CONSUMED_EVENT, mode=2)
            if dsl.const_expr(self.Dr != 0):
                if valid_rows > 0:
                    if rope_mode != 0:
                        copy(
                            sin_buffer,
                            tile_slice(rope_sin, (vector_rows, self.Dr), (batch, 0)),
                        )
                        copy(
                            cos_buffer,
                            tile_slice(rope_cos, (vector_rows, self.Dr), (batch, 0)),
                        )
                    self.rotate_mx_rows(
                        values,
                        width,
                        sin_buffer,
                        cos_buffer,
                        rope_values,
                        rope_mode,
                        valid_rows,
                    )
                    rope_offset = KV_ELEMENTS if packed_output else 0
                    head_rope = output_heads[
                        head, None, rope_offset : rope_offset + self.Dr
                    ]
                    copy(
                        tile_slice(head_rope, (vector_rows, self.Dr), (batch, 0)),
                        rope_values,
                    )

    @jit
    def run_mx_resident_pipeline_vf(self, valid_rows, nope_values, values, width):
        with vf(mode="simd"):
            mask = rr.full_mask()
            for row in range(valid_rows):
                for offset in range(0, self.Dn, VECTOR_FLOAT_ELEMENTS):
                    __encoded = store_bf16_rounded_zero_layout(
                        nope_values,
                        row * self.Dn + offset,
                        rr.vload(values, row * width + offset),
                        mask,
                        mask,
                    )

    @jit
    def run_mx_batch8(
        self,
        heads: int,
        rope_mode: int,
        wqb_matmul_fp32: Tensor,
        rope_sin: Tensor,
        rope_cos: Tensor,
        q_nope_bf16: Tensor,
        q_rope_bf16: Tensor,
    ):
        batch_rows = 8
        width = self.Dn + self.Dr
        rows = wqb_matmul_fp32.shape[0]
        task_count = rows * heads
        batch_count = task_count // batch_rows
        source_rows = wqb_matmul_fp32.view((task_count, width))
        input_batches = ring_buffer(
            MemLoc.UB, (batch_rows, width), dtypes.float32, depth=2
        )
        nope_batches = ring_buffer(
            MemLoc.UB, (batch_rows, self.Dn), dtypes.bfloat16, depth=2
        )
        if dsl.const_expr(self.Dr != 0):
            rope_batches = ring_buffer(
                MemLoc.UB, (batch_rows, self.Dr), dtypes.bfloat16, depth=2
            )
            rope_sin_buffer = buffer(MemLoc.UB, (1, self.Dr), dtypes.bfloat16)
            rope_cos_buffer = buffer(MemLoc.UB, (1, self.Dr), dtypes.bfloat16)
        worker = get_block_idx() * VECTOR_SUBBLOCKS + get_subblock_id()
        worker_count = get_block_num() * VECTOR_SUBBLOCKS
        batches_per_worker = (batch_count + worker_count - 1) // worker_count
        batch_begin = worker * batches_per_worker
        batch_end = batch_begin + batches_per_worker
        if batch_end > batch_count:
            batch_end = batch_count
        for batch in range(batch_begin, batch_end):
            copy(
                input_batches.next_write(),
                tile_slice(source_rows, (batch_rows, width), (batch, 0)),
            )
            values = input_batches.next_read()
            nope_values = nope_batches.next_write()
            with vf(mode="simd"):
                mask = rr.full_mask()
                for local_row in range(batch_rows):
                    source_base = local_row * width
                    target_base = local_row * self.Dn
                    for offset in range(0, self.Dn, VECTOR_FLOAT_ELEMENTS):
                        __encoded = store_bf16_rounded_zero_layout(
                            nope_values,
                            target_base + offset,
                            rr.vload(values, source_base + offset),
                            mask,
                            mask,
                        )
            copy(
                tile_slice(q_nope_bf16, (batch_rows, self.Dn), (batch, 0)),
                nope_batches.next_read(),
            )
            if dsl.const_expr(self.Dr != 0):
                rope_values = rope_batches.next_write()
                # N is divisible by eight, so the batch shares one token's RoPE.
                token = batch * batch_rows // heads
                if rope_mode != 0:
                    copy(
                        rope_sin_buffer, tile_slice(rope_sin, (1, self.Dr), (token, 0))
                    )
                    copy(
                        rope_cos_buffer, tile_slice(rope_cos, (1, self.Dr), (token, 0))
                    )
                for local_row in range(batch_rows):
                    rope_row(
                        values,
                        local_row * width + self.Dn,
                        rope_sin_buffer,
                        rope_cos_buffer,
                        tile_slice(rope_values, (1, self.Dr), (local_row, 0)),
                        rope_mode,
                    )
                copy(
                    tile_slice(q_rope_bf16, (batch_rows, self.Dr), (batch, 0)),
                    rope_batches.next_read(),
                )

    @jit
    def run_onchip_rope(
        self,
        heads: int,
        rope_mode: int,
        wqb_matmul_fp32: Tensor,
        rope_sin: Tensor,
        rope_cos: Tensor,
        q_nope_bf16: Tensor,
        q: Tensor,
        tile_rows: int,
        rope_handoff,
        resident_order: bool = False,
    ):
        rows = q.shape[0] // heads
        row_tiles = (rows + tile_rows - 1) // tile_rows
        vector_rows = tile_rows // VECTOR_SUBBLOCKS
        ub_capacity = (WQB_LARGE_HEAD_ROWS // VECTOR_SUBBLOCKS, self.Dr)
        rope_tile = dsl.make_tiler(
            (vector_rows, self.Dr),
            alignment=(WQB_SMALL_HEAD_ROWS // VECTOR_SUBBLOCKS, self.Dr),
        )
        if dsl.const_expr(self.Dr != 0):
            sin_buffer = buffer(
                MemLoc.UB, (vector_rows, self.Dr), dtypes.bfloat16, capacity=ub_capacity
            )
            cos_buffer = buffer(
                MemLoc.UB, (vector_rows, self.Dr), dtypes.bfloat16, capacity=ub_capacity
            )
            rope_values = buffer(
                MemLoc.UB, (vector_rows, self.Dr), dtypes.bfloat16, capacity=ub_capacity
            )
            output_heads = permute(q.view((rows, heads, q.shape[1])), (1, 0, 2))
        received = buffer(
            MemLoc.UB, (vector_rows, self.Dr), dtypes.float32, capacity=ub_capacity
        )
        core = get_block_idx()
        cores = get_block_num()
        task_start = core
        task_stop = row_tiles * heads
        task_stride = cores
        if dsl.const_expr(resident_order):
            task_start, task_stop = prefill_head_task_range(
                core, cores, heads, row_tiles
            )
            task_stride = 1
        for task in range(task_start, task_stop, task_stride):
            if dsl.const_expr(resident_order):
                head, row_tile = task // row_tiles, task % row_tiles
            else:
                row_tile, head = task // heads, task % heads
            batch = row_tile * VECTOR_SUBBLOCKS + get_subblock_id()
            valid_rows = min(vector_rows, max(0, rows - batch * vector_rows))
            incoming = rope_handoff.next_read()
            copy(received, incoming)
            values = received
            if dsl.const_expr(self.Dr != 0):
                if valid_rows > 0:
                    if rope_mode != 0:
                        copy(sin_buffer, tile_slice(rope_sin, rope_tile, (batch, 0)))
                        copy(cos_buffer, tile_slice(rope_cos, rope_tile, (batch, 0)))
                    rope_group(
                        rope_mode,
                        values,
                        sin_buffer,
                        cos_buffer,
                        rope_values,
                        rope_values,
                        vector_rows,
                        False,
                        valid_rows,
                        1,
                        0,
                        self.Dr,
                    )
                    head_rope = output_heads[
                        head, None, KV_ELEMENTS : KV_ELEMENTS + self.Dr
                    ]
                    copy(tile_slice(head_rope, rope_tile, (batch, 0)), rope_values)


class _Assemble:
    @jit
    def store_bf16_slice(self, source, mask, input_base, offset, target, output_base):
        values = rr.vcast(
            rr.vload_unpack(
                source, input_base + offset, unpack_mode=rr.UnpackMode.UNPACK2
            ),
            dtypes.float32,
            mask=mask,
        )
        rr.vstore(target, output_base + offset, values, mask)
        return values

    @jit
    def store_rope_slice(self, rope_source, rope_mask, local_row, target):
        rope_values = rr.vcast(
            rr.vload_unpack(
                rope_source, local_row * self.Dr, unpack_mode=rr.UnpackMode.UNPACK2
            ),
            dtypes.float32,
            mask=rope_mask,
        )
        rr.vstore(
            target, local_row * (LATENT + self.Dr) + LATENT, rope_values, rope_mask
        )
        return rope_values

    def __init__(
        self, N, Dr, qkv_quant_mode, batch_rows, absorb_tile_rows, query_prepare
    ):
        self.Dr = Dr
        self.qkv_quant_mode = qkv_quant_mode
        self.batch_rows = batch_rows
        self.absorb_tile_rows = absorb_tile_rows
        self.query_prepare = query_prepare
        self.assembly_storage = (
            _Bfloat16Storage() if qkv_quant_mode == 3 else _Float32Storage()
        )

    @jit
    def run(
        self,
        heads: int,
        rope_mode: int,
        q_nope_absorbed_bf16: Tensor,
        q_rope_bf16: Tensor,
        q_fp32: Tensor,
        q: Tensor,
        descale_q: Tensor,
        scratch_fp32: Tensor,
        wqb_matmul_fp32: Tensor,
        descale_qr: Tensor,
        descale_wqb: Tensor,
        rope_sin: Tensor,
        rope_cos: Tensor,
        q_nope_bf16: Tensor,
        input_prepared: bool = False,
        head_group: int = 1,
        wait_for_wkb: bool = True,
    ):
        T = q_nope_bf16.shape[0] // heads
        encoded_outputs, inputs, outputs = self.allocate_assembly_row_buffers()
        scale_stride = FRACTAL_BYTES // FLOAT_BYTES
        scale_outputs = ring_buffer(
            MemLoc.UB, (self.batch_rows, scale_stride), dtypes.float32, depth=2
        )
        scale_buffer = buffer(MemLoc.UB, (self.batch_rows, 2 * VECTOR), dtypes.float32)
        q_tokens = q.view((T, heads * (LATENT + self.Dr)))
        if dsl.const_expr(self.qkv_quant_mode == 3):
            q_fp32_tokens = q_fp32.view((T, heads * (LATENT + self.Dr)))
        else:
            head_inputs = q_nope_absorbed_bf16.view((heads, T, LATENT))
        if dsl.const_expr(self.qkv_quant_mode == 2):
            descale_tokens = descale_q.view((T, heads))
        if dsl.const_expr(self.Dr != 0):
            rope_inputs = ring_buffer(
                MemLoc.UB, (self.batch_rows, self.Dr), dtypes.bfloat16, depth=2
            )
            rope_tokens = q_rope_bf16.view((T, heads * self.Dr))
        block = get_block_idx()
        core_count = get_block_num()
        subblock = get_subblock_id()
        use_partial_max = (
            core_count * VECTOR_SUBBLOCKS
            <= scratch_fp32.shape[1] // MAXIMUM_PARTIAL_ELEMENTS
        )
        q_maximum = buffer(MemLoc.UB, (2 * VECTOR_FLOAT_ELEMENTS,), dtypes.float32)
        if dsl.const_expr(self.qkv_quant_mode == 3):
            if use_partial_max:
                with vf(mode="simd"):
                    initial_mask = rr.full_mask()
                    initial_zero = rr.vdups(0.0, dtypes.float32, mask=initial_mask)
                    rr.vstore(q_maximum, 0, initial_zero, initial_mask)
                    rr.vstore(
                        q_maximum, VECTOR_FLOAT_ELEMENTS, initial_zero, initial_mask
                    )
        token_tiles = (T + self.absorb_tile_rows - 1) // self.absorb_tile_rows
        if not input_prepared and block < token_tiles * heads:
            self.query_prepare.prepare_wkb_tile(
                heads,
                rope_mode,
                wqb_matmul_fp32,
                descale_qr,
                descale_wqb,
                rope_sin,
                rope_cos,
                q_nope_bf16,
                q_rope_bf16,
                block,
                self.absorb_tile_rows,
            )
        for group_task in range(block, token_tiles * (heads // head_group), core_count):
            for local_head in range(head_group):
                task = group_task * head_group + local_head
                # Prepare one task ahead before waiting for the current WKB result.
                if not input_prepared and task + core_count < token_tiles * heads:
                    self.query_prepare.prepare_wkb_tile(
                        heads,
                        rope_mode,
                        wqb_matmul_fp32,
                        descale_qr,
                        descale_wqb,
                        rope_sin,
                        rope_cos,
                        q_nope_bf16,
                        q_rope_bf16,
                        task + core_count,
                        self.absorb_tile_rows,
                    )
                head = task % heads
                token_batch_begin = (
                    task // heads * self.absorb_tile_rows // self.batch_rows
                )
                token_begin = token_batch_begin + subblock
                token_step = VECTOR_SUBBLOCKS
                token_end = min(
                    token_batch_begin + self.absorb_tile_rows // self.batch_rows,
                    (T + self.batch_rows - 1) // self.batch_rows,
                )
                if dsl.const_expr(wait_for_wkb):
                    vec_sync_block_wait(_sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2)
                for token_batch in range(token_begin, token_end, token_step):
                    valid_rows = min(self.batch_rows, T - token_batch * self.batch_rows)
                    if dsl.const_expr(self.qkv_quant_mode == 3):
                        copy(
                            inputs.next_write()[0:valid_rows, None],
                            tile_slice(
                                q_fp32_tokens,
                                (self.batch_rows, LATENT + self.Dr),
                                (token_batch, head),
                            )[None, 0:LATENT],
                        )
                    else:
                        copy(
                            inputs.next_write()[0:valid_rows, None],
                            tile_slice(
                                head_inputs[head, None, None],
                                (self.batch_rows, LATENT),
                                (token_batch, 0),
                            ),
                        )
                    source = inputs.next_read()
                    target = outputs.next_write()
                    self.assemble_nope_rows(valid_rows, source, target, scale_buffer)
                    if dsl.const_expr(self.Dr != 0):
                        copy(
                            rope_inputs.next_write()[0:valid_rows, None],
                            tile_slice(
                                rope_tokens,
                                (self.batch_rows, self.Dr),
                                (token_batch, head),
                            ),
                        )
                        rope_source = rope_inputs.next_read()
                        if dsl.const_expr(self.qkv_quant_mode == 2):
                            with vf(mode="simd"):
                                rope_mask = rr.full_mask()
                                rr.vmem_bar("vst_vld")
                                for local_row in range(valid_rows):
                                    rope_values = self.store_rope_slice(
                                        rope_source, rope_mask, local_row, target
                                    )
                                    stats_base = local_row * 2 * VECTOR
                                    maximum = rr.vmax(
                                        rr.vload(scale_buffer, stats_base),
                                        rr.vabs(rope_values, mask=rope_mask),
                                        mask=rope_mask,
                                    )
                                    rr.vstore(
                                        scale_buffer, stats_base, maximum, rope_mask
                                    )
                        elif dsl.const_expr(self.qkv_quant_mode == 3):
                            with vf(mode="simd"):
                                rope_mask = rr.full_mask()
                                for local_row in range(valid_rows):
                                    packed_rope = rr.vload_unpack(
                                        rope_source,
                                        local_row * self.Dr,
                                        unpack_mode=rr.UnpackMode.UNPACK2,
                                    )
                                    rr.vstore_pack(
                                        target,
                                        local_row * (LATENT + self.Dr) + LATENT,
                                        packed_rope,
                                        rope_mask,
                                        pack_mode=rr.PackMode.B32_TO_B16,
                                    )
                            copy(
                                tile_slice(
                                    q_fp32_tokens,
                                    (self.batch_rows, LATENT + self.Dr),
                                    (token_batch, head),
                                )[None, LATENT : LATENT + self.Dr],
                                rope_source[0:valid_rows, None],
                            )
                        else:
                            with vf(mode="simd"):
                                rope_mask = rr.full_mask()
                                for local_row in range(valid_rows):
                                    rope_values = self.store_rope_slice(
                                        rope_source, rope_mask, local_row, target
                                    )
                    values = outputs.next_read()
                    if dsl.const_expr(self.qkv_quant_mode == 3):
                        if use_partial_max:
                            self.accumulate_assembly_maximum(
                                q_maximum, valid_rows, values
                            )
                    else:
                        encoded_target = encoded_outputs.next_write()
                        if dsl.const_expr(self.qkv_quant_mode == 2):
                            batch_scales = scale_outputs.next_write()
                            with vf(mode="simd"):
                                full = rr.full_mask()
                                rr.vmem_bar("vst_vld")
                                for local_row in range(valid_rows):
                                    stats_base = local_row * 2 * VECTOR
                                    maximum = rr.vload(scale_buffer, stats_base)
                                    amax = rr.vdup(
                                        rr.vreduce_max(maximum, mask=full), mask=full
                                    )
                                    scale = rr.vdiv(
                                        amax,
                                        rr.vdups(E4_MAX, dtypes.float32, mask=full),
                                        mask=full,
                                        precision_mode=True,
                                    )
                                    rr.vstore_first(scale_buffer, stats_base, scale)
                                    rr.vstore_first(
                                        batch_scales, local_row * scale_stride, scale
                                    )
                            scales = scale_outputs.next_read()
                            for local_row in range(valid_rows):
                                token = token_batch * self.batch_rows + local_row
                                copy(
                                    descale_tokens[token : token + 1, head : head + 1],
                                    scales[local_row : local_row + 1, 0:1],
                                )
                            self.encode_fp8_row_batch(
                                valid_rows, scale_buffer, values, encoded_target
                            )
                        else:
                            with vf(mode="simd"):
                                cast_mask = rr.full_mask()
                                for local_row in range(valid_rows):
                                    row_base = local_row * (LATENT + self.Dr)
                                    for cast_offset in range(
                                        0, LATENT + self.Dr, VECTOR
                                    ):
                                        __encoded_bf16 = store_bf16_rounded_zero_layout(
                                            encoded_target,
                                            row_base + cast_offset,
                                            rr.vload(values, row_base + cast_offset),
                                            cast_mask,
                                            cast_mask,
                                        )
                        encoded_values = encoded_outputs.next_read()
                        copy(
                            tile_slice(
                                q_tokens,
                                (self.batch_rows, LATENT + self.Dr),
                                (token_batch, head),
                            ),
                            encoded_values[0:valid_rows, None],
                        )
                # Empty subblocks must acknowledge the same task generation.
                if dsl.const_expr(wait_for_wkb):
                    vec_sync_block_arrive(
                        _sync_ops.PIPE.MTE3, HEAD_CONSUMED_EVENT, mode=2
                    )
        if dsl.const_expr(self.qkv_quant_mode == 3):
            if use_partial_max:
                partials = _maximum_partial_tiles(scratch_fp32)
                partial = buffer(
                    MemLoc.UB, (1, MAXIMUM_PARTIAL_ELEMENTS), dtypes.float32
                )
                copy(
                    partial,
                    tile_slice(
                        partials,
                        (1, MAXIMUM_PARTIAL_ELEMENTS),
                        (block * VECTOR_SUBBLOCKS + subblock, 0),
                    ),
                )
                with vf(mode="simd"):
                    final_partial_mask = rr.full_mask()
                    final_partial_maximum = rr.vdup(
                        rr.vreduce_max(rr.vload(q_maximum, 0), mask=final_partial_mask),
                        mask=final_partial_mask,
                    )
                    final_partial_nan = rr.vdup(
                        rr.vreduce_max(
                            rr.vload(q_maximum, VECTOR_FLOAT_ELEMENTS),
                            mask=final_partial_mask,
                        ),
                        mask=final_partial_mask,
                    )
                    final_partial_maximum = rr.vmax(
                        final_partial_maximum,
                        rr.vload_broadcast(partial, 0),
                        mask=final_partial_mask,
                    )
                    final_partial_nan = rr.vmax(
                        final_partial_nan,
                        rr.vload_broadcast(partial, 1),
                        mask=final_partial_mask,
                    )
                    rr.vmem_bar("vld_vst")
                    rr.vstore_first(partial, 0, final_partial_maximum)
                    rr.vstore_first(partial, 1, final_partial_nan)
                copy(
                    tile_slice(
                        partials,
                        (1, MAXIMUM_PARTIAL_ELEMENTS),
                        (block * VECTOR_SUBBLOCKS + subblock, 0),
                    ),
                    partial,
                )

    @jit
    def assemble_nope_rows(self, valid_rows, source, target, scale_buffer):
        if dsl.const_expr(self.qkv_quant_mode == 2):
            with vf(mode="simd"):
                mask = rr.full_mask()
                for local_row in range(valid_rows):
                    input_base = local_row * LATENT
                    output_base = local_row * (LATENT + self.Dr)
                    maximum = rr.vdups(0.0, dtypes.float32, mask=mask)
                    for offset in range(0, LATENT, VECTOR):
                        values = self.store_bf16_slice(
                            source, mask, input_base, offset, target, output_base
                        )
                        maximum = rr.vmax(
                            maximum, rr.vabs(values, mask=mask), mask=mask
                        )
                    stats_base = local_row * 2 * VECTOR
                    rr.vstore(scale_buffer, stats_base, maximum, mask)
        elif dsl.const_expr(self.qkv_quant_mode == 3):
            with vf(mode="simd"):
                mask = rr.full_mask()
                for local_row in range(valid_rows):
                    input_base = local_row * LATENT
                    output_base = local_row * (LATENT + self.Dr)
                    for offset in range(0, LATENT, VECTOR):
                        packed_values = rr.vload_unpack(
                            source,
                            input_base + offset,
                            unpack_mode=rr.UnpackMode.UNPACK2,
                        )
                        rr.vstore_pack(
                            target,
                            output_base + offset,
                            packed_values,
                            mask,
                            pack_mode=rr.PackMode.B32_TO_B16,
                        )
        else:
            with vf(mode="simd"):
                mask = rr.full_mask()
                for local_row in range(valid_rows):
                    input_base = local_row * LATENT
                    output_base = local_row * (LATENT + self.Dr)
                    for offset in range(0, LATENT, VECTOR):
                        values = self.store_bf16_slice(
                            source, mask, input_base, offset, target, output_base
                        )

    @jit
    def encode_fp8_row_batch(self, valid_rows, scale_buffer, values, encoded_target):
        with vf(mode="simd"):
            quant_mask = rr.full_mask()
            rr.vmem_bar("vst_vld")
            zero = rr.vdups(0.0, dtypes.float32, mask=quant_mask)
            for local_row in range(valid_rows):
                row_base = local_row * (LATENT + self.Dr)
                broadcast_scale = rr.vload_broadcast(
                    scale_buffer, local_row * 2 * VECTOR
                )
                is_zero = rr.veq(broadcast_scale, zero, mask=quant_mask)
                denominator = rr.vselect(
                    rr.vdups(1.0, dtypes.float32, mask=quant_mask),
                    broadcast_scale,
                    cond_mask=is_zero,
                )
                for quant_offset in range(0, LATENT + self.Dr, VECTOR):
                    normalized = rr.vdiv(
                        rr.vload(values, row_base + quant_offset),
                        denominator,
                        mask=quant_mask,
                        precision_mode=False,
                    )
                    normalized = rr.vselect(zero, normalized, cond_mask=is_zero)
                    encoded = quantize_cast(normalized, quant_mask, False)
                    rr.vstore_pack(
                        encoded_target,
                        row_base + quant_offset,
                        encoded,
                        quant_mask,
                        pack_mode=rr.PackMode.B32_TO_B8,
                    )

    @jit
    def accumulate_assembly_maximum(self, q_maximum, valid_rows, values):
        with vf(mode="simd"):
            max_mask = rr.full_mask()
            rr.vmem_bar("vst_vld")
            q_row_maximum = rr.vload(q_maximum, 0)
            q_row_nan = rr.vload(q_maximum, VECTOR_FLOAT_ELEMENTS)
            one = rr.vdups(1.0, dtypes.float32, mask=max_mask)
            zero = rr.vdups(0.0, dtypes.float32, mask=max_mask)
            for local_row in range(valid_rows):
                for offset in range(0, LATENT + self.Dr, VECTOR):
                    value = self.assembly_storage.load(
                        values, local_row * (LATENT + self.Dr) + offset
                    )
                    q_row_maximum = rr.vmax(
                        q_row_maximum, rr.vabs(value, mask=max_mask), mask=max_mask
                    )
                    q_row_nan = rr.vmax(
                        q_row_nan,
                        rr.vselect(
                            one, zero, cond_mask=rr.vne(value, value, mask=max_mask)
                        ),
                        mask=max_mask,
                    )
            rr.vstore(q_maximum, 0, q_row_maximum, max_mask)
            rr.vstore(q_maximum, VECTOR_FLOAT_ELEMENTS, q_row_nan, max_mask)

    @jit
    def allocate_assembly_row_buffers(self):
        inputs = ring_buffer(
            MemLoc.UB, (self.batch_rows, LATENT), dtypes.bfloat16, depth=2
        )
        outputs = ring_buffer(
            MemLoc.UB,
            (self.batch_rows, LATENT + self.Dr),
            self.assembly_storage.dtype,
            depth=2,
        )
        output_dtype = dtypes.bfloat16
        if dsl.const_expr(self.qkv_quant_mode == 2):
            output_dtype = dtypes.float8_e4m3fn
        encoded_outputs = ring_buffer(
            MemLoc.UB, (self.batch_rows, LATENT + self.Dr), output_dtype, depth=2
        )
        return encoded_outputs, inputs, outputs


class _PrefillPairedMxWqb:
    @jit
    def multiply_mx_pair(self, a, a_l0, k_tile, sa0, scale_groups, group, acc0, b_tile):
        copy(
            a_l0.next_write(),
            tile_slice(a, (self.rows, self.k_l0), (0, k_tile)),
            mx_scale=tile_slice(sa0, (self.rows, scale_groups), (0, group)),
        )
        matmul(acc0, a_l0.next_read(), b_tile, init=group == 0, mx_mode=True)

    def __init__(self, projection):
        self.rows = projection.tile_rows
        self.columns = projection.tile_columns
        self.k_l1 = projection.tile_reduction
        self.k_l0 = projection.l0_reduction
        self.max_lora = projection.resident_qr_width
        self.nz = projection.weight_is_nz

    @jit
    def load_activation_scale(self, dest, scales, reduction, row_tile, engine):
        copy(
            dest[None, 0 : reduction // MX_GROUP_ELEMENTS],
            tile_slice(
                scales,
                dsl.make_tiler(
                    (self.rows, reduction // 64, MX_SCALE_PAIR),
                    alignment=(self.rows, MX_SCALE_PAIR, MX_SCALE_PAIR),
                ),
                (row_tile, 0, 0),
            ),
            plan=engine,
        )

    @jit
    def run(
        self, qr, wqb, qr_scale, weight_scale, projection, paired_rows, publish=True
    ):
        dtype = dtypes.float8_e4m3fn
        reduction = qr.shape[1]
        heads = projection.shape[1] // self.columns
        scale_width = self.max_lora // MX_GROUP_ELEMENTS
        activation = buffer(
            MemLoc.L1, (self.rows, self.max_lora), dtype, data_format="nz"
        )
        partner_l1 = ring_buffer(
            MemLoc.L1, (self.rows, self.k_l1), dtype, depth=1, data_format="nz"
        )
        b_l1 = ring_buffer(
            MemLoc.L1,
            (self.columns, self.k_l1),
            dtype,
            depth=2,
            data_format="nz",
            transpose_storage=self.nz,
        )
        sa_l1 = ring_buffer(
            MemLoc.L1,
            (2 * self.rows, scale_width),
            dtypes.float8_e8m0,
            depth=1,
            data_format="zn",
        )
        sb_l1 = ring_buffer(
            MemLoc.L1,
            (scale_width, self.columns),
            dtypes.float8_e8m0,
            depth=1,
            data_format="nz",
            raw_bytes=self.nz,
        )
        a_l0 = ring_buffer(
            MemLoc.L0A, (self.rows, self.k_l0), dtype, depth=2, data_format="nz"
        )
        b_l0 = ring_buffer(
            MemLoc.L0B, (self.columns, self.k_l0), dtype, depth=2, data_format="nz"
        )
        c_l0 = ring_buffer(
            MemLoc.L0C, (self.rows, self.columns), dtypes.float32, depth=2
        )
        nd_engine = copy_plan(format_transform="nd2nz")
        b_engine = copy_plan(format_transform="nz_weight") if self.nz else nd_engine
        sa_engine = copy_plan(format_transform="mx_scale_and")
        sb_engine = copy_plan(format_transform="mx_scale_bdn")

        core = get_block_idx()
        cores = get_block_num()
        k_panels = reduction // self.k_l1
        tile_groups = (qr.shape[0] + self.rows - 1) // self.rows
        if paired_rows:
            tile_groups = 1
        resident_row = -1
        published_heads = 0
        for task in range(core, tile_groups * heads, cores):
            row_tile = task // heads
            head = task % heads
            if row_tile != resident_row:
                self.run_prepare_buffers(
                    activation,
                    reduction,
                    qr,
                    row_tile,
                    nd_engine,
                    sa_l1,
                    scale_width,
                    qr_scale,
                    sa_engine,
                    paired_rows,
                )
            resident_row = row_tile
            sa_read = sa_l1.next_read()
            sa0 = tile_slice(sa_read, (self.rows, scale_width), (0, 0))
            sa1 = tile_slice(sa_read, (self.rows, scale_width), (1, 0))
            self.load_paired_wqb_operands(
                reduction, weight_scale, heads, head, sb_l1, sb_engine
            )
            sb = sb_l1.next_read()
            acc0 = c_l0.next_write()
            acc1 = c_l0.next_write()
            self.project_paired_mx_panels(
                k_panels,
                b_l1,
                wqb,
                head,
                b_engine,
                activation,
                paired_rows,
                partner_l1,
                qr,
                row_tile,
                nd_engine,
                b_l0,
                sb,
                a_l0,
                sa0,
                acc0,
                sa1,
                acc1,
            )
            published_heads = self.run_prepare_published_heads(
                publish, published_heads, projection, row_tile, head, c_l0, paired_rows
            )
        if dsl.const_expr(publish):
            # Consume the outstanding Vector credits before the next tail chunk.
            for _ in range(min(published_heads, HEAD_PIPELINE_DEPTH)):
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                )
            _sync_ops.cube_sync_all()

    @jit
    def load_paired_wqb_operands(
        self, reduction, weight_scale, heads, head, sb_l1, sb_engine
    ):
        if dsl.const_expr(self.nz):
            packed_width = reduction // 64 * NZ_SCALE_COLUMNS * MX_SCALE_PAIR
            packed_rows = weight_scale.view(
                (heads * self.columns // NZ_SCALE_COLUMNS, packed_width)
            )
            packed = tile_slice(
                packed_rows,
                dsl.make_tiler(
                    (self.columns // NZ_SCALE_COLUMNS, packed_width),
                    alignment=(1, NZ_SCALE_COLUMNS * MX_SCALE_PAIR),
                ),
                (head, 0),
            )
            raw = make_tensor_view(
                sb_l1.next_write_raw(),
                shape=(self.columns // NZ_SCALE_COLUMNS, packed_width),
                data_format="nd",
            )
            copy(raw, packed.view(dtype=dtypes.uint8))
        else:
            copy(
                sb_l1.next_write()[0 : reduction // MX_GROUP_ELEMENTS, None],
                tile_slice(
                    weight_scale,
                    dsl.make_tiler(
                        (self.columns, reduction // 64, MX_SCALE_PAIR),
                        alignment=(self.columns, MX_SCALE_PAIR, MX_SCALE_PAIR),
                    ),
                    (head, 0, 0),
                ),
                plan=sb_engine,
            )

    @jit
    def project_paired_mx_panels(
        self,
        k_panels,
        b_l1,
        wqb,
        head,
        b_engine,
        activation,
        paired_rows,
        partner_l1,
        qr,
        row_tile,
        nd_engine,
        b_l0,
        sb,
        a_l0,
        sa0,
        acc0,
        sa1,
        acc1,
    ):
        for panel in range(k_panels + 1):
            if panel < k_panels:
                copy(
                    b_l1.next_write(),
                    weight_tile(wqb, (self.columns, self.k_l1), (head, panel), self.nz),
                    plan=b_engine,
                )
            if panel > 0:
                a = tile_slice(activation, (self.rows, self.k_l1), (0, panel - 1))
                if paired_rows:
                    copy(
                        partner_l1.next_write(),
                        tile_slice(
                            qr, (self.rows, self.k_l1), (row_tile + 1, panel - 1)
                        ),
                        plan=nd_engine,
                    )
                partner = partner_l1.next_read()
                b = b_l1.next_read()
                for k_tile in range(self.k_l1 // self.k_l0):
                    group = (panel - 1) * (self.k_l1 // self.k_l0) + k_tile
                    scale_groups = self.k_l0 // MX_GROUP_ELEMENTS
                    copy(
                        b_l0.next_write(),
                        tile_slice(b, (self.columns, self.k_l0), (0, k_tile)),
                        mx_scale=tile_slice(
                            sb, (scale_groups, self.columns), (group, 0)
                        ),
                    )
                    b_tile = b_l0.next_read()
                    self.multiply_mx_pair(
                        a, a_l0, k_tile, sa0, scale_groups, group, acc0, b_tile
                    )
                    if paired_rows:
                        self.multiply_mx_pair(
                            partner,
                            a_l0,
                            k_tile,
                            sa1,
                            scale_groups,
                            group,
                            acc1,
                            b_tile,
                        )

    @jit
    def run_prepare_published_heads(
        self, publish, published_heads, projection, row_tile, head, c_l0, paired_rows
    ):
        if dsl.const_expr(publish):
            if published_heads >= HEAD_PIPELINE_DEPTH:
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                )
        copy(
            tile_slice(projection, (self.rows, self.columns), (row_tile, head)),
            c_l0.next_read(),
        )
        if dsl.const_expr(publish):
            cube_sync_block_arrive(_sync_ops.PIPE.FIXPIPE, HEAD_READY_EVENT, mode=2)
            published_heads += 1
        partner_result = c_l0.next_read()
        if paired_rows:
            if dsl.const_expr(publish):
                if published_heads >= HEAD_PIPELINE_DEPTH:
                    _sync_ops.cube_sync_block_wait(
                        _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                    )
            copy(
                tile_slice(projection, (self.rows, self.columns), (row_tile + 1, head)),
                partner_result,
            )
            if dsl.const_expr(publish):
                cube_sync_block_arrive(_sync_ops.PIPE.FIXPIPE, HEAD_READY_EVENT, mode=2)
                published_heads += 1
        return published_heads

    @jit
    def run_prepare_buffers(
        self,
        activation,
        reduction,
        qr,
        row_tile,
        nd_engine,
        sa_l1,
        scale_width,
        qr_scale,
        sa_engine,
        paired_rows,
    ):
        copy(
            activation[None, 0:reduction],
            tile_slice(
                qr,
                dsl.make_tiler(
                    (self.rows, reduction), alignment=(self.rows, self.k_l1)
                ),
                (row_tile, 0),
            ),
            plan=nd_engine,
        )
        sa_write = sa_l1.next_write()
        sa0_tile = tile_slice(sa_write, (self.rows, scale_width), (0, 0))
        self.load_activation_scale(sa0_tile, qr_scale, reduction, row_tile, sa_engine)
        if paired_rows:
            sa1_tile = tile_slice(sa_write, (self.rows, scale_width), (1, 0))
            self.load_activation_scale(
                sa1_tile, qr_scale, reduction, row_tile + 1, sa_engine
            )


class _PrefillWkbFp8Q:
    def __init__(self, reduction, rope_width):
        self.reduction = reduction
        self.rope_width = rope_width
        self.tile_rows = 64
        self.vector_rows = self.tile_rows // VECTOR_SUBBLOCKS
        self.columns = 128
        self.group_rows = 8

    @jit
    def project(self, activation, weights, a_l1, a_l0, b_l0, acc):
        load_engine = copy_plan(format_transform="nd2nz")
        reduction = WKB_C2V_REDUCTION
        for k_tile in range(self.reduction // reduction):
            copy(
                a_l1.next_write(),
                tile_slice(activation, (self.tile_rows, reduction), (0, k_tile)),
                plan=load_engine,
            )
            copy(a_l0.next_write(), a_l1.next_read())
            a = a_l0.next_read()
            for column in range(KV_ELEMENTS // self.columns):
                copy(
                    b_l0.next_write(),
                    tile_slice(weights, (reduction, self.columns), (k_tile, column)),
                    transpose=True,
                )
                matmul(
                    tile_slice(acc, (self.tile_rows, self.columns), (0, column)),
                    a,
                    b_l0.next_read(),
                    init=k_tile == 0,
                )

    @jit
    def stage_values(
        self,
        nope,
        rope,
        values,
        scales,
        start,
        rows,
        batch_scale=False,
        nope_right=None,
    ):
        width = KV_ELEMENTS + self.rope_width
        scale_stride = FRACTAL_BYTES // FLOAT_BYTES
        with vf(mode="simd"):
            mask = rr.full_mask()
            divisor = rr.vdups(E4_MAX, dtypes.float32, mask=mask)
            lanes = rr.varange(0, dtypes.uint32)
            maxima = rr.vdups(0.0, dtypes.float32, mask=mask)
            for row in range(rows):
                even_max = rr.vdups(0.0, dtypes.float32, mask=mask)
                odd_max = even_max
                for segment in dsl.range_constexpr(KV_ELEMENTS // VECTOR):
                    column = segment * VECTOR
                    if dsl.const_expr(nope_right is None):
                        rounded = rr.vcast(
                            rr.vload(nope, (start + row) * KV_ELEMENTS + column),
                            dtypes.bfloat16,
                            mask=mask,
                            rounding=rr.RoundingMode.RN,
                            reg_layout=RegLayout.ZERO,
                        )
                    else:
                        panel_width = KV_ELEMENTS // 2
                        operand = nope if column < panel_width else nope_right
                        rounded = rr.vload_unpack(
                            operand,
                            (start + row) * panel_width + column % panel_width,
                            unpack_mode=rr.UnpackMode.UNPACK2,
                        )
                    value = rr.vcast(rounded, dtypes.float32, mask=mask)
                    rr.vstore(values, row * width + column, value, mask)
                    magnitude = rr.vabs(value, mask=mask)
                    if dsl.const_expr(segment % 2 == 0):
                        even_max = rr.vmax(even_max, magnitude, mask=mask)
                    else:
                        odd_max = rr.vmax(odd_max, magnitude, mask=mask)
                maximum = rr.vmax(even_max, odd_max, mask=mask)
                if dsl.const_expr(self.rope_width):
                    value = rr.vcast(
                        rr.vload_unpack(
                            rope,
                            row * self.rope_width,
                            unpack_mode=rr.UnpackMode.UNPACK2,
                        ),
                        dtypes.float32,
                        mask=mask,
                    )
                    rr.vstore(values, row * width + KV_ELEMENTS, value, mask)
                    maximum = rr.vmax(maximum, rr.vabs(value, mask=mask), mask=mask)
                row_maximum = rr.vdup(rr.vreduce_max(maximum, mask=mask), mask=mask)
                if dsl.const_expr(batch_scale):
                    row_lane = rr.veqs(lanes, row * scale_stride, mask=mask)
                    maxima = rr.vselect(row_maximum, maxima, cond_mask=row_lane)
                else:
                    scale = rr.vdiv(
                        row_maximum, divisor, mask=mask, precision_mode=True
                    )
                    rr.vstore_first(scales, row * scale_stride, scale)
            if dsl.const_expr(batch_scale):
                batch = rr.vdiv(maxima, divisor, mask=mask, precision_mode=True)
                rr.vstore(scales, 0, batch, mask)

    @jit
    def encode(self, values, scales, output, rows):
        width = KV_ELEMENTS + self.rope_width
        with vf(mode="simd"):
            mask = rr.full_mask()
            rr.vmem_bar("vst_vld")
            zero = rr.vdups(0.0, dtypes.float32, mask=mask)
            one = rr.vdups(1.0, dtypes.float32, mask=mask)
            for row in range(rows):
                scale = rr.vload_broadcast(scales, row * (FRACTAL_BYTES // FLOAT_BYTES))
                is_zero = rr.veq(scale, zero, mask=mask)
                denominator = rr.vselect(one, scale, cond_mask=is_zero)
                for segment in dsl.range_constexpr(width // VECTOR):
                    offset = row * width + segment * VECTOR
                    normalized = rr.vdiv(
                        rr.vload(values, offset),
                        denominator,
                        mask=mask,
                        precision_mode=False,
                    )
                    normalized = rr.vselect(zero, normalized, cond_mask=is_zero)
                    rr.vstore_pack(
                        output,
                        offset,
                        quantize_cast(normalized, mask, False),
                        mask,
                        pack_mode=rr.PackMode.B32_TO_B8,
                    )

    @jit
    def run(self, q_nope, wkb, q_rope, q, descale_q):
        reduction = WKB_C2V_REDUCTION
        width = KV_ELEMENTS + self.rope_width
        a_l0, a_l1 = self.run_prepare_a_l0(reduction)
        b_l1 = buffer(
            MemLoc.L1, (self.reduction, KV_ELEMENTS), dtypes.bfloat16, data_format="nz"
        )
        b_l0, c_l0, handoff = self.run_prepare_b_l0(reduction)
        encoded, scales, staged = self.run_prepare_encoded(width)
        rope = None
        subblock = get_subblock_id()
        heads = wkb.shape[0]
        rows = q_nope.shape[0] // heads
        row_tiles = (rows + self.tile_rows - 1) // self.tile_rows
        tokens = q_nope.view((rows, heads * self.reduction))
        q_tokens = q.view((rows, heads * width))
        descale_tokens = descale_q.view((rows, heads))
        if dsl.const_expr(self.rope_width):
            rope = ring_buffer(
                MemLoc.UB, (self.group_rows, self.rope_width), dtypes.bfloat16, depth=2
            )
            rope_tokens = q_rope.view((rows, heads * self.rope_width))
        empty_credit = buffer(MemLoc.UB, (1, VECTOR), dtypes.float32)
        load_engine = copy_plan(format_transform="nd2nz")
        split_engine = copy_plan(split_axis=0)
        tasks = row_tiles * heads
        start = tasks * get_block_idx() // get_block_num()
        end = tasks * (get_block_idx() + 1) // get_block_num()
        for task in range(start, end):
            head = task // row_tiles
            row_tile = task % row_tiles
            if task == start or row_tile == 0:
                copy(
                    b_l1,
                    wkb[head, None, None].view((self.reduction, KV_ELEMENTS)),
                    plan=load_engine,
                    l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL,
                )
            activation = tile_slice(
                tokens, (self.tile_rows, self.reduction), (row_tile, head)
            )
            self.project(activation, b_l1, a_l1, a_l0, b_l0, c_l0.next_write())
            copy(handoff.next_write(), c_l0.next_read(), plan=split_engine)
            nope = handoff.next_read()
            vector_base = row_tile * self.tile_rows + subblock * self.vector_rows
            valid = max(0, min(self.vector_rows, rows - vector_base))
            if valid == 0:
                # A tail with no rows on this subblock still releases the handoff.
                with vf(mode="simd"):
                    mask = rr.full_mask()
                    rr.vstore(empty_credit, 0, rr.vload(nope, 0), mask)
                    rr.vmem_bar("vst_vld")
            for offset in range(0, valid, self.group_rows):
                count = min(self.group_rows, valid - offset)
                first = vector_base + offset
                rope_values = None
                if dsl.const_expr(self.rope_width):
                    copy(
                        rope.next_write()[0:count, None],
                        rope_tokens[
                            first : first + count,
                            head * self.rope_width : (head + 1) * self.rope_width,
                        ],
                    )
                    rope_values = rope.next_read()
                self.stage_values(
                    nope,
                    rope_values,
                    staged.next_write(),
                    scales.next_write(),
                    offset,
                    count,
                )
                scale_values = scales.next_read()
                self.encode(
                    staged.next_read(), scale_values, encoded.next_write(), count
                )
                copy(
                    q_tokens[first : first + count, head * width : (head + 1) * width],
                    encoded.next_read()[0:count, None],
                )
                for row in range(count):
                    token = first + row
                    copy(
                        descale_tokens[token : token + 1, head : head + 1],
                        scale_values[row : row + 1, 0:1],
                    )

    @jit
    def run_prepare_b_l0(self, reduction):
        b_l0 = ring_buffer(
            MemLoc.L0B,
            (reduction, self.columns),
            dtypes.bfloat16,
            depth=2,
            data_format="zn",
        )
        c_l0 = ring_buffer(
            MemLoc.L0C, (self.tile_rows, KV_ELEMENTS), dtypes.float32, depth=2
        )
        handoff = ring_buffer(
            MemLoc.UB,
            (self.vector_rows, KV_ELEMENTS),
            dtypes.float32,
            depth=2,
            cross_core=True,
        )
        return b_l0, c_l0, handoff

    @jit
    def run_prepare_a_l0(self, reduction):
        a_l1 = ring_buffer(
            MemLoc.L1,
            (self.tile_rows, reduction),
            dtypes.bfloat16,
            depth=2,
            data_format="nz",
        )
        a_l0 = ring_buffer(
            MemLoc.L0A, (self.tile_rows, reduction), dtypes.bfloat16, depth=2
        )
        return a_l0, a_l1

    @jit
    def run_prepare_encoded(self, width):
        staged = ring_buffer(
            MemLoc.UB, (self.group_rows, width), dtypes.float32, depth=2
        )
        encoded = ring_buffer(
            MemLoc.UB, (self.group_rows, width), dtypes.float8_e4m3fn, depth=2
        )
        scales = ring_buffer(
            MemLoc.UB,
            (self.group_rows, FRACTAL_BYTES // FLOAT_BYTES),
            dtypes.float32,
            depth=2,
        )
        return encoded, scales, staged


class _PrefillMxWqb:
    def __init__(
        self, columns, k_l1, k_l0, q_lora, nz, cache_panels, b_l0_rows, *, half=False
    ):
        self.width = columns
        self.k_l1 = k_l1
        self.k_l0 = k_l0
        self.max_lora = q_lora
        self.nz = nz
        self.wqb_cache_panels = cache_panels
        self.wqb_cache_half_panel = half
        self.cached_bytes = columns * (k_l0 if half else k_l1 * cache_panels)
        self.b_l0_rows = b_l0_rows

    @jit
    def load_wqb_scale(self, weight_scale, sb_l1, head, heads, reduction):
        if dsl.const_expr(self.nz):
            self.load_wqb_scale_prepare_buffers(
                reduction, weight_scale, heads, head, sb_l1
            )
        else:
            copy(
                sb_l1.next_write()[0 : reduction // MX_GROUP_ELEMENTS, None],
                tile_slice(
                    weight_scale,
                    dsl.make_tiler(
                        (self.width, reduction // 64, MX_SCALE_PAIR),
                        alignment=(self.width, MX_SCALE_PAIR, MX_SCALE_PAIR),
                    ),
                    (head, 0, 0),
                ),
                plan=copy_plan(format_transform="mx_scale_bdn"),
            )

    @jit
    def load_wqb_scale_prepare_buffers(
        self, reduction, weight_scale, heads, head, sb_l1
    ):
        packed_width = reduction // 64 * NZ_SCALE_COLUMNS * MX_SCALE_PAIR
        packed_rows = weight_scale.view(
            (heads * self.width // NZ_SCALE_COLUMNS, packed_width)
        )
        packed = tile_slice(
            packed_rows,
            dsl.make_tiler(
                (self.width // NZ_SCALE_COLUMNS, packed_width),
                alignment=(1, NZ_SCALE_COLUMNS * MX_SCALE_PAIR),
            ),
            (head, 0),
        )
        raw = make_tensor_view(
            sb_l1.next_write_raw(),
            shape=(self.width // NZ_SCALE_COLUMNS, packed_width),
            data_format="nd",
        )
        copy(raw, packed.view(dtype=dtypes.uint8))

    @jit
    def wqb_weight_view(self, storage, reduction, offset=0):
        if dsl.const_expr(self.nz):
            return make_tensor_view(
                storage,
                dtype=dtypes.float8_e4m3fn,
                shape=(reduction, self.width),
                offset=offset,
                data_format="nz",
            ).permute(1, 0)
        return make_tensor_view(
            storage,
            dtype=dtypes.float8_e4m3fn,
            shape=(self.width, reduction),
            offset=offset,
            data_format="nz",
        )

    @jit
    def cached_wqb_panel(self, cached_weight, panel):
        return self.wqb_weight_view(
            cached_weight, self.k_l1, panel * self.width * self.k_l1
        )

    @jit
    def wqb_stream_view(self, slot):
        if dsl.const_expr(self.wqb_cache_half_panel):
            return self.wqb_weight_view(slot, self.k_l1)
        return slot

    @jit
    def load_wqb_weight(self, wqb, head, panel, target, reduction=None):
        if dsl.const_expr(reduction is None):
            reduction = self.k_l1
        plan = copy_plan(format_transform="nz_weight" if self.nz else "nd2nz")
        copy(
            target,
            weight_tile(wqb, (self.width, reduction), (head, panel), self.nz),
            plan=plan,
        )

    @jit
    def load_wqb_activation(self, qr, row_tile, panel, qr_l1, tile_rows):
        tiler = dsl.make_tiler(
            (tile_rows, self.k_l1), alignment=(WQB_SMALL_HEAD_ROWS, self.k_l1)
        )
        copy(
            qr_l1.next_write(),
            tile_slice(qr, tiler, (row_tile, panel)),
            plan=copy_plan(format_transform="nd2nz"),
        )

    @jit
    def prefetch_wqb_second_half(self, wqb, head, qb_l1):
        second_half = self.wqb_weight_view(qb_l1.next_write(), self.k_l0)
        self.load_wqb_weight(wqb, head, 1, second_half, self.k_l0)

    @jit
    def load_wqb_prefix(self, wqb, head, cache):
        if dsl.const_expr(self.wqb_cache_half_panel):
            self.load_wqb_weight(
                wqb, head, 0, self.wqb_weight_view(cache, self.k_l0), self.k_l0
            )
        else:
            for panel in range(self.wqb_cache_panels):
                self.load_wqb_weight(
                    wqb, head, panel, self.cached_wqb_panel(cache, panel)
                )

    @jit
    def load_wqb_first_panel(self, qr, row_tile, wqb, head, qr_l1, qb_l1, tile_rows):
        self.load_wqb_activation(qr, row_tile, 0, qr_l1, tile_rows)
        if dsl.const_expr(self.wqb_cache_half_panel):
            self.prefetch_wqb_second_half(wqb, head, qb_l1)
        elif dsl.const_expr(self.wqb_cache_panels == 0):
            self.load_wqb_weight(wqb, head, 0, qb_l1.next_write())

    @jit
    def multiply_wqb_tile(
        self,
        a,
        b,
        a_tile_index,
        b_tile_index,
        group,
        sa,
        sb,
        operands,
        accumulation,
        tile_rows,
    ):
        a_l0, b_l0 = operands.activation, operands.weight
        scale_groups = self.k_l0 // MX_GROUP_ELEMENTS
        a_shape = (tile_rows, self.k_l0)
        a_tile = dsl.make_tiler(a_shape, alignment=(WQB_SMALL_HEAD_ROWS, self.k_l0))
        scale_tile = dsl.make_tiler(
            (tile_rows, scale_groups), alignment=(WQB_SMALL_HEAD_ROWS, scale_groups)
        )
        b_shape = (self.width, self.k_l0)
        a_write = make_tensor_view(a_l0.next_write(), shape=a_shape, data_format="nz")
        b_write = b_l0.next_write()
        if dsl.const_expr(self.b_l0_rows != self.width):
            b_write = make_tensor_view(b_write, shape=b_shape, data_format="nz")
        copy(
            a_write,
            tile_slice(a, a_tile, (0, a_tile_index)),
            mx_scale=tile_slice(sa, scale_tile, (0, group)),
        )
        copy(
            b_write,
            tile_slice(b, b_shape, (0, b_tile_index)),
            mx_scale=tile_slice(sb, (scale_groups, self.width), (group, 0)),
        )
        a_read = make_tensor_view(a_l0.next_read(), shape=a_shape, data_format="nz")
        b_read = b_l0.next_read()
        if dsl.const_expr(self.b_l0_rows != self.width):
            b_read = make_tensor_view(b_read, shape=b_shape, data_format="nz")
        matmul(accumulation, a_read, b_read, init=group == 0, mx_mode=True)

    @jit
    def multiply_wqb_panel(
        self, a, b, panel, sa, sb, operands, accumulation, tile_rows
    ):
        for k in range(self.k_l1 // self.k_l0):
            group = panel * (self.k_l1 // self.k_l0) + k
            self.multiply_wqb_tile(
                a, b, k, k, group, sa, sb, operands, accumulation, tile_rows
            )

    @jit
    def project_wqb(
        self,
        qr,
        row_tile,
        wqb,
        head,
        reduction,
        sa,
        sb,
        accumulation,
        tile_rows,
        buffers,
    ):
        qr_l1, qb_l1 = buffers.activation_l1, buffers.weight_l1
        cached_weight, operands = buffers.cached_weight, buffers.operands
        panels = reduction // self.k_l1
        resident_end = 0
        if dsl.const_expr(self.wqb_cache_half_panel):
            if panels > 1:
                self.load_wqb_activation(qr, row_tile, 1, qr_l1, tile_rows)
                self.load_wqb_weight(
                    wqb, head, 1, self.wqb_stream_view(qb_l1.next_write())
                )
            a = qr_l1.next_read()
            first_half = self.wqb_weight_view(cached_weight, self.k_l0)
            second_half = self.wqb_weight_view(qb_l1.next_read(), self.k_l0)
            self.multiply_wqb_tile(
                a, first_half, 0, 0, 0, sa, sb, operands, accumulation, tile_rows
            )
            self.multiply_wqb_tile(
                a, second_half, 1, 0, 1, sa, sb, operands, accumulation, tile_rows
            )
            resident_end = 1
        elif dsl.const_expr(self.wqb_cache_panels > 0):
            resident_end = min(panels, self.wqb_cache_panels)
            if resident_end < panels:
                self.load_wqb_weight(wqb, head, resident_end, qb_l1.next_write())
            for panel in range(resident_end):
                if panel + 1 < panels:
                    self.load_wqb_activation(qr, row_tile, panel + 1, qr_l1, tile_rows)
                self.multiply_wqb_panel(
                    qr_l1.next_read(),
                    self.cached_wqb_panel(cached_weight, panel),
                    panel,
                    sa,
                    sb,
                    operands,
                    accumulation,
                    tile_rows,
                )
        for panel in range(resident_end, panels):
            # A fixed-K NZ key may have only the last panel left to stream.
            # Avoid lowering an unreachable next-panel copy with zero width.
            if dsl.const_expr(
                not self.nz or self.max_lora // self.k_l1 - self.wqb_cache_panels > 1
            ):
                if panel + 1 < panels:
                    self.load_wqb_activation(qr, row_tile, panel + 1, qr_l1, tile_rows)
                    self.load_wqb_weight(
                        wqb, head, panel + 1, self.wqb_stream_view(qb_l1.next_write())
                    )
            self.multiply_wqb_panel(
                qr_l1.next_read(),
                self.wqb_stream_view(qb_l1.next_read()),
                panel,
                sa,
                sb,
                operands,
                accumulation,
                tile_rows,
            )


@jit
def prefill_project_wkb_k_tile(
    nope, weight, operands, accumulation, part, k, geometry, init
):
    a_l0, b_l0 = operands.activation, operands.weight
    tile_rows, k_width, n_width = geometry.rows, geometry.reduction, geometry.columns
    row_alignment = geometry.row_alignment
    columns_per_half = KV_ELEMENTS // (2 * n_width)
    a_shape = (tile_rows, k_width)
    a_tile = dsl.make_tiler(a_shape, alignment=(row_alignment, k_width))
    c_tile = dsl.make_tiler((tile_rows, n_width), alignment=(row_alignment, n_width))
    b_shape = (k_width, n_width)
    a_write = make_tensor_view(
        make_tensor_view(
            a_l0.next_write(), dtype=dtypes.bfloat16, shape=a_shape, data_format="nd"
        ),
        shape=a_shape,
        data_format="nz",
    )
    copy(a_write, tile_slice(nope, a_tile, (0, k)))
    prefill_project_wkb_k_tile_prepare_buffers(
        a_l0,
        a_shape,
        columns_per_half,
        b_l0,
        b_shape,
        weight,
        k,
        part,
        accumulation,
        c_tile,
        init,
    )


@jit
def prefill_project_wkb_k_tile_prepare_buffers(
    a_l0,
    a_shape,
    columns_per_half,
    b_l0,
    b_shape,
    weight,
    k,
    part,
    accumulation,
    c_tile,
    init,
):
    a = make_tensor_view(
        make_tensor_view(
            a_l0.next_read(), dtype=dtypes.bfloat16, shape=a_shape, data_format="nd"
        ),
        shape=a_shape,
        data_format="nz",
    )
    for column in range(columns_per_half):
        copy(
            make_tensor_view(
                b_l0.next_write(),
                dtype=dtypes.bfloat16,
                shape=b_shape,
                data_format="zn",
            ),
            tile_slice(weight, b_shape, (k, part * columns_per_half + column)),
            transpose=True,
        )
        matmul(
            tile_slice(accumulation, c_tile, (0, column)),
            a,
            make_tensor_view(
                b_l0.next_read(), dtype=dtypes.bfloat16, shape=b_shape, data_format="zn"
            ),
            init=init,
        )


class _PrefillHifWqbWkb:
    """Keep the HiF8 projection and WKB operand in NZ through their handoff."""

    k_l1 = WQB_PROJECTION_REDUCTION
    k_l0 = WQB_L0_REDUCTION

    def __init__(self, nope_columns, rope_columns, weight_is_nz, reduction, rows=None):
        self.dn = nope_columns
        self.dr = rope_columns
        self.width = nope_columns + rope_columns
        self.nz = weight_is_nz
        reuse_weight_panels = rows is None or weight_is_nz
        if rows is None:
            rows = WQB_MEDIUM_HEAD_ROWS
            if self.tile_fits(WQB_LARGE_HEAD_ROWS):
                rows = WQB_LARGE_HEAD_ROWS
        self.rows = rows
        self.q_stripe_columns = KV_ELEMENTS // 4
        if self.ub_bytes(self.rows, KV_ELEMENTS // 2) <= dsl.get_mem_size("ub"):
            self.q_stripe_columns = KV_ELEMENTS // 2
        panel_bytes = self.width * self.k_l1
        spare_l1 = max(0, dsl.get_mem_size("l1") - self.streaming_l1_bytes(self.rows))
        self.panel_count = reduction // self.k_l1
        # ND Decode has a single row tile per head. Stream it through the two L1 slots.
        self.resident_panels = (
            min(self.panel_count, spare_l1 // panel_bytes) if reuse_weight_panels else 0
        )
        self.cache_half_panel = (
            reuse_weight_panels
            and self.resident_panels == 0
            and reduction >= self.k_l1
            and self.k_l1 == 2 * self.k_l0
            and spare_l1 >= self.width * self.k_l0
        )

    def streaming_l1_bytes(self, rows):
        return (
            2 * (rows + self.width) * self.k_l1
            + BF16_BYTES * (2 * rows + KV_ELEMENTS) * self.dn
        )

    def ub_bytes(self, rows, stripe_columns):
        half_cols = self.dn // VECTOR_SUBBLOCKS
        half_rows = rows // VECTOR_SUBBLOCKS
        nope_ub = rows * half_cols * (2 * FLOAT_BYTES + BF16_BYTES)
        rope_ub = half_rows * self.dr * (3 * FLOAT_BYTES + 4 * BF16_BYTES)
        scale_ub = (self.width + VECTOR_FLOAT_ELEMENTS - NZ_COLUMNS + 1) * FLOAT_BYTES
        q_ub = 2 * half_rows * stripe_columns * BF16_BYTES
        peak_ub = (VECTOR_FLOAT_ELEMENTS + MAXIMUM_PARTIAL_ELEMENTS) * FLOAT_BYTES
        return nope_ub + rope_ub + scale_ub + q_ub + peak_ub + FRACTAL_BYTES

    def tile_fits(self, rows):
        return (
            self.streaming_l1_bytes(rows) <= dsl.get_mem_size("l1")
            and 2 * rows * (KV_ELEMENTS // 2) * FLOAT_BYTES <= dsl.get_mem_size("l0c")
            and 2 * rows * self.k_l0 <= dsl.get_mem_size("l0a")
            and self.ub_bytes(rows, KV_ELEMENTS // 4) <= dsl.get_mem_size("ub")
        )

    def fits(self, reduction):
        return (
            reduction % self.k_l1 == 0
            and self.k_l1 % self.k_l0 == 0
            and self.dn % (VECTOR_SUBBLOCKS * NZ_COLUMNS) == 0
            and self.dn % WKB_C2V_REDUCTION == 0
            and self.tile_fits(self.rows)
        )

    @jit
    def weight_view(self, storage, reduction, offset=0):
        if dsl.const_expr(self.nz):
            return make_tensor_view(
                storage, shape=(reduction, self.width), offset=offset, data_format="nz"
            ).permute(1, 0)
        return make_tensor_view(
            storage, shape=(self.width, reduction), offset=offset, data_format="nz"
        )

    @jit
    def resident_weight(self, storage, panel):
        return self.weight_view(storage, self.k_l1, panel * self.width * self.k_l1)

    @jit
    def stream_weight(self, slot):
        if dsl.const_expr(self.cache_half_panel):
            return self.weight_view(slot, self.k_l1)
        return slot

    @jit
    def load_weight(self, target, weight, head, panel, reduction=None):
        if dsl.const_expr(reduction is None):
            reduction = self.k_l1
        plan = copy_plan(format_transform="nz_weight" if self.nz else "nd2nz")
        copy(
            target,
            weight_tile(weight, (self.width, reduction), (head, panel), self.nz),
            plan=plan,
        )

    @jit
    def prefetch_first_weight(self, b_l1, weight, head, resident, panels):
        if dsl.const_expr(self.cache_half_panel):
            second_half = self.weight_view(b_l1.next_write(), self.k_l0)
            self.load_weight(second_half, weight, head, 1, self.k_l0)
        else:
            if resident < panels:
                self.load_weight(b_l1.next_write(), weight, head, resident)

    @jit
    def load_activation(self, target, qr, row, panel):
        copy(
            target,
            tile_slice(qr, (self.rows, self.k_l1), (row, panel)),
            plan=copy_plan(format_transform="nd2nz"),
        )

    @jit
    def multiply_wqb_tile(self, a, b, a_step, b_step, a_l0, b_l0, acc, init):
        a_tile = (self.rows, self.k_l0)
        b_tile = (self.width, self.k_l0)
        a_write = make_tensor_view(
            a_l0.next_write(), dtype=dtypes.hifloat8, shape=a_tile, data_format="nz"
        )
        b_write = make_tensor_view(
            b_l0.next_write(), dtype=dtypes.hifloat8, shape=b_tile, data_format="nz"
        )
        copy(a_write, tile_slice(a, a_tile, (0, a_step)))
        copy(b_write, tile_slice(b, b_tile, (0, b_step)))
        a_read = make_tensor_view(
            a_l0.next_read(), dtype=dtypes.hifloat8, shape=a_tile, data_format="nz"
        )
        b_read = make_tensor_view(
            b_l0.next_read(), dtype=dtypes.hifloat8, shape=b_tile, data_format="nz"
        )
        matmul(acc, a_read, b_read, init=init)

    @jit
    def multiply_wqb_panel(self, a, b, panel, a_l0, b_l0, acc):
        for step in range(self.k_l1 // self.k_l0):
            self.multiply_wqb_tile(
                a, b, step, step, a_l0, b_l0, acc, panel == 0 and step == 0
            )

    @jit
    def project_wqb(
        self, qr, weight, row, head, l1_prefix, a_l1, b_l1, a_l0, b_l0, acc
    ):
        panels, resident = self.panel_count, self.resident_panels
        ctrl = select_cube_saturation(True)
        stream_start = resident
        if dsl.const_expr(self.cache_half_panel):
            if panels > 1:
                self.load_activation(a_l1.next_write(), qr, row, 1)
                self.load_weight(self.stream_weight(b_l1.next_write()), weight, head, 1)
            a = make_tensor_view(a_l1.next_read(), dtype=dtypes.hifloat8)
            first = make_tensor_view(
                self.weight_view(l1_prefix, self.k_l0), dtype=dtypes.hifloat8
            )
            second = make_tensor_view(
                self.weight_view(b_l1.next_read(), self.k_l0), dtype=dtypes.hifloat8
            )
            self.multiply_wqb_tile(a, first, 0, 0, a_l0, b_l0, acc, True)
            self.multiply_wqb_tile(a, second, 1, 0, a_l0, b_l0, acc, False)
            stream_start = 1
        elif dsl.const_expr(self.resident_panels != 0):
            for panel in range(resident):
                if panel + 1 < panels:
                    self.load_activation(a_l1.next_write(), qr, row, panel + 1)
                a = make_tensor_view(a_l1.next_read(), dtype=dtypes.hifloat8)
                b = make_tensor_view(
                    self.resident_weight(l1_prefix, panel), dtype=dtypes.hifloat8
                )
                self.multiply_wqb_panel(a, b, panel, a_l0, b_l0, acc)
        for panel in range(stream_start, panels):
            # A single streamed panel is already prefetched. Omit the dead copy before
            # layout inference, which would resolve its source to a zero-width tile.
            if dsl.const_expr(stream_start + 1 < panels):
                if panel + 1 < panels:
                    self.load_activation(a_l1.next_write(), qr, row, panel + 1)
                    self.load_weight(
                        self.stream_weight(b_l1.next_write()), weight, head, panel + 1
                    )
            a = make_tensor_view(a_l1.next_read(), dtype=dtypes.hifloat8)
            b = make_tensor_view(
                self.stream_weight(b_l1.next_read()), dtype=dtypes.hifloat8
            )
            self.multiply_wqb_panel(a, b, panel, a_l0, b_l0, acc)
        restore_cube_ctrl(ctrl)

    @jit
    def cast_nope_nz(self, source, target, scale, channel_scale, start_column):
        half_cols = self.dn // VECTOR_SUBBLOCKS
        physical_elements = self.rows * half_cols
        raw = make_tensor_view(source, shape=(physical_elements,), data_format="nd")
        packed = make_tensor_view(target, shape=(physical_elements,), data_format="nd")
        plane_extent = self.rows * NZ_COLUMNS
        with vf(mode="simd"):
            mask = rr.full_mask()
            positions = rr.varange(0, dtypes.uint32)
            lane_mask = rr.vdups(NZ_COLUMNS - 1, dtypes.uint32, mask=mask)
            columns = rr.vbitwise_and(positions, lane_mask, mask=mask)
            activation_scale = rr.vload_broadcast(scale, 0)
            for plane in range(half_cols // NZ_COLUMNS):
                weight_scale = rr.vgather_reg(
                    rr.vload(channel_scale, start_column + plane * NZ_COLUMNS), columns
                )
                for offset in range(0, plane_extent, VECTOR_FLOAT_ELEMENTS):
                    index = plane * plane_extent + offset
                    value = rr.vmul(rr.vload(raw, index), weight_scale, mask=mask)
                    value = rr.vmul(value, activation_scale, mask=mask)
                    __encoded = store_bf16_rounded_zero_layout(
                        packed, index, value, mask, mask
                    )

    @jit
    def write_rope(
        self, values, scale, channel_scale, sin, cos, scaled, encoded, rope_mode
    ):
        with vf(mode="simd"):
            mask = rr.full_mask()
            weight_scale = rr.vload(channel_scale, self.dn)
            activation_scale = rr.vload_broadcast(scale, 0)
            for row in range(self.rows // VECTOR_SUBBLOCKS):
                offset = row * self.dr
                value = rr.vmul(rr.vload(values, offset), weight_scale, mask=mask)
                rr.vstore(
                    scaled, offset, rr.vmul(value, activation_scale, mask=mask), mask
                )
        half_rows = self.rows // VECTOR_SUBBLOCKS
        rope_group(
            rope_mode,
            scaled,
            sin,
            cos,
            encoded,
            encoded,
            half_rows,
            False,
            half_rows,
            1,
            0,
            self.dr,
        )

    @jit
    def accumulate_q_peak(self, values, peak, columns):
        words = self.rows // VECTOR_SUBBLOCKS * columns * BF16_BYTES // FLOAT_BYTES
        values = make_tensor_view(
            values, dtype=dtypes.uint32, shape=(words,), data_format="nd"
        )
        with vf(mode="simd"):
            mask = rr.full_mask()
            rr.vmem_bar("vst_vld")
            maximum = rr.vload(peak, 0)
            # Positive BF16 bit patterns are ordered as unsigned integers, with NaNs above +Inf.
            sign_mask = rr.vdups(BF16_ABSOLUTE_MASK, dtypes.uint32, mask=mask)
            for offset in range(0, words, VECTOR_FLOAT_ELEMENTS):
                raw = rr.vload(values, offset)
                lower = rr.vbitwise_and(raw, sign_mask, mask=mask)
                upper = rr.vbitwise_and(
                    rr.vshr(raw, BF16_BYTES * 8, mask=mask), sign_mask, mask=mask
                )
                absolute = rr.vmax(lower, upper, mask=mask)
                maximum = rr.vmax(maximum, absolute, mask=mask)
            rr.vstore(peak, 0, maximum, mask)

    @jit
    def publish_q_peak(self, scratch, peak, vector):
        partials = scratch.view(
            (
                scratch.shape[0] * scratch.shape[1] // MAXIMUM_PARTIAL_ELEMENTS,
                MAXIMUM_PARTIAL_ELEMENTS,
            )
        )
        worker = get_block_idx() * VECTOR_SUBBLOCKS + vector
        gm_partial = tile_slice(partials, (1, MAXIMUM_PARTIAL_ELEMENTS), (worker, 0))
        partial = buffer(MemLoc.UB, (1, MAXIMUM_PARTIAL_ELEMENTS), dtypes.float32)
        copy(partial, gm_partial)
        with vf(mode="simd"):
            mask = rr.full_mask()
            rr.vmem_bar("vst_vld")
            bits = rr.vdup(rr.vreduce_max(rr.vload(peak, 0), mask=mask), mask=mask)
            maximum = rr.vreinterpret(
                rr.vshl(bits, BF16_BYTES * 8, mask=mask), dtypes.float32
            )
            is_nan = rr.vne(maximum, maximum, mask=mask)
            one = rr.vdups(1.0, dtypes.float32, mask=mask)
            zero = rr.vdups(0.0, dtypes.float32, mask=mask)
            found_nan = rr.vselect(one, zero, cond_mask=is_nan)
            maximum = rr.vselect(zero, maximum, cond_mask=is_nan)
            maximum = rr.vmax(maximum, rr.vload_broadcast(partial, 0), mask=mask)
            found_nan = rr.vmax(found_nan, rr.vload_broadcast(partial, 1), mask=mask)
            rr.vmem_bar("vld_vst")
            rr.vstore_first(partial, 0, maximum)
            rr.vstore_first(partial, 1, found_nan)
        copy(gm_partial, partial)

    @jit
    def notify_vectors_after_qr_join(self):
        cube_sync_block_arrive(_sync_ops.PIPE.MTE3, QR_SCALE_READY_VECTOR_EVENT, mode=2)
        vec_sync_block_wait(_sync_ops.PIPE.S, QR_SCALE_READY_VECTOR_EVENT, mode=2)

    @jit
    def run(
        self,
        qr,
        wqb,
        qr_scale,
        weight_scale,
        wkb,
        sin,
        cos,
        q_bf16,
        maximum_scratch,
        rope_mode,
        wait_cache=False,
    ):
        rows = self.rows
        defer_qr_read = wait_cache and maximum_scratch is not None
        half_rows = rows // VECTOR_SUBBLOCKS
        half_cols = self.dn // VECTOR_SUBBLOCKS
        tokens, heads = qr.shape[0], wkb.shape[0]
        panel_columns = KV_ELEMENTS // 2
        fp32, bf16 = dtypes.float32, dtypes.bfloat16
        a_l1, b_l1 = self.allocate_hif_wqb_wkb_buffers(rows)
        l1_prefix = None
        panels = self.panel_count
        resident = self.resident_panels
        a_l0, b_l0, l1_prefix = self.run_prepare_a_l0(rows, panel_columns, l1_prefix)
        c_l0 = ring_buffer(MemLoc.L0C, (rows, panel_columns), fp32, depth=2)
        wkb_l1 = buffer(MemLoc.L1, (self.dn, KV_ELEMENTS), bf16, data_format="nz")
        raw_nope = RingBuffer(
            MemLoc.UB,
            fp32,
            make_layout((rows, half_cols)),
            depth=2,
            data_format="nz",
            physical_layout=make_layout(
                (half_cols // NZ_COLUMNS, rows // NZ_COLUMNS, NZ_COLUMNS, NZ_COLUMNS)
            ),
        )
        local_nope = buffer(MemLoc.UB, (rows, half_cols), bf16, data_format="nz")
        nope_l1 = ring_buffer(
            MemLoc.L1, (rows, self.dn), bf16, depth=2, data_format="nz"
        )
        scale = buffer(MemLoc.UB, (1,), fp32)
        # One physical vector load may run past the final 16-column scale group.
        channel_scale = buffer(
            MemLoc.UB, (1, self.width + VECTOR_FLOAT_ELEMENTS - NZ_COLUMNS), fp32
        )
        if dsl.const_expr(not defer_qr_read):
            if dsl.const_expr(wait_cache):
                # The BF16 path joins QR on Cube before entering the handoff.
                self.notify_vectors_after_qr_join()
            copy(scale, qr_scale)
        vector = get_subblock_id()
        q_stripe_columns = self.q_stripe_columns
        stripes_per_panel = panel_columns // q_stripe_columns
        q_shape = (half_rows, q_stripe_columns)
        q_handoff = None
        q_peak = None
        wkb_ctrl = None
        if dsl.const_expr(maximum_scratch is not None):
            q_handoff = ring_buffer(MemLoc.UB, q_shape, bf16, depth=2)
            q_peak = buffer(MemLoc.UB, (VECTOR_FLOAT_ELEMENTS,), dtypes.uint32)
            with vf(mode="simd"):
                mask = rr.full_mask()
                rr.vstore(q_peak, 0, rr.vdups(0, dtypes.uint32, mask=mask), mask)
        else:
            # WQB switches to HiF8 saturation around its projection.
            wkb_ctrl = select_cube_saturation(False)
        if dsl.const_expr(self.dr != 0):
            rope_shape = (half_rows, self.dr)
            raw_rope = ring_buffer(MemLoc.UB, rope_shape, fp32, depth=2)
            rope_scaled = buffer(MemLoc.UB, rope_shape, fp32)
            rope_encoded = ring_buffer(MemLoc.UB, rope_shape, bf16, depth=2)
            sin_ub = buffer(MemLoc.UB, rope_shape, bf16)
            cos_ub = buffer(MemLoc.UB, rope_shape, bf16)
        q_output = permute(
            q_bf16.view((tokens, heads, KV_ELEMENTS + self.dr)), (1, 0, 2)
        )
        row_tiles = tokens // rows
        start, stop = prefill_head_task_range(
            get_block_idx(), get_block_num(), heads, row_tiles
        )
        prefetch_wkb = (
            wait_cache
            and maximum_scratch is not None
            and self.rows == WQB_MEDIUM_HEAD_ROWS
            and self.resident_panels == 0
            and not self.cache_half_panel
        )
        for task in range(start, stop + 1):
            if dsl.const_expr(prefetch_wkb):
                # Decode has one row tile per head. Load WKB before projecting
                # the following WQB when the WQB weights are streamed.
                if task > start + 1:
                    copy(
                        wkb_l1,
                        wkb[task - 1, None, None].view((self.dn, KV_ELEMENTS)),
                        plan=copy_plan(format_transform="nd2nz"),
                        l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL,
                    )
            if task < stop:
                head, row = task // row_tiles, task % row_tiles
                if task == start or row == 0:
                    self.run_weight_view(
                        l1_prefix, wqb, head, resident, channel_scale, weight_scale
                    )
                acc, projection = accumulator(c_l0, rows, self.width)
                if task == start:
                    copy(
                        wkb_l1,
                        wkb[head, None, None].view((self.dn, KV_ELEMENTS)),
                        plan=copy_plan(format_transform="nd2nz"),
                        l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL,
                    )
                    if dsl.const_expr(not defer_qr_read):
                        self.load_activation(a_l1.next_write(), qr, row, 0)
                    self.prefetch_first_weight(b_l1, wqb, head, resident, panels)
                    if dsl.const_expr(defer_qr_read):
                        # Every Cube has a head task before this grid wait.
                        wait_qr_for_wqb()
                        self.notify_vectors_after_qr_join()
                        copy(scale, qr_scale)
                        self.load_activation(a_l1.next_write(), qr, row, 0)
                self.project_wqb(
                    qr, wqb, row, head, l1_prefix, a_l1, b_l1, a_l0, b_l0, acc
                )
                if dsl.const_expr(wait_cache):
                    if task == start:
                        # Cache uses the Vector cores. Cube can compute the first WQB tile
                        # before waiting to publish its NoPE and RoPE to Vector.
                        _sync_ops.cube_sync_block_wait(
                            _sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2
                        )
                c_l0.next_read()
                # Leading NoPE planes have the same NZ pitch as the full accumulator.
                self.stage_hif_nope_projection(projection, rows, raw_nope)
                if dsl.const_expr(self.dr != 0):
                    copy(
                        raw_rope.next_write(),
                        projection[None, self.dn : self.width],
                        plan=copy_plan(split_axis=0),
                    )
                self.prefetch_and_cast_hif_nope(
                    task,
                    stop,
                    row_tiles,
                    a_l1,
                    qr,
                    b_l1,
                    wqb,
                    resident,
                    panels,
                    raw_nope,
                    local_nope,
                    scale,
                    channel_scale,
                    vector,
                    half_cols,
                    nope_l1,
                )
                if dsl.const_expr(self.dr != 0):
                    batch = row * VECTOR_SUBBLOCKS + vector
                    if rope_mode != 0:
                        copy(sin_ub, tile_slice(sin, rope_shape, (batch, 0)))
                        copy(cos_ub, tile_slice(cos, rope_shape, (batch, 0)))
                    self.write_rope(
                        raw_rope.next_read(),
                        scale,
                        channel_scale,
                        sin_ub,
                        cos_ub,
                        rope_scaled,
                        rope_encoded.next_write(),
                        rope_mode,
                    )
                    encoded = rope_encoded.next_read()
                    if dsl.const_expr(maximum_scratch is not None):
                        self.accumulate_q_peak(encoded, q_peak, self.dr)
                    rope_output = q_output[
                        head, None, KV_ELEMENTS : KV_ELEMENTS + self.dr
                    ]
                    copy(tile_slice(rope_output, rope_shape, (batch, 0)), encoded)
            if task > start:
                current = task - 1
                head, row = current // row_tiles, current % row_tiles
                if dsl.const_expr(not prefetch_wkb):
                    if current > start and row == 0:
                        copy(
                            wkb_l1,
                            wkb[head, None, None].view((self.dn, KV_ELEMENTS)),
                            plan=copy_plan(format_transform="nd2nz"),
                            l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL,
                        )
                nope = nope_l1.next_read()
                head_output = q_output[head, None, 0:KV_ELEMENTS]
                self.project_hif_wkb_parts(
                    panel_columns,
                    c_l0,
                    rows,
                    nope,
                    wkb_l1,
                    a_l0,
                    b_l0,
                    maximum_scratch,
                    head_output,
                    row,
                    stripes_per_panel,
                    q_handoff,
                    q_shape,
                    q_peak,
                    q_stripe_columns,
                    vector,
                )
        if dsl.const_expr(maximum_scratch is not None):
            self.publish_q_peak(maximum_scratch, q_peak, vector)
        else:
            restore_cube_ctrl(wkb_ctrl)

    @jit
    def project_hif_wkb_parts(
        self,
        panel_columns,
        c_l0,
        rows,
        nope,
        wkb_l1,
        a_l0,
        b_l0,
        maximum_scratch,
        head_output,
        row,
        stripes_per_panel,
        q_handoff,
        q_shape,
        q_peak,
        q_stripe_columns,
        vector,
    ):
        for part in range(KV_ELEMENTS // panel_columns):
            wkb_acc, result = accumulator(c_l0, rows, panel_columns)
            for k in range(self.dn // WKB_C2V_REDUCTION):
                prefill_project_wkb_k_tile(
                    nope,
                    wkb_l1,
                    _CubeOperandRings(a_l0, b_l0),
                    wkb_acc,
                    part,
                    k,
                    _WkbTileGeometry(
                        rows,
                        WKB_C2V_REDUCTION,
                        panel_columns,
                        min(rows, WQB_SMALL_HEAD_ROWS),
                    ),
                    k == 0,
                )
            c_l0.next_read()
            if dsl.const_expr(maximum_scratch is None):
                copy(
                    tile_slice(head_output, (rows, panel_columns), (row, part)), result
                )
            else:
                for stripe in range(stripes_per_panel):
                    slot = q_handoff.next_write()
                    for subblock in dsl.range_constexpr(VECTOR_SUBBLOCKS):
                        c = tile_slice(result, q_shape, (subblock, stripe))
                        copy(slot, c.convert(dtypes.bfloat16), dst_subblock=subblock)
                    bf16_values = q_handoff.next_read()
                    self.accumulate_q_peak(bf16_values, q_peak, q_stripe_columns)
                    target = tile_slice(
                        head_output,
                        q_shape,
                        (
                            row * VECTOR_SUBBLOCKS + vector,
                            part * stripes_per_panel + stripe,
                        ),
                    )
                    copy(target, bf16_values)

    @jit
    def stage_hif_nope_projection(self, projection, rows, raw_nope):
        nope_projection = make_tensor_view(
            projection,
            shape=(rows, self.dn),
            data_format="nz",
            physical_layout=make_layout(
                (self.dn // NZ_COLUMNS, rows // NZ_COLUMNS, NZ_COLUMNS, NZ_COLUMNS)
            ),
        )
        _dsl_mem_copy(
            raw_nope.next_write(),
            nope_projection.partition(dim=1),
            _copy_options(channel_split=False),
        )

    @jit
    def allocate_hif_wqb_wkb_buffers(self, rows):
        a_l1 = ring_buffer(
            MemLoc.L1, (rows, self.k_l1), dtypes.uint8, depth=2, data_format="nz"
        )
        if dsl.const_expr(self.cache_half_panel):
            b_shape = (self.k_l1, self.width) if self.nz else (self.width, self.k_l1)
            b_l1 = ring_buffer(
                MemLoc.L1, b_shape, dtypes.uint8, depth=2, data_format="nz"
            )
        else:
            b_l1 = ring_buffer(
                MemLoc.L1,
                (self.width, self.k_l1),
                dtypes.uint8,
                depth=2,
                data_format="nz",
                transpose_storage=self.nz,
            )
        return a_l1, b_l1

    @jit
    def run_prepare_a_l0(self, rows, panel_columns, l1_prefix):
        prefix_elements = self.width * (
            self.k_l0 if self.cache_half_panel else self.resident_panels * self.k_l1
        )
        if dsl.const_expr(prefix_elements != 0):
            l1_prefix = buffer(
                MemLoc.L1, (prefix_elements,), dtypes.uint8, data_format="nd"
            )
        # These two rings accommodate both the HiF8 and BF16 operand views.
        a_l0 = ring_buffer(
            MemLoc.L0A, (rows, self.k_l0), dtypes.uint8, depth=2, data_format="nz"
        )
        b_l0 = ring_buffer(
            MemLoc.L0B,
            (panel_columns, self.k_l0),
            dtypes.uint8,
            depth=2,
            data_format="nz",
        )
        return a_l0, b_l0, l1_prefix

    @jit
    def run_weight_view(
        self, l1_prefix, wqb, head, resident, channel_scale, weight_scale
    ):
        if dsl.const_expr(self.cache_half_panel):
            prefix = self.weight_view(l1_prefix, self.k_l0)
            self.load_weight(prefix, wqb, head, 0, self.k_l0)
        elif dsl.const_expr(self.resident_panels != 0):
            for panel in range(resident):
                self.load_weight(
                    self.resident_weight(l1_prefix, panel), wqb, head, panel
                )
        copy(
            channel_scale[None, 0 : self.width],
            tile_slice(weight_scale, (1, self.width), (0, head)),
        )

    @jit
    def prefetch_and_cast_hif_nope(
        self,
        task,
        stop,
        row_tiles,
        a_l1,
        qr,
        b_l1,
        wqb,
        resident,
        panels,
        raw_nope,
        local_nope,
        scale,
        channel_scale,
        vector,
        half_cols,
        nope_l1,
    ):
        if task + 1 < stop:
            next_head, next_row = ((task + 1) // row_tiles, (task + 1) % row_tiles)
            self.load_activation(a_l1.next_write(), qr, next_row, 0)
            self.prefetch_first_weight(b_l1, wqb, next_head, resident, panels)
        self.cast_nope_nz(
            raw_nope.next_read(), local_nope, scale, channel_scale, vector * half_cols
        )
        copy(
            nope_l1.next_write(),
            local_nope,
            plan=copy_plan(split_axis=1),
            part_id=vector,
        )


class _PrefillMxFp8QTilePipeline(_PrefillMxWqb):
    def __init__(
        self, projection, wkb_projection, q_lora, nz, tile_rows=WQB_LARGE_HEAD_ROWS
    ):
        self.wqb_rows = tile_rows
        self.rows = tile_rows // VECTOR_SUBBLOCKS
        self.dn = wkb_projection.reduction
        self.dr = wkb_projection.rope_width
        self.width = self.dn + self.dr
        self.k_l0 = projection.l0_reduction
        self.max_lora = q_lora
        self.wkb_projection = wkb_projection
        wide_wkb_k = 2 * WKB_C2V_REDUCTION
        a_elements = self.wqb_rows * max(self.k_l0, wide_wkb_k * BF16_BYTES)
        b_elements = max(
            self.width * self.k_l0, wkb_projection.columns * wide_wkb_k * BF16_BYTES
        )
        self.wkb_k_l0 = (
            wide_wkb_k
            if (
                self.dn >= wide_wkb_k
                and self.dn % WKB_C2V_REDUCTION == 0
                and 2 * a_elements <= dsl.get_mem_size("l0a")
                and 2 * b_elements <= dsl.get_mem_size("l0b")
            )
            else WKB_C2V_REDUCTION
        )
        self.a_l0_columns = max(self.k_l0, self.wkb_k_l0 * BF16_BYTES)
        self.b_l0_rows = max(
            self.width, wkb_projection.columns * self.wkb_k_l0 * BF16_BYTES // self.k_l0
        )
        remaining_k = self.dn % self.wkb_k_l0
        half_columns = KV_ELEMENTS // 2
        l0b_slot_bytes = self.b_l0_rows * self.k_l0
        self.wkb_tail_columns = wkb_projection.columns
        if remaining_k and remaining_k * half_columns * BF16_BYTES <= l0b_slot_bytes:
            self.wkb_tail_columns = half_columns
        k_l1 = projection.tile_reduction
        if not self.fits(k_l1):
            k_l1 = self.k_l0
        panel_bytes = self.width * k_l1
        free_l1 = dsl.get_mem_size("l1") - self.streaming_l1_bytes(k_l1)
        cache_panels = min(self.max_lora // k_l1, max(0, free_l1 // panel_bytes))
        super().__init__(
            self.width, k_l1, self.k_l0, q_lora, nz, cache_panels, self.b_l0_rows
        )

    def streaming_l1_bytes(self, k_l1):
        return prefill_mm34_l1_bytes(
            self.wqb_rows, self.width, k_l1, self.max_lora, self.dn
        )

    def fits(self, k_l1=None):
        if k_l1 is None:
            k_l1 = self.k_l1
        return (
            self.k_l0 == BF16_BYTES * WKB_C2V_REDUCTION
            and self.max_lora >= k_l1
            and self.max_lora % k_l1 == 0
            and self.streaming_l1_bytes(k_l1) <= dsl.get_mem_size("l1")
        )

    @jit
    def project_wkb(self, nope, weight, a_l0, b_l0, accumulation, part, tile_rows):
        operands = _CubeOperandRings(a_l0, b_l0)
        k_width = self.wkb_k_l0
        full_tiles = self.dn // k_width
        for k in range(full_tiles):
            prefill_project_wkb_k_tile(
                nope,
                weight,
                operands,
                accumulation,
                part,
                k,
                _WkbTileGeometry(tile_rows, k_width, self.wkb_projection.columns),
                k == 0,
            )
        if dsl.const_expr(self.dn % k_width):
            remaining_tile = full_tiles * k_width // WKB_C2V_REDUCTION
            prefill_project_wkb_k_tile(
                nope,
                weight,
                operands,
                accumulation,
                part,
                remaining_tile,
                _WkbTileGeometry(tile_rows, WKB_C2V_REDUCTION, self.wkb_tail_columns),
                False,
            )

    @jit
    def run(
        self,
        qr,
        wqb,
        qr_scale,
        weight_scale,
        wkb,
        sin,
        cos,
        q,
        descale_q,
        rope_mode,
        tile_rows,
    ):
        onchip_rewind(reset_sync_id=True)
        dtype = dtypes.float8_e4m3fn
        reduction = qr.shape[1]
        tokens = qr.shape[0]
        heads = wkb.shape[0]
        scale_width = self.max_lora // MX_GROUP_ELEMENTS
        nd_plan = copy_plan(format_transform="nd2nz")
        split_rows = copy_plan(split_axis=0)
        cached_weight, qb_l1, qr_l1 = self.prepare_fp8_q_tile_buffers(dtype, tile_rows)
        sa_l1, sb_l1 = mx_scale_rings(
            tile_rows, self.wqb_rows, self.width, scale_width, scale_width, self.nz
        )
        nope_storage = buffer(
            MemLoc.L1, (self.wqb_rows, self.dn), dtypes.bfloat16, data_format="nz"
        )
        nope_l1 = make_tensor_view(
            nope_storage, shape=(tile_rows, self.dn), data_format="nz"
        )
        a_l0, b_l0, kb_l1 = self.run_prepare_a_l0(dtype)
        c_l0 = ring_buffer(
            MemLoc.L0C, (self.rows, KV_ELEMENTS), dtypes.float32, depth=2
        )
        half = tile_rows // VECTOR_SUBBLOCKS
        vector_group = self.wkb_projection.group_rows
        result_width = KV_ELEMENTS + self.dr
        panel_width = KV_ELEMENTS // 2
        nope_left, nope_right = self.run_prepare_nope_left(panel_width, half)
        staged = ring_buffer(
            MemLoc.UB, (vector_group, result_width), dtypes.float32, depth=2
        )
        encoded = ring_buffer(MemLoc.UB, (vector_group, result_width), dtype, depth=2)
        scales = ring_buffer(
            MemLoc.UB,
            (vector_group, FRACTAL_BYTES // FLOAT_BYTES),
            dtypes.float32,
            depth=2,
        )
        credit = buffer(MemLoc.UB, (1, VECTOR), dtypes.float32)
        if dsl.const_expr(self.dr):
            cos_buffer, rope_bf16, rope_handoff, sin_buffer = (
                self.allocate_prefill_rope_handoff(half)
            )
            rope_tile = dsl.make_tiler(
                (half, self.dr),
                alignment=(WQB_SMALL_HEAD_ROWS // VECTOR_SUBBLOCKS, self.dr),
            )
        row_tiles = prefill_tail_row_tiles(tokens, tile_rows)
        start, stop = prefill_head_task_range(
            get_block_idx(), get_block_num(), heads, row_tiles
        )
        q_tokens = q.view((tokens, heads * result_width))
        scale_tokens = descale_q.view((tokens, heads))
        vec_sync_block_arrive(_sync_ops.PIPE.MTE3, HEAD_READY_EVENT, mode=2)
        if start == stop:
            _sync_ops.cube_sync_block_wait(_sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2)
        for task in range(start, stop):
            head = task // row_tiles
            row_tile = task % row_tiles
            if task == start or row_tile == 0:
                self.load_wqb_scale(weight_scale, sb_l1, head, heads, reduction)
                self.run_load_wqb_weight(
                    reduction, wqb, head, cached_weight, kb_l1, wkb, nd_plan
                )
            copy(
                sa_l1.next_write()[None, 0 : reduction // MX_GROUP_ELEMENTS],
                tile_slice(
                    qr_scale,
                    dsl.make_tiler(
                        (tile_rows, reduction // 64, MX_SCALE_PAIR),
                        alignment=(WQB_SMALL_HEAD_ROWS, MX_SCALE_PAIR, MX_SCALE_PAIR),
                    ),
                    (row_tile, 0, 0),
                ),
                plan=copy_plan(format_transform="mx_scale_and"),
            )
            if task == start:
                self.load_wqb_first_panel(
                    qr, row_tile, wqb, head, qr_l1, qb_l1, tile_rows
                )
            self.project_wqb(
                qr,
                row_tile,
                wqb,
                head,
                reduction,
                sa_l1.next_read(),
                sb_l1.next_read(),
                make_tensor_view(c_l0.next_write(), shape=(tile_rows, self.width)),
                tile_rows,
                _MxWqbBuffers(
                    qr_l1, qb_l1, cached_weight, _CubeOperandRings(a_l0, b_l0)
                ),
            )
            projected = make_tensor_view(
                c_l0.next_read(), shape=(tile_rows, self.width)
            )
            _dsl_mem_copy(
                nope_l1, projected[None, 0 : self.dn].convert(dtype=dtypes.bfloat16)
            )
            if task + 1 < stop:
                next_task = task + 1
                self.load_wqb_first_panel(
                    qr,
                    next_task % row_tiles,
                    wqb,
                    next_task // row_tiles,
                    qr_l1,
                    qb_l1,
                    tile_rows,
                )
            if task == start:
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2
                )
            if dsl.const_expr(self.dr):
                copy(
                    rope_handoff.next_write(),
                    projected[None, self.dn : self.width],
                    plan=split_rows,
                )
            left_acc = make_tensor_view(
                c_l0.next_write(), shape=(tile_rows, panel_width)
            )
            self.project_wkb(nope_l1, kb_l1, a_l0, b_l0, left_acc, 0, tile_rows)
            self.publish_wkb_half(
                c_l0.next_read(), nope_left.next_write(), half, panel_width, tile_rows
            )
            right_acc = make_tensor_view(
                c_l0.next_write(), shape=(tile_rows, panel_width)
            )
            self.project_wkb(nope_l1, kb_l1, a_l0, b_l0, right_acc, 1, tile_rows)
            self.publish_wkb_half(
                c_l0.next_read(), nope_right.next_write(), half, panel_width, tile_rows
            )
            batch = row_tile * VECTOR_SUBBLOCKS + get_subblock_id()
            first_row = batch * half
            valid = max(0, min(half, tokens - first_row))
            if dsl.const_expr(self.dr):
                rope_values = rope_handoff.next_read()
                if valid > 0:
                    if rope_mode != 0:
                        copy(sin_buffer, tile_slice(sin, rope_tile, (batch, 0)))
                        copy(cos_buffer, tile_slice(cos, rope_tile, (batch, 0)))
                    rope_group(
                        rope_mode,
                        rope_values,
                        sin_buffer,
                        cos_buffer,
                        rope_bf16,
                        rope_bf16,
                        half,
                        False,
                        valid,
                        1,
                        0,
                        self.dr,
                    )
                else:
                    self.release_empty(rope_values, credit)
            nope = nope_left.next_read()
            nope_next = nope_right.next_read()
            if valid == 0:
                self.release_empty_nope(nope, credit)
                self.release_empty_nope(nope_next, credit)
            for offset in range(0, valid, vector_group):
                count = min(vector_group, valid - offset)
                first = first_row + offset
                rope_group_values = None
                if dsl.const_expr(self.dr):
                    rope_group_values = rope_bf16[offset : offset + count, None]
                self.wkb_projection.stage_values(
                    nope,
                    rope_group_values,
                    staged.next_write(),
                    scales.next_write(),
                    offset,
                    count,
                    batch_scale=True,
                    nope_right=nope_next,
                )
                scale_values = scales.next_read()
                self.wkb_projection.encode(
                    staged.next_read(), scale_values, encoded.next_write(), count
                )
                copy(
                    q_tokens[
                        first : first + count,
                        head * result_width : (head + 1) * result_width,
                    ],
                    encoded.next_read()[0:count, None],
                )
                _dsl_mem_copy(
                    scale_tokens[first : first + count, head : head + 1],
                    scale_values[0:count, 0:1],
                )

    @jit
    def prepare_fp8_q_tile_buffers(self, dtype, tile_rows):
        qr_l1 = _RingBufferView(
            ring_buffer(
                MemLoc.L1, (self.wqb_rows, self.k_l1), dtype, depth=2, data_format="nz"
            ),
            (tile_rows, self.k_l1),
            dtype,
            "nz",
        )
        qb_l1 = ring_buffer(
            MemLoc.L1,
            (self.width, self.k_l1),
            dtype,
            depth=2,
            data_format="nz",
            transpose_storage=self.nz,
        )
        cached_weight = None
        if dsl.const_expr(self.wqb_cache_panels > 0):
            bytes_reserved = self.wqb_cache_panels * self.width * self.k_l1
            cached_weight = buffer(
                MemLoc.L1, (bytes_reserved,), dtypes.uint8, data_format="nd"
            )
        return cached_weight, qb_l1, qr_l1

    @jit
    def run_prepare_nope_left(self, panel_width, half):
        nope_capacity = (self.rows, panel_width)
        nope_left = ring_buffer(
            MemLoc.UB,
            (half, panel_width),
            dtypes.bfloat16,
            depth=2,
            capacity=nope_capacity,
            cross_core=True,
        )
        nope_right = ring_buffer(
            MemLoc.UB,
            (half, panel_width),
            dtypes.bfloat16,
            depth=2,
            capacity=nope_capacity,
            cross_core=True,
        )
        return nope_left, nope_right

    @jit
    def run_prepare_a_l0(self, dtype):
        kb_l1 = buffer(
            MemLoc.L1, (self.dn, KV_ELEMENTS), dtypes.bfloat16, data_format="nz"
        )
        a_l0 = ring_buffer(
            MemLoc.L0A,
            (self.wqb_rows, self.a_l0_columns),
            dtype,
            depth=2,
            data_format="nz",
        )
        b_l0 = ring_buffer(
            MemLoc.L0B, (self.b_l0_rows, self.k_l0), dtype, depth=2, data_format="nz"
        )
        return a_l0, b_l0, kb_l1

    @jit
    def allocate_prefill_rope_handoff(self, half):
        rope_capacity = (self.rows, self.dr)
        rope_handoff = ring_buffer(
            MemLoc.UB,
            (half, self.dr),
            dtypes.float32,
            depth=2,
            capacity=rope_capacity,
            cross_core=True,
        )
        rope_bf16 = buffer(
            MemLoc.UB, (half, self.dr), dtypes.bfloat16, capacity=rope_capacity
        )
        sin_buffer = buffer(
            MemLoc.UB, (half, self.dr), dtypes.bfloat16, capacity=rope_capacity
        )
        cos_buffer = buffer(
            MemLoc.UB, (half, self.dr), dtypes.bfloat16, capacity=rope_capacity
        )
        return cos_buffer, rope_bf16, rope_handoff, sin_buffer

    @jit
    def run_load_wqb_weight(
        self, reduction, wqb, head, cached_weight, kb_l1, wkb, nd_plan
    ):
        if dsl.const_expr(self.wqb_cache_panels > 0):
            for panel in range(min(reduction // self.k_l1, self.wqb_cache_panels)):
                self.load_wqb_weight(
                    wqb, head, panel, self.cached_wqb_panel(cached_weight, panel)
                )
        copy(
            kb_l1,
            wkb[head, None, None].view((self.dn, KV_ELEMENTS)),
            plan=nd_plan,
            l2_cache_ctl=WKB_WEIGHT_L2_CACHE_CTL,
        )

    @jit
    def publish_wkb_half(self, accumulation, destination, half, panel_width, tile_rows):
        half_tile = dsl.make_tiler(
            (half, panel_width),
            alignment=(WQB_SMALL_HEAD_ROWS // VECTOR_SUBBLOCKS, panel_width),
        )
        values = make_tensor_view(accumulation, shape=(tile_rows, panel_width))
        for vector_id in dsl.range_constexpr(VECTOR_SUBBLOCKS):
            subblock = tile_slice(values, half_tile, (vector_id, 0))
            copy(destination, subblock.convert(dtypes.bfloat16), dst_subblock=vector_id)

    @jit
    def release_empty_nope(self, value, credit):
        with vf(mode="simd"):
            mask = rr.full_mask()
            packed = rr.vload_unpack(value, 0, unpack_mode=rr.UnpackMode.UNPACK2)
            rr.vstore(credit, 0, rr.vcast(packed, dtypes.float32, mask=mask), mask)
            rr.vmem_bar("vst_vld")

    @jit
    def release_empty(self, value, credit):
        with vf(mode="simd"):
            mask = rr.full_mask()
            rr.vstore(credit, 0, rr.vload(value, 0), mask)
            rr.vmem_bar("vst_vld")


class _PerTokenHeadQStrategy:
    def __init__(self, N, Dr, batch_rows, absorb_tile_rows, query_prepare):
        query_prepare = _QueryPrepare(
            N,
            query_prepare.Dn,
            Dr,
            query_prepare.w_qr_quant_mode,
            mx_token_batch_rows=8,
        )
        self.assemble = _Assemble(N, Dr, 2, batch_rows, absorb_tile_rows, query_prepare)

    @jit
    def finish(
        self, q_fp32: Tensor, q: Tensor, descale_q: Tensor, scratch_fp32: Tensor
    ):
        return


class _Hif8OutputQuantize:
    def __init__(self, width):
        self.width = width
        self.batch_rows = 8
        self.wide_batch_rows = 16
        self.single = _Hif8Quantize(width, False, _Bfloat16Storage())
        self.batch = _Hif8Quantize(width * self.batch_rows, False, _Bfloat16Storage())
        self.wide_batch = _Hif8Quantize(
            width * self.wide_batch_rows, False, _Bfloat16Storage()
        )
        self.prefill_batch_rows = 64
        self.prefill_batch = None
        # Two BF16 input buffers, two byte output buffers and the aligned scale.
        bytes_per_row = 2 * width * (BF16_BYTES + 1)
        if (
            self.prefill_batch_rows * bytes_per_row + 2 * FRACTAL_BYTES
            <= dsl.get_mem_size("ub")
        ):
            self.prefill_batch = _Hif8Quantize(
                width * self.prefill_batch_rows, False, _Bfloat16Storage()
            )

    @jit
    def run_prefill(self, values_fp32, quantized_values, descale_output):
        scalar = buffer(MemLoc.UB, (1,), dtypes.float32)
        copy(scalar, descale_output)
        if dsl.const_expr(self.prefill_batch is not None):
            rows = values_fp32.shape[0]
            batch = self.prefill_batch_rows
            workers = get_block_num() * VECTOR_SUBBLOCKS
            if rows % batch == 0 and rows >= workers * batch:
                self.prefill_batch.run_with_scale(
                    values_fp32.view((rows // batch, self.width * batch)),
                    quantized_values.view((rows // batch, self.width * batch)),
                    scalar,
                )
            else:
                self.run_with_scale(values_fp32, quantized_values, scalar)
        else:
            self.run_with_scale(values_fp32, quantized_values, scalar)

    @jit
    def run(
        self, values_fp32: Tensor, quantized_values: Tensor, descale_output: Tensor
    ):
        scalar = buffer(MemLoc.UB, (1,), dtypes.float32)
        copy(scalar, descale_output)
        self.run_with_scale(values_fp32, quantized_values, scalar)

    @jit
    def run_with_scale(
        self, values_fp32: Tensor, quantized_values: Tensor, scalar: Tensor
    ):
        rows = values_fp32.shape[0]
        worker_count = get_block_num() * VECTOR_SUBBLOCKS
        if (
            rows % self.wide_batch_rows == 0
            and rows >= worker_count * self.wide_batch_rows
        ):
            self.wide_batch.run_with_scale(
                values_fp32.view(
                    (rows // self.wide_batch_rows, self.width * self.wide_batch_rows)
                ),
                quantized_values.view(
                    (rows // self.wide_batch_rows, self.width * self.wide_batch_rows)
                ),
                scalar,
            )
        elif rows % self.batch_rows == 0 and rows >= worker_count * self.batch_rows:
            self.batch.run_with_scale(
                values_fp32.view(
                    (rows // self.batch_rows, self.width * self.batch_rows)
                ),
                quantized_values.view(
                    (rows // self.batch_rows, self.width * self.batch_rows)
                ),
                scalar,
            )
        else:
            self.single.run_with_scale(values_fp32, quantized_values, scalar)


class _PerTensorQStrategy:
    def __init__(self, N, Dr, batch_rows, absorb_tile_rows, query_prepare):
        self.assemble = _Assemble(N, Dr, 3, batch_rows, absorb_tile_rows, query_prepare)
        self.maximum = _GlobalMaximum(KV_ELEMENTS + Dr, _Bfloat16Storage())
        self.quantize = _Hif8OutputQuantize(KV_ELEMENTS + Dr)

    @jit
    def finish(
        self, q_fp32: Tensor, q: Tensor, descale_q: Tensor, scratch_fp32: Tensor
    ):
        partial_capacity = scratch_fp32.shape[1] // MAXIMUM_PARTIAL_ELEMENTS
        if get_block_num() * VECTOR_SUBBLOCKS <= partial_capacity:
            local_q_scale = buffer(MemLoc.UB, (1,), dtypes.float32)
            self.maximum.reduce_partials(
                scratch_fp32,
                local_q_scale,
                get_block_num() * VECTOR_SUBBLOCKS,
                partial_capacity,
            )
            if get_block_idx() == 0 and get_subblock_id() == 0:
                copy(descale_q, local_q_scale)
            self.quantize.run_with_scale(q_fp32, q, local_q_scale)
        else:
            if q_fp32.shape[0] >= MAXIMUM_PARALLEL_ROWS:
                self.maximum.run_parallel(
                    q_fp32, descale_q, scratch_fp32, partial_capacity
                )
            elif get_block_idx() == 0 and get_subblock_id() == 0:
                self.maximum.run(q_fp32, descale_q)
            mix_join()
            onchip_rewind()
            self.quantize.run(q_fp32, q, descale_q)
        mix_join()

    @jit
    def finish_accumulated(
        self, q_fp32: Tensor, q: Tensor, descale_q: Tensor, scratch_fp32: Tensor
    ):
        partial_capacity = scratch_fp32.shape[1] // MAXIMUM_PARTIAL_ELEMENTS
        if get_block_num() * VECTOR_SUBBLOCKS <= partial_capacity:
            self.maximum.finish_partials(
                scratch_fp32,
                descale_q,
                get_block_num() * VECTOR_SUBBLOCKS,
                partial_capacity,
            )
        else:
            self.maximum.run_parallel(q_fp32, descale_q, scratch_fp32, partial_capacity)
        mix_join()
        onchip_rewind()
        self.quantize.run_prefill(q_fp32, q, descale_q)
        mix_join()


class _Cache:
    def __init__(self, Dr, w_qr_quant_mode, qkv_quant_mode):
        self.Dr = Dr
        self.w_qr_quant_mode = w_qr_quant_mode
        self.qkv_quant_mode = qkv_quant_mode
        self.quant_dtype = dtypes.float8_e4m3fn
        self.quant_rounding = rr.RoundingMode.RN
        if qkv_quant_mode == 3:
            self.quant_dtype = dtypes.hifloat8
            self.quant_rounding = rr.RoundingMode.RNA
        self.payload_bytes = KV_ELEMENTS + Dr
        if qkv_quant_mode == 0:
            self.payload_bytes = BF16_BYTES * (KV_ELEMENTS + Dr)
        elif qkv_quant_mode == 1:
            self.payload_bytes = (
                KV_ELEMENTS + BF16_BYTES * Dr + FLOAT_BYTES * GROUP_COUNT
            )

    @jit
    def run(
        self,
        rope_mode: int,
        kv_norm_fp32: Tensor,
        kva_matmul_fp32: Tensor,
        descale_x: Tensor,
        descale_wkva: Tensor,
        rope_sin: Tensor,
        rope_cos: Tensor,
        quant_scale_kv: Tensor,
        kv_cache: Tensor,
        cache_index: Tensor,
        cache_mode: int,
        cache_quant_mode: int,
        norm_weight=None,
        norm_eps=1e-5,
        post_norm_scale=1.0,
        fuse_hif_norm=False,
    ):
        input_rows = ring_buffer(MemLoc.UB, (1, KV_ELEMENTS), dtypes.float32, depth=2)
        payload_rows = ring_buffer(
            MemLoc.UB, (1, self.payload_bytes), dtypes.uint8, depth=2
        )
        cache_scale = 1.0
        activation_scale = 1.0
        norm_weight_buffer = None
        if dsl.const_expr(norm_weight is not None):
            norm_weight_buffer = buffer(MemLoc.UB, (1, KV_ELEMENTS), dtypes.float32)
            copy(norm_weight_buffer, norm_weight)
        kv_scales = None
        if dsl.const_expr(fuse_hif_norm):
            kv_scales = buffer(MemLoc.UB, (1, KV_ELEMENTS), dtypes.float32)
            copy(kv_scales, tile_slice(descale_wkva, (1, KV_ELEMENTS), (0, 0)))
            activation_scale = descale_x[0]
        kr_rounded = None
        if dsl.const_expr(self.qkv_quant_mode in (2, 3)):
            cache_scale = quant_scale_kv[0]
        if dsl.const_expr(self.Dr != 0):
            kr_rows = ring_buffer(MemLoc.UB, (1, self.Dr), dtypes.float32, depth=2)
            rope_sin_buffer = buffer(MemLoc.UB, (1, self.Dr), dtypes.bfloat16)
            rope_cos_buffer = buffer(MemLoc.UB, (1, self.Dr), dtypes.bfloat16)
            if dsl.const_expr(self.qkv_quant_mode in (2, 3)):
                kr_rounded = buffer(MemLoc.UB, (1, self.Dr), dtypes.bfloat16)
            if dsl.const_expr(self.w_qr_quant_mode == 2):
                kr_scales = buffer(MemLoc.UB, (1, self.Dr), dtypes.float32)
                copy(
                    kr_scales,
                    tile_slice(descale_wkva, (1, self.Dr), (0, KV_ELEMENTS // self.Dr)),
                )
                activation_scale = descale_x[0]
        worker = get_block_idx() * VECTOR_SUBBLOCKS + get_subblock_id()
        worker_count = get_block_num() * VECTOR_SUBBLOCKS
        for token in range(worker, kv_norm_fp32.shape[0], worker_count):
            slot = cache_index[token]
            if slot >= 0 and slot < kv_cache.shape[0] * kv_cache.shape[1]:
                copy(
                    input_rows.next_write(),
                    tile_slice(kv_norm_fp32, (1, KV_ELEMENTS), (token, 0)),
                )
                values = input_rows.next_read()
                self.prepare_cache_norm_row(
                    fuse_hif_norm,
                    values,
                    kv_scales,
                    activation_scale,
                    norm_weight,
                    norm_weight_buffer,
                    norm_eps,
                    post_norm_scale,
                )
                payload = payload_rows.next_write()
                self.encode_cache_nope(
                    cache_quant_mode,
                    values,
                    payload,
                    norm_weight,
                    norm_eps,
                    norm_weight_buffer,
                    post_norm_scale,
                    cache_scale,
                )
                if dsl.const_expr(self.Dr != 0):
                    copy(
                        kr_rows.next_write(),
                        tile_slice(
                            kva_matmul_fp32,
                            (1, self.Dr),
                            (token, KV_ELEMENTS // self.Dr),
                        ),
                    )
                    kr = kr_rows.next_read()
                    if dsl.const_expr(self.w_qr_quant_mode == 2):
                        with vf(mode="simd"):
                            mask = rr.full_mask()
                            value = rr.vmul(
                                rr.vload(kr, 0), rr.vload(kr_scales, 0), mask=mask
                            )
                            rr.vstore(
                                kr,
                                0,
                                rr.vmuls(value, activation_scale, mask=mask),
                                mask,
                            )
                            rr.vmem_bar("vst_vld")
                    if rope_mode != 0:
                        copy(
                            rope_sin_buffer,
                            tile_slice(rope_sin, (1, self.Dr), (token, 0)),
                        )
                        copy(
                            rope_cos_buffer,
                            tile_slice(rope_cos, (1, self.Dr), (token, 0)),
                        )
                    if dsl.const_expr(self.qkv_quant_mode in (0, 1)):
                        kr_offset_bytes = KV_ELEMENTS
                        if cache_quant_mode == 0:
                            kr_offset_bytes = KV_ELEMENTS * BF16_BYTES
                        kr_target = make_tensor_view(
                            payload,
                            dtype=dtypes.bfloat16,
                            shape=(1, self.Dr),
                            offset=kr_offset_bytes,
                        )
                        rope_row(
                            kr,
                            0,
                            rope_sin_buffer,
                            rope_cos_buffer,
                            kr_target,
                            rope_mode,
                            cache_sat=True,
                        )
                    else:
                        rope_row(
                            kr,
                            0,
                            rope_sin_buffer,
                            rope_cos_buffer,
                            kr_rounded,
                            rope_mode,
                            cache_sat=True,
                        )
                        with vf(mode="simd"):
                            mask = rr.full_mask()
                            value = rr.vcast(
                                rr.vload_unpack(
                                    kr_rounded, 0, unpack_mode=rr.UnpackMode.UNPACK2
                                ),
                                dtypes.float32,
                                mask=mask,
                            )
                            encoded = quantize_cast(
                                rr.vmuls(value, cache_scale, mask=mask),
                                mask,
                                self.qkv_quant_mode == 3,
                            )
                            rr.vstore_pack(
                                payload,
                                KV_ELEMENTS,
                                rr.vreinterpret(encoded, dtypes.float8_e4m3fn),
                                mask,
                                pack_mode=rr.PackMode.B32_TO_B8,
                            )
                ready = payload_rows.next_read()
                self.store_cache_payload(
                    cache_quant_mode, kv_cache, slot, ready, cache_mode
                )

    @jit
    def encode_cache_nope(
        self,
        cache_quant_mode,
        values,
        payload,
        norm_weight,
        norm_eps,
        norm_weight_buffer,
        post_norm_scale,
        cache_scale,
    ):
        if dsl.const_expr(self.qkv_quant_mode == 0):
            if cache_quant_mode == 0:
                self.encode_bf16(values, payload)
            else:
                self.encode_group(values, payload)
        elif dsl.const_expr(self.qkv_quant_mode == 1):
            self.encode_group(values, payload)
        else:
            with vf(mode="simd"):
                mask = rr.full_mask()
                denominator = rr.vdups(1.0, dtypes.float32, mask=mask)
                if dsl.const_expr(norm_weight is not None):
                    denominator = row_rms_denominator(
                        values, KV_ELEMENTS, float(KV_ELEMENTS), norm_eps, mask
                    )
                for offset in range(0, KV_ELEMENTS, VECTOR_ELEMENTS):
                    value = rr.vload(values, offset)
                    if dsl.const_expr(norm_weight is not None):
                        value = rr.vdiv(
                            value, denominator, mask=mask, precision_mode=True
                        )
                        value = rr.vmul(
                            value, rr.vload(norm_weight_buffer, offset), mask=mask
                        )
                        value = rr.vmuls(value, post_norm_scale, mask=mask)
                    value = rr.vmuls(value, cache_scale, mask=mask)
                    encoded = quantize_cast(value, mask, self.qkv_quant_mode == 3)
                    rr.vstore_pack(
                        payload,
                        offset,
                        rr.vreinterpret(encoded, dtypes.float8_e4m3fn),
                        mask,
                        pack_mode=rr.PackMode.B32_TO_B8,
                    )

    @jit
    def prepare_cache_norm_row(
        self,
        fuse_hif_norm,
        values,
        kv_scales,
        activation_scale,
        norm_weight,
        norm_weight_buffer,
        norm_eps,
        post_norm_scale,
    ):
        if dsl.const_expr(fuse_hif_norm):
            with vf(mode="simd"):
                mask = rr.full_mask()
                for offset in range(0, KV_ELEMENTS, VECTOR_FLOAT_ELEMENTS):
                    raw = rr.vload(values, offset)
                    with_weight_scale = rr.vmul(
                        raw, rr.vload(kv_scales, offset), mask=mask
                    )
                    rr.vstore(
                        values,
                        offset,
                        rr.vmuls(with_weight_scale, activation_scale, mask=mask),
                        mask,
                    )
                rr.vmem_bar("vst_vld")
        if dsl.const_expr(norm_weight is not None and self.qkv_quant_mode in (0, 1)):
            normalize_fp32_row(
                values,
                values,
                norm_weight_buffer,
                KV_ELEMENTS,
                norm_eps,
                post_norm_scale,
                inplace=True,
            )

    @jit
    def store_cache_payload(self, cache_quant_mode, kv_cache, slot, ready, cache_mode):
        if cache_quant_mode == 1:
            self.store_bsnd(kv_cache, slot, ready)
        elif cache_mode == 0:
            self.store_bsnd(kv_cache, slot, ready)
        else:
            self.store_nz(kv_cache, slot, ready)

    @jit
    def encode_bf16(self, values: Tensor, payload: Tensor):
        bf16_payload = make_tensor_view(
            payload, dtype=dtypes.bfloat16, shape=(1, KV_ELEMENTS + self.Dr)
        )
        with vf(mode="simd"):
            mask = rr.full_mask()
            for offset in range(0, KV_ELEMENTS, VECTOR_ELEMENTS):
                value = bf16_sat_input(rr.vload(values, offset), mask)
                __encoded = store_bf16_rounded_zero_layout(
                    bf16_payload, offset, value, mask, mask
                )

    @jit
    def encode_group(self, values: Tensor, payload: Tensor):
        scale_payload = make_tensor_view(
            payload,
            dtype=dtypes.float32,
            shape=(1, GROUP_COUNT),
            offset=KV_ELEMENTS + BF16_BYTES * self.Dr,
        )
        with vf(mode="simd"):
            mask = rr.full_mask()
            zero = rr.vdups(0.0, dtypes.float32, mask=mask)
            one = rr.vdups(1.0, dtypes.float32, mask=mask)
            nan = rr.vreinterpret(
                rr.vdups(2143289344, dtypes.uint32, mask=mask), dtypes.float32
            )
            for group in range(GROUP_COUNT):
                maximum = zero
                has_nan = zero
                for step in range(GROUP_ELEMENTS // VECTOR_ELEMENTS):
                    value = rr.vload(
                        values, group * GROUP_ELEMENTS + step * VECTOR_ELEMENTS
                    )
                    maximum = rr.vmax(maximum, rr.vabs(value, mask=mask), mask=mask)
                    has_nan = rr.vmax(
                        has_nan,
                        rr.vselect(
                            one, zero, cond_mask=rr.vne(value, value, mask=mask)
                        ),
                        mask=mask,
                    )
                amax = rr.vdup(rr.vreduce_max(maximum, mask=mask), mask=mask)
                nan_seen = rr.vdup(rr.vreduce_max(has_nan, mask=mask), mask=mask)
                scale = rr.vdiv(
                    rr.vmaxs(amax, CACHE_AMAX_FLOOR, mask=mask),
                    rr.vdups(E4M3_MAX, dtypes.float32, mask=mask),
                    mask=mask,
                    precision_mode=True,
                )
                scale = rr.vselect(
                    nan, scale, cond_mask=rr.vgts(nan_seen, 0.0, mask=mask)
                )
                rr.vstore_first(scale_payload, group, scale)
                for step in range(GROUP_ELEMENTS // VECTOR_ELEMENTS):
                    offset = group * GROUP_ELEMENTS + step * VECTOR_ELEMENTS
                    normalized = rr.vdiv(
                        rr.vload(values, offset), scale, mask=mask, precision_mode=True
                    )
                    encoded = quantize_cast(normalized, mask, False)
                    rr.vstore_pack(
                        payload, offset, encoded, mask, pack_mode=rr.PackMode.B32_TO_B8
                    )

    @jit
    def store_bsnd(self, kv_cache: Tensor, slot: int, payload: Tensor):
        cache_rows = kv_cache[slot // kv_cache.shape[1], None, 0, None].view(
            (kv_cache.shape[1], kv_cache.shape[3])
        )
        copy(
            tile_slice(
                cache_rows,
                dsl.make_tiler((1, kv_cache.shape[3]), alignment=(1, 16)),
                (slot % kv_cache.shape[1], 0),
            ),
            payload[None, 0 : kv_cache.shape[3]],
        )

    @jit
    def store_nz(self, kv_cache: Tensor, slot: int, payload: Tensor):
        page = slot // kv_cache.shape[1]
        row = slot % kv_cache.shape[1]
        physical = kv_cache[page, None, 0, None].view(
            (kv_cache.shape[3] // FRACTAL_BYTES, kv_cache.shape[1], FRACTAL_BYTES)
        )
        for chunk in range(kv_cache.shape[3] // FRACTAL_BYTES):
            destination = physical[chunk, row, None].view((1, FRACTAL_BYTES))
            copy(destination, tile_slice(payload, (1, FRACTAL_BYTES), (0, chunk)))


@jit
def prefill_peak_qa_rows(rows, tile_rows, column_tiles, cores):
    complete_tiles = (rows - 1) // tile_rows
    complete_tasks = complete_tiles * column_tiles
    last_rows = rows - complete_tiles * tile_rows
    alignment = _MX_PREFILL_MMAD_ROW_ALIGNMENT
    last_rows = (last_rows + alignment - 1) // alignment * alignment
    peak = complete_tasks // cores * tile_rows + column_tiles // cores * last_rows
    extra_complete = complete_tasks % cores
    extra_last = column_tiles % cores
    if extra_complete > 0:
        peak += tile_rows
        # The final row tile starts at extra_complete and wraps to core zero.
        if extra_complete + extra_last > cores:
            peak += last_rows
    elif extra_last > 0:
        peak += last_rows
    return peak


@jit
def prefill_front_rows_for_cores(
    rows, max_rows, columns, tile_columns, cores, clipped_tail=False, balance_waves=True
):
    tile_rows = max_rows
    if dsl.const_expr(max_rows > _MX_PREFILL_MIN_FRONT_ROWS):
        column_tiles = (columns + tile_columns - 1) // tile_columns
        max_row_tiles = (rows + max_rows - 1) // max_rows
        waves = 1
        if dsl.const_expr(balance_waves):
            waves = (max_row_tiles * column_tiles + cores - 1) // cores
        row_slots = waves * cores // column_tiles
        if row_slots > 0:
            alignment = _MX_PREFILL_FRONT_ROW_ALIGNMENT
            rows_per_slot = (rows + row_slots - 1) // row_slots
            aligned_rows = (rows_per_slot + alignment - 1) // alignment * alignment
            tile_rows = max(_MX_PREFILL_MIN_FRONT_ROWS, min(max_rows, aligned_rows))
        if dsl.const_expr(balance_waves):
            tile_rows = prefill_front_rows_for_cores_prefill_peak_qa_rows(
                waves,
                tile_rows,
                max_rows,
                clipped_tail,
                rows,
                column_tiles,
                cores,
                tile_columns,
                columns,
                max_row_tiles,
            )
    return tile_rows


@jit
def prefill_front_rows_for_cores_prefill_peak_qa_rows(
    waves,
    tile_rows,
    max_rows,
    clipped_tail,
    rows,
    column_tiles,
    cores,
    tile_columns,
    columns,
    max_row_tiles,
):
    if waves > 1 and tile_rows < max_rows:
        if dsl.const_expr(clipped_tail):
            prior_peak = prefill_peak_qa_rows(rows, max_rows, column_tiles, cores)
            new_peak = prefill_peak_qa_rows(rows, tile_rows, column_tiles, cores)
            if new_peak >= prior_peak:
                tile_rows = max_rows
        else:
            missing_columns = column_tiles * tile_columns - columns
            if missing_columns > 0 and cores % column_tiles != 0:
                # A core changing column indices cannot get consecutive short tiles.
                prior_wave_columns = (
                    waves * tile_columns - (waves + 1) // 2 * missing_columns
                )
                prior_mean_columns = (max_row_tiles * columns + cores - 1) // cores
                prior_min = max(prior_wave_columns, prior_mean_columns) * max_rows
                new_max = waves * tile_columns * tile_rows
                if new_max >= prior_min:
                    tile_rows = max_rows
    return tile_rows


class _PrefillQaRowPipeline(_QaScaleTransfer):
    def __init__(
        self,
        width,
        mode,
        nz,
        bm,
        splits,
        row_major=False,
        columns=QA_PIPELINE_COLUMNS,
        dynamic_width=False,
    ):
        self.dynamic_width = dynamic_width
        self.width = width
        self.mode = mode
        self.nz = nz
        self.bm = bm
        self.splits = splits
        self.row_major = row_major
        self.columns = columns
        self.nc = width // self.columns
        self.l1_reduction = QA_PIPELINE_REDUCTION
        self.l0_reduction = QA_PIPELINE_REDUCTION

    @jit
    def project(
        self,
        x: Tensor,
        weight: Tensor,
        descale_activation: Tensor,
        descale_weight: Tensor,
        partial: Tensor,
        front=None,
    ):
        width = self.width
        column_tiles = self.nc
        if dsl.const_expr(self.dynamic_width):
            width = weight.shape[1] if self.nz else weight.shape[0]
            column_tiles = width // self.columns
        dtype = dtypes.float8_e4m3fn
        cube_dtype = dtypes.float8_e4m3fn
        if dsl.const_expr(self.mode == 2):
            dtype = dtypes.uint8
            cube_dtype = dtypes.hifloat8
        if dsl.const_expr(front is None):
            a0, a1, b1 = self.allocate_prefill_qa_cube_buffers(dtype, cube_dtype)
            b0, c0 = self.project_prepare_b0(cube_dtype)
        else:
            a1, b1, a0, b0, c0 = front[0], front[1], front[2], front[3], front[4]
        ae = copy_plan(format_transform="nd2nz")
        be = copy_plan(format_transform="nd2nz")
        if dsl.const_expr(self.nz):
            be = copy_plan(format_transform="nz_weight")
        if dsl.const_expr(self.mode == 1):
            if dsl.const_expr(front is None):
                sa, sb = self.make_qa_scale_rings()
            else:
                sa, sb = front[5], front[6]
            sae = copy_plan(format_transform="mx_scale_and")
            sbe = copy_plan(format_transform="mx_scale_bdn")
        rows = x.shape[0]
        task_start = get_block_idx()
        task_stride = get_block_num()
        tile_rows = self.bm
        row_alignment = 32
        if dsl.const_expr(self.mode == 1 and self.row_major and self.splits == 1):
            tile_rows = prefill_front_rows_for_cores(
                rows, self.bm, width, self.columns, task_stride, clipped_tail=True
            )
        activation_l0_tile, activation_scale_tile, activation_tile = (
            self.project_prepare_activation_l0_tile(tile_rows, row_alignment)
        )
        output_tile = dsl.make_tiler(
            (tile_rows, self.columns), alignment=(row_alignment, self.columns)
        )
        row_tiles = (rows + tile_rows - 1) // tile_rows
        task_count = row_tiles * column_tiles * self.splits
        for task in range(task_start, task_count, task_stride):
            split = task % self.splits
            tile = task // self.splits
            mt = tile // column_tiles
            nt = tile % column_tiles
            valid_rows = min(tile_rows, rows - mt * tile_rows)
            acc_slot, acc = accumulator(c0, valid_rows, self.columns)
            sa_full = None
            sb_full = None
            if dsl.const_expr(self.mode == 1):
                sa_full, sb_full = self.load_scales(
                    descale_activation,
                    descale_weight,
                    sa,
                    sb,
                    sae,
                    sbe,
                    width,
                    x.shape[1],
                    valid_rows,
                    mt,
                    nt,
                    tile_rows,
                )
            start = split * (x.shape[1] // self.l1_reduction) // self.splits
            stop = (split + 1) * (x.shape[1] // self.l1_reduction) // self.splits
            for kt in range(start, stop + 1):
                if kt < stop:
                    copy(
                        make_tensor_view(
                            a1.next_write(), shape=(valid_rows, self.l1_reduction)
                        ),
                        tile_slice(x, activation_tile, (mt, kt)),
                        plan=ae,
                    )
                    copy(
                        b1.next_write(),
                        weight_tile(
                            weight, (self.columns, self.l1_reduction), (nt, kt), self.nz
                        ),
                        plan=be,
                    )
                if kt > start:
                    av = make_tensor_view(
                        a1.next_read(), shape=(valid_rows, self.l1_reduction)
                    )
                    bv = b1.next_read()
                    self.multiply_prefill_qa_panel(
                        kt,
                        a0,
                        valid_rows,
                        av,
                        activation_l0_tile,
                        sa_full,
                        activation_scale_tile,
                        b0,
                        bv,
                        sb_full,
                        acc_slot,
                        start,
                    )
                    if dsl.const_expr(self.l1_reduction == self.l0_reduction):
                        matmul(
                            acc_slot,
                            make_tensor_view(
                                a0.next_read(), shape=(valid_rows, self.l0_reduction)
                            ),
                            b0.next_read(),
                            init=kt == start + 1,
                            mx_mode=self.mode == 1,
                        )
            dest = self.prefill_qa_output_tile(
                partial, row_tiles, width, output_tile, split, mt, nt, task
            )
            c0.next_read()
            copy(dest[0:valid_rows, None], acc)

    @jit
    def multiply_prefill_qa_panel(
        self,
        kt,
        a0,
        valid_rows,
        av,
        activation_l0_tile,
        sa_full,
        activation_scale_tile,
        b0,
        bv,
        sb_full,
        acc_slot,
        start,
    ):
        if dsl.const_expr(self.l1_reduction > self.l0_reduction):
            for inner in range(self.l1_reduction // self.l0_reduction):
                scale_tile = (kt - 1) * (self.l1_reduction // self.l0_reduction) + inner
                copy(
                    make_tensor_view(
                        a0.next_write(), shape=(valid_rows, self.l0_reduction)
                    ),
                    make_tensor_view(
                        tile_slice(av, activation_l0_tile, (0, inner)),
                        shape=(valid_rows, self.l0_reduction),
                    ),
                    mx_scale=tile_slice(
                        sa_full, activation_scale_tile, (0, scale_tile)
                    ),
                )
                copy(
                    b0.next_write(),
                    tile_slice(bv, (self.columns, self.l0_reduction), (0, inner)),
                    mx_scale=tile_slice(
                        sb_full,
                        (self.l0_reduction // 32, self.columns),
                        (scale_tile, 0),
                    ),
                )
                matmul(
                    acc_slot,
                    make_tensor_view(
                        a0.next_read(), shape=(valid_rows, self.l0_reduction)
                    ),
                    b0.next_read(),
                    init=(kt == start + 1 and inner == 0),
                    mx_mode=True,
                )
        elif dsl.const_expr(self.mode == 1):
            copy(
                make_tensor_view(
                    a0.next_write(), shape=(valid_rows, self.l0_reduction)
                ),
                make_tensor_view(av, shape=(valid_rows, self.l0_reduction)),
                mx_scale=tile_slice(sa_full, activation_scale_tile, (0, kt - 1)),
            )
            copy(
                b0.next_write(),
                bv,
                mx_scale=tile_slice(
                    sb_full, (self.l0_reduction // 32, self.columns), (kt - 1, 0)
                ),
            )
        else:
            copy(
                make_tensor_view(
                    a0.next_write(), shape=(valid_rows, self.l0_reduction)
                ),
                make_tensor_view(
                    make_tensor_view(av, dtype=dtypes.hifloat8),
                    shape=(valid_rows, self.l0_reduction),
                ),
            )
            copy(b0.next_write(), make_tensor_view(bv, dtype=dtypes.hifloat8))

    @jit
    def allocate_prefill_qa_cube_buffers(self, dtype, cube_dtype):
        a1 = ring_buffer(
            MemLoc.L1, (self.bm, self.l1_reduction), dtype, depth=2, data_format="nz"
        )
        b1 = ring_buffer(
            MemLoc.L1,
            (self.columns, self.l1_reduction),
            dtype,
            depth=2,
            data_format="nz",
            transpose_storage=self.nz,
        )
        a0 = ring_buffer(
            MemLoc.L0A,
            (self.bm, self.l0_reduction),
            cube_dtype,
            depth=1 if self.bm * self.l0_reduction > 32768 else 2,
            data_format="nz",
        )
        return a0, a1, b1

    @jit
    def project_prepare_activation_l0_tile(self, tile_rows, row_alignment):
        activation_tile = dsl.make_tiler(
            (tile_rows, self.l1_reduction), alignment=(row_alignment, self.l1_reduction)
        )
        activation_l0_tile = dsl.make_tiler(
            (tile_rows, self.l0_reduction), alignment=(row_alignment, self.l0_reduction)
        )
        scale_groups = self.l0_reduction // MX_GROUP_ELEMENTS
        activation_scale_tile = dsl.make_tiler(
            (tile_rows, scale_groups), alignment=(row_alignment, scale_groups)
        )
        return activation_l0_tile, activation_scale_tile, activation_tile

    @jit
    def project_prepare_b0(self, cube_dtype):
        b0 = ring_buffer(
            MemLoc.L0B,
            (self.columns, self.l0_reduction),
            cube_dtype,
            depth=1 if self.columns * self.l0_reduction > 32768 else 2,
            data_format="nz",
        )
        c0 = ring_buffer(MemLoc.L0C, (self.bm, self.columns), dtypes.float32, depth=1)
        return b0, c0

    @jit
    def prefill_qa_output_tile(
        self, partial, row_tiles, width, output_tile, split, mt, nt, task
    ):
        if dsl.const_expr(self.row_major):
            row_major_output = partial
            if dsl.const_expr(self.splits > 1):
                row_major_output = partial.view(
                    (self.splits * row_tiles * self.bm, width)
                )
            dest = tile_slice(
                row_major_output, output_tile, (split * row_tiles + mt, nt)
            )
        else:
            dest = tile_slice(partial, (1, self.bm * self.columns), (task, 0)).view(
                (self.bm, self.columns)
            )
        return dest


@jit
def prefill_kva_weight_tile(weight, tiler, col_tile, k_tile, nz):
    if dsl.const_expr(nz):
        return tile_slice(weight, tiler, (k_tile, col_tile))
    return tile_slice(weight, tiler, (col_tile, k_tile))


class _PrefillProjection(_ProjectionGeometry):
    @jit
    def make_prefill_matrix_buffers(self, dtype, cube_dtype):
        a_l1 = self.make_activation_l1_ring(dtype)
        b_l1 = self.make_weight_l1_ring(dtype)
        activation_depth = 1 if self.tile_rows * self.l0_reduction > 32768 else 2
        a_l0, b_l0, c_l0 = self.make_projection_cube_rings(cube_dtype, activation_depth)
        return a_l1, b_l1, a_l0, b_l0, c_l0

    @jit
    def make_prefill_nz_scale_buffers(self, reduction):
        return mx_scale_rings(
            self.tile_rows,
            self.tile_rows,
            self.tile_columns,
            reduction // MX_GROUP_ELEMENTS,
            MAX_REDUCTION_ELEMENTS // MX_GROUP_ELEMENTS,
            True,
        )

    @jit
    def make_prefill_nd_scale_buffers(self):
        groups = MAX_REDUCTION_ELEMENTS // MX_GROUP_ELEMENTS
        return mx_scale_rings(
            self.tile_rows, self.tile_rows, self.tile_columns, groups, groups, False
        )

    @jit
    def make_prefill_buffers(self, front, reduction, dtype, cube_dtype):
        if dsl.const_expr(front is None):
            a_l1, b_l1, a_l0, b_l0, c_l0 = self.make_prefill_matrix_buffers(
                dtype, cube_dtype
            )
            if dsl.const_expr(self.weight_is_nz):
                sa_l1, sb_l1 = self.make_prefill_nz_scale_buffers(reduction)
            else:
                sa_l1, sb_l1 = self.make_prefill_nd_scale_buffers()
        else:
            a_l1, b_l1, a_l0, b_l0, c_l0 = (
                front[0],
                front[1],
                front[2],
                front[3],
                front[4],
            )
            sa_l1, sb_l1 = front[5], front[6]
        return a_l1, b_l1, a_l0, b_l0, c_l0, sa_l1, sb_l1

    @jit
    def load_packed_weight_scale(
        self, reduction, descale_weight, columns, col_tile, tile_columns
    ):
        packed_width = reduction // 64 * NZ_SCALE_COLUMNS * MX_SCALE_PAIR
        packed_rows = descale_weight.view((columns // NZ_SCALE_COLUMNS, packed_width))
        packed = tile_slice(
            packed_rows,
            dsl.make_tiler(
                (tile_columns // NZ_SCALE_COLUMNS, packed_width),
                alignment=(
                    FRACTAL_BYTES // NZ_SCALE_COLUMNS,
                    NZ_SCALE_COLUMNS * MX_SCALE_PAIR,
                ),
            ),
            (col_tile, 0),
        )
        return packed_width, packed_rows, packed

    @jit
    def cached_weight_panel(self, storage, panel, columns, panel_bytes):
        offset = panel * panel_bytes
        if dsl.const_expr(self.weight_is_nz):
            return make_tensor_view(
                storage,
                dtype=dtypes.float8_e4m3fn,
                shape=(self.tile_reduction, columns),
                offset=offset,
                data_format="nz",
            ).permute(1, 0)
        return make_tensor_view(
            storage,
            dtype=dtypes.float8_e4m3fn,
            shape=(columns, self.tile_reduction),
            offset=offset,
            data_format="nz",
        )

    @jit
    def load_l0_weight_panel(
        self, destination, panel, scale, weight_tiler, scale_tile, part, k_group
    ):
        copy(
            destination,
            tile_slice(panel, weight_tiler, (0, part)),
            mx_scale=tile_slice(scale, scale_tile, (k_group, 0)),
        )

    @jit
    def run(
        self,
        activation: Tensor,
        weight_input: Tensor,
        descale_activation: Tensor,
        descale_weight: Tensor,
        projection_fp32: Tensor,
        core_begin: int = 0,
        core_count: int = 0,
        defer_qr: bool = False,
        c_to_v=None,
        front=None,
    ):
        rows = activation.shape[0]
        columns = weight_input.shape[1] if self.weight_is_nz else weight_input.shape[0]
        reduction = activation.shape[1]
        dtype = dtypes.float8_e4m3fn
        cube_dtype = dtype
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            dtype = dtypes.uint8
            cube_dtype = dtypes.hifloat8
        cores = get_block_num()
        if core_count > 0:
            cores = core_count
        row_alignment = 32
        tile_columns = self.tile_columns
        tasks_per_row = (self.columns + tile_columns - 1) // tile_columns
        tile_columns, tasks_per_row = self.choose_prefill_columns(
            front, rows, tile_columns, cores, tasks_per_row
        )
        tile_rows = prefill_front_rows_for_cores(
            rows, self.tile_rows, self.columns, tile_columns, cores
        )
        a_l1, b_l1, a_l0, b_l0, c_l0, sa_l1, sb_l1 = self.make_prefill_buffers(
            front, reduction, dtype, cube_dtype
        )
        sa_engine = copy_plan(format_transform="mx_scale_and")
        sb_engine = copy_plan(format_transform="mx_scale_bdn")
        nd_engine = copy_plan(format_transform="nd2nz")
        b_engine = copy_plan(format_transform="nd2nz")
        if dsl.const_expr(self.weight_is_nz):
            b_engine = copy_plan(format_transform="nz_weight")
        # Only the active layout shrinks. WQA can reuse the original buffers.
        a_l1 = _RingBufferView(a_l1, (tile_rows, self.tile_reduction), dtype, "nz")
        a_l0 = _RingBufferView(a_l0, (tile_rows, self.l0_reduction), cube_dtype, "nz")
        activation_l0_tile, activation_tile, sa_l1 = (
            self.run_prepare_activation_l0_tile(
                reduction, sa_l1, tile_rows, row_alignment
            )
        )
        activation_scale_groups = self.l0_reduction // MX_GROUP_ELEMENTS
        scale_l0_tile = dsl.make_tiler(
            (tile_rows, activation_scale_groups),
            alignment=(row_alignment, activation_scale_groups),
        )
        activation_scale_tile = dsl.make_tiler(
            (tile_rows, reduction // 64, MX_SCALE_PAIR),
            alignment=(row_alignment, MX_SCALE_PAIR, MX_SCALE_PAIR),
        )
        weight_l0_tile, weight_l1_tile = self.run_prepare_weight_l0_tile(tile_columns)
        weight_scale_l0_tile = dsl.make_tiler(
            (activation_scale_groups, tile_columns),
            alignment=(activation_scale_groups, FRACTAL_BYTES),
        )
        output_tile = dsl.make_tiler(
            (tile_rows, tile_columns), alignment=(row_alignment, FRACTAL_BYTES)
        )
        task_count = (rows + tile_rows - 1) // tile_rows * tasks_per_row
        first_task = get_block_idx() - core_begin
        panels = reduction // self.tile_reduction
        cached_weight = None
        resident_panels = 0
        scale_resident = False
        resident_panel_bytes = tile_columns * self.tile_reduction
        if dsl.const_expr(
            self.w_qr_quant_mode == 1
            and self.split_l0
            and not self.weight_lookahead
            and not self.join_after_prefetch
        ):
            (
                resident_panel_bytes,
                resident_panels,
                scale_resident,
                cache_bytes,
                max_panel_bytes,
            ) = self.plan_prefill_weight_cache(
                tile_columns,
                defer_qr,
                first_task,
                cores,
                task_count,
                tasks_per_row,
                panels,
                resident_panel_bytes,
                resident_panels,
                scale_resident,
            )
            if dsl.const_expr(cache_bytes >= max_panel_bytes):
                cached_weight = buffer(
                    MemLoc.L1, (cache_bytes,), dtypes.uint8, data_format="nd"
                )
        if defer_qr:
            self.run_get_block_idx(
                core_begin,
                task_count,
                tasks_per_row,
                b_l1,
                weight_input,
                weight_l1_tile,
                b_engine,
            )
        if dsl.const_expr(self.join_after_prefetch):
            self.prefetch_prefill_weight_scale(
                task_count,
                tasks_per_row,
                b_l1,
                weight_input,
                weight_l1_tile,
                b_engine,
                reduction,
                descale_weight,
                columns,
                tile_columns,
                sb_l1,
                sb_engine,
            )
        if dsl.const_expr(self.hif_c2v):
            split_engine = copy_plan(split_axis=0)
        published_heads = 0
        for task in range(first_task, task_count, cores):
            if dsl.const_expr(self.head_pipeline):
                if published_heads >= HEAD_PIPELINE_DEPTH:
                    _sync_ops.cube_sync_block_wait(
                        _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                    )
            row_tile = task // tasks_per_row
            col_tile = task % tasks_per_row
            valid_columns = min(tile_columns, columns - col_tile * tile_columns)
            matmul_rows = tile_rows
            if dsl.const_expr(self.w_qr_quant_mode == 1 and self.split_l0):
                matmul_rows = min(tile_rows, rows - row_tile * tile_rows)
            acc = make_tensor_view(
                c_l0.next_write(), shape=(matmul_rows, valid_columns)
            )
            if dsl.const_expr(self.w_qr_quant_mode == 1):
                copy(
                    (
                        make_tensor_view(
                            sa_l1.next_write(),
                            shape=(matmul_rows, reduction // MX_GROUP_ELEMENTS),
                        )
                        if dsl.const_expr(self.weight_is_nz)
                        else sa_l1.next_write()[
                            0:matmul_rows, 0 : reduction // MX_GROUP_ELEMENTS
                        ]
                    ),
                    tile_slice(
                        descale_activation, activation_scale_tile, (row_tile, 0, 0)
                    ),
                    plan=sa_engine,
                )
                if (not self.join_after_prefetch or task != get_block_idx()) and (
                    not scale_resident or task == first_task
                ):
                    self.load_nz_weight_scales(
                        reduction,
                        descale_weight,
                        columns,
                        col_tile,
                        tile_columns,
                        sb_l1,
                        valid_columns,
                        sb_engine,
                    )
                sa_full = (
                    make_tensor_view(
                        sa_l1.next_read(),
                        shape=(matmul_rows, reduction // MX_GROUP_ELEMENTS),
                    )
                    if dsl.const_expr(self.weight_is_nz)
                    else sa_l1.next_read()[0:matmul_rows, None]
                )
                sb_full = sb_l1.next_read()[None, 0:valid_columns]
            if dsl.const_expr(self.weight_lookahead):
                if (not self.join_after_prefetch or task != get_block_idx()) and (
                    not defer_qr or task != get_block_idx() - core_begin
                ):
                    copy(
                        b_l1.next_write()[0:valid_columns, None],
                        prefill_kva_weight_tile(
                            weight_input, weight_l1_tile, col_tile, 0, self.weight_is_nz
                        ),
                        plan=b_engine,
                    )
            for reduction_tile in range(panels + 1):
                self.prefetch_prefill_reduction_panel(
                    reduction_tile,
                    panels,
                    a_l1,
                    matmul_rows,
                    activation,
                    activation_tile,
                    row_tile,
                    nd_engine,
                    reduction,
                    b_l1,
                    valid_columns,
                    weight_input,
                    weight_l1_tile,
                    col_tile,
                    b_engine,
                    task,
                    defer_qr,
                    first_task,
                    cached_weight,
                    resident_panels,
                    tile_columns,
                    resident_panel_bytes,
                )
                if reduction_tile > 0:
                    a = make_tensor_view(
                        a_l1.next_read(), shape=(matmul_rows, self.tile_reduction)
                    )
                    b = b_l1.next_read()[0:valid_columns, None]
                    if dsl.const_expr(self.split_l0):
                        for l0_tile in range(self.tile_reduction // self.l0_reduction):
                            scale_tile = (reduction_tile - 1) * (
                                self.tile_reduction // self.l0_reduction
                            ) + l0_tile
                            if dsl.const_expr(self.w_qr_quant_mode == 1):
                                copy(
                                    make_tensor_view(
                                        a_l0.next_write(),
                                        shape=(matmul_rows, self.l0_reduction),
                                    ),
                                    make_tensor_view(
                                        tile_slice(a, activation_l0_tile, (0, l0_tile)),
                                        shape=(matmul_rows, self.l0_reduction),
                                    ),
                                    mx_scale=tile_slice(
                                        sa_full, scale_l0_tile, (0, scale_tile)
                                    ),
                                )
                                b_destination = make_tensor_view(
                                    b_l0.next_write(),
                                    shape=(valid_columns, self.l0_reduction),
                                )
                                if dsl.const_expr(cached_weight is not None):
                                    if reduction_tile <= resident_panels:
                                        resident = self.cached_weight_panel(
                                            cached_weight,
                                            reduction_tile - 1,
                                            tile_columns,
                                            resident_panel_bytes,
                                        )
                                        self.load_l0_weight_panel(
                                            b_destination,
                                            resident[0:valid_columns, None],
                                            sb_full,
                                            weight_l0_tile,
                                            weight_scale_l0_tile,
                                            l0_tile,
                                            scale_tile,
                                        )
                                    else:
                                        self.load_l0_weight_panel(
                                            b_destination,
                                            b,
                                            sb_full,
                                            weight_l0_tile,
                                            weight_scale_l0_tile,
                                            l0_tile,
                                            scale_tile,
                                        )
                                else:
                                    self.load_l0_weight_panel(
                                        b_destination,
                                        b,
                                        sb_full,
                                        weight_l0_tile,
                                        weight_scale_l0_tile,
                                        l0_tile,
                                        scale_tile,
                                    )
                            else:
                                copy(
                                    a_l0.next_write(),
                                    tile_slice(
                                        make_tensor_view(a, dtype=dtypes.hifloat8),
                                        activation_l0_tile,
                                        (0, l0_tile),
                                    ),
                                )
                                copy(
                                    make_tensor_view(
                                        b_l0.next_write(),
                                        shape=(valid_columns, self.l0_reduction),
                                    ),
                                    tile_slice(
                                        make_tensor_view(b, dtype=dtypes.hifloat8),
                                        weight_l0_tile,
                                        (0, l0_tile),
                                    ),
                                )
                            matmul(
                                acc,
                                make_tensor_view(
                                    a_l0.next_read(),
                                    shape=(matmul_rows, self.l0_reduction),
                                ),
                                make_tensor_view(
                                    b_l0.next_read(),
                                    shape=(valid_columns, self.l0_reduction),
                                ),
                                init=scale_tile == 0,
                                mx_mode=self.w_qr_quant_mode == 1,
                            )
                    else:
                        if dsl.const_expr(self.w_qr_quant_mode == 1):
                            copy(
                                a_l0.next_write(),
                                a,
                                mx_scale=tile_slice(
                                    sa_full, scale_l0_tile, (0, reduction_tile - 1)
                                ),
                            )
                            copy(
                                make_tensor_view(
                                    b_l0.next_write(),
                                    shape=(valid_columns, self.l0_reduction),
                                ),
                                b,
                                mx_scale=tile_slice(
                                    sb_full,
                                    weight_scale_l0_tile,
                                    (reduction_tile - 1, 0),
                                ),
                            )
                        else:
                            copy(
                                a_l0.next_write(),
                                make_tensor_view(a, dtype=dtypes.hifloat8),
                            )
                            copy(
                                make_tensor_view(
                                    b_l0.next_write(),
                                    shape=(valid_columns, self.l0_reduction),
                                ),
                                make_tensor_view(b, dtype=dtypes.hifloat8),
                            )
                        matmul(
                            acc,
                            a_l0.next_read(),
                            make_tensor_view(
                                b_l0.next_read(),
                                shape=(valid_columns, self.l0_reduction),
                            ),
                            init=reduction_tile == 1,
                            mx_mode=self.w_qr_quant_mode == 1,
                        )
            if dsl.const_expr(self.drain_handoff):
                if published_heads == 0:
                    _sync_ops.cube_sync_block_wait(
                        _sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2
                    )
            if dsl.const_expr(self.hif_c2v):
                c_l0.next_read()
                copy(
                    c_to_v.next_write(),
                    acc,
                    plan=split_engine,
                    actual_shape=(tile_rows, tile_columns),
                )
            else:
                c_l0.next_read()
                copy(
                    tile_slice(projection_fp32, output_tile, (row_tile, col_tile)), acc
                )
            if dsl.const_expr(self.head_pipeline):
                if dsl.const_expr(not self.hif_c2v):
                    cube_sync_block_arrive(
                        _sync_ops.PIPE.FIXPIPE, HEAD_READY_EVENT, mode=2
                    )
                published_heads += 1
        self.finish_prefill_pipeline(published_heads)

    @jit
    def choose_prefill_columns(self, front, rows, tile_columns, cores, tasks_per_row):
        if dsl.const_expr(front is not None and self.tile_columns > FRACTAL_BYTES * 4):
            narrow_columns = (
                (self.columns + 4 * FRACTAL_BYTES - 1)
                // (4 * FRACTAL_BYTES)
                * FRACTAL_BYTES
            )
            narrow_tiles_per_row = (self.columns + narrow_columns - 1) // narrow_columns
            wide_rows = prefill_front_rows_for_cores(
                rows,
                self.tile_rows,
                self.columns,
                tile_columns,
                cores,
                balance_waves=False,
            )
            narrow_rows = prefill_front_rows_for_cores(
                rows,
                self.tile_rows,
                self.columns,
                narrow_columns,
                cores,
                balance_waves=False,
            )
            wide_row_tiles = (rows + wide_rows - 1) // wide_rows
            narrow_row_tiles = (rows + narrow_rows - 1) // narrow_rows
            # Compare a lower bound for the wide layout with an upper bound
            # for the narrow layout, since their tail columns may differ.
            wide_min = (
                max(
                    min(self.columns, tile_columns),
                    (wide_row_tiles * self.columns + cores - 1) // cores,
                )
                * wide_rows
            )
            narrow_max = (
                (narrow_row_tiles * narrow_tiles_per_row + cores - 1)
                // cores
                * narrow_rows
                * narrow_columns
            )
            if narrow_max < wide_min:
                tile_columns = narrow_columns
                tasks_per_row = narrow_tiles_per_row
        return tile_columns, tasks_per_row

    @jit
    def prefetch_prefill_weight_scale(
        self,
        task_count,
        tasks_per_row,
        b_l1,
        weight_input,
        weight_l1_tile,
        b_engine,
        reduction,
        descale_weight,
        columns,
        tile_columns,
        sb_l1,
        sb_engine,
    ):
        if get_block_idx() < task_count:
            col_tile = get_block_idx() % tasks_per_row
            copy(
                b_l1.next_write(),
                prefill_kva_weight_tile(
                    weight_input, weight_l1_tile, col_tile, 0, self.weight_is_nz
                ),
                plan=b_engine,
            )
            if dsl.const_expr(self.descale_weight_is_nz):
                packed_width, packed_rows, packed = self.load_packed_weight_scale(
                    reduction, descale_weight, columns, col_tile, tile_columns
                )
                raw_scale_tile = make_tensor_view(
                    sb_l1.next_write_raw(),
                    shape=(tile_columns // NZ_SCALE_COLUMNS, packed_width),
                    data_format="nd",
                )
                copy(raw_scale_tile, packed.view(dtype=dtypes.uint8))
            else:
                copy(
                    sb_l1.next_write()[0 : reduction // MX_GROUP_ELEMENTS, None],
                    tile_slice(
                        descale_weight,
                        dsl.make_tiler(
                            (tile_columns, reduction // 64, MX_SCALE_PAIR),
                            alignment=(FRACTAL_BYTES, MX_SCALE_PAIR, MX_SCALE_PAIR),
                        ),
                        (col_tile, 0, 0),
                    ),
                    plan=sb_engine,
                )
        wait_qr_for_wqb()

    @jit
    def load_nz_weight_scales(
        self,
        reduction,
        descale_weight,
        columns,
        col_tile,
        tile_columns,
        sb_l1,
        valid_columns,
        sb_engine,
    ):
        if dsl.const_expr(self.descale_weight_is_nz):
            packed_width, packed_rows, packed = self.load_packed_weight_scale(
                reduction, descale_weight, columns, col_tile, tile_columns
            )
            raw_scale_tile = make_tensor_view(
                sb_l1.next_write_raw(),
                shape=(valid_columns // NZ_SCALE_COLUMNS, packed_width),
                data_format="nd",
            )
            copy(raw_scale_tile, packed.view(dtype=dtypes.uint8))
        else:
            copy(
                sb_l1.next_write()[0 : reduction // MX_GROUP_ELEMENTS, 0:valid_columns],
                tile_slice(
                    descale_weight,
                    dsl.make_tiler(
                        (tile_columns, reduction // 64, MX_SCALE_PAIR),
                        alignment=(FRACTAL_BYTES, MX_SCALE_PAIR, MX_SCALE_PAIR),
                    ),
                    (col_tile, 0, 0),
                ),
                plan=sb_engine,
            )

    @jit
    def prefetch_prefill_reduction_panel(
        self,
        reduction_tile,
        panels,
        a_l1,
        matmul_rows,
        activation,
        activation_tile,
        row_tile,
        nd_engine,
        reduction,
        b_l1,
        valid_columns,
        weight_input,
        weight_l1_tile,
        col_tile,
        b_engine,
        task,
        defer_qr,
        first_task,
        cached_weight,
        resident_panels,
        tile_columns,
        resident_panel_bytes,
    ):
        if reduction_tile < panels:
            copy(
                make_tensor_view(
                    a_l1.next_write(), shape=(matmul_rows, self.tile_reduction)
                ),
                tile_slice(activation, activation_tile, (row_tile, reduction_tile)),
                plan=nd_engine,
            )
            if dsl.const_expr(self.weight_lookahead):
                if reduction_tile + 1 < reduction // self.tile_reduction:
                    copy(
                        b_l1.next_write()[0:valid_columns, None],
                        prefill_kva_weight_tile(
                            weight_input,
                            weight_l1_tile,
                            col_tile,
                            reduction_tile + 1,
                            self.weight_is_nz,
                        ),
                        plan=b_engine,
                    )
            else:
                if (
                    not self.join_after_prefetch
                    or task != get_block_idx()
                    or reduction_tile != 0
                ) and (not defer_qr or task != first_task or reduction_tile != 0):
                    stream = b_l1.next_write()[0:valid_columns, None]
                    weight_panel = prefill_kva_weight_tile(
                        weight_input,
                        weight_l1_tile,
                        col_tile,
                        reduction_tile,
                        self.weight_is_nz,
                    )
                    if dsl.const_expr(cached_weight is not None):
                        # Keep the streaming ring cursors paired even for resident panels.
                        if reduction_tile >= resident_panels:
                            copy(stream, weight_panel, plan=b_engine)
                        elif task == first_task:
                            resident = self.cached_weight_panel(
                                cached_weight,
                                reduction_tile,
                                tile_columns,
                                resident_panel_bytes,
                            )
                            copy(
                                resident[0:valid_columns, None],
                                weight_panel,
                                plan=b_engine,
                            )
                    else:
                        copy(stream, weight_panel, plan=b_engine)

    @jit
    def finish_prefill_pipeline(self, published_heads):
        if dsl.const_expr(self.drain_handoff):
            if published_heads == 0:
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2
                )
            for _ in range(min(published_heads, HEAD_PIPELINE_DEPTH)):
                _sync_ops.cube_sync_block_wait(
                    _sync_ops.PIPE.S, HEAD_CONSUMED_EVENT, mode=2
                )
        if dsl.const_expr(self.head_pipeline):
            # Complete Cube accesses before WKB reuses its on-chip storage.
            _sync_ops.cube_sync_all()

    @jit
    def run_prepare_weight_l0_tile(self, tile_columns):
        if dsl.const_expr(self.weight_is_nz):
            weight_l1_tile = dsl.make_tiler(
                (self.tile_reduction, tile_columns),
                alignment=(self.tile_reduction, FRACTAL_BYTES),
            )
        else:
            weight_l1_tile = dsl.make_tiler(
                (tile_columns, self.tile_reduction),
                alignment=(FRACTAL_BYTES, self.tile_reduction),
            )
        weight_l0_tile = dsl.make_tiler(
            (tile_columns, self.l0_reduction),
            alignment=(FRACTAL_BYTES, self.l0_reduction),
        )
        return weight_l0_tile, weight_l1_tile

    @jit
    def run_get_block_idx(
        self,
        core_begin,
        task_count,
        tasks_per_row,
        b_l1,
        weight_input,
        weight_l1_tile,
        b_engine,
    ):
        if get_block_idx() - core_begin < task_count:
            first_col = (get_block_idx() - core_begin) % tasks_per_row
            copy(
                b_l1.next_write(),
                prefill_kva_weight_tile(
                    weight_input, weight_l1_tile, first_col, 0, self.weight_is_nz
                ),
                plan=b_engine,
            )
        wait_qr_for_wqb()

    @jit
    def run_prepare_activation_l0_tile(
        self, reduction, sa_l1, tile_rows, row_alignment
    ):
        scale_groups = reduction // MX_GROUP_ELEMENTS
        if dsl.const_expr(not self.weight_is_nz):
            scale_groups = MAX_REDUCTION_ELEMENTS // MX_GROUP_ELEMENTS
        sa_l1 = _RingBufferView(
            sa_l1, (tile_rows, scale_groups), dtypes.float8_e8m0, "zn"
        )
        activation_tile = dsl.make_tiler(
            (tile_rows, self.tile_reduction),
            alignment=(row_alignment, self.tile_reduction),
        )
        activation_l0_tile = dsl.make_tiler(
            (tile_rows, self.l0_reduction), alignment=(row_alignment, self.l0_reduction)
        )
        return activation_l0_tile, activation_tile, sa_l1

    @jit
    def plan_prefill_weight_cache(
        self,
        tile_columns,
        defer_qr,
        first_task,
        cores,
        task_count,
        tasks_per_row,
        panels,
        resident_panel_bytes,
        resident_panels,
        scale_resident,
    ):
        weight_capacity_columns = self.tile_columns
        if dsl.const_expr(self.weight_is_nz):
            align = _MX_PREFILL_NZ_WEIGHT_COLUMN_ALIGNMENT
            weight_capacity_columns = (self.tile_columns + align - 1) // align * align
            resident_panel_bytes = (
                (tile_columns + align - 1) // align * align * self.tile_reduction
            )
        buffer_bytes = 2 * (
            self.tile_rows + weight_capacity_columns
        ) * self.tile_reduction + (self.tile_rows + self.tile_columns) * (
            MAX_REDUCTION_ELEMENTS // MX_GROUP_ELEMENTS
        )
        max_panel_bytes = weight_capacity_columns * self.tile_reduction
        cache_bytes = max(0, dsl.get_mem_size("l1") - buffer_bytes)
        if (
            not defer_qr
            and first_task + cores < task_count
            and cores % tasks_per_row == 0
        ):
            scale_resident = True
            if dsl.const_expr(cache_bytes >= max_panel_bytes):
                resident_panels = min(panels, cache_bytes // resident_panel_bytes)
        return (
            resident_panel_bytes,
            resident_panels,
            scale_resident,
            cache_bytes,
            max_panel_bytes,
        )


@_dataclass(frozen=True)
class _QuantFrontInputs:
    x: Tensor
    wqa: Tensor
    wkva: Tensor
    wkb: Tensor
    descale_x: Tensor
    descale_wqa: Tensor
    descale_wkva: Tensor
    norm_weight_qa: Tensor
    norm_weight_kva: Tensor


@_dataclass(frozen=True)
class _QuantFrontWorkspace:
    qa_matmul_fp32: Tensor
    kva_matmul_fp32: Tensor
    qa_norm_fp32: Tensor
    kv_norm_fp32: Tensor
    qr: Tensor
    descale_qr: Tensor
    wqb_matmul_fp32: Tensor
    qa_partial: Tensor


@_dataclass(frozen=True)
class _QuantTailProjection:
    wqb: Tensor
    descale_wqb: Tensor
    wkb: Tensor
    qr: Tensor
    descale_qr: Tensor
    wqb_matmul_fp32: Tensor
    q_nope_bf16: Tensor
    q_rope_bf16: Tensor
    q_nope_absorbed_bf16: Tensor
    q_fp32: Tensor
    q: Tensor
    descale_q: Tensor
    qa_partial: Tensor


@_dataclass(frozen=True)
class _QuantTailCache:
    descale_x: Tensor
    descale_wkva: Tensor
    kv_cache: Tensor
    cache_index: Tensor
    quant_scale_kv: Tensor
    rope_sin: Tensor
    rope_cos: Tensor
    kva_matmul_fp32: Tensor
    kv_norm_fp32: Tensor


@_dataclass(frozen=True)
class _QuantTailControls:
    cache_mode: int
    rope_mode: int
    cache_quant_mode: int
    qr_ready: bool
    finish_q: bool
    cache_ready: bool


@_dataclass(frozen=True)
class _FusedTailOperands:
    qr: Tensor
    scales: Tensor
    wqb: Tensor
    descale_wqb: Tensor
    wkb: Tensor
    q: Tensor
    wqb_scratch: Tensor
    nope_scratch: Tensor


@_dataclass(frozen=True)
class _FusedTailCache:
    group_kv_norm: Tensor
    norm_weight: Tensor
    kv: Tensor
    group_descale_x: Tensor
    descale_wkva: Tensor
    group_rope_sin: Tensor
    group_rope_cos: Tensor
    quant_scale: Tensor
    cache: Tensor
    slots: Tensor


@_dataclass(frozen=True)
class _ExecutionInputs:
    x: Tensor
    wqa: Tensor
    wqb: Tensor
    wkva: Tensor
    wkb: Tensor
    descale_x: Tensor
    descale_wqa: Tensor
    descale_wqb: Tensor
    descale_wkva: Tensor
    norm_weight_qa: Tensor
    norm_weight_kva: Tensor
    kv_cache: Tensor
    cache_index: Tensor
    quant_scale_kv: Tensor
    rope_sin: Tensor
    rope_cos: Tensor


@_dataclass(frozen=True)
class _ExecutionWorkspace:
    qa_matmul_fp32: Tensor
    kva_matmul_fp32: Tensor
    qa_norm_fp32: Tensor
    kv_norm_fp32: Tensor
    qr: Tensor
    descale_qr: Tensor
    wqb_matmul_fp32: Tensor
    q_nope_bf16: Tensor
    q_rope_bf16: Tensor
    q_nope_absorbed_bf16: Tensor
    q_fp32: Tensor
    q: Tensor
    descale_q: Tensor
    qa_partial: Tensor


@_dataclass(frozen=True)
class _ExecutionOptions:
    norm_eps: float
    qr_scale: float
    kvr_scale: float
    cache_mode: int
    rope_mode: int
    cache_quant_mode: int


class _QuantMlaPrologKernel:
    @jit
    def make_front_workspace(self, scratch):
        return _QuantFrontWorkspace(
            scratch.qa_matmul_fp32,
            scratch.kva_matmul_fp32,
            scratch.qa_norm_fp32,
            scratch.kv_norm_fp32,
            scratch.qr,
            scratch.descale_qr,
            scratch.wqb_matmul_fp32,
            scratch.qa_partial,
        )

    @jit
    def assemble_prepared_projection(
        self, heads, controls, projection, cache, q_lora, input_prepared, head_group=1
    ):
        self.q_strategy.assemble.run(
            heads,
            controls.rope_mode,
            projection.q_nope_absorbed_bf16,
            projection.q_rope_bf16,
            projection.q_fp32,
            projection.q,
            projection.descale_q,
            maximum_scratch_view(projection.qa_partial, q_lora),
            projection.wqb_matmul_fp32,
            projection.descale_qr,
            projection.descale_wqb,
            cache.rope_sin,
            cache.rope_cos,
            projection.q_nope_bf16,
            input_prepared=input_prepared,
            head_group=head_group,
        )

    @jit
    def make_front_inputs(self, inputs):
        return _QuantFrontInputs(
            inputs.x,
            inputs.wqa,
            inputs.wkva,
            inputs.wkb,
            inputs.descale_x,
            inputs.descale_wqa,
            inputs.descale_wkva,
            inputs.norm_weight_qa,
            inputs.norm_weight_kva,
        )

    @jit
    def normalize_kva_and_join(self, norm_eps, kvr_scale, scratch, front):
        self.kva_rmsnorm.run(
            scratch.kva_matmul_fp32,
            front.norm_weight_kva,
            front.descale_x,
            front.descale_wkva,
            scratch.kv_norm_fp32,
            norm_eps,
            kvr_scale,
            scratch.kv_norm_fp32,
        )
        vec_sync_all()

    @jit
    def write_tail_cache(self, controls, cache):
        self.cache_writer.run(
            controls.rope_mode,
            cache.kv_norm_fp32,
            cache.kva_matmul_fp32,
            cache.descale_x,
            cache.descale_wkva,
            cache.rope_sin,
            cache.rope_cos,
            cache.quant_scale_kv,
            cache.kv_cache,
            cache.cache_index,
            controls.cache_mode,
            controls.cache_quant_mode,
        )

    def __init__(
        self,
        q_lora,
        N,
        Dn,
        Dr,
        w_qr_quant_mode,
        qkv_quant_mode,
        weight_is_nz,
        input_tile_rows,
        wqb_tile_rows,
        absorb_tile_rows,
        token_profile,
        qa_l1_reduction=QA_PIPELINE_REDUCTION,
        qa_config=_QaTile(0, 1, 128),
        compact_head_handoff=(0, 0),
        dynamic_lora=False,
    ):
        self.hif8_saturation_at_entry = w_qr_quant_mode == 2 and qkv_quant_mode == 0
        saturate_hif8_locally = w_qr_quant_mode == 2 and qkv_quant_mode == 3
        self.dynamic_lora = dynamic_lora
        self.short_tokens = token_profile.capacity != 0
        self.tail_group1 = self.tail_group2 = self.tail_group3 = self.tail_group4 = None
        self.tail_hif = None
        self.tail_slots1 = self.tail_slots2 = self.tail_slots3 = self.tail_slots4 = 0
        modes = (w_qr_quant_mode, qkv_quant_mode)
        mx_bf16_query = modes == (1, 0)
        mx_fp8_query = modes == (1, 2)
        mx_query_path = mx_bf16_query or mx_fp8_query
        mx_handoff_mode = modes in ((1, 0), (1, 1), (1, 2))
        hif_bf16_query = modes == (2, 0)
        hif_fp8_query = modes == (2, 3)
        profile_rows = token_profile.capacity or COMPACT_HANDOFF_MAX_ROWS + 1
        self.configure_qa_pipeline(
            qa_config,
            q_lora,
            mx_query_path,
            weight_is_nz,
            profile_rows,
            w_qr_quant_mode,
            dynamic_lora,
            saturate_hif8_locally,
            qa_l1_reduction,
        )
        wqb_reduction, hif_wqb_hierarchy = self.configure_projection_rows(
            q_lora,
            Dn,
            Dr,
            w_qr_quant_mode,
            qkv_quant_mode,
            input_tile_rows,
            wqb_tile_rows,
            absorb_tile_rows,
            mx_handoff_mode,
            profile_rows,
            compact_head_handoff,
        )
        # Quantized Q retains its scale reduction and encoding after WKB.
        # Prepare each head while WQB runs, instead of waiting for all heads.
        wqb_output, wqb_columns = self.configure_wqb_projection(
            hif_fp8_query,
            profile_rows,
            mx_fp8_query,
            token_profile,
            N,
            Dn,
            Dr,
            qkv_quant_mode,
            hif_bf16_query,
            mx_bf16_query,
            weight_is_nz,
            q_lora,
            w_qr_quant_mode,
            wqb_reduction,
            hif_wqb_hierarchy,
            saturate_hif8_locally,
        )
        self.configure_decode_hif_tail(
            mx_bf16_query,
            token_profile,
            weight_is_nz,
            q_lora,
            wqb_columns,
            wqb_reduction,
            Dn,
            hif_fp8_query,
            hif_wqb_hierarchy,
            Dr,
            hif_bf16_query,
        )
        self.configure_shared_mm34(
            w_qr_quant_mode,
            qkv_quant_mode,
            wqb_columns,
            hif_bf16_query,
            hif_wqb_hierarchy,
            profile_rows,
            Dn,
            Dr,
        )
        wqb_wide_rows_fit = self.configure_stripe_wide_wqb(
            mx_fp8_query, weight_is_nz, q_lora, wqb_output, profile_rows
        )
        self.configure_nz_wqb_reduction(
            wqb_columns,
            q_lora,
            mx_bf16_query,
            weight_is_nz,
            Dn,
            wqb_wide_rows_fit,
            wqb_reduction,
            token_profile,
        )
        self.use_mx_handoff = (
            mx_fp8_query
            and weight_is_nz
            and profile_rows <= WQB_WIDE_MAX_ROWS
            and Dn == 192
            and Dr == 64
            and N % 2 == 0
            and isinstance(self.wqb_projection, _Projection)
            and self.wqb_projection.tile_columns == WQB_WIDE_COLUMNS
            and self.wqb_projection.split_l0
        )
        self.nope_l1_depth = 1
        self.reserve_wkb_input_l1 = True
        self.handoff_reduction_panel = REDUCTION_PANEL
        self.shared_weight_columns = STRIPE_COLUMNS
        self.shared_acc_columns = STRIPE_COLUMNS
        if compact_head_handoff[0]:
            self.configure_compact_handoff(
                compact_head_handoff,
                Dn,
                Dr,
                qkv_quant_mode,
                profile_rows,
                mx_fp8_query,
                weight_is_nz,
                q_lora,
                mx_handoff_mode,
                dynamic_lora,
            )
        self.configure_handoff_transport(
            mx_fp8_query, weight_is_nz, Dn, Dr, profile_rows, N
        )
        self.configure_front_projections(
            q_lora,
            w_qr_quant_mode,
            weight_is_nz,
            saturate_hif8_locally,
            mx_query_path,
            hif_bf16_query,
            profile_rows,
            input_tile_rows,
            Dr,
            hif_fp8_query,
            token_profile,
        )
        self.configure_output_stages(
            q_lora,
            w_qr_quant_mode,
            dynamic_lora,
            N,
            Dn,
            Dr,
            absorb_tile_rows,
            qkv_quant_mode,
        )

    def configure_nz_wqb_reduction(
        self,
        wqb_columns,
        q_lora,
        mx_bf16_query,
        weight_is_nz,
        Dn,
        wqb_wide_rows_fit,
        wqb_reduction,
        token_profile,
    ):
        if not (mx_bf16_query and weight_is_nz) or self.use_mm34_shared:
            return
        projection = self.wqb_projection
        full_l0_k = projection.l0_reduction == WQB_PROJECTION_REDUCTION
        rows_and_columns = self.wqb_tile_rows + wqb_columns
        wqb_head_l1_bytes = 2 * rows_and_columns * WQB_HEAD_L1_REDUCTION + (
            rows_and_columns * q_lora // MX_GROUP_ELEMENTS
        )
        wqb_head_shape = (
            Dn == 192 and wqb_wide_rows_fit and q_lora % WQB_HEAD_L1_REDUCTION == 0
        )
        if (
            wqb_head_shape
            and wqb_columns <= MM34_SHARED_COLUMNS
            and full_l0_k
            and wqb_head_l1_bytes <= dsl.get_mem_size("l1")
        ):
            projection.tile_reduction = WQB_HEAD_L1_REDUCTION
            projection.split_l0 = True
        large_m_l1_bytes = (
            2 * WQB_LARGE_HEAD_ROWS + 3 * wqb_columns
        ) * wqb_reduction + (
            WQB_LARGE_HEAD_ROWS + wqb_columns
        ) * q_lora // MX_GROUP_ELEMENTS
        wqb_large_shape = (
            token_profile.large_m
            and self.wqb_tile_rows == WKB_C2V_MAX_ROWS
            and wqb_columns <= MM34_SHARED_COLUMNS
        )
        if wqb_large_shape and full_l0_k and large_m_l1_bytes <= dsl.get_mem_size("l1"):
            self.wqb_tile_rows = WQB_LARGE_HEAD_ROWS
            self.wkb_tile_rows = WQB_LARGE_HEAD_ROWS
            projection.tile_rows = WQB_LARGE_HEAD_ROWS
        lookahead_l1_bytes = (
            2 * self.wqb_tile_rows + 3 * wqb_columns
        ) * projection.tile_reduction + (
            self.wqb_tile_rows + wqb_columns
        ) * q_lora // MX_GROUP_ELEMENTS
        if lookahead_l1_bytes <= dsl.get_mem_size("l1"):
            projection.weight_lookahead = True

    def configure_qa_pipeline(
        self,
        qa_config,
        q_lora,
        mx_query_path,
        weight_is_nz,
        profile_rows,
        w_qr_quant_mode,
        dynamic_lora,
        saturate_hif8_locally,
        qa_l1_reduction,
    ):
        self.qa_enabled = True
        self.hif_qr_resident_rows = HIF_QR_EXTENDED_ROWS
        self.qa_bm = qa_config.rows
        self.qa_splits = qa_config.splits
        self.qa_bn = qa_config.columns
        self.qa_fused_norm = self.qa_splits == 2
        self.qa_nc = q_lora // 128
        qa_columns = QA_PIPELINE_COLUMNS
        nz_balanced_qa = (
            mx_query_path and weight_is_nz and profile_rows <= QA_BALANCED_MAX_ROWS
        )
        if nz_balanced_qa and self.qa_splits == 2 and q_lora % QA_BALANCED_COLUMNS == 0:
            qa_columns = QA_BALANCED_COLUMNS
        geometry = (q_lora, w_qr_quant_mode, weight_is_nz)
        self.qa_pipeline = self._make_qa_pipeline(
            *geometry, qa_columns, dynamic_lora, qa_l1_reduction, saturate_hif8_locally
        )
        self.qa_balanced_pipeline = None
        if (
            mx_query_path
            and not weight_is_nz
            and dynamic_lora
            and self.qa_splits == QA_SHORT_SPLITS
            and 0 < profile_rows <= QA_BALANCED_MAX_ROWS
        ):
            self.qa_balanced_pipeline = self._make_qa_pipeline(
                *geometry, QA_BALANCED_COLUMNS, dynamic_lora, qa_l1_reduction
            )

    def _make_qa_pipeline(
        self,
        q_lora,
        w_qr_quant_mode,
        nz,
        columns,
        dynamic_lora,
        reduction,
        saturate=False,
    ):
        pipeline = QaRowPipeline(
            q_lora,
            w_qr_quant_mode,
            nz,
            self.qa_bm,
            self.qa_splits,
            True,
            columns,
            dynamic_lora,
            saturate_hif8_locally=saturate,
        )
        pipeline.l1_reduction = reduction
        return pipeline

    def configure_handoff_transport(
        self, mx_fp8_query, weight_is_nz, Dn, Dr, profile_rows, N
    ):
        projection = self.wqb_projection
        compact = isinstance(projection, WqbCompactHeadProjection)
        self.use_nope_shared = compact or (
            mx_fp8_query
            and weight_is_nz
            and Dn == 128
            and Dr == 64
            and profile_rows <= 32
            and 0 < N <= 128
            and isinstance(projection, WqbStripeProjection)
            and self.wqb_tile_rows == self.wkb_tile_rows
        )
        self.handoff_ub = True
        self.handoff_heads = 2
        self.handoff_rows = self.wqb_tile_rows
        self.use_stripe_local = False
        columns = self._stripe_handoff_columns(
            projection, compact, Dn, Dr, profile_rows, N
        )
        if columns is not None:
            self.use_mx_handoff = True
            self.handoff_heads = columns // (Dn + Dr)
            self.use_stripe_local = True
        if self.use_mx_handoff:
            projection.head_pipeline = True
            projection.hif_c2v = self.handoff_ub
            projection.drain_handoff = True

    def _stripe_handoff_columns(self, projection, compact, Dn, Dr, profile_rows, N):
        if compact:
            return projection.stripe_columns
        if (
            isinstance(projection, WqbStripeProjection)
            and profile_rows <= WQB_WIDE_MAX_ROWS
            and self.wqb_tile_rows == self.wkb_tile_rows
            and (Dn, Dr) == (128, 64)
            and N % (STRIPE_COLUMNS // (Dn + Dr)) == 0
        ):
            return STRIPE_COLUMNS
        return None

    def configure_output_stages(
        self,
        q_lora,
        w_qr_quant_mode,
        dynamic_lora,
        N,
        Dn,
        Dr,
        absorb_tile_rows,
        qkv_quant_mode,
    ):
        self.qa_rmsnorm = _Normalize(
            q_lora,
            w_qr_quant_mode,
            self.qa_bm if self.qa_fused_norm else 0,
            hif_resident_rows=self.hif_qr_resident_rows,
            dynamic_width=dynamic_lora,
        )
        self.kva_rmsnorm = _Normalize(KV_ELEMENTS, w_qr_quant_mode)
        self.qr_max = _GlobalMaximum(q_lora)
        self.qr_hif = _Hif8Quantize(q_lora)
        self.prepare = _QueryPrepare(N, Dn, Dr, w_qr_quant_mode)
        tail_batch_rows = 8 if absorb_tile_rows >= 32 else 1
        if qkv_quant_mode == 2:
            self.q_strategy = _PerTokenHeadQStrategy(
                N, Dr, tail_batch_rows, self.wkb_tile_rows, self.prepare
            )
        elif qkv_quant_mode == 3:
            self.q_strategy = _PerTensorQStrategy(
                N, Dr, tail_batch_rows, self.wkb_tile_rows, self.prepare
            )
        self.cache_writer = _Cache(Dr, w_qr_quant_mode, qkv_quant_mode)
        self.overlap_hif_bf16_cache = False
        if self.hif_bf16_handoff is not None:
            fused = self.hif_bf16_handoff
            cache_ub_bytes = 2 * (
                KV_ELEMENTS * FLOAT_BYTES + self.cache_writer.payload_bytes
            ) + Dr * (3 * FLOAT_BYTES + 2 * BF16_BYTES)
            self.overlap_hif_bf16_cache = fused.ub_bytes(
                fused.rows, fused.q_stripe_columns
            ) + cache_ub_bytes <= dsl.get_mem_size("ub")
        self.wkb_to_fp8_q = None
        self.fp8_q_tile_pipeline = None
        self.wqb_pair = None

    def configure_compact_handoff(
        self,
        compact_head_handoff,
        Dn,
        Dr,
        qkv_quant_mode,
        profile_rows,
        mx_fp8_query,
        weight_is_nz,
        q_lora,
        mx_handoff_mode,
        dynamic_lora,
    ):
        head_group, handoff_slots = compact_head_handoff
        stripe_columns = head_group * (Dn + Dr)
        reduction_panel = (
            COMPACT_BOUNDARY_REDUCTION_PANEL
            if qkv_quant_mode in (0, 1, 2) and profile_rows > WQB_WIDE_MAX_ROWS
            else REDUCTION_PANEL
        )
        l1_panel, activation_depth = reduction_panel, 2
        reserve_wkb_input_l1 = True
        if mx_fp8_query and not weight_is_nz and MX_NOPE_L1_HANDOFF:
            reserve_wkb_input_l1 = False
            l1_panel, activation_depth = self._compact_activation_layout(
                head_group, Dn, Dr, q_lora, handoff_slots, reduction_panel
            )
        weight_columns = max(
            stripe_columns, Dn * WKB_C2V_COLUMNS * BF16_BYTES // l1_panel
        )
        l1_bytes = compact_l1_bytes(
            self.wqb_tile_rows,
            self.wkb_tile_rows,
            head_group,
            Dn,
            Dr,
            q_lora,
            handoff_slots,
            l1_panel,
            activation_depth,
            reserve_wkb_input_l1,
        )
        compact_rows_fit = mx_handoff_mode and profile_rows <= COMPACT_HANDOFF_MAX_ROWS
        compact_tile_match = (
            self.wqb_tile_rows == self.wkb_tile_rows
            and q_lora % WQB_PROJECTION_REDUCTION == 0
        )
        if (
            compact_rows_fit
            and compact_tile_match
            and l1_bytes <= dsl.get_mem_size("l1")
        ):
            l0c_bytes = (
                2
                * self.wqb_tile_rows
                * max(stripe_columns, WKB_C2V_COLUMNS)
                * FLOAT_BYTES
            )
            if l0c_bytes <= dsl.get_mem_size("l0c"):
                self.wqb_projection = WqbCompactHeadProjection(
                    self.wqb_tile_rows,
                    QR_READY_CUBE_EVENT,
                    MIX_JOIN_GRID_EVENT,
                    head_group,
                    Dn + Dr,
                    weight_is_nz,
                    reduction_panel,
                    2048 if dynamic_lora else 0,
                    q_lora
                    if l1_bytes
                    + self.wqb_tile_rows * (q_lora - activation_depth * l1_panel)
                    <= dsl.get_mem_size("l1")
                    else 0,
                    l1_reduction_panel=l1_panel,
                    activation_depth=activation_depth,
                )
                self.reserve_wkb_input_l1 = reserve_wkb_input_l1
                self.handoff_reduction_panel = l1_panel
                self.nope_l1_depth = handoff_slots
                self.shared_weight_columns = weight_columns
                self.shared_acc_columns = max(stripe_columns, WKB_C2V_COLUMNS)

    def _compact_activation_layout(
        self, head_group, Dn, Dr, q_lora, handoff_slots, reduction_panel
    ):
        # Keep the MMAD K; choose the GM load width from L1 capacity.
        for panel in (512, 256):
            if panel < reduction_panel or q_lora % panel:
                continue
            for depth in (2, 1):
                needed = compact_l1_bytes(
                    self.wqb_tile_rows,
                    self.wkb_tile_rows,
                    head_group,
                    Dn,
                    Dr,
                    q_lora,
                    handoff_slots,
                    panel,
                    depth,
                    False,
                )
                if needed <= dsl.get_mem_size("l1"):
                    return panel, depth
            if panel == reduction_panel:
                break
        return reduction_panel, 2

    def configure_decode_hif_tail(
        self,
        mx_bf16_query,
        token_profile,
        weight_is_nz,
        q_lora,
        wqb_columns,
        wqb_reduction,
        Dn,
        hif_fp8_query,
        hif_wqb_hierarchy,
        Dr,
        hif_bf16_query,
    ):
        self.decode_prefill_tail = None
        if mx_bf16_query and token_profile.capacity in (0, 128):
            rows = WQB_LARGE_HEAD_ROWS
            scale_width = q_lora if weight_is_nz else MAX_REDUCTION_ELEMENTS
            l1_bytes = (rows + wqb_columns) * (
                2 * wqb_reduction + scale_width // MX_GROUP_ELEMENTS
            ) + BF16_BYTES * (rows * Dn + 2 * WKB_C2V_REDUCTION * WKB_C2V_COLUMNS)
            if l1_bytes <= dsl.get_mem_size("l1") and q_lora % wqb_reduction == 0:
                self.decode_prefill_tail = _Projection(
                    0,
                    q_lora if weight_is_nz else 0,
                    1,
                    weight_is_nz,
                    weight_is_nz,
                    tile_rows=rows,
                    tile_columns=wqb_columns,
                    tile_reduction=wqb_reduction,
                    head_pipeline=True,
                    join_after_prefetch=True,
                    nope_width=Dn,
                )
        self.pair_hif_prefill_wqb = (
            hif_fp8_query
            and hif_wqb_hierarchy
            and self.wqb_tile_rows == WQB_LARGE_HEAD_ROWS
            and 2 * (2 * self.wqb_tile_rows + wqb_columns) * wqb_reduction
            <= dsl.get_mem_size("l1")
        )
        self.hif_prefill_handoff = None
        self.hif_decode_handoff = None
        self.hif_bf16_handoff = None
        if self.pair_hif_prefill_wqb:
            self.hif_prefill_handoff = self._hif_handoff_if_fits(
                Dn, Dr, weight_is_nz, q_lora
            )
        elif (
            hif_fp8_query
            and token_profile.capacity > 0
            and self.wqb_tile_rows <= WQB_MEDIUM_HEAD_ROWS
        ):
            self.hif_decode_handoff = self._hif_handoff_if_fits(
                Dn, Dr, weight_is_nz, q_lora, rows=self.wqb_tile_rows
            )
        elif hif_bf16_query and not token_profile.capacity and hif_wqb_hierarchy:
            self.hif_bf16_handoff = self._hif_handoff_if_fits(
                Dn, Dr, weight_is_nz, q_lora
            )

    @staticmethod
    def _hif_handoff_if_fits(Dn, Dr, weight_is_nz, q_lora, rows=None):
        fused = _PrefillHifWqbWkb(Dn, Dr, weight_is_nz, q_lora, rows=rows)
        return fused if fused.fits(q_lora) else None

    def configure_front_projections(
        self,
        q_lora,
        w_qr_quant_mode,
        weight_is_nz,
        saturate_hif8_locally,
        mx_query_path,
        hif_bf16_query,
        profile_rows,
        input_tile_rows,
        Dr,
        hif_fp8_query,
        token_profile,
    ):
        self.qa_projection = _Projection(
            q_lora,
            0,
            w_qr_quant_mode,
            weight_is_nz,
            weight_is_nz and w_qr_quant_mode == 1,
            tile_rows=self.qa_bm,
            tile_columns=self.qa_bn,
            tile_reduction=QA_PROJECTION_REDUCTION,
            saturate_hif8_locally=saturate_hif8_locally,
        )
        kva_columns = self._kva_tile_columns(
            mx_query_path or hif_bf16_query, profile_rows, input_tile_rows, Dr
        )
        self.kva_projection = _Projection(
            KV_ELEMENTS + Dr,
            0,
            w_qr_quant_mode,
            weight_is_nz,
            weight_is_nz and w_qr_quant_mode == 1,
            tile_rows=input_tile_rows,
            tile_columns=kva_columns,
            tile_reduction=KVA_PROJECTION_REDUCTION,
            saturate_hif8_locally=saturate_hif8_locally,
        )
        kva_padded_rows = (input_tile_rows + NZ_COLUMNS - 1) // NZ_COLUMNS * NZ_COLUMNS
        kva_l1_bytes = (kva_padded_rows + KVA_PROJECTION_COLUMNS) * (
            2 * KVA_L1_REDUCTION + MAX_REDUCTION_ELEMENTS // MX_GROUP_ELEMENTS
        )
        wide_kva_mode = mx_query_path or hif_bf16_query or hif_fp8_query
        if (
            wide_kva_mode
            and 0 < token_profile.capacity <= WQB_SMALL_HEAD_ROWS
            and kva_l1_bytes <= dsl.get_mem_size("l1")
        ):
            self.kva_projection.tile_reduction = KVA_L1_REDUCTION
            self.kva_projection.l0_reduction = KVA_PROJECTION_REDUCTION
            self.kva_projection.split_l0 = True
            self.kva_projection.adaptive_l1_reduction = True

    @staticmethod
    def _kva_tile_columns(use_narrow_kva, profile_rows, input_tile_rows, Dr):
        narrow_columns = KVA_PROJECTION_COLUMNS // 2
        if (
            use_narrow_kva
            and 0 < profile_rows <= min(WQB_WIDE_MAX_ROWS, input_tile_rows)
            and (KV_ELEMENTS + Dr) % narrow_columns == 0
        ):
            return narrow_columns
        return KVA_PROJECTION_COLUMNS

    def configure_projection_rows(
        self,
        q_lora,
        Dn,
        Dr,
        w_qr_quant_mode,
        qkv_quant_mode,
        input_tile_rows,
        wqb_tile_rows,
        absorb_tile_rows,
        mx_handoff_mode,
        profile_rows,
        compact_head_handoff,
    ):
        self.q_lora = q_lora
        self.Dn = Dn
        self.Dr = Dr
        self.w_qr_quant_mode = w_qr_quant_mode
        self.qkv_quant_mode = qkv_quant_mode
        self.input_tile_rows = input_tile_rows
        self.wqb_tile_rows = wqb_tile_rows
        self.wkb_tile_rows = min(
            WKB_C2V_MAX_ROWS, max(WKB_C2V_MIN_ROWS, absorb_tile_rows)
        )
        if qkv_quant_mode in (0, 1):
            self.wqb_tile_rows = self._wqb_decode_tile_rows(
                wqb_tile_rows, w_qr_quant_mode, Dn + Dr
            )
            self.wkb_tile_rows = self.wqb_tile_rows
        if (
            mx_handoff_mode
            and WQB_WIDE_MAX_ROWS < profile_rows <= COMPACT_HANDOFF_MAX_ROWS
            and compact_head_handoff[0]
        ):
            self.wqb_tile_rows = wqb_tile_rows
            self.wkb_tile_rows = absorb_tile_rows
        wqb_reduction = (
            PROJECTION_REDUCTION if q_lora == 640 else WQB_PROJECTION_REDUCTION
        )
        hif_wqb_hierarchy = (
            w_qr_quant_mode == 2
            and qkv_quant_mode in (0, 3)
            and q_lora % HIF_WQB_L1_REDUCTION == 0
        )
        if hif_wqb_hierarchy:
            wqb_reduction = HIF_WQB_L1_REDUCTION
        return wqb_reduction, hif_wqb_hierarchy

    @staticmethod
    def _wqb_decode_tile_rows(rows, w_qr_quant_mode, q_width):
        if rows == WKB_DIRECT_MAX_ROWS:
            return rows
        if w_qr_quant_mode == 1 and (
            rows in (WQB_TAIL_HEAD_ROWS, WQB_LARGE_HEAD_ROWS)
            or (q_width == 192 and rows == WQB_SINGLE_TAIL_ROWS)
        ):
            return rows
        return min(WKB_C2V_MAX_ROWS, rows)

    def configure_stripe_wide_wqb(
        self, mx_fp8_query, weight_is_nz, q_lora, wqb_output, profile_rows
    ):
        nz_fp8_query = mx_fp8_query and weight_is_nz
        wqb_stripe_aligned = (
            q_lora % WQB_PROJECTION_REDUCTION == 0 and wqb_output % STRIPE_COLUMNS == 0
        )
        if nz_fp8_query and self.wqb_tile_rows <= 32 and wqb_stripe_aligned:
            self.wqb_projection = WqbStripeProjection(
                self.wqb_tile_rows, QR_READY_CUBE_EVENT, MIX_JOIN_GRID_EVENT
            )
        wqb_wide_l1_bytes = (
            2 * (self.wqb_tile_rows + WQB_WIDE_COLUMNS) * WQB_PROJECTION_REDUCTION
            + (self.wqb_tile_rows + WQB_WIDE_COLUMNS) * q_lora // MX_GROUP_ELEMENTS
        )
        wqb_wide_rows_fit = max(profile_rows, self.wqb_tile_rows) <= WQB_WIDE_MAX_ROWS
        wqb_wide_columns_fit = (
            wqb_output % WQB_WIDE_COLUMNS == 0
            and wqb_output // WQB_WIDE_COLUMNS >= WQB_WIDE_MIN_COLUMN_TASKS
            and wqb_output % STRIPE_COLUMNS != 0
        )
        wqb_wide_shape = (
            wqb_wide_rows_fit
            and wqb_wide_columns_fit
            and q_lora % WQB_PROJECTION_REDUCTION == 0
        )
        if (
            nz_fp8_query
            and wqb_wide_shape
            and wqb_wide_l1_bytes <= dsl.get_mem_size("l1")
        ):
            self.wqb_projection.tile_columns = WQB_WIDE_COLUMNS
            self.wqb_projection.tile_reduction = WQB_PROJECTION_REDUCTION
            self.wqb_projection.l0_reduction = WQB_L0_REDUCTION
            self.wqb_projection.split_l0 = True
        return wqb_wide_rows_fit

    def configure_wqb_projection(
        self,
        hif_fp8_query,
        profile_rows,
        mx_fp8_query,
        token_profile,
        N,
        Dn,
        Dr,
        qkv_quant_mode,
        hif_bf16_query,
        mx_bf16_query,
        weight_is_nz,
        q_lora,
        w_qr_quant_mode,
        wqb_reduction,
        hif_wqb_hierarchy,
        saturate_hif8_locally,
    ):
        self.prepare_before_wkb = (hif_fp8_query and profile_rows <= 32) or (
            mx_fp8_query and not token_profile.capacity
        )
        wqb_output = N * (Dn + Dr)
        wqb_columns = (
            256
            if wqb_output % 256 == 0
            else (
                QA_PROJECTION_COLUMNS
                if wqb_output % QA_PROJECTION_COLUMNS == 0
                else PROJECTION_COLUMNS
            )
        )
        if qkv_quant_mode in (0, 1) or self.prepare_before_wkb:
            wqb_columns = Dn + Dr
        # Experimental transport routing, not a public shape restriction.
        # Keep the scalar path for small T and partial row tiles.
        self.use_hif_c2v = hif_bf16_query and token_profile.hif_c2v
        self.coalesce_wkb_b = (
            mx_fp8_query and profile_rows <= 32 and N >= 64 and Dn == 128
        )
        wkb_columns = (
            128 if self.wkb_tile_rows == WQB_SINGLE_TAIL_ROWS else WKB_C2V_COLUMNS
        )
        self.mode0_coalesce_wkb_b = (
            mx_bf16_query
            and profile_rows <= 32
            and Dn == 128
            and 2
            * BF16_BYTES
            * (self.wkb_tile_rows * WKB_C2V_REDUCTION + Dn * wkb_columns)
            <= dsl.get_mem_size("l1")
        )
        self.wqb_projection = _Projection(
            0,
            q_lora if weight_is_nz else 0,
            w_qr_quant_mode,
            weight_is_nz,
            weight_is_nz and w_qr_quant_mode == 1,
            tile_rows=self.wqb_tile_rows,
            tile_columns=wqb_columns,
            tile_reduction=wqb_reduction,
            head_pipeline=qkv_quant_mode in (0, 1) or self.prepare_before_wkb,
            drain_handoff=self.prepare_before_wkb,
            nope_width=Dn,
            hif_c2v=self.use_hif_c2v,
            hif_split_l0=hif_wqb_hierarchy,
            join_after_prefetch=w_qr_quant_mode == 1,
            force_split_l0=token_profile.split_l0_tail,
            saturate_hif8_locally=saturate_hif8_locally,
        )
        return wqb_output, wqb_columns

    def configure_shared_mm34(
        self,
        w_qr_quant_mode,
        qkv_quant_mode,
        wqb_columns,
        hif_bf16_query,
        hif_wqb_hierarchy,
        profile_rows,
        Dn,
        Dr,
    ):
        self.use_mm34_shared = (
            w_qr_quant_mode == 1
            and qkv_quant_mode in (0, 1)
            and self.wqb_projection.l0_reduction == 128
            and self.wqb_tile_rows <= 128
            and self.wkb_tile_rows == self.wqb_tile_rows
            and wqb_columns <= MM34_SHARED_COLUMNS
        )
        hif_shared_projection = (
            hif_bf16_query and not self.use_hif_c2v and hif_wqb_hierarchy
        )
        hif_shared_rows = self.wqb_tile_rows == PROJECTION_ROWS or profile_rows <= 32
        hif_shared_shape = (
            hif_shared_rows
            and self.wkb_tile_rows == self.wqb_tile_rows
            and Dn + Dr <= MM34_SHARED_COLUMNS
        )
        hif_shared_l1_bytes = (
            2 * (self.wqb_tile_rows + wqb_columns) * HIF_WQB_L1_REDUCTION
            + 2 * (self.wqb_tile_rows + WKB_C2V_COLUMNS) * Dn * BF16_BYTES
        )
        if (
            hif_shared_projection
            and hif_shared_shape
            and hif_shared_l1_bytes <= dsl.get_mem_size("l1")
        ):
            self.use_mm34_shared = True

    @jit
    def execute(
        self,
        inputs: _ExecutionInputs,
        scratch: _ExecutionWorkspace,
        options: _ExecutionOptions,
    ):
        if dsl.const_expr(self.w_qr_quant_mode != 1):
            self.run_hif(inputs, scratch, options)
            return
        if dsl.const_expr(self.short_tokens):
            onchip_rewind(reset_sync_id=True)
            self.run_chunk(inputs, scratch, options)
            return
        heads = inputs.wkb.shape[0]
        chunk_capacity = scratch.qa_matmul_fp32.shape[0]
        for start in range(0, inputs.x.shape[0], scratch.qa_matmul_fp32.shape[0]):
            onchip_rewind(reset_sync_id=True)
            rows = min(scratch.qa_matmul_fp32.shape[0], inputs.x.shape[0] - start)
            qr_start = 0
            if scratch.qr.shape[0] == inputs.x.shape[0]:
                qr_start = start
            rope_start = 0
            if options.rope_mode != 0:
                rope_start = start
            cache_index_chunk, descale_x_chunk, x_chunk = (
                self.prepare_execute_row_views(inputs, chunk_capacity, start)
            )
            kv_norm_fp32_chunk, kva_matmul_fp32_chunk, qa_matmul_fp32_chunk = (
                self.prepare_front_scratch_views(scratch, rows)
            )
            descale_qr_chunk, qr_chunk, wqb_matmul_fp32_chunk = (
                self.execute_row_chunk_view(scratch, rows, chunk_capacity, qr_start)
            )
            q_nope_bf16_chunk = row_chunk_view(
                scratch.q_nope_bf16, heads * rows, scratch.q_nope_bf16.shape[1], 0
            )
            q_chunk = row_chunk_view(
                scratch.q,
                heads * chunk_capacity,
                scratch.q.shape[1],
                start // chunk_capacity,
            )
            if dsl.const_expr(self.Dr != 0):
                rope_sin_chunk = self.rope_sin_row_chunk(
                    inputs, chunk_capacity, rope_start, rows
                )
                rope_cos_chunk = self.rope_cos_row_chunk(
                    inputs, chunk_capacity, rope_start, rows
                )
            else:
                rope_sin_chunk = q_nope_bf16_chunk
                rope_cos_chunk = q_nope_bf16_chunk
            if dsl.const_expr(self.qkv_quant_mode == 2):
                q_nope_absorbed_chunk = row_chunk_view(
                    scratch.q_nope_absorbed_bf16, heads * rows, KV_ELEMENTS, 0
                )
                descale_q_chunk = row_chunk_view(
                    scratch.descale_q,
                    heads * chunk_capacity,
                    1,
                    start // chunk_capacity,
                )
                if dsl.const_expr(self.Dr != 0):
                    q_rope_chunk = row_chunk_view(
                        scratch.q_rope_bf16, heads * rows, self.Dr, 0
                    )
                else:
                    q_rope_chunk = q_nope_bf16_chunk
            else:
                q_nope_absorbed_chunk = scratch.q_nope_absorbed_bf16
                descale_q_chunk = scratch.descale_q
                q_rope_chunk = scratch.q_rope_bf16
            qa_partial_chunk = self.prepare_qa_partial_view(
                rows, scratch, qa_matmul_fp32_chunk
            )
            self.run_chunk(
                _ExecutionInputs(
                    x_chunk,
                    inputs.wqa,
                    inputs.wqb,
                    inputs.wkva,
                    inputs.wkb,
                    descale_x_chunk,
                    inputs.descale_wqa,
                    inputs.descale_wqb,
                    inputs.descale_wkva,
                    inputs.norm_weight_qa,
                    inputs.norm_weight_kva,
                    inputs.kv_cache,
                    cache_index_chunk,
                    inputs.quant_scale_kv,
                    rope_sin_chunk,
                    rope_cos_chunk,
                ),
                _ExecutionWorkspace(
                    qa_matmul_fp32_chunk,
                    kva_matmul_fp32_chunk,
                    scratch.qa_norm_fp32,
                    kv_norm_fp32_chunk,
                    qr_chunk,
                    descale_qr_chunk,
                    wqb_matmul_fp32_chunk,
                    q_nope_bf16_chunk,
                    q_rope_chunk,
                    q_nope_absorbed_chunk,
                    scratch.q_fp32,
                    q_chunk,
                    descale_q_chunk,
                    qa_partial_chunk,
                ),
                options,
            )

    @jit
    def prepare_execute_row_views(self, inputs, chunk_capacity, start):
        x_chunk = row_chunk_view(
            inputs.x, chunk_capacity, inputs.x.shape[1], start // chunk_capacity
        )
        descale_x_chunk = tile_slice(
            inputs.descale_x,
            dsl.make_tiler(
                (chunk_capacity, inputs.descale_x.shape[1], 2), alignment=(1, 1, 1)
            ),
            (start // chunk_capacity, 0, 0),
        )
        cache_index_chunk = tile_slice(
            inputs.cache_index,
            dsl.make_tiler((chunk_capacity,), alignment=(1,)),
            (start // chunk_capacity,),
        )
        return cache_index_chunk, descale_x_chunk, x_chunk

    @jit
    def execute_row_chunk_view(self, scratch, rows, chunk_capacity, qr_start):
        wqb_matmul_fp32_chunk = row_chunk_view(
            scratch.wqb_matmul_fp32, rows, scratch.wqb_matmul_fp32.shape[1], 0
        )
        qr_chunk = row_chunk_view(
            row_chunk_view(
                scratch.qr,
                chunk_capacity,
                scratch.qr.shape[1],
                qr_start // chunk_capacity,
            ),
            rows,
            scratch.qr.shape[1],
            0,
        )
        descale_qr_chunk = row_chunk_view(
            row_chunk_view(
                scratch.descale_qr,
                chunk_capacity,
                scratch.descale_qr.shape[1],
                qr_start // chunk_capacity,
            ),
            rows,
            scratch.descale_qr.shape[1],
            0,
        )
        return descale_qr_chunk, qr_chunk, wqb_matmul_fp32_chunk

    @jit
    def prepare_front_scratch_views(self, scratch, rows):
        qa_matmul_fp32_chunk = row_chunk_view(
            scratch.qa_matmul_fp32, rows, scratch.qa_matmul_fp32.shape[1], 0
        )
        kva_matmul_fp32_chunk = row_chunk_view(
            scratch.kva_matmul_fp32, rows, scratch.kva_matmul_fp32.shape[1], 0
        )
        kv_norm_fp32_chunk = row_chunk_view(
            scratch.kv_norm_fp32, rows, scratch.kv_norm_fp32.shape[1], 0
        )
        return kv_norm_fp32_chunk, kva_matmul_fp32_chunk, qa_matmul_fp32_chunk

    @jit
    def prepare_qa_partial_view(self, rows, scratch, qa_matmul_fp32_chunk):
        if dsl.const_expr(self.qa_splits == 2):
            partial_rows = (
                ((rows + self.qa_bm - 1) // self.qa_bm)
                * (scratch.qr.shape[1] // self.qa_bn)
                * self.qa_splits
            )
            qa_partial_chunk = row_chunk_view(
                scratch.qa_partial, partial_rows, scratch.qa_partial.shape[1], 0
            )
        else:
            qa_partial_chunk = qa_matmul_fp32_chunk
        return qa_partial_chunk

    @jit
    def rope_cos_row_chunk(self, inputs, chunk_capacity, rope_start, rows):
        rope_cos_chunk = row_chunk_view(
            row_chunk_view(
                inputs.rope_cos, chunk_capacity, self.Dr, rope_start // chunk_capacity
            ),
            rows,
            self.Dr,
            0,
        )
        return rope_cos_chunk

    @jit
    def rope_sin_row_chunk(self, inputs, chunk_capacity, rope_start, rows):
        rope_sin_chunk = row_chunk_view(
            row_chunk_view(
                inputs.rope_sin, chunk_capacity, self.Dr, rope_start // chunk_capacity
            ),
            rows,
            self.Dr,
            0,
        )
        return rope_sin_chunk

    @jit
    def run_chunk(
        self,
        inputs: _ExecutionInputs,
        scratch: _ExecutionWorkspace,
        options: _ExecutionOptions,
    ):
        self.run_front(
            self.make_front_inputs(inputs),
            self.make_front_workspace(scratch),
            options.norm_eps,
            options.qr_scale,
            options.kvr_scale,
        )
        self.run_tail(
            _QuantTailProjection(
                inputs.wqb,
                inputs.descale_wqb,
                inputs.wkb,
                scratch.qr,
                scratch.descale_qr,
                scratch.wqb_matmul_fp32,
                scratch.q_nope_bf16,
                scratch.q_rope_bf16,
                scratch.q_nope_absorbed_bf16,
                scratch.q_fp32,
                scratch.q,
                scratch.descale_q,
                scratch.qa_partial,
            ),
            _QuantTailCache(
                inputs.descale_x,
                inputs.descale_wkva,
                inputs.kv_cache,
                inputs.cache_index,
                inputs.quant_scale_kv,
                inputs.rope_sin,
                inputs.rope_cos,
                scratch.kva_matmul_fp32,
                scratch.kv_norm_fp32,
            ),
            _QuantTailControls(
                options.cache_mode,
                options.rope_mode,
                options.cache_quant_mode,
                False,
                True,
                False,
            ),
            inputs.x,
            options.norm_eps,
            options.kvr_scale,
        )

    @jit
    def run_front(
        self,
        front: _QuantFrontInputs,
        scratch: _QuantFrontWorkspace,
        norm_eps: float,
        qr_scale: float,
        kvr_scale: float,
        defer_kva_normalization: bool = False,
    ):
        _heads = front.wkb.shape[0]
        q_lora = self.q_lora
        if dsl.const_expr(self.dynamic_lora):
            q_lora = scratch.qr.shape[1]
        self.project_front_qa(front, q_lora, scratch)
        onchip_rewind(reset_sync_id=False)
        self.kva_projection.run(
            front.x,
            front.wkva,
            front.descale_x,
            front.descale_wkva,
            scratch.kva_matmul_fp32,
        )
        use_hif_norm_summary = (
            get_block_num() * VECTOR_SUBBLOCKS <= q_lora // MAXIMUM_PARTIAL_ELEMENTS
            and get_block_num() * VECTOR_SUBBLOCKS
            <= scratch.wqb_matmul_fp32.shape[0]
            * scratch.wqb_matmul_fp32.shape[1]
            // MAXIMUM_PARTIAL_ELEMENTS
        )
        use_hif_resident = (
            use_hif_norm_summary
            and front.x.shape[0]
            <= get_block_num() * VECTOR_SUBBLOCKS * HIF_QR_ROWS_PER_VECTOR
        )
        self.normalize_front_qa(
            scratch, front, norm_eps, qr_scale, use_hif_resident, use_hif_norm_summary
        )
        if dsl.const_expr(self.w_qr_quant_mode == 1):
            publish_kva_and_qr()
        else:
            if front.x.shape[0] <= self.hif_qr_resident_rows or use_hif_resident:
                publish_kva_and_qr()
            else:
                mix_join()
        # Complete both roles at the merged control-flow boundary so 0.8 can
        # release buffer IDs from every preceding normalization branch.
        _sync_ops.cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=False)
        if dsl.const_expr(self.w_qr_quant_mode == 1):
            self.normalize_kva_and_join(norm_eps, kvr_scale, scratch, front)
        onchip_rewind(reset_sync_id=False)
        self.finish_front_hif_qr(
            front, use_hif_resident, use_hif_norm_summary, scratch, q_lora
        )
        if dsl.const_expr(self.w_qr_quant_mode == 2 and not defer_kva_normalization):
            self.normalize_kva_and_join(norm_eps, kvr_scale, scratch, front)
        _sync_ops.cube_sync_all()
        onchip_rewind(reset_sync_id=False)
        _descale_qr_view = scratch.descale_qr
        if dsl.const_expr(self.w_qr_quant_mode == 1):
            _descale_qr_view = scratch.descale_qr.view(
                (front.x.shape[0], q_lora // 64, 2)
            )
        self.initialize_front_query_peak(q_lora, scratch)

    @jit
    def project_front_qa(self, front, q_lora, scratch):
        if dsl.const_expr(self.qa_enabled):
            if dsl.const_expr(self.qa_balanced_pipeline is not None):
                cores = get_block_num()
                row_tiles = (front.x.shape[0] + self.qa_bm - 1) // self.qa_bm
                tasks_per_column = row_tiles * self.qa_splits
                regular_columns = self.qa_pipeline.columns
                balanced_columns = self.qa_balanced_pipeline.columns
                regular_tasks = tasks_per_column * (q_lora // regular_columns)
                balanced_tasks = tasks_per_column * (q_lora // balanced_columns)
                regular_load = (regular_tasks + cores - 1) // cores * regular_columns
                balanced_load = (balanced_tasks + cores - 1) // cores * balanced_columns
                if q_lora % balanced_columns == 0 and balanced_load < regular_load:
                    onchip_rewind(reset_sync_id=False)
                    self.qa_balanced_pipeline.project(
                        front.x,
                        front.wqa,
                        front.descale_x,
                        front.descale_wqa,
                        scratch.qa_partial,
                    )
                else:
                    onchip_rewind(reset_sync_id=False)
                    self.qa_pipeline.project(
                        front.x,
                        front.wqa,
                        front.descale_x,
                        front.descale_wqa,
                        scratch.qa_partial,
                    )
            elif dsl.const_expr(self.w_qr_quant_mode == 2 and not self.qa_fused_norm):
                self.qa_pipeline.project(
                    front.x,
                    front.wqa,
                    front.descale_x,
                    front.descale_wqa,
                    scratch.qa_matmul_fp32,
                )
            else:
                self.qa_pipeline.project(
                    front.x,
                    front.wqa,
                    front.descale_x,
                    front.descale_wqa,
                    scratch.qa_partial,
                )
            mix_join(False)
        else:
            self.qa_projection.run(
                front.x,
                front.wqa,
                front.descale_x,
                front.descale_wqa,
                scratch.qa_matmul_fp32,
            )
            mix_join(False)

    @jit
    def normalize_front_qa(
        self, scratch, front, norm_eps, qr_scale, use_hif_resident, use_hif_norm_summary
    ):
        if dsl.const_expr(self.w_qr_quant_mode == 1):
            if dsl.const_expr(self.qa_fused_norm):
                self.qa_rmsnorm.run_mx_quantized(
                    scratch.qa_partial,
                    front.norm_weight_qa,
                    scratch.qr,
                    scratch.descale_qr,
                    norm_eps,
                    qr_scale,
                )
            else:
                self.qa_rmsnorm.run_mx_quantized(
                    scratch.qa_matmul_fp32,
                    front.norm_weight_qa,
                    scratch.qr,
                    scratch.descale_qr,
                    norm_eps,
                    qr_scale,
                )
        else:
            hif_projection = scratch.qa_matmul_fp32
            if dsl.const_expr(self.qa_fused_norm):
                hif_projection = scratch.qa_partial
            if front.x.shape[0] <= self.hif_qr_resident_rows:
                if get_block_idx() == 0 and get_subblock_id() == 0:
                    self.qa_rmsnorm.run_hif_quantized(
                        hif_projection,
                        front.norm_weight_qa,
                        front.descale_x,
                        front.descale_wqa,
                        scratch.qr,
                        scratch.descale_qr,
                        norm_eps,
                        qr_scale,
                        scratch.wqb_matmul_fp32,
                    )
            elif use_hif_resident:
                self.qa_rmsnorm.run_hif_quantized(
                    hif_projection,
                    front.norm_weight_qa,
                    front.descale_x,
                    front.descale_wqa,
                    scratch.qr,
                    scratch.descale_qr,
                    norm_eps,
                    qr_scale,
                    scratch.wqb_matmul_fp32,
                    True,
                )
            else:
                if use_hif_norm_summary:
                    self.qa_rmsnorm.run(
                        hif_projection,
                        front.norm_weight_qa,
                        front.descale_x,
                        front.descale_wqa,
                        scratch.qa_norm_fp32,
                        norm_eps,
                        qr_scale,
                        scratch.wqb_matmul_fp32,
                        True,
                    )
                else:
                    self.qa_rmsnorm.run(
                        hif_projection,
                        front.norm_weight_qa,
                        front.descale_x,
                        front.descale_wqa,
                        scratch.qa_norm_fp32,
                        norm_eps,
                        qr_scale,
                        scratch.wqb_matmul_fp32,
                    )

    @jit
    def finish_front_hif_qr(
        self, front, use_hif_resident, use_hif_norm_summary, scratch, q_lora
    ):
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            if front.x.shape[0] > self.hif_qr_resident_rows and not use_hif_resident:
                if use_hif_norm_summary:
                    local_qr_scale = buffer(MemLoc.UB, (1,), dtypes.float32)
                    self.qr_max.reduce_partials(
                        scratch.wqb_matmul_fp32,
                        local_qr_scale,
                        get_block_num() * VECTOR_SUBBLOCKS,
                        q_lora // MAXIMUM_PARTIAL_ELEMENTS,
                    )
                    if get_block_idx() == 0 and get_subblock_id() == 0:
                        copy(scratch.descale_qr, local_qr_scale)
                    self.qr_hif.run_with_scale(
                        scratch.qa_norm_fp32, scratch.qr, local_qr_scale
                    )
                else:
                    if scratch.qa_norm_fp32.shape[0] >= MAXIMUM_PARALLEL_ROWS:
                        self.qr_max.run_parallel(
                            scratch.qa_norm_fp32,
                            scratch.descale_qr,
                            maximum_scratch_view(scratch.qa_partial, q_lora),
                            q_lora // MAXIMUM_PARTIAL_ELEMENTS,
                        )
                    elif get_block_idx() == 0 and get_subblock_id() == 0:
                        self.qr_max.run(scratch.qa_norm_fp32, scratch.descale_qr)
                    mix_join()
                    onchip_rewind()
                    self.qr_hif.run(
                        scratch.qa_norm_fp32, scratch.qr, scratch.descale_qr
                    )
                mix_join()
                onchip_rewind()

    @jit
    def initialize_front_query_peak(self, q_lora, scratch):
        if dsl.const_expr(self.qkv_quant_mode == 3):
            if get_block_num() * VECTOR_SUBBLOCKS <= q_lora // MAXIMUM_PARTIAL_ELEMENTS:
                maximum_scratch = maximum_scratch_view(scratch.qa_partial, q_lora)
                partials = maximum_scratch.view(
                    (
                        maximum_scratch.shape[0] * q_lora // MAXIMUM_PARTIAL_ELEMENTS,
                        MAXIMUM_PARTIAL_ELEMENTS,
                    )
                )
                initial_partial = buffer(
                    MemLoc.UB, (1, MAXIMUM_PARTIAL_ELEMENTS), dtypes.float32
                )
                with vf(mode="simd"):
                    mask = rr.full_mask()
                    zero = rr.vdups(0.0, dtypes.float32, mask=mask)
                    partial_mask = rr.update_mask(
                        MAXIMUM_PARTIAL_ELEMENTS, elem_bits=32
                    )[0]
                    rr.vstore(initial_partial, 0, zero, partial_mask)
                # Inactive Vector roles also publish a neutral summary.
                copy(
                    tile_slice(
                        partials,
                        (1, MAXIMUM_PARTIAL_ELEMENTS),
                        (get_block_idx() * VECTOR_SUBBLOCKS + get_subblock_id(), 0),
                    ),
                    initial_partial,
                )

    @jit
    def run_tail(
        self,
        projection: _QuantTailProjection,
        cache: _QuantTailCache,
        controls: _QuantTailControls,
        x: Tensor,
        norm_eps: float,
        kvr_scale: float,
    ):
        policy = 0
        heads = projection.wkb.shape[0]
        cores = get_block_num()
        row_tiles = (x.shape[0] + self.wqb_tile_rows - 1) // self.wqb_tile_rows
        policy = self.select_wide_tail_policy(x, heads, cores, row_tiles, policy)
        policy = self.select_compact_tail_policy(policy, heads, row_tiles, cores)
        single_tile_handoff = (
            not controls.qr_ready and self.hif_decode_handoff is not None
        )
        wait_cache = single_tile_handoff
        hif_handoff = (
            self.hif_decode_handoff if single_tile_handoff else self.hif_prefill_handoff
        )
        if dsl.const_expr(not controls.qr_ready and self.hif_bf16_handoff is not None):
            hif_handoff = self.hif_bf16_handoff
            wait_cache = self.overlap_hif_bf16_cache
        if dsl.const_expr(hif_handoff is not None):
            policy = self.select_hif_handoff_policy(
                hif_handoff,
                cores,
                projection,
                controls,
                x,
                single_tile_handoff,
                heads,
                policy,
            )
        if dsl.const_expr(
            self.decode_prefill_tail is not None and not controls.qr_ready
        ):
            tile_rows = WQB_LARGE_HEAD_ROWS
            rows = x.shape[0]
            if (
                tile_rows <= rows < 2 * tile_rows
                and prefill_tail_row_tiles(rows, tile_rows) * heads >= cores
                and not controls.cache_ready
            ):
                policy = 7
        if policy == 7:
            if dsl.const_expr(
                self.decode_prefill_tail is not None and not controls.qr_ready
            ):
                self.run_decode_prefill_tail(
                    projection, cache, norm_eps, kvr_scale, controls
                )
        elif policy == 6:
            if dsl.const_expr(hif_handoff is not None):
                self.run_hif_handoff_tail(
                    controls, wait_cache, cache, projection, hif_handoff
                )
        elif policy == 5:
            if dsl.const_expr(self.tail_hif is not None):
                onchip_rewind(reset_sync_id=False)
                self.tail_hif.run_tail_impl(projection, cache, controls, x)
        elif policy == 4:
            if dsl.const_expr(self.tail_group4 is not None):
                onchip_rewind(reset_sync_id=False)
                self.tail_group4.run_tail_impl(projection, cache, controls, x)
        elif policy == 3:
            if dsl.const_expr(self.tail_group3 is not None):
                onchip_rewind(reset_sync_id=False)
                self.tail_group3.run_tail_impl(projection, cache, controls, x)
        elif policy == 2:
            if dsl.const_expr(self.tail_group2 is not None):
                onchip_rewind(reset_sync_id=False)
                self.tail_group2.run_tail_impl(projection, cache, controls, x)
        elif policy == 1:
            if dsl.const_expr(self.tail_group1 is not None):
                onchip_rewind(reset_sync_id=False)
                self.tail_group1.run_tail_impl(projection, cache, controls, x)
        else:
            if dsl.const_expr(
                self.hif_prefill_handoff is not None and controls.qr_ready
            ):
                onchip_rewind(reset_sync_id=True)
            self.run_tail_impl(projection, cache, controls, x)
        if dsl.const_expr(self.hif_prefill_handoff is not None and controls.qr_ready):
            # End both branches with the same memory and synchronization epoch.
            onchip_rewind(reset_sync_id=True)

    @jit
    def run_hif_handoff_tail(
        self, controls, wait_cache, cache, projection, hif_handoff
    ):
        if dsl.const_expr(
            not controls.qr_ready and not (wait_cache and self.qkv_quant_mode == 3)
        ):
            wait_qr_for_wqb()
        onchip_rewind(reset_sync_id=True)
        if not controls.cache_ready:
            self.write_tail_cache(controls, cache)
            if dsl.const_expr(not wait_cache):
                mix_join()
        if dsl.const_expr(not wait_cache):
            onchip_rewind(reset_sync_id=True)
        else:
            # Keep Cache and the WQB handoff in the same allocation epoch.
            vec_sync_all()
            vec_sync_block_arrive(_sync_ops.PIPE.MTE3, HEAD_READY_EVENT, mode=2)
        scratch = None
        result = projection.q
        if dsl.const_expr(self.qkv_quant_mode == 3):
            scratch = maximum_scratch_view(
                projection.qa_partial, projection.qr.shape[1]
            )
            result = projection.q_fp32
        hif_handoff.run(
            projection.qr,
            projection.wqb,
            projection.descale_qr,
            projection.descale_wqb,
            projection.wkb,
            cache.rope_sin,
            cache.rope_cos,
            result,
            scratch,
            controls.rope_mode,
            wait_cache=wait_cache,
        )
        mix_join()
        onchip_rewind(reset_sync_id=True)
        if dsl.const_expr(self.qkv_quant_mode == 3):
            if controls.finish_q:
                self.q_strategy.finish(
                    projection.q_fp32, projection.q, projection.descale_q, scratch
                )

    @jit
    def select_hif_handoff_policy(
        self,
        hif_handoff,
        cores,
        projection,
        controls,
        x,
        single_tile_handoff,
        heads,
        policy,
    ):
        tile_rows = hif_handoff.rows
        workers = cores * VECTOR_SUBBLOCKS
        partials = projection.qr.shape[1] // MAXIMUM_PARTIAL_ELEMENTS
        enough_partials = workers <= partials
        handoff_shape = False
        if dsl.const_expr(controls.qr_ready):
            handoff_shape = x.shape[0] >= 2 * tile_rows and x.shape[0] % tile_rows == 0
        else:
            # Match the QR producer before consuming its local readiness event.
            qr_event_ready = x.shape[0] <= self.hif_qr_resident_rows or (
                workers
                <= projection.wqb_matmul_fp32.shape[0]
                * projection.wqb_matmul_fp32.shape[1]
                // MAXIMUM_PARTIAL_ELEMENTS
                and x.shape[0] <= workers * HIF_QR_ROWS_PER_VECTOR
            )
            if dsl.const_expr(single_tile_handoff):
                handoff_shape = (
                    x.shape[0] == tile_rows
                    and projection.qr.shape[0] == tile_rows
                    and heads >= cores
                    and qr_event_ready
                )
            else:
                handoff_shape = (
                    x.shape[0] >= 2 * tile_rows
                    and x.shape[0] % tile_rows == 0
                    and x.shape[0] == projection.qr.shape[0]
                    and x.shape[0] // tile_rows * heads >= cores
                    and qr_event_ready
                )
        if (
            handoff_shape
            and projection.qr.shape[1] % hif_handoff.k_l1 == 0
            and enough_partials
        ):
            policy = 6
        return policy

    @jit
    def run_decode_prefill_tail(self, projection, cache, norm_eps, kvr_scale, controls):
        self.run_fused_tail(
            _FusedTailOperands(
                projection.qr,
                projection.descale_qr,
                projection.wqb,
                projection.descale_wqb,
                projection.wkb,
                projection.q,
                projection.wqb_matmul_fp32,
                projection.q_nope_bf16,
            ),
            _FusedTailCache(
                cache.kv_norm_fp32,
                None,
                cache.kva_matmul_fp32,
                cache.descale_x,
                cache.descale_wkva,
                cache.rope_sin,
                cache.rope_cos,
                cache.quant_scale_kv,
                cache.kv_cache,
                cache.cache_index,
            ),
            norm_eps,
            kvr_scale,
            controls.cache_mode,
            controls.cache_quant_mode,
            controls.rope_mode,
            False,
            WQB_LARGE_HEAD_ROWS,
            self.decode_prefill_tail,
        )

    @jit
    def select_wide_tail_policy(self, x, heads, cores, row_tiles, policy):
        if dsl.const_expr(self.tail_hif is not None):
            if x.shape[0] >= 128 and x.shape[0] % self.wqb_tile_rows == 0:
                policy = 5
        if dsl.const_expr(self.tail_group4 is not None):
            if (
                heads > 2 * cores
                and heads % 4 == 0
                and row_tiles * (heads // 4) <= self.tail_slots4 * cores
            ):
                policy = 4
        if dsl.const_expr(self.tail_group3 is not None):
            if (
                policy == 0
                and heads > 2 * cores
                and heads % 3 == 0
                and row_tiles * (heads // 3) <= self.tail_slots3 * cores
            ):
                policy = 3
        return policy

    @jit
    def select_compact_tail_policy(self, policy, heads, row_tiles, cores):
        if dsl.const_expr(self.tail_group2 is not None):
            if (
                policy == 0
                and heads % 2 == 0
                and row_tiles * (heads // 2) <= self.tail_slots2 * cores
            ):
                if heads > cores or self.wqb_tile_rows >= 64:
                    policy = 2
        if dsl.const_expr(self.tail_group1 is not None):
            if policy == 0 and row_tiles * heads <= self.tail_slots1 * cores:
                policy = 1
        return policy

    @jit
    def run_fused_tail(
        self,
        operands: _FusedTailOperands,
        cache_inputs: _FusedTailCache,
        norm_eps: float,
        kvr_scale: float,
        cache_mode: int,
        cache_quant_mode: int,
        rope_mode: int,
        resident: bool,
        tile_rows: int,
        projection=None,
    ):
        # The mutually exclusive tails own complete allocation epochs.
        onchip_rewind(reset_sync_id=True)
        rope_local = self.prepare_fused_rope_local(
            tile_rows, operands, projection, resident
        )
        self.cache_writer.run(
            rope_mode,
            cache_inputs.group_kv_norm,
            cache_inputs.kv,
            cache_inputs.group_descale_x,
            cache_inputs.descale_wkva,
            cache_inputs.group_rope_sin,
            cache_inputs.group_rope_cos,
            cache_inputs.quant_scale,
            cache_inputs.cache,
            cache_inputs.slots,
            cache_mode,
            cache_quant_mode,
            norm_weight=cache_inputs.norm_weight,
            norm_eps=norm_eps,
            post_norm_scale=kvr_scale,
        )
        self.run_fused_tail_prepare_buffers(
            operands, rope_mode, cache_inputs, tile_rows, rope_local, resident
        )

    @jit
    def prepare_fused_rope_local(self, tile_rows, operands, projection, resident):
        rope_local = None
        if dsl.const_expr(self.Dr != 0):
            vec_sync_block_arrive(_sync_ops.PIPE.MTE3, HEAD_READY_EVENT, mode=2)
            rope_local = ring_buffer(
                MemLoc.UB,
                (tile_rows // VECTOR_SUBBLOCKS, self.Dr),
                dtypes.float32,
                depth=2,
                cross_core=True,
                capacity=(WQB_LARGE_HEAD_ROWS // VECTOR_SUBBLOCKS, self.Dr),
            )
        scales3 = operands.scales.view(
            (operands.qr.shape[0], operands.qr.shape[1] // 64, 2)
        )
        if dsl.const_expr(projection is None):
            projection = self.wqb_projection
        projection_args = (
            operands.qr,
            operands.wqb,
            scales3,
            operands.descale_wqb,
            operands.wqb_scratch,
            operands.nope_scratch,
            operands.wkb,
            operands.q,
            rope_local,
        )
        if dsl.const_expr(resident):
            projection.run_onchip_resident(*projection_args, self.resident_wqb_k_l1)
        else:
            projection.run_onchip(*projection_args, tile_rows)
        return rope_local

    @jit
    def run_fused_tail_prepare_buffers(
        self, operands, rope_mode, cache_inputs, tile_rows, rope_local, resident
    ):
        if dsl.const_expr(self.Dr != 0):
            self.prepare.run_onchip_rope(
                operands.wkb.shape[0],
                rope_mode,
                operands.wqb_scratch,
                cache_inputs.group_rope_sin,
                cache_inputs.group_rope_cos,
                operands.nope_scratch,
                operands.q,
                tile_rows,
                rope_local,
                resident,
            )
        mix_join()
        onchip_rewind(reset_sync_id=True)

    @jit
    def run_tail_impl(
        self,
        projection: _QuantTailProjection,
        cache: _QuantTailCache,
        controls: _QuantTailControls,
        x: Tensor,
    ):
        heads = projection.wkb.shape[0]
        q_lora = projection.qr.shape[1]
        use_hif_resident = (
            get_block_num() * VECTOR_SUBBLOCKS <= q_lora // MAXIMUM_PARTIAL_ELEMENTS
            and get_block_num() * VECTOR_SUBBLOCKS
            <= projection.wqb_matmul_fp32.shape[0]
            * projection.wqb_matmul_fp32.shape[1]
            // MAXIMUM_PARTIAL_ELEMENTS
            and x.shape[0]
            <= get_block_num() * VECTOR_SUBBLOCKS * HIF_QR_ROWS_PER_VECTOR
        )
        paired_wqb = False
        if dsl.const_expr(self.wqb_pair is not None):
            paired_wqb = (
                self.wqb_tile_rows < x.shape[0] <= 2 * self.wqb_tile_rows
                and heads >= get_block_num()
                and heads % get_block_num() == 0
            )
        descale_qr_view = projection.descale_qr
        if dsl.const_expr(self.w_qr_quant_mode == 1):
            descale_qr_view = projection.descale_qr.view((x.shape[0], q_lora // 64, 2))
        if dsl.const_expr(self.use_mx_handoff):
            vec_sync_all()
            if not controls.cache_ready:
                self.write_tail_cache(controls, cache)
            vec_sync_block_arrive(_sync_ops.PIPE.MTE3, HEAD_READY_EVENT, mode=2)
            mx_handoff = None
            if dsl.const_expr(self.handoff_ub):
                mx_handoff = ring_buffer(
                    MemLoc.UB,
                    (
                        self.handoff_rows // VECTOR_SUBBLOCKS,
                        self.handoff_heads * (self.Dn + self.Dr),
                    ),
                    dtypes.float32,
                    depth=HEAD_PIPELINE_DEPTH,
                    cross_core=True,
                )
            shared_l1_b = None
            shared_l0_b = None
            shared_l0_c = None
            nope_l1 = None
            if dsl.const_expr(self.use_nope_shared):
                shared_l1_b = ring_buffer(
                    MemLoc.L1,
                    (self.shared_weight_columns, self.handoff_reduction_panel),
                    dtypes.float8_e4m3fn,
                    depth=2,
                    data_format="nz",
                    transpose_storage=self.qa_projection.weight_is_nz,
                )
                nope_l1, shared_l0_b, shared_l0_c = self.allocate_mx_handoff_buffers(
                    projection, descale_qr_view, mx_handoff, shared_l1_b, nope_l1
                )
            else:
                self.wqb_projection.run(
                    projection.qr,
                    projection.wqb,
                    descale_qr_view,
                    projection.descale_wqb,
                    projection.wqb_matmul_fp32,
                    c_to_v=mx_handoff,
                )
            self.prepare_and_join_mx_handoff(
                heads, controls, projection, mx_handoff, cache, nope_l1
            )
            wkb_projection = _WkbProjection(
                self.wkb_tile_rows, self.Dn, self.hif8_saturation_at_entry
            )
            if dsl.const_expr(self.qkv_quant_mode in (0, 1)):
                wkb_projection.run_direct(
                    projection.q_nope_bf16,
                    projection.wkb,
                    projection.q,
                    input_prepared=True,
                    head_group=self.handoff_heads,
                    shared_l1_b=shared_l1_b,
                    shared_l0_b=shared_l0_b,
                    shared_l0_c=shared_l0_c,
                    nope_l1=nope_l1,
                )
                mix_join()
                return
            wkb_projection.run_direct(
                projection.q_nope_bf16,
                projection.wkb,
                projection.q_nope_absorbed_bf16,
                publish_heads=True,
                coalesce_b=self.coalesce_wkb_b,
                input_prepared=True,
                head_group=self.handoff_heads,
                shared_l1_b=shared_l1_b,
                shared_l0_b=shared_l0_b,
                shared_l0_c=shared_l0_c,
                nope_l1=nope_l1,
                reserve_input_l1=self.reserve_wkb_input_l1,
            )
            self.assemble_prepared_projection(
                heads, controls, projection, cache, q_lora, True, self.handoff_heads
            )
            mix_join()
            return
        if dsl.const_expr(self.use_hif_c2v):
            # Do not reuse the KVA Vector UB before its writes complete.
            vec_sync_block_arrive(_sync_ops.PIPE.MTE3, HEAD_READY_EVENT, mode=2)
            _sync_ops.cube_sync_block_wait(_sync_ops.PIPE.S, HEAD_READY_EVENT, mode=2)
            wqb_to_prepare = ring_buffer(
                MemLoc.UB,
                (self.wqb_tile_rows // VECTOR_SUBBLOCKS, self.Dn + self.Dr),
                dtypes.float32,
                depth=HEAD_PIPELINE_DEPTH,
                cross_core=True,
            )
            self.wqb_projection.run(
                projection.qr,
                projection.wqb,
                descale_qr_view,
                projection.descale_wqb,
                projection.wqb_matmul_fp32,
                defer_qr=(
                    not controls.qr_ready
                    and (x.shape[0] <= self.hif_qr_resident_rows or use_hif_resident)
                ),
                c_to_v=wqb_to_prepare,
            )
        elif dsl.const_expr(self.use_mm34_shared):
            self.wqb_projection.run_mm34(
                projection.qr,
                projection.wqb,
                descale_qr_view,
                projection.descale_wqb,
                projection.wqb_matmul_fp32,
                projection.q_nope_bf16,
                projection.wkb,
                projection.q,
                defer_qr=(
                    not controls.qr_ready
                    and self.w_qr_quant_mode == 2
                    and (x.shape[0] <= self.hif_qr_resident_rows or use_hif_resident)
                ),
            )
        elif dsl.const_expr(self.pair_hif_prefill_wqb and controls.qr_ready):
            self.wqb_projection.run_hif_prefill_paired(
                projection.qr, projection.wqb, projection.wqb_matmul_fp32
            )
        elif dsl.const_expr(self.w_qr_quant_mode == 2):
            self.wqb_projection.run(
                projection.qr,
                projection.wqb,
                descale_qr_view,
                projection.descale_wqb,
                projection.wqb_matmul_fp32,
                defer_qr=(
                    not controls.qr_ready
                    and (x.shape[0] <= self.hif_qr_resident_rows or use_hif_resident)
                ),
            )
        elif dsl.const_expr(self.wqb_pair is not None):
            self.wqb_pair.run(
                projection.qr,
                projection.wqb,
                descale_qr_view,
                projection.descale_wqb,
                projection.wqb_matmul_fp32,
                paired_wqb,
            )
        else:
            self.wqb_projection.run(
                projection.qr,
                projection.wqb,
                descale_qr_view,
                projection.descale_wqb,
                projection.wqb_matmul_fp32,
            )
        if dsl.const_expr(not self.use_hif_c2v and self.qkv_quant_mode in (0, 1)):
            # The remaining Cast credits are consumed per head by WKB.
            onchip_rewind()
        vec_sync_all()
        if not controls.cache_ready:
            self.write_tail_cache(controls, cache)
        if dsl.const_expr(self.qkv_quant_mode in (0, 1)):
            if dsl.const_expr(self.use_hif_c2v):
                self.prepare.run_hif_prepare(
                    heads,
                    projection.wqb_matmul_fp32,
                    projection.descale_qr,
                    projection.descale_wqb,
                    _RopeInputs(cache.rope_sin, cache.rope_cos, controls.rope_mode),
                    projection.q_nope_bf16,
                    projection.q,
                    self.wqb_tile_rows,
                    c_to_v=wqb_to_prepare,
                )
                onchip_rewind(reset_sync_id=False)
            else:
                self.prepare.run_pipeline(
                    heads,
                    controls.rope_mode,
                    projection.wqb_matmul_fp32,
                    projection.descale_qr,
                    projection.descale_wqb,
                    cache.rope_sin,
                    cache.rope_cos,
                    projection.q_nope_bf16,
                    projection.q,
                    self.wqb_tile_rows,
                )
            if dsl.const_expr(not self.use_mm34_shared):
                wkb_projection = _WkbProjection(
                    self.wkb_tile_rows, self.Dn, self.hif8_saturation_at_entry
                )
                wkb_projection.run_direct(
                    projection.q_nope_bf16,
                    projection.wkb,
                    projection.q,
                    coalesce_b=self.mode0_coalesce_wkb_b,
                )
            mix_join()
            return
        self.finish_prepare_before_wkb(heads, projection, cache, controls, paired_wqb)
        if dsl.const_expr(self.wkb_to_fp8_q is not None):
            self.wkb_to_fp8_q.run(
                projection.q_nope_bf16,
                projection.wkb,
                projection.q_rope_bf16,
                projection.q,
                projection.descale_q,
            )
            mix_join()
            onchip_rewind(reset_sync_id=True)
            return
        self.run_wkb_tail_projection(projection, heads, controls, cache, q_lora)

    @jit
    def prepare_and_join_mx_handoff(
        self, heads, controls, projection, mx_handoff, cache, nope_l1
    ):
        if dsl.const_expr(self.qkv_quant_mode in (0, 1)):
            self.prepare.run_mx_handoff(
                heads,
                controls.rope_mode,
                projection.wqb_matmul_fp32,
                mx_handoff,
                cache.rope_sin,
                cache.rope_cos,
                projection.q_nope_bf16,
                projection.q,
                self.handoff_rows,
                self.handoff_heads,
                self.handoff_ub,
                nope_l1=nope_l1,
                packed_output=True,
            )
        else:
            self.prepare.run_mx_handoff(
                heads,
                controls.rope_mode,
                projection.wqb_matmul_fp32,
                mx_handoff,
                cache.rope_sin,
                cache.rope_cos,
                projection.q_nope_bf16,
                projection.q_rope_bf16,
                self.handoff_rows,
                self.handoff_heads,
                self.handoff_ub,
                nope_l1=nope_l1,
            )
        if dsl.const_expr(
            self.qkv_quant_mode == 2
            and self.use_nope_shared
            and MX_NOPE_L1_HANDOFF
            and isinstance(self.wqb_projection, WqbCompactHeadProjection)
            and not self.wqb_projection.weight_is_nz
        ):
            # WQB drains the two Vector MTE3 acknowledgements before WKB
            # reads the local NoPE tiles and reuses the Cube buffers.
            vec_sync_all()
        elif dsl.const_expr(
            self.use_stripe_local
            or (self.handoff_heads == 2 and self.handoff_rows == self.wkb_tile_rows)
        ):
            _sync_ops.cube_sync_all()
            vec_sync_all()
            vec_sync_block_arrive(_sync_ops.PIPE.MTE3, MIX_JOIN_INPUT_EVENT, mode=2)
            _sync_ops.cube_sync_block_wait(
                _sync_ops.PIPE.S, MIX_JOIN_INPUT_EVENT, mode=2
            )
            cube_sync_block_arrive(_sync_ops.PIPE.MTE3, MIX_JOIN_OUTPUT_EVENT, mode=2)
            vec_sync_block_wait(_sync_ops.PIPE.S, MIX_JOIN_OUTPUT_EVENT, mode=2)
        else:
            mix_join()
        if dsl.const_expr(not self.use_nope_shared):
            onchip_rewind(reset_sync_id=True)

    @jit
    def run_wkb_tail_projection(self, projection, heads, controls, cache, q_lora):
        wkb_projection = _WkbProjection(
            self.wkb_tile_rows, self.Dn, self.hif8_saturation_at_entry
        )
        if dsl.const_expr(self.qkv_quant_mode == 3):
            wkb_projection.run_direct(
                projection.q_nope_bf16,
                projection.wkb,
                projection.q_fp32,
                publish_heads=True,
                token_major_output=True,
                input_prepared=self.prepare_before_wkb,
            )
        else:
            wkb_projection.run_direct(
                projection.q_nope_bf16,
                projection.wkb,
                projection.q_nope_absorbed_bf16,
                publish_heads=True,
                coalesce_b=self.coalesce_wkb_b,
                input_prepared=self.prepare_before_wkb,
            )
        self.assemble_prepared_projection(
            heads, controls, projection, cache, q_lora, self.prepare_before_wkb
        )
        mix_join()
        onchip_rewind(reset_sync_id=True)
        if controls.finish_q:
            self.q_strategy.finish(
                projection.q_fp32,
                projection.q,
                projection.descale_q,
                maximum_scratch_view(projection.qa_partial, q_lora),
            )

    @jit
    def allocate_mx_handoff_buffers(
        self, projection, descale_qr_view, mx_handoff, shared_l1_b, nope_l1
    ):
        shared_l0_b = ring_buffer(
            MemLoc.L0B,
            (COLUMNS_PER_PART, REDUCTION_PANEL),
            dtypes.float8_e4m3fn,
            depth=2,
            data_format="nz",
        )
        shared_l0_c = ring_buffer(
            MemLoc.L0C,
            (self.handoff_rows, self.shared_acc_columns),
            dtypes.float32,
            depth=2,
        )
        if dsl.const_expr(MX_NOPE_L1_HANDOFF):
            nope_l1 = ring_buffer(
                MemLoc.L1,
                (
                    self.handoff_heads * self.Dn // (FRACTAL_BYTES // BF16_BYTES),
                    self.handoff_rows * (FRACTAL_BYTES // BF16_BYTES),
                ),
                dtypes.bfloat16,
                depth=self.nope_l1_depth,
                data_format="nd",
                cross_core=True,
            )
        self.wqb_projection.run(
            projection.qr,
            projection.wqb,
            descale_qr_view,
            projection.descale_wqb,
            projection.wqb_matmul_fp32,
            c_to_v=mx_handoff,
            shared_l1_b=shared_l1_b,
            shared_l0_b=shared_l0_b,
            shared_l0_c=shared_l0_c,
        )
        return nope_l1, shared_l0_b, shared_l0_c

    @jit
    def finish_prepare_before_wkb(self, heads, projection, cache, controls, paired_wqb):
        if dsl.const_expr(self.prepare_before_wkb):
            if dsl.const_expr(self.w_qr_quant_mode == 2):
                self.prepare.run_hif_prepare(
                    heads,
                    projection.wqb_matmul_fp32,
                    projection.descale_qr,
                    projection.descale_wqb,
                    _RopeInputs(cache.rope_sin, cache.rope_cos, controls.rope_mode),
                    projection.q_nope_bf16,
                    projection.q_rope_bf16,
                    self.wqb_tile_rows,
                    packed_output=False,
                )
            else:
                self.prepare.run_mx_resident_pipeline(
                    heads,
                    controls.rope_mode,
                    projection.wqb_matmul_fp32,
                    cache.rope_sin,
                    cache.rope_cos,
                    projection.q_nope_bf16,
                    projection.q_rope_bf16,
                    self.wqb_tile_rows,
                    packed_output=False,
                    paired_rows=paired_wqb,
                )
        mix_join()
        onchip_rewind(reset_sync_id=True)

    @jit
    def run_hif(
        self,
        inputs: _ExecutionInputs,
        scratch: _ExecutionWorkspace,
        options: _ExecutionOptions,
    ):
        if inputs.x.shape[0] <= scratch.wqb_matmul_fp32.shape[0]:
            self.run_chunk(inputs, scratch, options)
        else:
            chunk_capacity, heads = self.run_hif_run_front(inputs, scratch, options)
            for start in range(0, inputs.x.shape[0], chunk_capacity):
                onchip_rewind(reset_sync_id=True)
                rows = min(chunk_capacity, inputs.x.shape[0] - start)
                x_chunk = row_chunk_view(
                    row_chunk_view(
                        inputs.x,
                        chunk_capacity,
                        inputs.x.shape[1],
                        start // chunk_capacity,
                    ),
                    rows,
                    inputs.x.shape[1],
                    0,
                )
                kv_norm_fp32_chunk, kva_matmul_fp32_chunk, qr_chunk = (
                    self.prepare_hif_row_views(scratch, chunk_capacity, start, rows)
                )
                cache_index_chunk = tile_slice(
                    inputs.cache_index,
                    dsl.make_tiler((chunk_capacity,), alignment=(1,)),
                    (start // chunk_capacity,),
                )
                q_chunk, q_fp32_chunk, wqb_matmul_fp32_chunk = (
                    self.run_hif_row_chunk_view(
                        scratch, heads, chunk_capacity, start, rows
                    )
                )
                q_nope_bf16_chunk = row_chunk_view(
                    scratch.q_nope_bf16, heads * rows, scratch.q_nope_bf16.shape[1], 0
                )
                q_rope_bf16_chunk = scratch.q_rope_bf16
                if dsl.const_expr(self.Dr != 0 and self.qkv_quant_mode == 3):
                    q_rope_bf16_chunk = row_chunk_view(
                        scratch.q_rope_bf16,
                        heads * rows,
                        scratch.q_rope_bf16.shape[1],
                        0,
                    )
                rope_start = 0
                if options.rope_mode != 0:
                    rope_start = start
                rope_sin_chunk = inputs.rope_sin
                if dsl.const_expr(self.Dr != 0):
                    rope_sin_chunk = self.rope_sin_row_chunk(
                        inputs, chunk_capacity, rope_start, rows
                    )
                rope_cos_chunk = inputs.rope_cos
                if dsl.const_expr(self.Dr != 0):
                    rope_cos_chunk = self.rope_cos_row_chunk(
                        inputs, chunk_capacity, rope_start, rows
                    )
                if dsl.const_expr(self.hif_prefill_handoff is not None):
                    self.cache_writer.run(
                        options.rope_mode,
                        kva_matmul_fp32_chunk,
                        kva_matmul_fp32_chunk,
                        inputs.descale_x,
                        inputs.descale_wkva,
                        rope_sin_chunk,
                        rope_cos_chunk,
                        inputs.quant_scale_kv,
                        inputs.kv_cache,
                        cache_index_chunk,
                        options.cache_mode,
                        options.cache_quant_mode,
                        norm_weight=inputs.norm_weight_kva,
                        norm_eps=options.norm_eps,
                        post_norm_scale=options.kvr_scale,
                        fuse_hif_norm=True,
                    )
                    mix_join()
                    onchip_rewind(reset_sync_id=True)
                self.run_tail(
                    _QuantTailProjection(
                        inputs.wqb,
                        inputs.descale_wqb,
                        inputs.wkb,
                        qr_chunk,
                        scratch.descale_qr,
                        wqb_matmul_fp32_chunk,
                        q_nope_bf16_chunk,
                        q_rope_bf16_chunk,
                        scratch.q_nope_absorbed_bf16,
                        q_fp32_chunk,
                        q_chunk,
                        scratch.descale_q,
                        scratch.qa_partial,
                    ),
                    _QuantTailCache(
                        inputs.descale_x,
                        inputs.descale_wkva,
                        inputs.kv_cache,
                        cache_index_chunk,
                        inputs.quant_scale_kv,
                        rope_sin_chunk,
                        rope_cos_chunk,
                        kva_matmul_fp32_chunk,
                        kv_norm_fp32_chunk,
                    ),
                    _QuantTailControls(
                        options.cache_mode,
                        options.rope_mode,
                        options.cache_quant_mode,
                        True,
                        False,
                        self.hif_prefill_handoff is not None,
                    ),
                    x_chunk,
                    options.norm_eps,
                    options.kvr_scale,
                )
            if dsl.const_expr(self.qkv_quant_mode == 3):
                # Host scratch retains BF16 Q for every token until the scale is ready.
                onchip_rewind(reset_sync_id=True)
                self.q_strategy.finish_accumulated(
                    scratch.q_fp32,
                    scratch.q,
                    scratch.descale_q,
                    maximum_scratch_view(scratch.qa_partial, self.q_lora),
                )

    @jit
    def prepare_hif_row_views(self, scratch, chunk_capacity, start, rows):
        kva_matmul_fp32_chunk = row_chunk_view(
            row_chunk_view(
                scratch.kva_matmul_fp32,
                chunk_capacity,
                scratch.kva_matmul_fp32.shape[1],
                start // chunk_capacity,
            ),
            rows,
            scratch.kva_matmul_fp32.shape[1],
            0,
        )
        kv_norm_fp32_chunk = row_chunk_view(
            row_chunk_view(
                scratch.kv_norm_fp32,
                chunk_capacity,
                scratch.kv_norm_fp32.shape[1],
                start // chunk_capacity,
            ),
            rows,
            scratch.kv_norm_fp32.shape[1],
            0,
        )
        qr_chunk = row_chunk_view(
            row_chunk_view(
                scratch.qr, chunk_capacity, scratch.qr.shape[1], start // chunk_capacity
            ),
            rows,
            scratch.qr.shape[1],
            0,
        )
        return kv_norm_fp32_chunk, kva_matmul_fp32_chunk, qr_chunk

    @jit
    def run_hif_row_chunk_view(self, scratch, heads, chunk_capacity, start, rows):
        q_chunk = row_chunk_view(
            row_chunk_view(
                scratch.q,
                heads * chunk_capacity,
                scratch.q.shape[1],
                start // chunk_capacity,
            ),
            heads * rows,
            scratch.q.shape[1],
            0,
        )
        q_fp32_chunk = scratch.q_fp32
        if dsl.const_expr(self.qkv_quant_mode == 3):
            q_fp32_chunk = row_chunk_view(
                row_chunk_view(
                    scratch.q_fp32,
                    heads * chunk_capacity,
                    scratch.q_fp32.shape[1],
                    start // chunk_capacity,
                ),
                heads * rows,
                scratch.q_fp32.shape[1],
                0,
            )
        wqb_matmul_fp32_chunk = row_chunk_view(
            scratch.wqb_matmul_fp32, rows, scratch.wqb_matmul_fp32.shape[1], 0
        )
        return q_chunk, q_fp32_chunk, wqb_matmul_fp32_chunk

    @jit
    def run_hif_run_front(self, inputs, scratch, options):
        self.run_front(
            self.make_front_inputs(inputs),
            self.make_front_workspace(scratch),
            options.norm_eps,
            options.qr_scale,
            options.kvr_scale,
            defer_kva_normalization=self.hif_prefill_handoff is not None,
        )
        mix_join()
        heads = inputs.wkb.shape[0]
        chunk_capacity = scratch.wqb_matmul_fp32.shape[0]
        if dsl.const_expr(self.hif_prefill_handoff is not None):
            tile_rows = self.hif_prefill_handoff.rows
            aligned_rows = inputs.x.shape[0] // tile_rows * tile_rows
            if (
                aligned_rows >= 2 * tile_rows
                and scratch.qr.shape[1] % self.hif_prefill_handoff.k_l1 == 0
                and get_block_num() * VECTOR_SUBBLOCKS
                <= scratch.qr.shape[1] // MAXIMUM_PARTIAL_ELEMENTS
            ):
                chunk_capacity = max(chunk_capacity, aligned_rows)
        return chunk_capacity, heads


def runtime_geometry_pipeline(
    q_lora,
    Dn,
    Dr,
    w_qr_quant_mode,
    qkv_quant_mode,
    weight_is_nz,
    input_tile_rows,
    wqb_tile_rows,
    absorb_tile_rows,
    token_profile,
    qa_l1_reduction,
    qa_config,
    compact_head_handoff,
    dynamic_lora,
):
    def build(handoff=(0, 0), profile=token_profile):
        return _QuantMlaPrologKernel(
            q_lora,
            1,
            Dn,
            Dr,
            w_qr_quant_mode,
            qkv_quant_mode,
            weight_is_nz,
            input_tile_rows,
            wqb_tile_rows,
            absorb_tile_rows,
            profile,
            qa_l1_reduction,
            qa_config,
            handoff,
            dynamic_lora,
        )

    pipeline = build()
    capacity = token_profile.capacity
    uses_mx_head_handoff = (w_qr_quant_mode, qkv_quant_mode) in ((1, 0), (1, 2))
    if uses_mx_head_handoff and capacity and q_lora % WQB_PROJECTION_REDUCTION == 0:
        choices = (
            ((1, 2), (2, 2), (4 if Dn + Dr == 192 else 3, 1))
            if capacity <= 32
            else ((1, 8), (2, 4))
            if Dr
            else ()
        )
        for group, slots in choices:
            alternate = build((group, slots))
            if alternate.use_mx_handoff and alternate.use_nope_shared:
                setattr(pipeline, f"tail_group{group}", alternate)
                setattr(pipeline, f"tail_slots{group}", slots)
    if (w_qr_quant_mode, qkv_quant_mode) == (2, 0) and (
        capacity == 0 or capacity >= 128
    ):
        pipeline.tail_hif = build(profile=_replace(token_profile, hif_c2v=True))
    return pipeline


class _RuntimeGeometryPipeline:
    def __init__(self, head128, head192, head256):
        self.head128 = head128
        self.head192 = head192
        self.head256 = head256

    @jit
    def execute(
        self,
        inputs: _ExecutionInputs,
        scratch: _ExecutionWorkspace,
        options: _ExecutionOptions,
    ):
        if inputs.wkb.shape[1] == 128:
            onchip_rewind(reset_sync_id=True)
            self.head128.execute(inputs, scratch, options)
        elif inputs.wkb.shape[1] == 192:
            onchip_rewind(reset_sync_id=True)
            self.head192.execute(inputs, scratch, options)
        else:
            onchip_rewind(reset_sync_id=True)
            self.head256.execute(inputs, scratch, options)


def profile_geometry_pipeline(
    q_lora,
    w_qr_quant_mode,
    qkv_quant_mode,
    weight_is_nz,
    capacity,
    qa_l1_reduction,
    dynamic_lora,
    small_token_l1_tile,
):
    rows = (
        16
        if capacity == 16
        else 32
        if capacity == 32
        else 64
        if capacity == 128
        else 128
    )
    qa_rows = 128 if capacity == 128 else rows
    splits = 1 if capacity == 0 else QA_SHORT_SPLITS
    profile = _TokenProfile(capacity, False, False, False)
    if 0 < capacity <= QA_BALANCED_MAX_ROWS:
        qa_l1_reduction = small_token_l1_tile
    heads = tuple(
        runtime_geometry_pipeline(
            q_lora,
            nope_width,
            rope_width,
            w_qr_quant_mode,
            qkv_quant_mode,
            weight_is_nz,
            rows,
            rows,
            rows,
            profile,
            qa_l1_reduction,
            _QaTile(qa_rows, splits, 128),
            (0, 0),
            dynamic_lora,
        )
        for nope_width, rope_width in ((128, 64), (192, 64), (256, 0))
    )
    return _RuntimeGeometryPipeline(*heads)


class _PrefillMxKernel(_QuantMlaPrologKernel):
    def __init__(self, q_lora, Dn, Dr, qkv_mode, nz, dynamic_lora):
        super().__init__(
            q_lora,
            1,
            Dn,
            Dr,
            1,
            qkv_mode,
            nz,
            128,
            128,
            128,
            _TokenProfile(0, False, False, False),
            256,
            _QaTile(128, 1, 128),
            (0, 0),
            dynamic_lora,
        )
        qa_columns = 256 if q_lora % 256 == 0 else 128
        front_rows = prefill_front_rows(q_lora)
        self.qa_pipeline = _PrefillQaRowPipeline(
            q_lora, 1, nz, front_rows, 1, True, qa_columns, dynamic_lora
        )
        self.kva_projection = _PrefillProjection(
            KV_ELEMENTS + Dr,
            0,
            1,
            nz,
            nz,
            tile_rows=front_rows,
            tile_columns=(
                (KV_ELEMENTS + Dr + 4 * FRACTAL_BYTES - 1) // (4 * FRACTAL_BYTES)
            )
            * FRACTAL_BYTES,
            tile_reduction=256,
        )
        self.qa_pipeline.l0_reduction = 128
        self.kva_projection.l0_reduction = 128
        self.kva_projection.split_l0 = True
        self.fast_prefill_tail = qkv_mode == 0
        projection = self.wqb_projection
        self.resident_wkb_fits = False
        projection.resident_wqb_prefix = None
        self.configure_prefill_tail_pipeline(nz, q_lora, projection, Dn, dynamic_lora)
        self.wqb_projection.join_after_prefetch = self.fast_prefill_tail
        self.configure_prefill_fp8_query(qkv_mode, Dn, Dr, q_lora, nz)
        if not self.fast_prefill_tail or front_rows == 128:
            self.kva_projection.tile_columns = qa_columns
        if not self.fast_prefill_tail:
            self.use_mm34_shared = False
        if self.fast_prefill_tail:
            self.wqb_projection.head_pipeline = True

    def configure_prefill_tail_pipeline(self, nz, q_lora, projection, Dn, dynamic_lora):
        if not self.fast_prefill_tail:
            return
        tile_rows = WQB_LARGE_HEAD_ROWS
        scale_width = q_lora if nz else 2048
        columns = projection.tile_columns
        wkb_bytes = KV_ELEMENTS * Dn * BF16_BYTES
        l1_bytes = dsl.get_mem_size("l1")
        k_l1 = projection.tile_reduction
        used_l1 = prefill_mm34_l1_bytes(tile_rows, columns, k_l1, scale_width, Dn)
        if used_l1 > l1_bytes:
            k_l1 = projection.l0_reduction
            used_l1 = prefill_mm34_l1_bytes(tile_rows, columns, k_l1, scale_width, Dn)
        free_l1 = l1_bytes - used_l1
        self.resident_wqb_k_l1 = k_l1
        self.resident_wkb_fits = q_lora % k_l1 == 0 and free_l1 >= 0
        projection.resident_wkb_depth = 2 if free_l1 >= wkb_bytes else 1
        self._configure_resident_wqb_prefix(
            projection, nz, q_lora, wkb_bytes, free_l1, dynamic_lora
        )

    def _configure_resident_wqb_prefix(
        self, projection, nz, q_lora, wkb_bytes, free_l1, dynamic_lora
    ):
        k_l1 = self.resident_wqb_k_l1
        panel_bytes = projection.tile_columns * k_l1
        min_lora = 1024 if dynamic_lora else q_lora
        prefix_capacity = wkb_bytes if projection.resident_wkb_depth == 2 else free_l1
        prefix_panels = min(prefix_capacity // panel_bytes, min_lora // k_l1 - 1)
        half = (
            projection.resident_wkb_depth == 1
            and prefix_panels == 0
            and prefix_capacity >= projection.tile_columns * projection.l0_reduction
        )
        has_resident_prefix = prefix_panels > 0 or half
        if (
            self.resident_wkb_fits
            and k_l1 == 2 * projection.l0_reduction
            and has_resident_prefix
        ):
            projection.resident_wqb_prefix = _PrefillMxWqb(
                projection.tile_columns,
                k_l1,
                projection.l0_reduction,
                q_lora,
                nz,
                prefix_panels,
                MM34_SHARED_COLUMNS,
                half=half,
            )

    def configure_prefill_fp8_query(self, qkv_mode, Dn, Dr, q_lora, nz):
        if qkv_mode != 2:
            return
        self.qa_rmsnorm.compact_mx_staging = True
        self.wkb_to_fp8_q = _PrefillWkbFp8Q(Dn, Dr)
        projection = self.wqb_projection
        tile_pipeline = _PrefillMxFp8QTilePipeline(
            projection, self.wkb_to_fp8_q, q_lora, nz
        )
        if tile_pipeline.fits():
            self.fp8_q_tile_pipeline = tile_pipeline
        self._configure_resident_prefill_qr(projection, q_lora, nz)

    def _configure_resident_prefill_qr(self, projection, q_lora, nz):
        scale_reduction = q_lora if nz else MAX_REDUCTION_ELEMENTS
        wqb_l1_bytes = (
            projection.tile_rows * q_lora
            + 2 * projection.tile_columns * projection.tile_reduction
            + (projection.tile_rows + projection.tile_columns)
            * scale_reduction
            // MX_GROUP_ELEMENTS
        )
        if (
            q_lora >= 2 * projection.tile_reduction
            and q_lora % projection.tile_reduction == 0
            and wqb_l1_bytes <= dsl.get_mem_size("l1")
        ):
            projection.resident_qr_width = q_lora
            pair_l1_bytes = (
                projection.tile_rows * (q_lora + 2 * projection.tile_reduction)
                + 2 * projection.tile_columns * projection.tile_reduction
                + (2 * projection.tile_rows + projection.tile_columns)
                * q_lora
                // MX_GROUP_ELEMENTS
            )
            pair_l0c_bytes = (
                2 * projection.tile_rows * projection.tile_columns * FLOAT_BYTES
            )
            if (
                projection.l0_reduction == WQB_L0_REDUCTION
                and pair_l1_bytes <= dsl.get_mem_size("l1")
                and pair_l0c_bytes <= dsl.get_mem_size("l0c")
            ):
                self.wqb_pair = _PrefillPairedMxWqb(projection)

    @jit
    def execute(
        self,
        inputs: _ExecutionInputs,
        scratch: _ExecutionWorkspace,
        options: _ExecutionOptions,
    ):
        group = scratch.qa_partial.shape[0]
        tokens = inputs.x.shape[0]
        width = inputs.norm_weight_qa.shape[1]
        heads = inputs.wkb.shape[0]
        kv_width = KV_ELEMENTS + self.Dr
        padded_kv_width = (
            (kv_width + _MX_PREFILL_KV_ALIGNMENT - 1)
            // _MX_PREFILL_KV_ALIGNMENT
            * _MX_PREFILL_KV_ALIGNMENT
        )
        kva_offset_bytes = (
            (scratch.qa_partial.shape[1] - padded_kv_width) * group * FLOAT_BYTES
        )
        group_count = (tokens + group - 1) // group
        front_rows = self.qa_pipeline.bm
        total_tiles = (tokens + front_rows - 1) // front_rows
        group_tiles = total_tiles // group_count
        extra_tiles = total_tiles % group_count
        next_first = min((group_tiles + min(extra_tiles, 1)) * front_rows, tokens)
        self.execute_prepare_buffers(scratch, next_first, width, inputs)
        first = 0
        for index in range(group_count):
            onchip_rewind(reset_sync_id=True)
            rows = next_first - first
            current_offset = (index % 2) * group * width * FLOAT_BYTES
            next_offset = ((index + 1) % 2) * group * width * FLOAT_BYTES
            qa_current = make_tensor_view(
                scratch.qa_partial, shape=(rows, width), offset=current_offset
            )
            kv = make_tensor_view(
                scratch.qa_partial, shape=(rows, kv_width), offset=kva_offset_bytes
            )
            group_kv_norm = kv[None, 0:KV_ELEMENTS]
            group_x = inputs.x[first : first + rows, None]
            group_descale_x = inputs.descale_x[first : first + rows, None, None]
            slots = inputs.cache_index[first : first + rows]
            group_rope_sin = inputs.rope_sin
            group_rope_cos = inputs.rope_cos
            if options.rope_mode != 0:
                group_rope_sin = inputs.rope_sin[first : first + rows, None]
                group_rope_cos = inputs.rope_cos[first : first + rows, None]
            qr_start = 0
            if scratch.qr.shape[0] == inputs.x.shape[0]:
                qr_start = first
            local_qr = scratch.qr[qr_start : qr_start + rows, None]
            local_s = scratch.descale_qr[qr_start : qr_start + rows, None]
            front = self.allocate_front_projection_buffers(inputs)
            self.kva_projection.run(
                group_x,
                inputs.wkva,
                group_descale_x,
                inputs.descale_wkva,
                kv,
                front=front,
            )
            _sync_ops.cube_sync_all()
            if dsl.const_expr(self.fast_prefill_tail):
                onchip_rewind(reset_sync_id=False)
            next_end = next_first
            if index + 1 < group_count:
                groups_prepared = index + 2
                next_end = min(
                    (groups_prepared * group_tiles + min(groups_prepared, extra_tiles))
                    * front_rows,
                    tokens,
                )
                qa_next = make_tensor_view(
                    scratch.qa_partial,
                    shape=(next_end - next_first, width),
                    offset=next_offset,
                )
                self.qa_pipeline.project(
                    inputs.x[next_first:next_end, None],
                    inputs.wqa,
                    inputs.descale_x[next_first:next_end, None, None],
                    inputs.descale_wqa,
                    qa_next,
                    front=front,
                )
            kva_norm_weight_for_cache = self.execute_prepare_cache_norm_weight(
                qa_current,
                inputs,
                local_qr,
                local_s,
                options,
                kv,
                group_descale_x,
                group_kv_norm,
            )
            if dsl.const_expr(self.fast_prefill_tail):
                self.run_prefill_fused_group_tail(
                    scratch,
                    first,
                    heads,
                    rows,
                    local_qr,
                    local_s,
                    inputs,
                    group_kv_norm,
                    kva_norm_weight_for_cache,
                    kv,
                    group_descale_x,
                    group_rope_sin,
                    group_rope_cos,
                    slots,
                    options,
                )
            else:
                self.run_prefill_group_tail(
                    options,
                    group_kv_norm,
                    kv,
                    group_descale_x,
                    inputs,
                    group_rope_sin,
                    group_rope_cos,
                    slots,
                    kva_norm_weight_for_cache,
                    first,
                    heads,
                    rows,
                    local_s,
                    width,
                    scratch,
                    local_qr,
                    qa_current,
                    group_x,
                )
            first = next_first
            next_first = next_end

    @jit
    def allocate_front_projection_buffers(self, inputs):
        front = None
        if dsl.const_expr(not self.fast_prefill_tail):
            m = self.qa_pipeline.bm
            n = self.qa_pipeline.columns
            k = self.qa_pipeline.l1_reduction
            k0 = self.qa_pipeline.l0_reduction
            fp8 = dtypes.float8_e4m3fn
            scale_groups = MAX_REDUCTION_ELEMENTS // MX_GROUP_ELEMENTS
            if dsl.const_expr(self.qa_pipeline.nz):
                scale_groups = inputs.x.shape[1] // MX_GROUP_ELEMENTS
            front = (
                ring_buffer(MemLoc.L1, (m, k), fp8, depth=2, data_format="nz"),
                ring_buffer(
                    MemLoc.L1,
                    (n, k),
                    fp8,
                    depth=2,
                    data_format="nz",
                    transpose_storage=self.qa_pipeline.nz,
                ),
                ring_buffer(MemLoc.L0A, (m, k0), fp8, depth=2, data_format="nz"),
                ring_buffer(MemLoc.L0B, (n, k0), fp8, depth=2, data_format="nz"),
                ring_buffer(MemLoc.L0C, (m, n), dtypes.float32, depth=1),
                ring_buffer(
                    MemLoc.L1,
                    (m, scale_groups),
                    dtypes.float8_e8m0,
                    depth=1,
                    capacity=(m, MAX_REDUCTION_ELEMENTS // MX_GROUP_ELEMENTS),
                    data_format="zn",
                ),
                ring_buffer(
                    MemLoc.L1,
                    (scale_groups, n),
                    dtypes.float8_e8m0,
                    depth=1,
                    capacity=(MAX_REDUCTION_ELEMENTS // MX_GROUP_ELEMENTS, n),
                    data_format="nz",
                    raw_bytes=self.qa_pipeline.nz,
                ),
            )
        return front

    @jit
    def run_prefill_fused_group_tail(
        self,
        scratch,
        first,
        heads,
        rows,
        local_qr,
        local_s,
        inputs,
        group_kv_norm,
        cache_norm_weight,
        kv,
        group_descale_x,
        group_rope_sin,
        group_rope_cos,
        slots,
        options,
    ):
        qg = scratch.q[first * heads : (first + rows) * heads, None]
        cores = get_block_num()
        use_resident = False
        if dsl.const_expr(self.resident_wkb_fits):
            use_resident = prefill_wkb_has_reuse(rows, heads, cores)
        operands = _FusedTailOperands(
            local_qr,
            local_s,
            inputs.wqb,
            inputs.descale_wqb,
            inputs.wkb,
            qg,
            scratch.wqb_matmul_fp32,
            scratch.q_nope_bf16,
        )
        cache_inputs = _FusedTailCache(
            group_kv_norm,
            cache_norm_weight,
            kv,
            group_descale_x,
            inputs.descale_wkva,
            group_rope_sin,
            group_rope_cos,
            inputs.quant_scale_kv,
            inputs.kv_cache,
            slots,
        )
        if use_resident:
            self.run_fused_tail(
                operands,
                cache_inputs,
                options.norm_eps,
                options.kvr_scale,
                options.cache_mode,
                options.cache_quant_mode,
                options.rope_mode,
                True,
                WQB_LARGE_HEAD_ROWS,
            )
        else:
            tile_rows = prefill_tail_tile_rows(rows, heads, cores)
            self.run_fused_tail(
                operands,
                cache_inputs,
                options.norm_eps,
                options.kvr_scale,
                options.cache_mode,
                options.cache_quant_mode,
                options.rope_mode,
                False,
                tile_rows,
            )

    @jit
    def run_prefill_group_tail(
        self,
        options,
        group_kv_norm,
        kv,
        group_descale_x,
        inputs,
        group_rope_sin,
        group_rope_cos,
        slots,
        cache_norm_weight,
        first,
        heads,
        rows,
        local_s,
        width,
        scratch,
        local_qr,
        qa_current,
        group_x,
    ):
        wait_qr_for_wqb()
        self.cache_writer.run(
            options.rope_mode,
            group_kv_norm,
            kv,
            group_descale_x,
            inputs.descale_wkva,
            group_rope_sin,
            group_rope_cos,
            inputs.quant_scale_kv,
            inputs.kv_cache,
            slots,
            options.cache_mode,
            options.cache_quant_mode,
            norm_weight=cache_norm_weight,
            norm_eps=options.norm_eps,
            post_norm_scale=options.kvr_scale,
        )
        vec_sync_all()
        if dsl.const_expr(self.fp8_q_tile_pipeline is not None):
            out_start = first * heads
            out_stop = (first + rows) * heads
            tile_scales = local_s.view((rows, width // 64, MX_SCALE_PAIR))
            local_q = scratch.q[out_start:out_stop, None]
            local_q_scale = scratch.descale_q[out_start:out_stop, None]
            self.fp8_q_tile_pipeline.run(
                local_qr,
                inputs.wqb,
                tile_scales,
                inputs.descale_wqb,
                inputs.wkb,
                group_rope_sin,
                group_rope_cos,
                local_q,
                local_q_scale,
                options.rope_mode,
                prefill_tail_tile_rows(rows, heads, get_block_num()),
            )
            mix_join()
            onchip_rewind(reset_sync_id=True)
        else:
            for offset in range(0, rows, scratch.wqb_matmul_fp32.shape[0]):
                onchip_rewind(reset_sync_id=True)
                tail_rows = min(scratch.wqb_matmul_fp32.shape[0], rows - offset)
                tsin = group_rope_sin
                tcos = group_rope_cos
                if options.rope_mode != 0:
                    tsin = group_rope_sin[offset : offset + tail_rows, None]
                    tcos = group_rope_cos[offset : offset + tail_rows, None]
                qt = scratch.q[
                    (first + offset) * heads : (first + offset + tail_rows) * heads,
                    None,
                ]
                ds = scratch.descale_q
                if dsl.const_expr(self.qkv_quant_mode == 2):
                    ds = scratch.descale_q[
                        (first + offset) * heads : (first + offset + tail_rows) * heads,
                        None,
                    ]
                self.run_tail(
                    _QuantTailProjection(
                        inputs.wqb,
                        inputs.descale_wqb,
                        inputs.wkb,
                        local_qr[offset : offset + tail_rows, None],
                        local_s[offset : offset + tail_rows, None],
                        scratch.wqb_matmul_fp32[0:tail_rows, None],
                        scratch.q_nope_bf16[0 : tail_rows * heads, None],
                        scratch.q_rope_bf16[0 : tail_rows * heads, None]
                        if self.qkv_quant_mode == 2
                        else scratch.q_rope_bf16,
                        scratch.q_nope_absorbed_bf16[0 : tail_rows * heads, None]
                        if self.qkv_quant_mode == 2
                        else scratch.q_nope_absorbed_bf16,
                        scratch.q_fp32,
                        qt,
                        ds,
                        qa_current,
                    ),
                    _QuantTailCache(
                        group_descale_x[offset : offset + tail_rows, None, None],
                        inputs.descale_wkva,
                        inputs.kv_cache,
                        slots[offset : offset + tail_rows],
                        inputs.quant_scale_kv,
                        tsin,
                        tcos,
                        kv[offset : offset + tail_rows, None],
                        group_kv_norm[offset : offset + tail_rows, None],
                    ),
                    _QuantTailControls(
                        options.cache_mode,
                        options.rope_mode,
                        options.cache_quant_mode,
                        True,
                        True,
                        True,
                    ),
                    group_x[offset : offset + tail_rows, None],
                    options.norm_eps,
                    options.kvr_scale,
                )

    @jit
    def execute_prepare_cache_norm_weight(
        self,
        qa_current,
        inputs,
        local_qr,
        local_s,
        options,
        kv,
        group_descale_x,
        group_kv_norm,
    ):
        self.qa_rmsnorm.run_mx_quantized(
            qa_current,
            inputs.norm_weight_qa,
            local_qr,
            local_s,
            options.norm_eps,
            options.qr_scale,
        )
        publish_kva_and_qr()
        _sync_ops.cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=False)
        cache_norm_weight = None
        if dsl.const_expr(
            self.fast_prefill_tail or self.fp8_q_tile_pipeline is not None
        ):
            # The fused Q path consumes only QR. Cache encoding reads KVA
            # directly, without publishing an intermediate normalized row.
            cache_norm_weight = inputs.norm_weight_kva
        else:
            self.kva_rmsnorm.run(
                kv,
                inputs.norm_weight_kva,
                group_descale_x,
                inputs.descale_wkva,
                group_kv_norm,
                options.norm_eps,
                options.kvr_scale,
                group_kv_norm,
            )
            vec_sync_all()
            onchip_rewind(reset_sync_id=False)
        return cache_norm_weight

    @jit
    def execute_prepare_buffers(self, scratch, next_first, width, inputs):
        qa_first = make_tensor_view(scratch.qa_partial, shape=(next_first, width))
        onchip_rewind(reset_sync_id=True)
        self.qa_pipeline.project(
            inputs.x[0:next_first, None],
            inputs.wqa,
            inputs.descale_x[0:next_first, None, None],
            inputs.descale_wqa,
            qa_first,
        )
        mix_join(False)


class _PrefillMxGeometry(_RuntimeGeometryPipeline):
    def __init__(self, q_lora, qkv_mode, nz, dynamic_lora):
        super().__init__(
            _PrefillMxKernel(q_lora, 128, 64, qkv_mode, nz, dynamic_lora),
            _PrefillMxKernel(q_lora, 192, 64, qkv_mode, nz, dynamic_lora),
            _PrefillMxKernel(q_lora, 256, 0, qkv_mode, nz, dynamic_lora),
        )


@_dataclass(frozen=True)
class _ArgumentField:
    name: str
    annotation: object
    role: str
    scalar_type: object = None
    runtime_name: _Optional[str] = None


_HOST_ARGUMENT_FIELDS = (
    _ArgumentField("x", Tensor, "inputs"),
    _ArgumentField("wqa", Tensor, "inputs"),
    _ArgumentField("wqb", Tensor, "inputs"),
    _ArgumentField("wkva", Tensor, "inputs"),
    _ArgumentField("wkb", Tensor, "inputs"),
    _ArgumentField("descale_x", Tensor, "inputs"),
    _ArgumentField("descale_wqa", Tensor, "inputs"),
    _ArgumentField("descale_wqb", Tensor, "inputs"),
    _ArgumentField("descale_wkva", Tensor, "inputs"),
    _ArgumentField("norm_weight_qa", Tensor, "inputs"),
    _ArgumentField("norm_weight_kva", Tensor, "inputs"),
    _ArgumentField("kv_cache", Tensor, "inputs"),
    _ArgumentField("cache_index", Tensor, "inputs"),
    _ArgumentField("quant_scale_kv", Tensor, "inputs"),
    _ArgumentField("rope_sin", Tensor, "inputs"),
    _ArgumentField("rope_cos", Tensor, "inputs"),
    _ArgumentField("qa_matmul_fp32", Tensor, "buffers"),
    _ArgumentField("kva_matmul_fp32", Tensor, "buffers"),
    _ArgumentField("qa_norm_fp32", Tensor, "buffers"),
    _ArgumentField("kv_norm_fp32", Tensor, "buffers"),
    _ArgumentField("qr", Tensor, "buffers"),
    _ArgumentField("descale_qr", Tensor, "buffers"),
    _ArgumentField("wqb_matmul_fp32", Tensor, "buffers"),
    _ArgumentField("q_nope_bf16", Tensor, "buffers"),
    _ArgumentField("q_rope_bf16", Tensor, "buffers"),
    _ArgumentField("q_nope_absorbed_bf16", Tensor, "buffers"),
    _ArgumentField("q_fp32", Tensor, "buffers"),
    _ArgumentField("q", Tensor, "buffers"),
    _ArgumentField("descale_q", Tensor, "buffers"),
    _ArgumentField("norm_eps", float, "attributes", _dtypes.float32),
    _ArgumentField("qr_scale", float, "attributes", _dtypes.float32),
    _ArgumentField("kvr_scale", float, "attributes", _dtypes.float32),
    _ArgumentField("qa_partial", Tensor, "buffers"),
    _ArgumentField("core_num", int, "host", _dtypes.int64),
    _ArgumentField("cache_mode", int, "attributes", _dtypes.int64),
    _ArgumentField("rope_mode", int, "attributes", _dtypes.int64),
    _ArgumentField(
        "cache_quant_mode", int, "controls", _dtypes.int64, "qkv_quant_mode"
    ),
)
_HOST_ARGUMENTS = tuple(field.name for field in _HOST_ARGUMENT_FIELDS)
_CORE_NUM_ARGUMENT_INDEX = _HOST_ARGUMENTS.index("core_num")
_KERNEL_ARGUMENTS = tuple(
    field.name for field in _HOST_ARGUMENT_FIELDS if field.role != "host"
)
_ARGUMENT_ANNOTATIONS = {
    field.name: field.annotation for field in _HOST_ARGUMENT_FIELDS
}


def compile_runtime_program(config, program_type):
    reduction_config = config.reduction
    q_lora = config.q_lora
    w_qr_quant_mode = config.w_qr_mode
    qkv_quant_mode = config.qkv_mode
    weight_is_nz = config.weight_is_nz
    dynamic_lora = w_qr_quant_mode == 1 and not weight_is_nz and q_lora == 2048
    lora_width = (
        dsl.Dim("q_lora", min=1024, max=2048, multiple_of=512)
        if dynamic_lora
        else q_lora
    )
    Dn, Dr, T = _program_shape_dimensions(reduction_config)
    S = dsl.Dim("scratch_tokens", min=1, max=_MX_SCRATCH_TOKEN_CAPACITY)
    F = dsl.Dim("front_tokens", min=1) if w_qr_quant_mode == 2 else S
    R = dsl.Dim("qr_tokens", min=1)
    P = dsl.Dim("rope_tokens", min=0)
    head_count = dsl.Dim("heads", min=1, max=128)
    block_number = dsl.Dim("cache_blocks", min=1)
    block_size, data_dtype, q_dtype, reduction = _projection_spec_types(
        reduction_config, w_qr_quant_mode, qkv_quant_mode
    )
    argument_specs = _projection_input_specs(
        config, T, Dn, Dr, lora_width, head_count, reduction, data_dtype
    )
    kv_cache_bytes_spec, cache_index_spec = _projection_cache_specs(
        qkv_quant_mode, Dr, w_qr_quant_mode, block_number, block_size, T
    )
    qa_matmul_fp32_spec = dsl.TensorSpec((F, lora_width), _dtypes.float32)
    qa_norm_fp32_spec = (
        qa_matmul_fp32_spec
        if w_qr_quant_mode == 2
        else dsl.TensorSpec((1, 1), _dtypes.float32)
    )
    kva_matmul_fp32_spec = dsl.TensorSpec((F, KV_ELEMENTS + Dr), _dtypes.float32)
    kv_norm_fp32_spec = dsl.TensorSpec(
        (F, KV_ELEMENTS), _dtypes.float32, stride=(KV_ELEMENTS + Dr, 1)
    )
    quant_scale_kv_spec = (
        dsl.TensorSpec((1,), _dtypes.float32)
        if qkv_quant_mode in (2, 3)
        else kv_norm_fp32_spec
    )
    qr_spec = dsl.TensorSpec((R, lora_width), data_dtype)
    descale_qr_spec = (
        dsl.TensorSpec((R, lora_width // 32), _dtypes.float8_e8m0)
        if w_qr_quant_mode == 1
        else dsl.TensorSpec((1,), _dtypes.float32)
    )
    wqb_matmul_fp32_spec = dsl.TensorSpec((S, head_count * (Dn + Dr)), _dtypes.float32)
    q_nope_bf16_spec = dsl.TensorSpec((head_count * S, Dn), _dtypes.bfloat16)
    q_rope_bf16_spec = (
        dsl.TensorSpec((head_count * S, Dr), _dtypes.bfloat16)
        if qkv_quant_mode in (2, 3)
        else dsl.TensorSpec((1, 1), _dtypes.bfloat16)
    )
    rope_sin_spec = dsl.TensorSpec((P, Dr), _dtypes.bfloat16)
    rope_cos_spec = rope_sin_spec
    q_nope_absorbed_bf16_spec, q_fp32_spec, q_spec, descale_q_spec = (
        _projection_query_specs(qkv_quant_mode, head_count, S, Dr, T, q_dtype)
    )
    entry = program_type(config, dynamic_lora)
    qa_partial_spec = dsl.TensorSpec(
        (
            dsl.Dim("qa_partial_rows", min=1),
            dsl.Dim("qa_partial_width", min=128, max=16384, multiple_of=128),
        ),
        _dtypes.float32,
    )
    argument_specs.update(
        kv_cache=kv_cache_bytes_spec,
        cache_index=cache_index_spec,
        quant_scale_kv=quant_scale_kv_spec,
        rope_sin=rope_sin_spec,
        rope_cos=rope_cos_spec,
        qa_matmul_fp32=qa_matmul_fp32_spec,
        kva_matmul_fp32=kva_matmul_fp32_spec,
        qa_norm_fp32=qa_norm_fp32_spec,
        kv_norm_fp32=kv_norm_fp32_spec,
        qr=qr_spec,
        descale_qr=descale_qr_spec,
        wqb_matmul_fp32=wqb_matmul_fp32_spec,
        q_nope_bf16=q_nope_bf16_spec,
        q_rope_bf16=q_rope_bf16_spec,
        q_nope_absorbed_bf16=q_nope_absorbed_bf16_spec,
        q_fp32=q_fp32_spec,
        q=q_spec,
        descale_q=descale_q_spec,
        qa_partial=qa_partial_spec,
    )
    argument_specs.update(
        {
            field.name: field.scalar_type
            for field in _HOST_ARGUMENT_FIELDS
            if field.scalar_type is not None
        }
    )
    return dsl.compile(entry.run, *(argument_specs[name] for name in _HOST_ARGUMENTS))


def _projection_input_specs(
    config, T, Dn, Dr, lora_width, head_count, reduction, data_dtype
):
    w_qr_quant_mode = config.w_qr_mode
    weight_is_nz = config.weight_is_nz
    x_spec = dsl.TensorSpec((T, reduction), data_dtype)
    weight_shapes = (
        (lora_width, reduction),
        (head_count * (Dn + Dr), lora_width),
        (KV_ELEMENTS + Dr, reduction),
    )
    weight_specs = _weight_tensor_specs(weight_shapes, weight_is_nz, data_dtype)
    wqa_spec, wqb_spec, wkva_spec = weight_specs
    wkb_spec = dsl.TensorSpec((head_count, Dn, KV_ELEMENTS), _dtypes.bfloat16)
    descale_x_spec = dsl.TensorSpec((T, reduction // 64, 2), _dtypes.float8_e8m0)
    if w_qr_quant_mode == 2:
        descale_x_spec = dsl.TensorSpec((1,), _dtypes.float32)
    descale_weight_specs = _projection_weight_scale_specs(
        weight_shapes, w_qr_quant_mode, weight_is_nz
    )
    descale_wqa_spec, descale_wqb_spec, descale_wkva_spec = descale_weight_specs
    norm_weight_qa_spec = dsl.TensorSpec((1, lora_width), _dtypes.float32)
    norm_weight_kva_spec = dsl.TensorSpec((1, KV_ELEMENTS), _dtypes.float32)
    return dict(
        x=x_spec,
        wqa=wqa_spec,
        wqb=wqb_spec,
        wkva=wkva_spec,
        wkb=wkb_spec,
        descale_x=descale_x_spec,
        descale_wqa=descale_wqa_spec,
        descale_wqb=descale_wqb_spec,
        descale_wkva=descale_wkva_spec,
        norm_weight_qa=norm_weight_qa_spec,
        norm_weight_kva=norm_weight_kva_spec,
    )


def _projection_query_specs(qkv_quant_mode, head_count, S, Dr, T, q_dtype):
    q_nope_absorbed_bf16_spec = dsl.TensorSpec(
        (head_count * S, KV_ELEMENTS) if qkv_quant_mode == 2 else (1, 1),
        _dtypes.bfloat16,
    )
    q_fp32_spec = dsl.TensorSpec(
        (dsl.Dim("q_storage_rows", min=1), KV_ELEMENTS + Dr)
        if qkv_quant_mode == 3
        else (1, 1),
        _dtypes.bfloat16 if qkv_quant_mode == 3 else _dtypes.float32,
    )
    q_spec = dsl.TensorSpec((head_count * T, KV_ELEMENTS + Dr), q_dtype)
    descale_q_spec = (
        dsl.TensorSpec((head_count * T, 1), _dtypes.float32)
        if qkv_quant_mode == 2
        else (
            dsl.TensorSpec((1,), _dtypes.float32)
            if qkv_quant_mode == 3
            else q_fp32_spec
        )
    )
    return q_nope_absorbed_bf16_spec, q_fp32_spec, q_spec, descale_q_spec


def _projection_cache_specs(
    qkv_quant_mode, Dr, w_qr_quant_mode, block_number, block_size, T
):
    payload_bytes = (
        2 * (KV_ELEMENTS + Dr)
        if qkv_quant_mode == 0
        else KV_ELEMENTS + 2 * Dr + 16
        if qkv_quant_mode == 1
        else KV_ELEMENTS + Dr
    )
    if w_qr_quant_mode == 1 and qkv_quant_mode == 0:
        payload_bytes = dsl.Dim(
            "cache_payload_bytes",
            min=KV_ELEMENTS,
            max=BF16_BYTES * (KV_ELEMENTS + 64),
            multiple_of=16,
        )
    kv_cache_bytes_spec = dsl.TensorSpec(
        (block_number, block_size, 1, payload_bytes),
        _dtypes.uint8,
        stride=(dsl.Dim("cache_stride0_bytes", min=1), payload_bytes, payload_bytes, 1),
    )
    cache_index_spec = dsl.TensorSpec((T,), _dtypes.int64)
    return kv_cache_bytes_spec, cache_index_spec


def _projection_weight_scale_specs(weight_shapes, w_qr_quant_mode, weight_is_nz):
    descale_weight_specs = []
    for outputs, k in weight_shapes:
        shape = (1, outputs)
        dtype = _dtypes.float32
        if w_qr_quant_mode == 1:
            shape = (
                (outputs // 16, k // 64, 16, 2)
                if weight_is_nz
                else (outputs, k // 64, 2)
            )
            dtype = _dtypes.uint8 if weight_is_nz else _dtypes.float8_e8m0
        descale_weight_specs.append(dsl.TensorSpec(shape, dtype))
    return descale_weight_specs


def _weight_tensor_specs(weight_shapes, weight_is_nz, data_dtype):
    storage_format = "nz" if weight_is_nz else "nd"
    return [
        dsl.TensorSpec(
            shape[::-1] if weight_is_nz else shape,
            data_dtype,
            storage_format=storage_format,
        )
        for shape in weight_shapes
    ]


def _projection_spec_types(reduction_config, w_qr_quant_mode, qkv_quant_mode):
    block_size = dsl.Dim("cache_block_size", min=16, max=1024)
    # The specialized short-token schedule requires an even split of L1 tiles.
    alignment = QA_PIPELINE_REDUCTION
    if reduction_config.small_token_l1_tile != QA_PIPELINE_REDUCTION:
        alignment = reduction_config.small_token_l1_tile * QA_SHORT_SPLITS
    reduction = dsl.Dim(
        "dim", min=1024, max=MAX_REDUCTION_ELEMENTS, multiple_of=alignment
    )
    data_dtype = _dtypes.float8_e4m3fn if w_qr_quant_mode == 1 else _dtypes.uint8
    q_dtype = _dtypes.bfloat16 if qkv_quant_mode in (0, 1) else data_dtype
    return block_size, data_dtype, q_dtype, reduction


def _program_shape_dimensions(reduction_config):
    Dn = dsl.Dim("nope_width", min=128, max=256, multiple_of=64)
    Dr = dsl.Dim("rope_width", min=0, max=64, multiple_of=64)
    token_capacity = reduction_config.token_capacity
    if token_capacity is None:
        T = dsl.Dim("tokens", min=1)
    else:
        # The split HiF8 schedules share the same host entry. Include their
        # dispatched token ranges in the call contract to distinguish them.
        minimum_tokens = {16: 1, 32: 17, 128: 33, 0: 129}[token_capacity]
        T = dsl.Dim("tokens", min=minimum_tokens, max=token_capacity or None)
    return Dn, Dr, T


def surface_signature(names, annotations):
    def decorate(function):
        parameters = [
            _inspect.Parameter("self", _inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        parameters.extend(
            _inspect.Parameter(
                name,
                _inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation=annotations[name],
            )
            for name in names
        )
        function.__signature__ = _inspect.Signature(parameters)
        function.__annotations__ = {name: annotations[name] for name in names}
        return function

    return decorate


@kernel(
    profile=ProfileSpec(
        name="quant_mla_prolog",
        op_type="quant_mla_prolog",
        inputs=(
            "x",
            "wqa",
            "wqb",
            "wkva",
            "wkb",
            "descale_x",
            "descale_wqa",
            "descale_wqb",
            "descale_wkva",
            "norm_weight_qa",
            "norm_weight_kva",
            "cache_index",
        ),
        outputs=("q",),
        inouts=("kv_cache",),
    )
)
class _RuntimeGeometryKernel:
    def __init__(
        self,
        q_lora,
        w_qr_quant_mode,
        qkv_quant_mode,
        weight_is_nz,
        input_tile_rows,
        _wqb_tile_rows,
        absorb_tile_rows,
        token_profile,
        qa_l1_reduction,
        qa_config,
        compact_head_handoff,
        dynamic_lora,
        small_token_l1_tile,
        token_capacity=None,
    ):
        self.hif8_saturation_at_entry = w_qr_quant_mode == 2 and qkv_quant_mode == 0
        self.dense_projection = w_qr_quant_mode == 1 and qkv_quant_mode == 0
        self.prefill_min_tokens = mx_prefill_min_tokens(qkv_quant_mode)
        geometry = (q_lora, w_qr_quant_mode, qkv_quant_mode, weight_is_nz)
        reduction = (qa_l1_reduction, dynamic_lora, small_token_l1_tile)
        self.selected_pipeline = None
        if token_capacity is not None:
            self.selected_pipeline = profile_geometry_pipeline(
                *geometry, token_capacity, *reduction
            )
            return
        self.short16, self.short32, self.medium128, self.large = (
            profile_geometry_pipeline(*geometry, capacity, *reduction)
            for capacity in (16, 32, 128, 0)
        )

        self.prefill = None
        if w_qr_quant_mode == 1 and qkv_quant_mode in (0, 2):
            self.prefill = _PrefillMxGeometry(
                q_lora, qkv_quant_mode, weight_is_nz, dynamic_lora
            )

    @surface_signature(_KERNEL_ARGUMENTS, _ARGUMENT_ANNOTATIONS)
    def __call__(self, *args):
        (
            x,
            wqa,
            wqb,
            wkva,
            wkb,
            descale_x,
            descale_wqa,
            descale_wqb,
            descale_wkva,
            norm_weight_qa,
            norm_weight_kva,
            kv_cache,
            cache_index,
            quant_scale_kv,
            rope_sin,
            rope_cos,
            qa_matmul_fp32,
            kva_matmul_fp32,
            qa_norm_fp32,
            kv_norm_fp32,
            qr,
            descale_qr,
            wqb_matmul_fp32,
            q_nope_bf16,
            q_rope_bf16,
            q_nope_absorbed_bf16,
            q_fp32,
            q,
            descale_q,
            norm_eps,
            qr_scale,
            kvr_scale,
            qa_partial,
            cache_mode,
            rope_mode,
            cache_quant_mode,
        ) = args
        # Select instruction-level SAT on Vector. MX retains its original
        # Cube controls, while HiF8 selects the input conversion mode.
        ctrl = get_ctrl()
        if is_aiv():
            set_ctrl(ctrl & ~GLOBAL_SATURATION_CTRL)
        if dsl.const_expr(self.hif8_saturation_at_entry):
            if is_aic():
                # Mode 0 shares the Cube buffer-ID namespace across schedules.
                set_ctrl((ctrl | GLOBAL_SATURATION_CTRL) & ~FLOAT_NON_SATURATION_CTRL)
        inputs = _ExecutionInputs(
            x,
            wqa,
            wqb,
            wkva,
            wkb,
            descale_x,
            descale_wqa,
            descale_wqb,
            descale_wkva,
            norm_weight_qa,
            norm_weight_kva,
            kv_cache,
            cache_index,
            quant_scale_kv,
            rope_sin,
            rope_cos,
        )
        scratch = _ExecutionWorkspace(
            qa_matmul_fp32,
            kva_matmul_fp32,
            qa_norm_fp32,
            kv_norm_fp32,
            qr,
            descale_qr,
            wqb_matmul_fp32,
            q_nope_bf16,
            q_rope_bf16,
            q_nope_absorbed_bf16,
            q_fp32,
            q,
            descale_q,
            qa_partial,
        )
        options = _ExecutionOptions(
            norm_eps, qr_scale, kvr_scale, cache_mode, rope_mode, cache_quant_mode
        )
        if dsl.const_expr(self.selected_pipeline is not None):
            onchip_rewind(reset_sync_id=True)
            self.selected_pipeline.execute(inputs, scratch, options)
        elif x.shape[0] <= 16:
            onchip_rewind(reset_sync_id=True)
            self.short16.execute(inputs, scratch, options)
        elif x.shape[0] <= 32:
            onchip_rewind(reset_sync_id=True)
            self.short32.execute(inputs, scratch, options)
        elif x.shape[0] <= 128 and (
            not self.dense_projection
            or x.shape[0] < 128
            or wkb.shape[0] < get_block_num()
            or wkb.shape[0] * (wkb.shape[1] + kva_matmul_fp32.shape[1] - 512)
            < _DENSE_PROJECTION_RATIO * x.shape[1]
        ):
            onchip_rewind(reset_sync_id=True)
            self.medium128.execute(inputs, scratch, options)
        else:
            prefill_ready = False
            if dsl.const_expr(self.prefill is not None):
                padded_kv_width = (
                    (q.shape[1] + _MX_PREFILL_KV_ALIGNMENT - 1)
                    // _MX_PREFILL_KV_ALIGNMENT
                    * _MX_PREFILL_KV_ALIGNMENT
                )
                qa_columns = qa_partial.shape[1] - padded_kv_width
                qr_width = norm_weight_qa.shape[1]
                prefill_ready = x.shape[0] >= self.prefill_min_tokens and (
                    qa_columns == 2 * qr_width
                    or (qa_columns == qr_width and qa_partial.shape[0] >= x.shape[0])
                )
            if prefill_ready:
                if dsl.const_expr(self.prefill is not None):
                    onchip_rewind(reset_sync_id=True)
                    self.prefill.execute(inputs, scratch, options)
            else:
                onchip_rewind(reset_sync_id=True)
                self.large.execute(inputs, scratch, options)
        if is_aiv():
            _sync_ops.vec_sync_pipe(_sync_ops.PIPE.V)
            set_ctrl(ctrl)
        if dsl.const_expr(self.hif8_saturation_at_entry):
            restore_cube_ctrl(ctrl)


def compact_l1_bytes(
    rows,
    absorb_rows,
    group,
    nope_width,
    rope_width,
    reduction,
    slots,
    panel,
    activation_depth=2,
    reserve_wkb_input_l1=True,
):
    columns = group * (nope_width + rope_width)
    weight_columns = max(columns, nope_width * WKB_C2V_COLUMNS * BF16_BYTES // panel)
    return (
        2 * weight_columns * panel
        + activation_depth * rows * panel
        + (rows + columns) * reduction // MX_GROUP
        + slots * rows * group * nope_width * BF16_BYTES
        + int(reserve_wkb_input_l1) * 2 * absorb_rows * WKB_C2V_REDUCTION * BF16_BYTES
    )


def _mode_label(mode):
    return f"{mode.name} ({mode.value})"


def describe_received_value(value):
    if value is None:
        return "None"
    kind = type(value)
    if isinstance(value, _torch.Tensor):
        return f"type {kind.__name__}, shape={tuple(value.shape)}, dtype={value.dtype}"
    if isinstance(value, _Enum):
        label = _mode_label(value) if type(value.value) is int else value.name
        return f"{kind.__name__}.{label}"
    scalar_types = (type(None), bool, int, float, complex, str, bytes)
    if kind is int and value.bit_length() > 4096:
        return f"type int, bit_length={value.bit_length()}"
    if kind in scalar_types:
        return f"type {kind.__name__}, value={_reprlib.repr(value)}"
    if kind in (list, tuple):
        sample = kind(
            item
            if type(item) in scalar_types
            and (type(item) is not int or item.bit_length() <= 4096)
            else f"<{type(item).__name__}>"
            for item in value[:4]
        )
        suffix = f" (first 4 of {len(value)})" if len(value) > 4 else ""
        return f"type {kind.__name__}, value={_reprlib.repr(sample)}{suffix}"
    return f"type {kind.__name__}"


def _dfx_text(value):
    if type(value) is float or (type(value) is int and value.bit_length() <= 4096):
        return repr(value)
    if not isinstance(value, str):
        return f"{describe_received_value(value)} (converted to text for DFX)"
    compatible = value.encode("utf-8", errors="backslashreplace").decode("utf-8")
    if compatible != value:
        compatible += " (invalid Unicode escaped for DFX)"
    if "\x00" in compatible:
        compatible = compatible.replace("\x00", "<NUL>")
        compatible += " (contains a NUL character)"
    return compatible


def mx_prefill_min_tokens(qkv_mode):
    if qkv_mode == 2:
        return WQB_LARGE_HEAD_ROWS + 1
    if qkv_mode == 0:
        return _MX_ONCHIP_MIN_TOKENS
    return _MX_PREFILL_MIN_TOKENS


def prefill_front_rows(q_lora):
    return 128 if q_lora % 256 else 256
