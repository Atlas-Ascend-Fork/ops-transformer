# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Fused quant_mla_prolog for Ascend 960 (one Vector per Cube)."""

import atexit as _atexit
import hashlib as _hashlib
import inspect as _inspect
from copy import copy
import json as _json
import math as _math
import threading as _threading
from functools import lru_cache as _lru_cache, wraps as _wraps
from pathlib import Path as _Path
from typing import NamedTuple as _NamedTuple, Optional as _Optional, Union as _Union

import cannbotdsl as dsl
import cannbotdsl.aot as _aot
import torch as _torch
from cannbotdsl import (
    MemLoc,
    ProfileSpec,
    RoundingMode,
    Tensor,
    dtypes,
    from_tensor,
    jit,
    kernel,
    vf,
)
from cannbotdsl.aot.cache import observe_compilations as _observe_compilations
from cannbotdsl.aot.collection import current_collection as _current_collection
from cannbotdsl.aot.runtime import event as _native_event, mode as _native_binary_mode
from cannbotdsl.buffer import Buffer as _DslBuffer
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import (
    get_block_idx,
    get_block_num,
    get_ctrl,
    is_aic,
    is_aiv,
    set_ctrl,
)
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options as _copy_options
from cannbotdsl.ops.memcpy import mem_copy as _dsl_mem_copy
from cannbotdsl.ops.reg import RegLayout
from cannbotdsl.ops.sync import (
    PIPE,
    cube_sync_all,
    cube_sync_block_arrive,
    cube_sync_block_wait,
    global_sync_all,
    onchip_rewind,
    vec_sync_all,
    vec_sync_block_arrive,
    vec_sync_block_wait,
    vec_sync_pipe,
)
from cannbotdsl.ops.sync import (
    cube_sync_intra_arrive,
    cube_sync_intra_wait,
    vec_sync_intra_arrive,
    vec_sync_intra_wait,
)

try:
    from cannbotdsl.ops.sync import cube_sync_notify, cube_sync_wait
except ImportError:
    cube_sync_notify = cube_sync_wait = None

from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import make_layout, tile_slice

# Native collection supplies a symbolic torch module; these bindings serve runtime calls.
if hasattr(_torch, "library"):
    import torch_npu as _torch_npu
    from torch.utils.dlpack import from_dlpack as _from_dlpack, to_dlpack as _to_dlpack

    _E4 = _torch.float8_e4m3fn
    _E8 = _torch.float8_e8m0fnu

if not __package__:
    import sys as _sys
    import types as _types

    __package__ = (
        "_quant_mla_prolog_"
        + _hashlib.sha256(str(_Path(__file__).resolve().parent).encode()).hexdigest()
    )
    if __package__ not in _sys.modules:
        _package = _types.ModuleType(__package__)
        _package.__path__ = [str(_Path(__file__).resolve().parent)]
        _sys.modules[__package__] = _package

from .quant_mla_prolog_validation import (
    BF16_BYTES,
    FLOAT_BYTES,
    GROUP_COUNT,
    GROUP_ELEMENTS,
    HIF4_E1M2_VALUES_PER_BYTE,
    HIF4_GROUP,
    HIF4_NZ_SCALE_C0,
    KV_ELEMENTS,
    LINEAR_NPU_FORMATS,
    MX_GROUP_ELEMENTS,
    CacheMode,
    QkvQuantMode,
    RopeMode,
    WQrQuantMode,
    _with_torch_dfx,
    cache_row_bytes,
    call_torch_with_dfx,
    mode_value,
    validate_inputs,
    validate_modes,
    validate_mx_scale_dtypes,
    validate_native_metadata,
    validate_native_program_contract,
    validate_native_sidecar,
    validate_native_variant_identity,
    validate_requested_core_num,
    validate_return_qr,
    validate_scalars,
    validate_stream_core_quota,
)

GLOBAL_SATURATION_CTRL = 1 << 60  # Set to select global saturation control.
FLOAT_NON_SATURATION_CTRL = 1 << 48  # Clear for saturating Cube MMAD and Fixpipe.
PROJECTION_ROWS = 16
FEW_HEAD_WINDOW_ROWS = 1024
ARCH92_USABLE_UB_BYTES = (
    384 - 8
) * 1024  # Leave 8 KiB outside the operator's UB budget.
ARCH92_L1_BYTES = 512 * 1024
L1_ALIGNMENT_BYTES = 512
ARCH92_L0A_BYTES = 64 * 1024
ARCH92_L0B_BYTES = 64 * 1024
ARCH92_L0C_BYTES = 256 * 1024
# Smallest split-M token band. Larger bands group N tiles and stream K.
SPLIT_M_TILE_ROWS = 32
PROJECTION_COLUMNS = 64
PROJECTION_REDUCTION = 128
# Load KR weights and scales in K256 tiles, independently of the MMAD size.
MX_KR_LOAD_K = 256
MX_KR_PANEL_K = 64
FRONT_RESIDENT_BYTES = 128 * 1024
SPLIT_K_PARTIAL_ROW_BYTES = (
    64 * 1024
)  # Upper bound on all FP32 partials of one output row.
TILING_MACS_PER_BYTE = 32  # Convert MAC count to the byte cost used to rank tilings.
MX_PREFILL_WINDOW_ROWS = 2048
MX_PREFILL_SHAPES = (
    (7168, 1536, 128, 64),
    (6144, 2048, 192, 64),
)  # dim, q_lora, Dn, Dr
MAXIMUM_PARTIAL_ELEMENTS = 8
VECTOR_FLOAT_ELEMENTS = 64
VECTOR_BF16_ELEMENTS = 2 * VECTOR_FLOAT_ELEMENTS
HIF_Q_TABLE_BYTES = 1 << 16  # One HiF8 output byte for each BF16 bit pattern.
HIF_Q_MIN_LOOKUP_ELEMENTS = 2 * HIF_Q_TABLE_BYTES
HIF_QR_ENCODE_ROWS = 4
FP32_EXPONENT_SHIFT = 23
FP32_EXPONENT_MASK = 255
BF16_UNIT_ROUNDOFF = 2.0**-8
BF16_MAGNITUDE_MASK = 0x7FFF  # Clear the sign bit before comparing BF16 magnitudes.
FP32_INFINITY_BITS = 0x7F800000
FP32_QUIET_NAN_BITS = 0x7FC00000
E4M3_EXPONENT_HEADROOM = 8
# With at most 2048 values, even a row of FP32 maxima has a finite
# sum of squares after scaling by 2**-72.
RMS_DOWN = 2.0**-72
RMS_UP = 2.0**72
FP32_NORMAL_RECIP = 2.0**126
E4M3_MAX_VALUE = 448.0
HIF8_MAX_VALUE = 32768.0
E4M3_NORMAL_PEAK = E4M3_MAX_VALUE * (2.0**-126)
HIF8_NORMAL_PEAK = HIF8_MAX_VALUE * (2.0**-126)
HIF_PREFILL_WINDOW_ROWS = 512
HIF_HEAD_WINDOW_ROWS = 1024
HIF_QR_PREPASS_ROWS = 4096
HIF_QR_WIDE_TILE_ROWS = 256
HIF_QR_PREPASS_PARTIAL_BYTES = 48 * 1024 * 1024
HIF_QR_RESIDENT_ROWS = 4
HIF_QR_PREFILL_ROWS = 16
QR_SINGLE_WINDOW = 0
QR_UB_RESIDENT = 1
QR_GLOBAL_PREPASS = 2
QR_PARALLEL_RESIDENT = 3
QR_PREFILL_RESIDENT = 4
STREAM_WEIGHT_L2_CACHE_CTL = 4  # Disable L2 allocation for streaming weight reads.
BF16_MAX_VALUE = 3.3895313892515355e38
WKB_TILE_COLUMNS = 128
FRACTAL_BYTES = 32
CACHE_AMAX_FLOOR = 0.0001
# Eight scale rows at a 32-byte UB stride span one 256-byte vector register.
Q_SCALE_BATCH_ROWS = 8


def _hif_output_batch_rows(q_lora, rope_dim, table_bytes=0):
    # The final scale reduction remains live beside two BF16 input and two
    # byte output slots. Earlier head/cache buffers retire at the stage cut.
    width = KV_ELEMENTS + rope_dim
    live_bytes = (
        64 * 2 * width * (BF16_BYTES + 1)
        + q_lora * FLOAT_BYTES
        + FRACTAL_BYTES
        + table_bytes
    )
    return 64 if live_bytes <= ARCH92_USABLE_UB_BYTES else 16


def _hif_resident_qr_batch_rows(width, groups, window, profile):
    if profile != QR_PREFILL_RESIDENT:
        return 1
    # Retained FP32 rows, split-K input/sum rings and two normalization
    # weights share this epoch with the peak lanes, scale reduction and payload.
    fp32_rows = HIF_QR_PREFILL_ROWS + 2 * (groups + int(groups > 1)) + 2
    record_bytes = (
        2 * VECTOR_FLOAT_ELEMENTS + window * MAXIMUM_PARTIAL_ELEMENTS
    ) * FLOAT_BYTES
    live_bytes = (
        fp32_rows * width * FLOAT_BYTES
        + record_bytes
        + 2 * FRACTAL_BYTES
        + 2 * HIF_QR_ENCODE_ROWS * width
    )
    ub = min(dsl.get_mem_size("ub") or ARCH92_USABLE_UB_BYTES, ARCH92_USABLE_UB_BYTES)
    return HIF_QR_ENCODE_ROWS if live_bytes <= ub else 1


def _packed_strides(shape):
    strides = [1] * len(shape)
    for index in range(len(shape) - 2, -1, -1):
        strides[index] = strides[index + 1] * shape[index + 1]
    return tuple(strides)


def _buffer(mem_loc, shape, dtype, *, capacity=None, data_format=None):
    physical_layout = make_layout(capacity) if capacity is not None else None
    layout = make_layout(
        shape,
        stride=_packed_strides(capacity) if capacity is not None else None,
    )
    return _DslBuffer(
        mem_loc,
        dtype,
        layout,
        physical_layout=physical_layout,
        data_format=data_format,
    )


def _ring_buffer(mem_loc, shape, dtype, *, depth, data_format=None, raw_bytes=False):
    packed_scale = data_format == "zn" or (raw_bytes and data_format == "nz")
    if packed_scale and dtype == dtypes.float8_e8m0 and mem_loc == MemLoc.L1:
        # Each 16-by-2 E8M0 tile occupies 32 bytes; NZ swaps the two logical axes.
        rows, groups = shape if data_format == "zn" else (shape[1], shape[0])
        storage_bytes = ((rows + 15) // 16) * ((groups + 1) // 2) * FRACTAL_BYTES
        ring = RingBuffer(
            mem_loc,
            dtypes.uint8,
            make_layout((storage_bytes,)),
            depth=depth,
            data_format="nd",
        )
        return _RingBufferView(ring, shape, dtype, data_format)
    if data_format == "zn":
        if mem_loc == MemLoc.L0B:
            shape = (shape[1], shape[0])
            data_format = None
        else:
            data_format = "nz"
    return RingBuffer(
        mem_loc, dtype, make_layout(shape), depth=depth, data_format=data_format
    )


class _RingBufferView:
    def __init__(self, ring, shape, dtype, data_format):
        self._ring = ring
        self._shape = shape
        self._dtype = dtype
        self._data_format = data_format

    def next_write(self):
        return _view(
            self._ring.next_write(),
            dtype=self._dtype,
            shape=self._shape,
            data_format=self._data_format,
        )

    def next_read(self):
        return _view(
            self._ring.next_read(),
            dtype=self._dtype,
            shape=self._shape,
            data_format=self._data_format,
        )

    def next_write_raw(self):
        return self._ring.next_write()


def _view(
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


def _hif8_l1(storage, rows, columns):
    # GM holds one uint8 encoding per HiF8 element. Rebind the full NZ
    # allocation before a runtime K slice or M tail can obscure its extent.
    return from_tensor(
        storage,
        dtype=dtypes.hifloat8,
        layout=make_layout((rows, columns)),
        physical_layout=storage.physical_layout,
        data_format="nz",
    )


def _copy(
    destination, source, *, plan=None, transpose=False, mx_scale=None, l2_cache_ctl=None
):
    if transpose:
        source = source.permute(1, 0)
    if plan == "mx_scale_and":
        source = source.flatten(1, 2)
    elif plan == "mx_scale_bdn":
        source = source.permute(1, 2, 0).flatten(0, 1)
    if source.memloc == MemLoc.L0C and destination.memloc == MemLoc.GM:
        # DSL 0.8 FIXPIPE uses the source domain. Clip to the GM tile's
        # valid extent without changing the accumulator's physical pitch.
        source = _view(
            source, shape=destination.shape, physical_layout=source.physical_layout
        )
    if source.memloc == MemLoc.UB and destination.memloc == MemLoc.GM:
        if source.rank == destination.rank:
            source = _view(
                source,
                layout=make_layout(destination.shape, stride=source.stride),
                physical_layout=source.physical_layout,
            )
    options = None
    if mx_scale is not None:
        options = _copy_options(mx_scale=mx_scale)
    elif l2_cache_ctl is not None:
        options = _copy_options(l2_cache_ctl=l2_cache_ctl)
    _dsl_mem_copy(destination, source, options=options)


def _weight_l1_shape(columns, reduction, nz):
    return (reduction, columns) if nz else (columns, reduction)


@jit
def _weight_for_cube(storage, columns, reduction, nz, hif):
    # Rebind the full byte allocation before slicing. NZ has K,O storage,
    # while the L0B loader consumes an O,K logical view in both formats.
    if dsl.const_expr(hif):
        rows, cols = _weight_l1_shape(columns, reduction, nz)
        storage = _hif8_l1(storage, rows, cols)
    if dsl.const_expr(nz):
        return storage.permute(1, 0)
    return storage


@jit
def _copy_weight(
    destination, weight, columns, reduction, column, panel, nz, l2_cache_ctl=None
):
    if dsl.const_expr(nz):
        _copy(
            destination,
            tile_slice(weight, (reduction, columns), (panel, column)),
            l2_cache_ctl=l2_cache_ctl,
        )
    else:
        _copy(
            destination,
            tile_slice(weight, (columns, reduction), (column, panel)),
            l2_cache_ctl=l2_cache_ctl,
        )


def _require_arch92():
    from cannbotdsl.core.toolchain.ascendc import npu_arch_mix_aiv_per_aic

    if npu_arch_mix_aiv_per_aic() != 1:
        raise ValueError("quant_mla_prolog arch92 requires one AIV per AIC")


def _store_head_rows(destination, source, rows, width):
    # tile_slice clips a runtime head coordinate, so even a complete head's
    # width can appear dynamic. The head owner writes all width columns.
    # Keep the tail height and each tensor's original row pitch.
    shape = (rows, width)
    dst = _view(destination, layout=make_layout(shape, stride=destination.stride))
    src = _view(source, layout=make_layout(shape, stride=source.stride))
    _dsl_mem_copy(dst, src)


@jit
def _stage_boundary(split_m=False):
    if dsl.const_expr(split_m):
        # Each MIX pair owns its token band. Use mode-2 block notifications
        # for stage completion. Flag 13 signals Vector to Cube, 15 signals Cube to Vector.
        cube_sync_all()
        vec_sync_all()
        vec_sync_block_arrive(PIPE.MTE3, 13, mode=2)
        cube_sync_block_wait(PIPE.S, 13, mode=2)
        cube_sync_block_arrive(PIPE.MTE3, 15, mode=2)
        vec_sync_block_wait(PIPE.S, 15, mode=2)
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=False)
    else:
        # The grid barrier reserves the three upper event IDs for its MIX handshake.
        global_sync_all(flag_ids=(13, 14, 15))
        onchip_rewind()
        # The 9201 MIX handshake retires on FIX/V. Fence the local pipelines
        # before MTE2 reads the preceding stage's GM results.
        cube_sync_all()
        vec_sync_all()


@jit
def _task_range(tokens, tasks_per_unit, tiled, split_m, tile_rows=PROJECTION_ROWS):
    """Keep each split-M Cube/Vector pair on the same token band at every stage."""
    if dsl.const_expr(split_m):
        tile_rows = split_m
    tiles = (tokens + tile_rows - 1) // tile_rows
    units = tiles if dsl.const_expr(tiled) else tokens
    block = get_block_idx()
    blocks = get_block_num()
    if dsl.const_expr(split_m):
        begin_tile = tiles * block // blocks
        end_tile = tiles * (block + 1) // blocks
        if dsl.const_expr(tiled):
            return begin_tile * tasks_per_unit, end_tile * tasks_per_unit, 1
        begin_row = min(tokens, begin_tile * tile_rows)
        end_row = min(tokens, end_tile * tile_rows)
        return begin_row * tasks_per_unit, end_row * tasks_per_unit, 1
    return block, units * tasks_per_unit, blocks


@jit
def _sync_set_cube_ctrl(ctrl):
    if is_aic():
        cube_sync_all()
        set_ctrl(ctrl)


@jit
def _dynamic_descale(peak, mask, hif):
    # Div can flush FP32 subnormals even in precision mode. As in MLA v4,
    # form the tiny result's mantissa directly in units of 2**-149.
    if dsl.const_expr(hif):
        boundary = rr.vdups(HIF8_NORMAL_PEAK, dtypes.float32, mask=mask)
        tiny = rr.vlt(peak, boundary, mask=mask)
        # The spacing at 2**-111 is 2**-134, exactly the rounding step
        # needed before the division by 2**15.
        biased = rr.vadd(boundary, peak, mask=tiny)
        bits = rr.vsub(
            rr.vreinterpret(biased, dtypes.int32),
            rr.vreinterpret(boundary, dtypes.int32),
            mask=tiny,
        )
        scale = rr.vmuls(peak, 1.0 / HIF8_MAX_VALUE, mask=mask)
    else:
        boundary = rr.vdups(E4M3_NORMAL_PEAK, dtypes.float32, mask=mask)
        tiny = rr.vlt(peak, boundary, mask=mask)
        scaled = rr.vmuls(peak, FP32_NORMAL_RECIP, mask=tiny)
        # Round the coarse quotient to a multiple of 2**-15. Its product
        # with 448 is exact, so only the residual needs a precise division.
        guess = rr.vmuls(scaled, 1.0 / E4M3_MAX_VALUE, mask=tiny)
        high = rr.vadds(rr.vadds(guess, 256.0, mask=tiny), -256.0, mask=tiny)
        rem = rr.vsub(scaled, rr.vmuls(high, E4M3_MAX_VALUE, mask=tiny), mask=tiny)
        numerator = rr.vselect(rem, peak, cond_mask=tiny)
        scale = rr.vdiv(
            numerator,
            rr.vdups(E4M3_MAX_VALUE, dtypes.float32, mask=mask),
            mask=mask,
            precision_mode=True,
        )
        one = rr.vdups(1.0, dtypes.float32, mask=mask)
        biased = rr.vadd(rr.vadd(one, high, mask=tiny), scale, mask=tiny)
        bits = rr.vsub(
            rr.vreinterpret(biased, dtypes.int32),
            rr.vreinterpret(one, dtypes.int32),
            mask=tiny,
        )
    return rr.vreinterpret(
        rr.vselect(bits, rr.vreinterpret(scale, dtypes.int32), cond_mask=tiny),
        dtypes.float32,
    )


@jit
def _encoding_divisor(scale, mask):
    # Div may also flush a tiny numerator with a *normal* scale. Above
    # 2**-103 even the largest subnormal rounds to zero in HiF8 and E4M3.
    # Below that threshold lift both operands by 2**126 before division.
    bits = rr.vreinterpret(scale, dtypes.int32)
    small = rr.vlts(bits, 0x0C000000, mask=mask)  # Exponent field 127 - 103.
    tiny = rr.vlts(bits, 0x00800000, mask=mask)
    # For subnormal s, placing its mantissa at 1.0 gives 1 + s * 2**126.
    # This also works when the rounded public scale was reloaded from GM.
    biased = rr.vreinterpret(rr.vadds(bits, 0x3F800000, mask=tiny), dtypes.float32)
    lifted = rr.vreinterpret(rr.vadds(bits, 0x3F000000, mask=small), dtypes.float32)
    lifted = rr.vselect(rr.vadds(biased, -1.0, mask=tiny), lifted, cond_mask=tiny)
    divisor = rr.vselect(lifted, scale, cond_mask=small)
    gain = rr.vselect(
        rr.vdups(FP32_NORMAL_RECIP, dtypes.float32, mask=mask),
        rr.vdups(1.0, dtypes.float32, mask=mask),
        cond_mask=small,
    )
    return divisor, gain


@jit
def _quantize_cast(value, mask, hif, mx_group=False):
    dtype = dtypes.float8_e4m3fn
    rounding = RoundingMode.RN
    if dsl.const_expr(hif):
        dtype = dtypes.hifloat8
        rounding = RoundingMode.RNA
    if dsl.const_expr(mx_group):
        # MX QR already sanitized the BF16 input; its power-of-two scaling stays finite.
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


def _front_columns(single_n):
    return next(n for n in (128, 96, 64, 32) if single_n % n == 0)


def _aligned_l1_bytes(size):
    return _ceil_div(size, L1_ALIGNMENT_BYTES) * L1_ALIGNMENT_BYTES


def _projection_l1_bytes(
    rows, columns, group_k, load_k, mx, nz, resident_a=False, resident_b=False
):
    # In L1, E4M3 NZ rounds its last logical axis to 64 elements. For an
    # NZ weight stored as (K, O), even an N96 transfer occupies N128.
    axis_alignment = 64 if mx else 32

    def panel_bytes(height, width):
        return (
            _ceil_div(height, 16)
            * 16
            * _ceil_div(width, axis_alignment)
            * axis_alignment
        )

    a = panel_bytes(rows, group_k if resident_a else load_k)
    b_shape = _weight_l1_shape(columns, group_k if resident_b else load_k, nz)
    b = panel_bytes(*b_shape)
    total = (1 if resident_a else 2) * a + (1 if resident_b else 2) * b
    if mx:
        # Rows and columns are multiples of 16, and K groups contain scale
        # pairs. The two E8M0 allocations start at separate 512-byte boundaries.
        groups = group_k // MX_GROUP_ELEMENTS
        total += _aligned_l1_bytes(rows * groups) + _aligned_l1_bytes(columns * groups)
    return total


class _MxWeightScales:
    def __init__(self, width, reduction, group_k, columns, nz):
        self.width = width
        self.reduction = reduction
        self.group_k = group_k
        self.columns = columns
        self.nz = nz
        self.packed = None
        shape = (group_k // MX_GROUP_ELEMENTS, columns)
        if nz:
            # The NZ carrier is packed as (N/16, K/64, 16, 2).
            storage = _buffer(
                MemLoc.L1,
                (columns * (group_k // MX_GROUP_ELEMENTS),),
                dtypes.uint8,
                data_format="nd",
            )
            self.packed = _view(
                storage, shape=(columns // 16, group_k // 64 * 16 * 2), data_format="nd"
            )
            self.tile = _view(
                storage, dtype=dtypes.float8_e8m0, shape=shape, data_format="nz"
            )
        else:
            self.tile = _buffer(MemLoc.L1, shape, dtypes.float8_e8m0, data_format="nz")

    @jit
    def load(self, scale, column_tile, group):
        if dsl.const_expr(self.nz):
            packed = scale.view((self.width // 16, self.reduction // 64 * 16 * 2))
            _copy(
                self.packed,
                tile_slice(
                    packed,
                    (self.columns // 16, self.group_k // 64 * 16 * 2),
                    (column_tile, group),
                ),
            )
        else:
            _copy(
                self.tile,
                tile_slice(
                    scale,
                    dsl.make_tiler(
                        (self.columns, self.group_k // 64, 2),
                        alignment=(self.columns, 2, 2),
                    ),
                    (column_tile, group, 0),
                ),
                plan="mx_scale_bdn",
            )


def _mx_kr_parts(tiling):
    return tiling[3] if len(tiling) == 5 else 0


def _mx_kr_routed(tiling):
    return len(tiling) == 5 and tiling[4] in (2, 4)


def _mx_ckv_routes(tiling):
    # Four fields encode (N tile, K groups per route, columns, CKV routes).
    return tiling[3] if len(tiling) == 4 else 1


def _mx_packed_rows(tiling, dr):
    if _mx_kr_routed(tiling):
        return tiling[4] * dr
    routes = _mx_ckv_routes(tiling)
    return routes * (KV_ELEMENTS + dr) if routes > 1 else 0


def _kva_row_width(tiling, dr):
    parts = _mx_kr_parts(tiling)
    return (KV_ELEMENTS * tiling[1] + dr * (parts or tiling[1])) * _mx_ckv_routes(
        tiling
    )


def _mx_kr_schedule(schedule, dim, dr, modes, cores, split_m):
    # Split only the MXFP8 / BF16 KR path with even-odd RoPE on MIX64.
    if (
        split_m
        or cores != 64
        or dr != VECTOR_FLOAT_ELEMENTS
        or modes != (1, 1, 1)
        or not MX_KR_LOAD_K <= dim <= 7168
        or dim % MX_KR_LOAD_K
    ):
        return schedule
    # Preserve CKV groups. Amortize weight packing over multiple prefill
    # windows. Two K256 routes and one K128 route need the same row width.
    groups = schedule[1][1]
    prefill = schedule[-2] == FEW_HEAD_WINDOW_ROWS and not schedule[-1]
    routes = 2 if prefill and groups > 1 else 1
    parts = dim // (PROJECTION_REDUCTION if prefill else MX_KR_PANEL_K)
    kva = (dr, groups, dr, parts, routes)
    if _kva_row_width(kva, dr) * FLOAT_BYTES > SPLIT_K_PARTIAL_ROW_BYTES:
        return schedule
    return (schedule[0], kva, *schedule[2:])


@jit
def _route_mx_kr_weights(weight, packed, reduction):
    # ND [N,K] and aligned NZ [K,N] both store the last 64 columns
    # in a contiguous suffix. Preserve physical order inside each copy.
    # MIX64 assigns exactly K bytes of this suffix to each Vector.
    words = reduction // FLOAT_BYTES
    rows = VECTOR_FLOAT_ELEMENTS
    src = _view(
        weight,
        dtype=dtypes.uint32,
        shape=(KV_ELEMENTS + rows, words),
        physical_layout=make_layout((KV_ELEMENTS + rows, words)),
        data_format="nd",
    )
    dst = _view(packed, dtype=dtypes.uint32, shape=(2 * rows, words), data_format="nd")
    worker = get_block_idx()
    raw = _buffer(MemLoc.UB, (1, words), dtypes.uint32)
    large = _buffer(MemLoc.UB, (1, words), dtypes.uint32)
    small = _buffer(MemLoc.UB, (1, words), dtypes.uint32)
    _copy(raw, tile_slice(src, (1, words), (KV_ELEMENTS + worker, 0)))
    _split_mx_weight_tile(raw, large, small, words)
    _copy(tile_slice(dst, (1, words), (worker, 0)), large)
    _copy(tile_slice(dst, (1, words), (rows + worker, 0)), small)
    # Drain MTE3 before the existing QA grid join signals Cube.
    vec_sync_all()


@jit
def _split_mx_weight_tile(raw, large, small, words):
    with vf(mode="simd"):
        mask = rr.full_mask()
        # Bit 6 of each E4M3 byte selects |w| >= 2 (or NaN). Expand
        # independently to four byte masks without converting FP8.
        exponent = rr.vdups(0x40404040, dtypes.uint32, mask=mask)
        for i in range(words // VECTOR_FLOAT_ELEMENTS):
            offset = i * VECTOR_FLOAT_ELEMENTS
            value = rr.vload(raw, offset)
            bits = rr.vshr(rr.vbitwise_and(value, exponent, mask=mask), 6, mask=mask)
            bits = rr.vbitwise_or(bits, rr.vshl(bits, 1, mask=mask), mask=mask)
            bits = rr.vbitwise_or(bits, rr.vshl(bits, 2, mask=mask), mask=mask)
            bits = rr.vbitwise_or(bits, rr.vshl(bits, 4, mask=mask), mask=mask)
            high = rr.vbitwise_and(value, bits, mask=mask)
            rr.vstore(large, offset, high, mask)
            rr.vstore(small, offset, rr.vbitwise_xor(value, high, mask=mask), mask)


@jit
def _route_mx_ckv_weights(weight, packed, reduction):
    # Two complete NZ copies keep the original 576-column scale addressing.
    words = reduction // FLOAT_BYTES
    width = KV_ELEMENTS + VECTOR_FLOAT_ELEMENTS
    src = _view(
        weight,
        dtype=dtypes.uint32,
        shape=(width, words),
        physical_layout=make_layout((width, words)),
        data_format="nd",
    )
    dst = _view(packed, dtype=dtypes.uint32, shape=(2 * width, words), data_format="nd")
    worker = get_block_idx()
    raw = _buffer(MemLoc.UB, (1, words), dtypes.uint32)
    large = _buffer(MemLoc.UB, (1, words), dtypes.uint32)
    small = _buffer(MemLoc.UB, (1, words), dtypes.uint32)
    for base in range(0, KV_ELEMENTS, VECTOR_FLOAT_ELEMENTS):
        row = base + worker
        _copy(raw, tile_slice(src, (1, words), (row, 0)))
        _split_mx_weight_tile(raw, large, small, words)
        _copy(tile_slice(dst, (1, words), (row, 0)), large)
        _copy(tile_slice(dst, (1, words), (width + row, 0)), small)
    # Keep all four original KR partials on the first route.
    _copy(raw, tile_slice(src, (1, words), (KV_ELEMENTS + worker, 0)))
    with vf(mode="simd"):
        mask = rr.full_mask()
        zero = rr.vdups(0, dtypes.uint32, mask=mask)
        for i in range(words // VECTOR_FLOAT_ELEMENTS):
            rr.vstore(small, i * VECTOR_FLOAT_ELEMENTS, zero, mask)
    _copy(tile_slice(dst, (1, words), (KV_ELEMENTS + worker, 0)), raw)
    _copy(tile_slice(dst, (1, words), (width + KV_ELEMENTS + worker, 0)), small)
    vec_sync_all()


@jit
def _route_mx_kr_k4(weight, packed, reduction, nz):
    # GM NZ [K, O] stores 32 output bytes per K row. Each worker's K-byte
    # slice starts at K mod 4 == 0, as does each 256-byte vector.
    words = reduction // FLOAT_BYTES
    rows = VECTOR_FLOAT_ELEMENTS
    src = _view(
        weight,
        dtype=dtypes.int32,
        shape=(KV_ELEMENTS + rows, words),
        physical_layout=make_layout((KV_ELEMENTS + rows, words)),
        data_format="nd",
    )
    dst = _view(packed, dtype=dtypes.int32, shape=(4 * rows, words), data_format="nd")
    worker = get_block_idx()
    raw = _buffer(MemLoc.UB, (1, words), dtypes.int32)
    routed = _buffer(MemLoc.UB, (4, words), dtypes.int32)
    _copy(raw, tile_slice(src, (1, words), (KV_ELEMENTS + worker, 0)))
    with vf(mode="simd"):
        mask = rr.full_mask()
        zero = rr.vdups(0, dtypes.int32, mask=mask)
        if dsl.const_expr(nz):
            # Eight int32 lanes per K row. Keep one row of each quartet per route.
            k = rr.vshr(rr.varange(0, dtypes.uint32), 3, mask=mask)
            lane = rr.vreinterpret(
                rr.vbitwise_and(k, rr.vdups(3, dtypes.uint32, mask=mask), mask=mask),
                dtypes.int32,
            )
        for i in range(words // VECTOR_FLOAT_ELEMENTS):
            offset = i * VECTOR_FLOAT_ELEMENTS
            value = rr.vload(raw, offset)
            for route in dsl.range_constexpr(4):
                if dsl.const_expr(nz):
                    keep = rr.veqs(lane, route, mask=mask)
                    selected = rr.vselect(value, zero, cond_mask=keep)
                else:
                    # ND [O, K] packs four consecutive K values in each word.
                    byte_mask = rr.vdups(255, dtypes.uint32, mask=mask)
                    if dsl.const_expr(route != 0):
                        byte_mask = rr.vshl(byte_mask, route * 8, mask=mask)
                    bits = rr.vreinterpret(value, dtypes.uint32)
                    selected = rr.vreinterpret(
                        rr.vbitwise_and(bits, byte_mask, mask=mask), dtypes.int32
                    )
                rr.vstore(routed, route * words + offset, selected, mask)
    for route in dsl.range_constexpr(4):
        _copy(
            tile_slice(dst, (1, words), (route * rows + worker, 0)),
            tile_slice(routed, (1, words), (route, 0)),
        )
    vec_sync_all()


class _Projection:
    """Project aligned M/N tiles into adjacent FP32 column ranges, one per K group."""

    def __init__(
        self,
        width,
        reduction,
        mode,
        nz,
        tiling,
        split_m=False,
        front_kn=False,
        tile_rows=PROJECTION_ROWS,
        resident_b=False,
        kr_panel_k=0,
    ):
        self.kr_only = kr_panel_k != 0
        self.kr_routed = self.kr_only and width in (
            2 * VECTOR_FLOAT_ELEMENTS,
            4 * VECTOR_FLOAT_ELEMENTS,
        )
        # CKV and KR both index the original 576-column weight scales.
        self.weight_width = (
            KV_ELEMENTS + VECTOR_FLOAT_ELEMENTS
            if self.kr_only or _mx_kr_parts(tiling)
            else width
        )
        self.rows = tile_rows
        self.width = width
        self.reduction = reduction
        single_n, self.k_groups = tiling[:2]
        # A KN group can span several physical N tiles.
        self.grouped_n = split_m and tile_rows >= 64 and mode == 1
        self.group_k = reduction // self.k_groups
        self.panel_k = 256 if split_m else _math.gcd(PROJECTION_REDUCTION, self.group_k)
        if self.kr_only:
            self.panel_k = kr_panel_k
        if self.grouped_n:
            if width % single_n:
                # The 640-column QR projection uses 64-column MMAD tiles.
                single_n = 128
            self.columns = single_n // 2
            # A and B each have two FP8 K panels and one full-K E8M0 scale
            # tile in L1. Keep a whole N group's FP32 partials in L0C so X
            # makes one pass per group while L0B still consumes narrow tiles.
            max_n = min(ARCH92_L0C_BYTES // (tile_rows * FLOAT_BYTES), width)
            candidates = []
            for n in range(self.columns, max_n + 1, self.columns):
                if width % n:
                    continue
                if (
                    _projection_l1_bytes(
                        tile_rows, n, reduction, self.panel_k, True, nz
                    )
                    <= ARCH92_L1_BYTES
                ):
                    candidates.append(n)
            self.group_n = max(candidates)
        else:
            self.columns = tiling[2] if len(tiling) == 3 else _front_columns(single_n)
        self.n_tiles_per_group = single_n // self.columns
        self.n_groups = width // single_n
        self.split_m = split_m
        self.front_kn = front_kn
        self.front_tasks_per_m = (
            width // self.columns * self.k_groups if front_kn and not split_m else 0
        )
        self.resident_a = (split_m and not self.grouped_n) or (
            front_kn and self.rows * self.group_k <= FRONT_RESIDENT_BYTES
        )
        self.resident_b = front_kn and resident_b
        self.load_k = self.panel_k
        if front_kn and not (self.resident_a and self.resident_b):
            # Keep the MMAD K grain and MX scale indexing independent of the DMA grain.
            # Each streamed operand needs two L1 slots, each resident operand just one.
            max_tiles = min(8, self.group_k // self.panel_k)
            for tiles in range(max_tiles, 1, -1):
                load_k = tiles * self.panel_k
                if self.group_k % load_k == 0 and _projection_l1_bytes(
                    self.rows,
                    self.columns,
                    self.group_k,
                    load_k,
                    mode == 1,
                    nz,
                    self.resident_a,
                    self.resident_b,
                ) <= ARCH92_L1_BYTES // _mx_ckv_routes(tiling):
                    self.load_k = load_k
                    break
        self.mode = mode
        self.nz = nz

    @jit
    def project(
        self,
        x: Tensor,
        weight: Tensor,
        descale_activation: Tensor,
        descale_weight: Tensor,
        output: Tensor,
        task_span=None,
    ):
        if dsl.const_expr(self.grouped_n):
            self.project_grouped_n(
                x, weight, descale_activation, descale_weight, output
            )
            return
        dtype = dtypes.float8_e4m3fn
        cube_dtype = dtypes.float8_e4m3fn
        if dsl.const_expr(self.mode == 2):
            dtype = dtypes.uint8
            cube_dtype = dtypes.hifloat8
        activation_l1 = None
        resident_a = None
        if dsl.const_expr(self.resident_a):
            resident_a = _buffer(
                MemLoc.L1, (self.rows, self.group_k), dtype, data_format="nz"
            )
        else:
            activation_l1 = _ring_buffer(
                MemLoc.L1,
                (self.rows, self.load_k),
                dtype,
                depth=2,
                data_format="nz",
            )
        weight_l1 = None
        resident_b = None
        if dsl.const_expr(self.resident_b):
            resident_b = _buffer(
                MemLoc.L1,
                _weight_l1_shape(self.columns, self.group_k, self.nz),
                dtype,
                data_format="nz",
            )
        else:
            weight_l1 = _ring_buffer(
                MemLoc.L1,
                _weight_l1_shape(self.columns, self.load_k, self.nz),
                dtype,
                depth=2,
                data_format="nz",
            )
        activation_l0 = _ring_buffer(
            MemLoc.L0A,
            (self.rows, self.panel_k),
            cube_dtype,
            depth=2,
            data_format="nz",
        )
        weight_l0 = _ring_buffer(
            MemLoc.L0B,
            (self.columns, self.panel_k),
            cube_dtype,
            depth=2,
            data_format="nz",
        )
        result_l0 = _ring_buffer(
            MemLoc.L0C, (self.rows, self.columns), dtypes.float32, depth=1
        )
        resident_a_read = resident_a
        resident_b_read = resident_b
        if dsl.const_expr(self.mode == 2 and self.resident_a):
            resident_a_read = _hif8_l1(resident_a, self.rows, self.group_k)
        if dsl.const_expr(self.resident_b):
            resident_b_read = _weight_for_cube(
                resident_b, self.columns, self.group_k, self.nz, self.mode == 2
            )
        activation_scales = None
        resident_scales = None
        weight_scales = None
        if dsl.const_expr(self.mode == 1):
            if dsl.const_expr(self.resident_a):
                # Each 16-row by two-exponent fractal occupies 32 bytes.
                scale_storage = _buffer(
                    MemLoc.L1,
                    (self.rows * (self.group_k // MX_GROUP_ELEMENTS),),
                    dtypes.uint8,
                    data_format="nd",
                )
                resident_scales = _view(
                    scale_storage,
                    dtype=dtypes.float8_e8m0,
                    shape=(self.rows, self.group_k // MX_GROUP_ELEMENTS),
                    data_format="zn",
                )
            else:
                activation_scales = _ring_buffer(
                    MemLoc.L1,
                    (self.rows, self.group_k // MX_GROUP_ELEMENTS),
                    dtypes.float8_e8m0,
                    depth=1,
                    data_format="zn",
                )
            weight_scales = _MxWeightScales(
                self.weight_width, self.reduction, self.group_k, self.columns, self.nz
            )
        rows = x.shape[0]
        column_tiles = self.width // self.columns
        block = get_block_idx()
        blocks = get_block_num() if dsl.const_expr(self.front_kn) else 0
        tensors = (x, weight, descale_activation, descale_weight, output)
        a_tiles = (
            activation_l1,
            resident_a,
            resident_a_read,
            activation_l0,
            activation_scales,
            resident_scales,
        )
        b_tiles = (weight_l1, resident_b, resident_b_read, weight_l0, weight_scales)
        if dsl.const_expr(task_span is not None):
            # Preserve the original M/N task numbers across a partial M tile.
            first_task, last_task = task_span
            for task in range(first_task + block, last_task, blocks):
                self._project_tile(
                    tensors,
                    a_tiles,
                    b_tiles,
                    result_l0,
                    task,
                    first_task + block,
                    blocks,
                )
            return
        # Split K keeps the one-M mapping; without K partials a full wave can
        # span M tiles. Count the rows of this window, including a short tail.
        task_count = self.front_tasks_per_m
        if dsl.const_expr(self.front_tasks_per_m and self.k_groups == 1):
            task_count = ((rows + self.rows - 1) // self.rows) * self.front_tasks_per_m
            direct = task_count <= blocks
        else:
            direct = (
                0 < rows and rows <= self.rows and task_count <= blocks
                if dsl.const_expr(self.front_tasks_per_m > 0)
                else False
            )
        if direct:
            if block < task_count:
                self._project_tile(
                    tensors,
                    a_tiles,
                    b_tiles,
                    result_l0,
                    block,
                    block,
                    blocks,
                    single_task=True,
                )
        else:
            if dsl.const_expr(self.front_kn):
                m_tiles = (rows + self.rows - 1) // self.rows
                # Extra workers take another M or physical N tile before adding K partials.
                begin, end, step = block, m_tiles * column_tiles * self.k_groups, blocks
                if dsl.const_expr(self.kr_routed and self.n_groups == 4):
                    # Keep all four routes of each (M, K) tile on one Cube so
                    # resident X and its scales survive across the four MMADs.
                    if rows == MX_PREFILL_WINDOW_ROWS:
                        groups = m_tiles * self.k_groups
                        begin = groups * block // blocks * column_tiles
                        end = groups * (block + 1) // blocks * column_tiles
                        step = 1
            else:
                begin, end, step = _task_range(
                    rows, column_tiles * self.k_groups, True, self.split_m, self.rows
                )
            for task in range(begin, end, step):
                self._project_tile(
                    tensors, a_tiles, b_tiles, result_l0, task, begin, step
                )

    @jit
    def _project_tile(
        self, tensors, a_tiles, b_tiles, result_l0, task, begin, step, single_task=False
    ):
        x, weight, descale_activation, descale_weight, output = tensors
        (
            activation_l1,
            resident_a,
            resident_a_read,
            activation_l0,
            activation_scales,
            resident_scales,
        ) = a_tiles
        weight_l1, resident_b, resident_b_read, weight_l0, weight_scales = b_tiles
        rows = x.shape[0]
        column_tiles = self.width // self.columns
        single_m = single_task and self.k_groups > 1
        if dsl.const_expr(single_m and self.n_tiles_per_group == 1):
            row_tile = 0
            group = task // self.n_groups
            column_tile = task - group * self.n_groups
        elif dsl.const_expr(self.front_kn):
            group = task // self.n_groups % self.k_groups
            tile_in_group = task // (self.n_groups * self.k_groups)
            row_tile = (
                0
                if dsl.const_expr(single_m)
                else tile_in_group // self.n_tiles_per_group
            )
            column_tile = (
                task % self.n_groups * self.n_tiles_per_group
                + tile_in_group % self.n_tiles_per_group
            )
        else:
            group = task % self.k_groups
            row_tile = task // (column_tiles * self.k_groups)
            column_tile = task // self.k_groups % column_tiles
        if dsl.const_expr(self.kr_only and not self.kr_routed):
            column_tile = KV_ELEMENTS // self.columns
        valid_rows = (
            rows
            if dsl.const_expr(single_m)
            else min(self.rows, rows - row_tile * self.rows)
        )
        # MMAD uses one statically shaped, compact L0 tile. Tail extents belong to the
        # transfers; rows outside the GM tile never contribute to a valid row.
        acc = None
        if dsl.const_expr(not self.kr_only):
            acc = result_l0.next_write()
        reload_b = True
        if dsl.const_expr(self.resident_b):
            # A complete stride through the physical N/K grid returns to the same weight.
            if dsl.const_expr(not single_task):
                reload_b = task == begin or step % (column_tiles * self.k_groups) != 0
            if reload_b:
                _copy_weight(
                    resident_b,
                    weight,
                    self.columns,
                    self.group_k,
                    column_tile,
                    group,
                    self.nz,
                )
        reload_a = True
        if dsl.const_expr(self.resident_a):
            if dsl.const_expr(self.split_m):
                reload_a = column_tile == 0
            elif dsl.const_expr(not single_task):
                previous = max(task - step, 0)
                previous_row = previous // (column_tiles * self.k_groups)
                previous_group = previous // self.n_groups % self.k_groups
                reload_a = (
                    task == begin or row_tile != previous_row or group != previous_group
                )
            if reload_a:
                _copy(
                    resident_a[:valid_rows, None],
                    tile_slice(x, (self.rows, self.group_k), (row_tile, group)),
                )
        activation_scale_tile = None
        if dsl.const_expr(self.mode == 1):
            scale_source = tile_slice(
                descale_activation,
                dsl.make_tiler(
                    (self.rows, self.group_k // 64, 2), alignment=(self.rows, 2, 2)
                ),
                (row_tile, group, 0),
            )
            if dsl.const_expr(self.resident_a):
                activation_scale_tile = resident_scales[:valid_rows, None]
                if reload_a:
                    _copy(activation_scale_tile, scale_source, plan="mx_scale_and")
            else:
                _copy(
                    activation_scales.next_write()[:valid_rows, None],
                    scale_source,
                    plan="mx_scale_and",
                )
                activation_scale_tile = activation_scales.next_read()[:valid_rows, None]
            if reload_b:
                # All KR routes use the same original E8M0 scales.
                if dsl.const_expr(self.kr_routed):
                    weight_scales.load(
                        descale_weight, KV_ELEMENTS // self.columns, group
                    )
                else:
                    weight_scales.load(descale_weight, column_tile, group)
        loads = self.group_k // self.load_k
        inner_tiles = self.load_k // self.panel_k
        for load in range(loads + 1):
            if load < loads:
                if dsl.const_expr(not self.resident_a):
                    _copy(
                        activation_l1.next_write()[:valid_rows, None],
                        tile_slice(
                            x,
                            (self.rows, self.load_k),
                            (row_tile, group * loads + load),
                        ),
                    )
                if dsl.const_expr(not self.resident_b):
                    _copy_weight(
                        weight_l1.next_write(),
                        weight,
                        self.columns,
                        self.load_k,
                        column_tile,
                        group * loads + load,
                        self.nz,
                    )
            if load > 0:
                if dsl.const_expr(self.resident_a):
                    a_load = resident_a_read
                else:
                    a_load = activation_l1.next_read()
                    if dsl.const_expr(self.mode == 2):
                        a_load = _hif8_l1(a_load, self.rows, self.load_k)
                if dsl.const_expr(self.resident_b):
                    b_load = resident_b_read
                else:
                    b_load = _weight_for_cube(
                        weight_l1.next_read(),
                        self.columns,
                        self.load_k,
                        self.nz,
                        self.mode == 2,
                    )
                for inner in dsl.range_constexpr(inner_tiles):
                    kt = (load - 1) * inner_tiles + inner
                    if dsl.const_expr(self.resident_a):
                        activation_panel = tile_slice(
                            a_load, (self.rows, self.panel_k), (0, kt)
                        )
                    elif dsl.const_expr(inner_tiles > 1):
                        activation_panel = tile_slice(
                            a_load, (self.rows, self.panel_k), (0, inner)
                        )
                    else:
                        activation_panel = a_load
                    if dsl.const_expr(self.resident_b):
                        weight_panel = tile_slice(
                            b_load, (self.columns, self.panel_k), (0, kt)
                        )
                    elif dsl.const_expr(inner_tiles > 1):
                        weight_panel = tile_slice(
                            b_load, (self.columns, self.panel_k), (0, inner)
                        )
                    else:
                        weight_panel = b_load
                    a_dest = activation_l0.next_write()[:valid_rows, None]
                    if dsl.const_expr(self.mode == 1):
                        _copy(
                            a_dest,
                            activation_panel[:valid_rows, : self.panel_k],
                            mx_scale=tile_slice(
                                activation_scale_tile,
                                (self.rows, self.panel_k // MX_GROUP_ELEMENTS),
                                (0, kt),
                            ),
                        )
                        _copy(
                            weight_l0.next_write(),
                            weight_panel,
                            mx_scale=tile_slice(
                                weight_scales.tile,
                                (self.panel_k // MX_GROUP_ELEMENTS, self.columns),
                                (kt, 0),
                            ),
                        )
                    else:
                        _copy(a_dest, activation_panel[:valid_rows, None])
                        _copy(weight_l0.next_write(), weight_panel)
                    matmul(
                        result_l0.next_write() if dsl.const_expr(self.kr_only) else acc,
                        activation_l0.next_read(),
                        weight_l0.next_read(),
                        init=True if dsl.const_expr(self.kr_only) else kt == 0,
                        mx_mode=self.mode == 1,
                    )
                    if dsl.const_expr(self.kr_only):
                        # Store the partials in route-major order.
                        part = group * (self.group_k // self.panel_k) + kt
                        if dsl.const_expr(self.kr_routed):
                            part = column_tile * (self.reduction // self.panel_k) + part
                        dest = tile_slice(
                            output, (self.rows, self.columns), (row_tile, part)
                        )
                        _copy(dest, result_l0.next_read())
        if dsl.const_expr(not self.kr_only):
            dest = tile_slice(
                output,
                (self.rows, self.columns),
                (row_tile, group * column_tiles + column_tile),
            )
            _copy(dest, result_l0.next_read())

    @jit
    def project_grouped_n(self, x, weight, scale_x, scale_w, output):
        columns = self.columns
        group_n = self.group_n
        # A packed (K, O) weight keeps O on the L1 NZ inner axis after permute.
        # Start each L0B load on a 64-element boundary without splitting the L1 group.
        if dsl.const_expr(self.nz and group_n > columns and columns % 64):
            columns = (columns + 63) // 64 * 64
        panel_k = self.panel_k
        panels = self.reduction // panel_k
        fp8 = dtypes.float8_e4m3fn
        a_l1 = _ring_buffer(
            MemLoc.L1, (self.rows, panel_k), fp8, depth=2, data_format="nz"
        )
        b_l1 = _ring_buffer(
            MemLoc.L1,
            _weight_l1_shape(group_n, panel_k, self.nz),
            fp8,
            depth=2,
            data_format="nz",
        )
        a_l0 = _ring_buffer(
            MemLoc.L0A, (self.rows, panel_k), fp8, depth=2, data_format="nz"
        )
        b_l0 = _ring_buffer(
            MemLoc.L0B, (columns, panel_k), fp8, depth=2, data_format="nz"
        )
        acc = _buffer(MemLoc.L0C, (self.rows, group_n), dtypes.float32)
        a_scales = _ring_buffer(
            MemLoc.L1,
            (self.rows, self.reduction // MX_GROUP_ELEMENTS),
            dtypes.float8_e8m0,
            depth=1,
            data_format="zn",
        )
        b_scales = _MxWeightScales(
            self.width, self.reduction, self.reduction, group_n, self.nz
        )
        rows = x.shape[0]
        begin, end, step = _task_range(rows, 1, True, self.split_m)
        for row_tile in range(begin, end, step):
            valid = min(self.rows, rows - row_tile * self.rows)
            _copy(
                a_scales.next_write()[:valid, None],
                tile_slice(
                    scale_x,
                    dsl.make_tiler(
                        (self.rows, self.reduction // 64, 2),
                        alignment=(self.rows, 2, 2),
                    ),
                    (row_tile, 0, 0),
                ),
                plan="mx_scale_and",
            )
            scale_tile = a_scales.next_read()[:valid, None]
            for n in range(self.width // group_n):
                b_scales.load(scale_w, n, 0)
                for kt in range(panels + 1):
                    if kt < panels:
                        _copy(
                            a_l1.next_write()[:valid, None],
                            tile_slice(x, (self.rows, panel_k), (row_tile, kt)),
                        )
                        _copy_weight(
                            b_l1.next_write(), weight, group_n, panel_k, n, kt, self.nz
                        )
                    if kt > 0:
                        _copy(
                            a_l0.next_write()[:valid, None],
                            a_l1.next_read()[:valid, None],
                            mx_scale=tile_slice(
                                scale_tile,
                                (self.rows, panel_k // MX_GROUP_ELEMENTS),
                                (0, kt - 1),
                            ),
                        )
                        a_panel = a_l0.next_read()
                        b_panel = _weight_for_cube(
                            b_l1.next_read(), group_n, panel_k, self.nz, False
                        )
                        for part in dsl.range_constexpr(
                            (group_n + columns - 1) // columns
                        ):
                            # tile_slice clips the weight, scales and L0C to the same N tail.
                            # Give the tail a matching compact layout in its existing L0B slot.
                            b_dest = b_l0.next_write()
                            if dsl.const_expr(part == group_n // columns):
                                b_dest = _view(
                                    b_dest,
                                    shape=(group_n % columns, panel_k),
                                    data_format="nz",
                                )
                            _copy(
                                b_dest,
                                tile_slice(b_panel, (columns, panel_k), (part, 0)),
                                mx_scale=tile_slice(
                                    b_scales.tile,
                                    (panel_k // MX_GROUP_ELEMENTS, columns),
                                    (kt - 1, part),
                                ),
                            )
                            b_read = b_l0.next_read()
                            if dsl.const_expr(part == group_n // columns):
                                b_read = _view(
                                    b_read,
                                    shape=(group_n % columns, panel_k),
                                    data_format="nz",
                                )
                            matmul(
                                tile_slice(acc, (self.rows, columns), (0, part)),
                                a_panel,
                                b_read,
                                init=kt == 1,
                                mx_mode=True,
                            )
                _copy(tile_slice(output, (self.rows, group_n), (row_tile, n)), acc)


@jit
def _absorb_query(
    q_nope: Tensor,
    wkb: Tensor,
    q: Tensor,
    tile_k: int,
    columns: int,
    weight_l2_ctl: int,
    split_m=False,
    tile_rows=PROJECTION_ROWS,
):
    # Preserve the existing K panel and task ownership. Both BF16 B slots
    # must fit L0B: K64 permits N256, while K128 permits only N128.
    inner_n = min(columns, ARCH92_L0B_BYTES // (2 * tile_k * BF16_BYTES))
    stripes = KV_ELEMENTS // columns
    heads = wkb.shape[0]
    reduction = wkb.shape[1]
    rows = q_nope.shape[0] // heads
    a_l1 = _ring_buffer(MemLoc.L1, (tile_rows, reduction), dtypes.bfloat16, depth=2)
    # The full K extent of a split-N stripe fits L1. Load it in one DMA
    # while keeping the original MMAD K-panel size and accumulation order.
    l1_bytes = (tile_rows + columns) * reduction * BF16_BYTES
    b_depth = 2 if dsl.const_expr(2 * l1_bytes <= 512 * 1024) else 1
    b_l1 = _ring_buffer(MemLoc.L1, (reduction, columns), dtypes.bfloat16, depth=b_depth)
    a_l0 = _ring_buffer(MemLoc.L0A, (tile_rows, tile_k), dtypes.bfloat16, depth=2)
    b_l0 = _ring_buffer(
        MemLoc.L0B, (tile_k, inner_n), dtypes.bfloat16, depth=2, data_format="zn"
    )
    c_l0 = _ring_buffer(
        MemLoc.L0C,
        (tile_rows, columns),
        dtypes.float32,
        depth=1 if tile_rows >= 64 else 2,
    )
    input_heads = q_nope.view((rows, heads, reduction)).permute(1, 0, 2)
    output_heads = q.view((rows, heads, q.shape[1])).permute(1, 0, 2)
    begin, end, step = _task_range(rows, heads * stripes, True, split_m, tile_rows)
    for task in range(begin, end, step):
        row_tile = task // (heads * stripes)
        head = task // stripes % heads
        stripe = 0 if dsl.const_expr(stripes == 1) else task % stripes
        head_weight = wkb[head, None, None].view((reduction, KV_ELEMENTS))
        head_output = output_heads[head, None, 0:KV_ELEMENTS]
        valid = min(tile_rows, rows - row_tile * tile_rows)
        _copy(
            a_l1.next_write()[:valid, None],
            tile_slice(
                input_heads[head, None, None], (tile_rows, reduction), (row_tile, 0)
            ),
        )
        _copy(
            b_l1.next_write(),
            tile_slice(head_weight, (reduction, columns), (0, stripe)),
            l2_cache_ctl=weight_l2_ctl,
        )
        inputs = a_l1.next_read()
        weights = b_l1.next_read()
        acc = c_l0.next_write()
        for kt in dsl.range_constexpr(reduction // tile_k):
            _copy(a_l0.next_write(), tile_slice(inputs, (tile_rows, tile_k), (0, kt)))
            activation = a_l0.next_read()
            # Reuse one L0A panel across all N subtiles owned by this core.
            for n_tile in dsl.range_constexpr(columns // inner_n):
                _copy(
                    b_l0.next_write(),
                    tile_slice(weights, (tile_k, inner_n), (kt, n_tile)),
                    transpose=True,
                )
                matmul(
                    tile_slice(acc, (tile_rows, inner_n), (0, n_tile)),
                    activation,
                    b_l0.next_read(),
                    init=kt == 0,
                )
        _copy(
            tile_slice(head_output, (tile_rows, columns), (row_tile, stripe)),
            c_l0.next_read(),
        )


class _ProjectionRows:
    """Gather a logical row section and sum K partials before its first cast or descale."""

    def __init__(self, width, projection_width, k_groups, column_tile, kr_width=0):
        self.packed_width = k_groups * width + kr_width if kr_width else 0
        self.width = width
        self.projection_width = projection_width
        self.k_groups = k_groups
        self.column_tile = column_tile
        self.inputs = _ring_buffer(
            MemLoc.UB,
            (1, self.packed_width) if self.packed_width else (k_groups, width),
            dtypes.float32,
            depth=2,
        )
        if k_groups > 1:
            self.sums = _ring_buffer(MemLoc.UB, (1, width), dtypes.float32, depth=2)

    @jit
    def read(self, source, row, head=0):
        partials = self.load_partials(source, row, head)
        return self.sum_partials(partials)

    @jit
    def load_partials(self, source, row, head=0):
        if dsl.const_expr(self.packed_width):
            _copy(
                self.inputs.next_write(),
                tile_slice(source, (1, self.packed_width), (row, 0)),
            )
            return self.inputs.next_read()
        grouped = source.view((source.shape[0] * self.k_groups, self.projection_width))
        _copy(
            self.inputs.next_write(),
            tile_slice(
                grouped, (self.k_groups, self.width), (row, self.column_tile + head)
            ),
        )
        return self.inputs.next_read()

    @jit
    def sum_partials(self, partials):
        if dsl.const_expr(self.k_groups > 1):
            summed = self.sums.next_write()
            with vf(mode="simd"):
                mask = rr.full_mask()
                for offset in range(0, self.width, VECTOR_FLOAT_ELEMENTS):
                    value = rr.vadd(
                        rr.vload(partials, offset),
                        rr.vload(partials, self.width + offset),
                        mask=mask,
                    )
                    for pair in dsl.range_constexpr(1, self.k_groups // 2):
                        second = rr.vadd(
                            rr.vload(partials, (2 * pair) * self.width + offset),
                            rr.vload(partials, (2 * pair + 1) * self.width + offset),
                            mask=mask,
                        )
                        value = rr.vadd(value, second, mask=mask)
                    if dsl.const_expr(self.k_groups % 2):
                        tail = rr.vload(
                            partials, (self.k_groups - 1) * self.width + offset
                        )
                        value = rr.vadd(value, tail, mask=mask)
                    rr.vstore(summed, offset, value, mask)
                rr.vmem_bar("vst_vld")
            values = self.sums.next_read()
        else:
            values = partials
        return values


@jit
def _rms_denominator(values, width, weight_scales, activation_scale, norm_eps, mask):
    rr.vmem_bar("vst_vld")
    squared_sum = rr.vdups(0.0, dtypes.float32, mask=mask)
    scaled_sum = squared_sum
    for offset in range(0, width, VECTOR_FLOAT_ELEMENTS):
        value = rr.vload(values, offset)
        if dsl.const_expr(weight_scales is not None):
            value = rr.vmul(value, rr.vload(weight_scales, offset), mask=mask)
            value = rr.vmuls(value, activation_scale, mask=mask)
            rr.vstore(values, offset, value, mask)
        sum_of_squares = rr.vreduce_sum(rr.vmul(value, value, mask=mask), mask=mask)
        squared_sum = rr.vadd(squared_sum, sum_of_squares, mask=mask)
        small = rr.vmuls(value, RMS_DOWN, mask=mask)
        scaled_sum = rr.vadd(
            scaled_sum,
            rr.vreduce_sum(rr.vmul(small, small, mask=mask), mask=mask),
            mask=mask,
        )
    # Preserve the ordinary reduction for tiny rows. Select the safe sum
    # before Div so both paths still share one precise division and sqrt.
    total = rr.vdup(squared_sum, mask=mask)
    eps = rr.vdups(norm_eps, dtypes.float32, mask=mask)
    large = rr.vgts(rr.vmax(total, eps, mask=mask), FP32_NORMAL_RECIP, mask=mask)
    total = rr.vselect(rr.vdup(scaled_sum, mask=mask), total, cond_mask=large)
    scaled_eps = rr.vmuls(rr.vmuls(eps, RMS_DOWN, mask=mask), RMS_DOWN, mask=mask)
    mean_square = rr.vdiv(
        total,
        rr.vdups(float(width), dtypes.float32, mask=mask),
        mask=mask,
        precision_mode=True,
    )
    root = rr.vsqrt(
        rr.vadd(mean_square, rr.vselect(scaled_eps, eps, cond_mask=large), mask=mask),
        mask=mask,
    )
    denominator = rr.vselect(rr.vmuls(root, RMS_UP, mask=mask), root, cond_mask=large)
    if dsl.const_expr(weight_scales is not None):
        rr.vmem_bar("vst_vld")
    return denominator


@jit
def _normalized_vector(values, weights, offset, denominator, scale, mask):
    value = rr.vdiv(
        rr.vload(values, offset), denominator, mask=mask, precision_mode=True
    )
    value = rr.vmul(value, rr.vload(weights, offset), mask=mask)
    return rr.vmuls(value, scale, mask=mask)


@jit
def _store_normalized_vector(
    values, weights, normalized, offset, denominator, scale, mask
):
    value = _normalized_vector(values, weights, offset, denominator, scale, mask)
    rr.vstore(normalized, offset, value, mask)
    return value


@jit
def _store_mx_qr_exponent(exponents, scale_bytes, group, group_mask, mask):
    field = rr.vdup(rr.vreduce_max(exponents, mask=group_mask), mask=mask)
    raw = rr.vmaxs(rr.vadds(field, -E4M3_EXPONENT_HEADROOM, mask=mask), 0, mask=mask)
    rr.vstore_first(scale_bytes, group, rr.vreinterpret_lanes(raw, dtypes.uint8))
    return field, raw


@jit
def _encode_mx_qr_group(value, payload, scale_bytes, group, mask, group_masks=None):
    value = _bf16_sat_input(value, mask)
    rounded = rr.vcast(
        value,
        dtypes.bfloat16,
        mask=mask,
        rounding=RoundingMode.RNA,
        reg_layout=RegLayout.ZERO,
    )
    value = rr.vcast(rounded, dtypes.float32, mask=mask)
    bits = rr.vreinterpret(value, dtypes.uint32)
    # The local SAT cast above maps NaN to zero and infinities to finite BF16.
    # A finite BF16 exponent is in [0, 254]; all scale arithmetic is integral.
    exponents = rr.vreinterpret(
        rr.vbitwise_and(
            rr.vshr(bits, FP32_EXPONENT_SHIFT, mask=mask),
            rr.vdups(FP32_EXPONENT_MASK, dtypes.uint32, mask=mask),
            mask=mask,
        ),
        dtypes.int32,
    )
    if dsl.const_expr(group_masks is None):
        field, raw = _store_mx_qr_exponent(exponents, scale_bytes, group, mask, mask)
    else:
        low, high = group_masks
        low_field, low_raw = _store_mx_qr_exponent(
            exponents, scale_bytes, group, low, mask
        )
        high_field, high_raw = _store_mx_qr_exponent(
            exponents, scale_bytes, group + 1, high, mask
        )
        # Keep the two MX32 scales independent and encode the original 64 lanes together.
        field = rr.vselect(low_field, high_field, cond_mask=low)
        raw = rr.vselect(low_raw, high_raw, cond_mask=low)
    inverse_field = rr.vsub(rr.vdups(254, dtypes.int32, mask=mask), raw, mask=mask)
    inverse = rr.vreinterpret(
        rr.vshl(
            rr.vreinterpret(inverse_field, dtypes.uint32),
            FP32_EXPONENT_SHIFT,
            mask=mask,
        ),
        dtypes.float32,
    )
    inverse = rr.vselect(
        rr.vdups(0.0, dtypes.float32, mask=mask),
        inverse,
        cond_mask=rr.veqs(field, 0, mask=mask),
    )
    quant_value = rr.vmul(value, inverse, mask=mask)
    if dsl.const_expr(group_masks is not None):
        # Finite BF16 times a power of two (or zero) has magnitude <= 510.
        # Rounding back to BF16 can only affect tiny values that already
        # round to signed zero in E4M3. Keep the local saturation at 448.
        encoded = _quantize_cast(quant_value, mask, False, mx_group=True)
    else:
        rounded = rr.vcast(
            quant_value,
            dtypes.bfloat16,
            mask=mask,
            rounding=RoundingMode.RN,
            reg_layout=RegLayout.ZERO,
        )
        encoded = _quantize_cast(
            rr.vcast(rounded, dtypes.float32, mask=mask), mask, False, mx_group=True
        )
    rr.vstore_pack(
        payload,
        group * MX_GROUP_ELEMENTS,
        encoded,
        mask,
        pack_mode=rr.PackMode.B32_TO_B8,
    )


class _Normalize:
    def __init__(
        self,
        width,
        w_qr_quant_mode,
        projection_width,
        k_groups,
        split_m,
        paired_mx_groups=False,
    ):
        self.width = width
        self.projection_width = projection_width
        self.k_groups = k_groups
        self.split_m = split_m
        self.w_qr_quant_mode = w_qr_quant_mode
        self.paired_mx_groups = paired_mx_groups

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
        summary=None,
        row_summaries=None,
        worker_record=None,
    ):
        input_rows = _ProjectionRows(
            self.width, self.projection_width, self.k_groups, 0
        )
        output_rows = None
        if dsl.const_expr(summary is None):
            output_rows = _ring_buffer(
                MemLoc.UB, (1, self.width), dtypes.float32, depth=2
            )
        stats_rows = None
        if dsl.const_expr(row_summaries is not None):
            stats_rows = _ring_buffer(
                MemLoc.UB, (1, MAXIMUM_PARTIAL_ELEMENTS), dtypes.float32, depth=2
            )
        lanes = summary
        if dsl.const_expr(worker_record is not None):
            lanes = _buffer(MemLoc.UB, (2 * VECTOR_FLOAT_ELEMENTS,), dtypes.float32)
            with vf(mode="simd"):
                mask = rr.full_mask()
                initial_zero = rr.vdups(0.0, dtypes.float32, mask=mask)
                rr.vstore(lanes, 0, initial_zero, mask)
                rr.vstore(lanes, VECTOR_FLOAT_ELEMENTS, initial_zero, mask)
        norm_weight_buffer = _buffer(MemLoc.UB, (1, self.width), dtypes.float32)
        weight_scale_buf = None
        activation_scale = 1.0
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            weight_scale_buf = _buffer(MemLoc.UB, (1, self.width), dtypes.float32)
            activation_scale = descale_activation[0]
        if dsl.const_expr(summary is not None):
            begin, end, step = 0, projection_fp32.shape[0], 1
        else:
            begin, end, step = _task_range(
                normalized_fp32.shape[0], 1, False, self.split_m
            )
        if begin < end:
            _copy(norm_weight_buffer, norm_weight)
            if dsl.const_expr(self.w_qr_quant_mode == 2):
                _copy(
                    weight_scale_buf,
                    tile_slice(descale_weight, (1, self.width), (0, 0)),
                )
        for row in range(begin, end, step):
            values = input_rows.read(projection_fp32, row)
            if dsl.const_expr(summary is not None):
                normalized = tile_slice(normalized_fp32, (1, self.width), (row, 0))
            else:
                normalized = output_rows.next_write()
            stats = None
            if dsl.const_expr(row_summaries is not None):
                stats = stats_rows.next_write()
            with vf(mode="simd"):
                mask = rr.full_mask()
                denominator = _rms_denominator(
                    values,
                    self.width,
                    weight_scale_buf,
                    activation_scale,
                    norm_eps,
                    mask,
                )
                if dsl.const_expr(lanes is not None or row_summaries is not None):
                    zero = rr.vdups(0.0, dtypes.float32, mask=mask)
                    one = rr.vdups(1.0, dtypes.float32, mask=mask)
                    maximum = zero
                    has_nan = zero
                    if dsl.const_expr(lanes is not None):
                        if dsl.const_expr(worker_record is not None):
                            rr.vmem_bar("vst_vld")
                        maximum = rr.vload(lanes, 0)
                        has_nan = rr.vload(lanes, VECTOR_FLOAT_ELEMENTS)
                    for offset in range(0, self.width, VECTOR_FLOAT_ELEMENTS):
                        value = _store_normalized_vector(
                            values,
                            norm_weight_buffer,
                            normalized,
                            offset,
                            denominator,
                            post_norm_scale,
                            mask,
                        )
                        maximum = rr.vmax(maximum, rr.vabs(value, mask=mask), mask=mask)
                        has_nan = rr.vmax(
                            has_nan,
                            rr.vselect(
                                one, zero, cond_mask=rr.vne(value, value, mask=mask)
                            ),
                            mask=mask,
                        )
                    if dsl.const_expr(lanes is not None):
                        rr.vstore(lanes, 0, maximum, mask)
                        rr.vstore(lanes, VECTOR_FLOAT_ELEMENTS, has_nan, mask)
                    else:
                        _pack_maximum_record(maximum, has_nan, stats, mask)
                else:
                    for offset in range(0, self.width, VECTOR_FLOAT_ELEMENTS):
                        _store_normalized_vector(
                            values,
                            norm_weight_buffer,
                            normalized,
                            offset,
                            denominator,
                            post_norm_scale,
                            mask,
                        )
            if dsl.const_expr(summary is None):
                _copy(
                    tile_slice(normalized_fp32, (1, self.width), (row, 0)),
                    output_rows.next_read(),
                )
            if dsl.const_expr(row_summaries is not None):
                _copy(
                    tile_slice(row_summaries, (1, MAXIMUM_PARTIAL_ELEMENTS), (row, 0)),
                    stats_rows.next_read(),
                )
        if dsl.const_expr(worker_record is not None):
            # Each worker owns its rows and publishes their maximum only after the last row.
            record = _buffer(MemLoc.UB, (1, MAXIMUM_PARTIAL_ELEMENTS), dtypes.float32)
            _store_maximum_record(lanes, record)
            _copy(worker_record, record)

    @jit
    def run_hif_resident(
        self,
        projection,
        gamma,
        descale_x,
        descale_wqa,
        qr,
        descale_qr,
        norm_eps,
        qr_scale,
    ):
        # A single Vector owns all rows, including NaN propagation and the per-tensor scale.
        if get_block_idx() == 0:
            values = _buffer(
                MemLoc.UB, (HIF_QR_RESIDENT_ROWS, self.width), dtypes.float32
            )
            summary = _buffer(MemLoc.UB, (2 * VECTOR_FLOAT_ELEMENTS,), dtypes.float32)
            with vf(mode="simd"):
                mask = rr.full_mask()
                zero = rr.vdups(0.0, dtypes.float32, mask=mask)
                rr.vstore(summary, 0, zero, mask)
                rr.vstore(summary, VECTOR_FLOAT_ELEMENTS, zero, mask)
            self.run(
                projection,
                gamma,
                descale_x,
                descale_wqa,
                values,
                norm_eps,
                qr_scale,
                summary,
            )
            scale = _buffer(MemLoc.UB, (1,), dtypes.float32)
            with vf(mode="simd"):
                mask = rr.full_mask()
                rr.vmem_bar("vst_vld")
                amax = rr.vdup(
                    rr.vreduce_max(rr.vload(summary, 0), mask=mask), mask=mask
                )
                nan_flag = rr.vdup(
                    rr.vreduce_max(rr.vload(summary, VECTOR_FLOAT_ELEMENTS), mask=mask),
                    mask=mask,
                )
                result = _dynamic_descale(amax, mask, True)
                nan = rr.vreinterpret(
                    rr.vdups(2143289344, dtypes.uint32, mask=mask), dtypes.float32
                )
                rr.vstore_first(
                    scale,
                    0,
                    rr.vselect(
                        nan, result, cond_mask=rr.vgts(nan_flag, 0.0, mask=mask)
                    ),
                )
            _copy(descale_qr, scale)
            encoder = _Hif8Quantize(self.width)
            payloads = _ring_buffer(MemLoc.UB, (1, self.width), dtypes.uint8, depth=2)
            for row in range(projection.shape[0]):
                encoder.encode_row(
                    tile_slice(values, (1, self.width), (row, 0)),
                    payloads.next_write(),
                    scale,
                    self.width,
                )
                _copy(tile_slice(qr, (1, self.width), (row, 0)), payloads.next_read())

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
        group_count = self.width // MX_GROUP_ELEMENTS
        input_rows = _ProjectionRows(
            self.width, self.projection_width, self.k_groups, 0
        )
        output_rows = _ring_buffer(
            MemLoc.UB, (1, self.width), dtypes.float8_e4m3fn, depth=2
        )
        scales = _ring_buffer(MemLoc.UB, (1, group_count), dtypes.float8_e8m0, depth=2)
        norm_weight_buffer = _buffer(MemLoc.UB, (1, self.width), dtypes.float32)
        begin, end, step = _task_range(qr.shape[0], 1, False, self.split_m)
        if begin < end:
            _copy(norm_weight_buffer, norm_weight)
        for row in range(begin, end, step):
            values = input_rows.read(projection_fp32, row)
            payload = output_rows.next_write()
            scale_bytes = _view(scales.next_write(), dtype=dtypes.uint8)
            with vf(mode="simd"):
                mask = rr.full_mask()
                rr.vmem_bar("vst_vld")
                squared_sum = rr.vdups(0.0, dtypes.float32, mask=mask)
                for offset in range(0, self.width, VECTOR_FLOAT_ELEMENTS):
                    value = rr.vload(values, offset)
                    squared_sum = rr.vadd(
                        squared_sum,
                        rr.vreduce_sum(rr.vmul(value, value, mask=mask), mask=mask),
                        mask=mask,
                    )
                total = rr.vdup(squared_sum, mask=mask)
                mean_square = rr.vdiv(
                    total,
                    rr.vdups(float(self.width), dtypes.float32, mask=mask),
                    mask=mask,
                    precision_mode=True,
                )
                denominator = rr.vsqrt(
                    rr.vadds(mean_square, norm_eps, mask=mask), mask=mask
                )
                half = rr.update_mask(MX_GROUP_ELEMENTS, elem_bits=32)[0]
                if dsl.const_expr(self.paired_mx_groups):
                    upper = rr.vgts(
                        rr.varange(0, dtypes.int32), MX_GROUP_ELEMENTS - 1, mask=mask
                    )
                    group_masks = (half, upper)
                    upper_indices = None
                else:
                    group_masks = None
                    upper_indices = rr.vreinterpret(
                        rr.varange(MX_GROUP_ELEMENTS, dtypes.int32), dtypes.uint32
                    )
                for offset in range(0, self.width, VECTOR_FLOAT_ELEMENTS):
                    value = _normalized_vector(
                        values,
                        norm_weight_buffer,
                        offset,
                        denominator,
                        post_norm_scale,
                        mask,
                    )
                    group = offset // MX_GROUP_ELEMENTS
                    if dsl.const_expr(self.paired_mx_groups):
                        _encode_mx_qr_group(
                            value, payload, scale_bytes, group, mask, group_masks
                        )
                    else:
                        _encode_mx_qr_group(value, payload, scale_bytes, group, half)
                        _encode_mx_qr_group(
                            rr.vgather_reg(value, upper_indices),
                            payload,
                            scale_bytes,
                            group + 1,
                            half,
                        )
            _copy(tile_slice(qr, (1, self.width), (row, 0)), output_rows.next_read())
            _copy(
                tile_slice(descale_qr, (1, group_count), (row, 0)), scales.next_read()
            )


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


@jit
def _pack_maximum_record(maximum, has_nan, record, mask):
    lanes = rr.varange(0, dtypes.int32)
    maximum = rr.vdup(rr.vreduce_max(maximum, mask=mask), mask=mask)
    has_nan = rr.vdup(rr.vreduce_max(has_nan, mask=mask), mask=mask)
    zero = rr.vdups(0.0, dtypes.float32, mask=mask)
    packed = rr.vselect(maximum, zero, cond_mask=rr.veqs(lanes, 0, mask=mask))
    packed = rr.vselect(has_nan, packed, cond_mask=rr.veqs(lanes, 1, mask=mask))
    rr.vstore(
        record, 0, packed, rr.update_mask(MAXIMUM_PARTIAL_ELEMENTS, elem_bits=32)[0]
    )


@jit
def _store_maximum_record(lanes, record):
    with vf(mode="simd"):
        mask = rr.full_mask()
        rr.vmem_bar("vst_vld")
        _pack_maximum_record(
            rr.vload(lanes, 0), rr.vload(lanes, VECTOR_FLOAT_ELEMENTS), record, mask
        )


class _GlobalMaximum:
    def __init__(self, storage=None):
        self.storage = storage if storage is not None else _Float32Storage()

    @jit
    def collect_summaries(
        self, source_values: Tensor, scratch_fp32: Tensor, partial_capacity: int
    ):
        # Both RMSNorm and the BF16 Q producer use 32-byte [amax, NaN, ...] records.
        rows = source_values.shape[0]
        workers = min(get_block_num(), min(rows, partial_capacity))
        worker = get_block_idx()
        records = _buffer(MemLoc.UB, (64, MAXIMUM_PARTIAL_ELEMENTS), dtypes.float32)
        local = _buffer(MemLoc.UB, (1, MAXIMUM_PARTIAL_ELEMENTS), dtypes.float32)
        if worker < workers:
            with vf(mode="simd"):
                mask = rr.update_mask(MAXIMUM_PARTIAL_ELEMENTS, elem_bits=32)[0]
                rr.vstore(local, 0, rr.vdups(0.0, dtypes.float32, mask=mask), mask)
            begin = rows * worker // workers
            end = rows * (worker + 1) // workers
            for first in range(begin, end, 64):
                count = min(end - first, 64)
                _copy(records[:count, None], source_values[first : first + count, None])
                with vf(mode="simd"):
                    mask = rr.full_mask()
                    rr.vmem_bar("vst_vld")
                    maximum = rr.vload_broadcast(local, 0)
                    nan_flag = rr.vload_broadcast(local, 1)
                    for row in range(count):
                        maximum = rr.vmax(
                            maximum,
                            rr.vload_broadcast(records, row * MAXIMUM_PARTIAL_ELEMENTS),
                            mask=mask,
                        )
                        nan_flag = rr.vmax(
                            nan_flag,
                            rr.vload_broadcast(
                                records, row * MAXIMUM_PARTIAL_ELEMENTS + 1
                            ),
                            mask=mask,
                        )
                    rr.vstore_first(local, 0, maximum)
                    rr.vstore_first(local, 1, nan_flag)
            partials = scratch_fp32.view(
                (
                    scratch_fp32.shape[0]
                    * scratch_fp32.shape[1]
                    // MAXIMUM_PARTIAL_ELEMENTS,
                    MAXIMUM_PARTIAL_ELEMENTS,
                )
            )
            _copy(
                tile_slice(partials, (1, MAXIMUM_PARTIAL_ELEMENTS), (worker, 0)), local
            )
        return workers

    @jit
    def write_partials(self, source_values, scratch_fp32, partial_count, width):
        worker = get_block_idx()
        partials = scratch_fp32.view(
            (
                scratch_fp32.shape[0]
                * scratch_fp32.shape[1]
                // MAXIMUM_PARTIAL_ELEMENTS,
                MAXIMUM_PARTIAL_ELEMENTS,
            )
        )
        input_rows = _ring_buffer(MemLoc.UB, (1, width), self.storage.dtype, depth=2)
        reduction = _buffer(MemLoc.UB, (2 * VECTOR_FLOAT_ELEMENTS,), dtypes.float32)
        partial = _buffer(MemLoc.UB, (1, MAXIMUM_PARTIAL_ELEMENTS), dtypes.float32)
        if worker < partial_count:
            with vf(mode="simd"):
                init_mask = rr.full_mask()
                init_zero = rr.vdups(0.0, dtypes.float32, mask=init_mask)
                rr.vstore(reduction, 0, init_zero, init_mask)
                rr.vstore(reduction, VECTOR_FLOAT_ELEMENTS, init_zero, init_mask)
            for row in range(worker, source_values.shape[0], partial_count):
                _copy(
                    input_rows.next_write(),
                    tile_slice(source_values, (1, width), (row, 0)),
                )
                values = input_rows.next_read()
                with vf(mode="simd"):
                    row_mask = rr.full_mask()
                    rr.vmem_bar("vst_vld")
                    row_maximum = rr.vload(reduction, 0)
                    row_nan = rr.vload(reduction, VECTOR_FLOAT_ELEMENTS)
                    row_one = rr.vdups(1.0, dtypes.float32, mask=row_mask)
                    row_zero = rr.vdups(0.0, dtypes.float32, mask=row_mask)
                    for offset in range(0, width, VECTOR_FLOAT_ELEMENTS):
                        row_value = self.storage.load(values, offset)
                        row_maximum = rr.vmax(
                            row_maximum,
                            rr.vabs(row_value, mask=row_mask),
                            mask=row_mask,
                        )
                        row_nan = rr.vmax(
                            row_nan,
                            rr.vselect(
                                row_one,
                                row_zero,
                                cond_mask=rr.vne(row_value, row_value, mask=row_mask),
                            ),
                            mask=row_mask,
                        )
                    rr.vstore(reduction, 0, row_maximum, row_mask)
                    rr.vstore(reduction, VECTOR_FLOAT_ELEMENTS, row_nan, row_mask)
            _store_maximum_record(reduction, partial)
            _copy(
                tile_slice(partials, (1, MAXIMUM_PARTIAL_ELEMENTS), (worker, 0)),
                partial,
            )

    @jit
    def finish_partials(
        self,
        scratch_fp32: Tensor,
        descale_output: Tensor,
        partial_count: int,
        partial_capacity: int,
    ):
        worker = get_block_idx()
        if worker == 0:
            scalar = _buffer(MemLoc.UB, (1,), dtypes.float32)
            self.reduce_partials(scratch_fp32, scalar, partial_count, partial_capacity)
            _copy(descale_output, scalar)

    @jit
    def reduce_partials(
        self,
        scratch_fp32: Tensor,
        scalar: Tensor,
        partial_count: int,
        partial_capacity: int,
    ):
        partials = scratch_fp32.view(
            (
                scratch_fp32.shape[0]
                * scratch_fp32.shape[1]
                // MAXIMUM_PARTIAL_ELEMENTS,
                MAXIMUM_PARTIAL_ELEMENTS,
            )
        )
        inputs = _buffer(
            MemLoc.UB,
            (partial_count, MAXIMUM_PARTIAL_ELEMENTS),
            dtypes.float32,
            capacity=(partial_capacity, MAXIMUM_PARTIAL_ELEMENTS),
        )
        _copy(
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
            scale = _dynamic_descale(final_maximum, final_mask, True)
            nan_value = rr.vreinterpret(
                rr.vdups(2143289344, dtypes.uint32, mask=final_mask), dtypes.float32
            )
            scale = rr.vselect(
                nan_value, scale, cond_mask=rr.vgts(final_nan, 0.0, mask=final_mask)
            )
            rr.vstore_first(scalar, 0, scale)


class _Hif8Quantize:
    def __init__(
        self,
        width,
        precision_mode=True,
        storage=None,
        use_q_table=False,
        batch_qr=False,
        check_table_work=False,
        prefetch_input=False,
    ):
        self.width = width
        self.precision_mode = precision_mode
        self.storage = storage if storage is not None else _Float32Storage()
        self.use_q_table = use_q_table
        self.batch_qr = batch_qr
        self.check_table_work = check_table_work
        self.prefetch_input = prefetch_input

    @jit
    def encode_resident(self, values, qr, scalar, first, last, batch_rows):
        payloads = _ring_buffer(
            MemLoc.UB, (batch_rows, self.width), dtypes.uint8, depth=2
        )
        tail = 0
        if dsl.const_expr(batch_rows > 1):
            # Each worker retains its own normalized rows starting at UB row 0.
            # Its first GM row can be unaligned to a four-row block.
            owner = qr[first:last, None]
            shape = (batch_rows, self.width)
            groups = (last - first) // batch_rows
            for group in range(groups):
                self.encode_row(
                    tile_slice(values, shape, (group, 0)),
                    payloads.next_write(),
                    scalar,
                    batch_rows * self.width,
                )
                _copy(tile_slice(owner, shape, (group, 0)), payloads.next_read())
            tail = groups * batch_rows
        for row in range(tail, last - first):
            self.encode_row(
                tile_slice(values, (1, self.width), (row, 0)),
                payloads.next_write(),
                scalar,
                self.width,
            )
            source = payloads.next_read()
            if dsl.const_expr(batch_rows > 1):
                source = tile_slice(source, (1, self.width), (0, 0))
            _copy(tile_slice(qr, (1, self.width), (first + row, 0)), source)

    @jit
    def run(
        self, source_values: Tensor, quantized_values: Tensor, descale_output: Tensor
    ):
        scalar = _buffer(MemLoc.UB, (1,), dtypes.float32)
        _copy(scalar, descale_output)
        rows = source_values.shape[0]
        workers = get_block_num()
        grouped = (
            rows % HIF_QR_ENCODE_ROWS == 0 and rows >= 2 * HIF_QR_ENCODE_ROWS * workers
            if dsl.const_expr(self.batch_qr)
            else False
        )
        if grouped:
            # Normalized QR and its byte output are contiguous and share one global scale.
            # Keep at least two batches per worker for the input and output rings.
            shape = (rows // HIF_QR_ENCODE_ROWS, self.width * HIF_QR_ENCODE_ROWS)
            self.run_with_scale(
                source_values.view(shape),
                quantized_values.view(shape),
                scalar,
                self.width * HIF_QR_ENCODE_ROWS,
            )
        elif rows < workers:
            shape = (
                rows * (self.width // VECTOR_FLOAT_ELEMENTS),
                VECTOR_FLOAT_ELEMENTS,
            )
            self.run_with_scale(
                source_values.view(shape),
                quantized_values.view(shape),
                scalar,
                VECTOR_FLOAT_ELEMENTS,
            )
        else:
            self.run_with_scale(source_values, quantized_values, scalar, self.width)

    @jit
    def run_with_scale(
        self, source_values: Tensor, quantized_values: Tensor, scalar: Tensor, width
    ):
        input_rows = _ring_buffer(MemLoc.UB, (1, width), self.storage.dtype, depth=2)
        output_rows = _ring_buffer(MemLoc.UB, (1, width), dtypes.uint8, depth=2)
        worker = get_block_idx()
        worker_count = get_block_num()
        batches = source_values.shape[0]
        table = None
        use_lookup = True
        if dsl.const_expr(self.use_q_table and width % (2 * VECTOR_BF16_ELEMENTS) == 0):
            if dsl.const_expr(self.check_table_work):
                # A small prefill shares one batch grid across the active quota.
                # Charge each worker the cost of generating all 65,536 entries.
                use_lookup = (
                    batches // worker_count * width >= HIF_Q_MIN_LOOKUP_ELEMENTS
                )
            table = _buffer(MemLoc.UB, (HIF_Q_TABLE_BYTES,), dtypes.uint8)
        prefetch = table is not None or self.prefetch_input
        if dsl.const_expr(prefetch):
            if worker < batches:
                _copy(
                    input_rows.next_write(),
                    tile_slice(source_values, (1, width), (worker, 0)),
                )
                if dsl.const_expr(table is not None):
                    if use_lookup:
                        self.encode_row(None, table, scalar, HIF_Q_TABLE_BYTES)
        for row in range(worker, batches, worker_count):
            if dsl.const_expr(not prefetch):
                _copy(
                    input_rows.next_write(),
                    tile_slice(source_values, (1, width), (row, 0)),
                )
            values = input_rows.next_read()
            payload = output_rows.next_write()
            if dsl.const_expr(prefetch):
                next_row = row + worker_count
                if next_row < batches:
                    _copy(
                        input_rows.next_write(),
                        tile_slice(source_values, (1, width), (next_row, 0)),
                    )
            if dsl.const_expr(table is not None):
                if use_lookup:
                    self.lookup_row(values, payload, table, width)
                else:
                    self.encode_row(values, payload, scalar, width)
            else:
                self.encode_row(values, payload, scalar, width)
            _copy(
                tile_slice(quantized_values, (1, width), (row, 0)),
                output_rows.next_read(),
            )

    @jit
    def lookup_row(self, values, payload, table, width):
        with vf(mode="simd"):
            mask16 = rr.full_mask(elem_bits=16)
            mask8 = rr.full_mask(elem_bits=8)
            for offset in range(0, width, 2 * VECTOR_BF16_ELEMENTS):
                first = rr.vreinterpret(rr.vload(values, offset), dtypes.uint16)
                second = rr.vreinterpret(
                    rr.vload(values, offset + VECTOR_BF16_ELEMENTS), dtypes.uint16
                )
                # B8 UB gather places the byte in each even byte lane.
                first_bytes = rr.vgather(table, first, mask=mask16)
                second_bytes = rr.vgather(table, second, mask=mask16)
                packed, _ = rr.vdeinterleave(first_bytes, second_bytes)
                rr.vstore(payload, offset, packed, mask8)

    @jit
    def encode_row(self, values, payload, scalar, width):
        with vf(mode="simd"):
            mask = rr.full_mask()
            rr.vmem_bar("vst_vld")
            scale, gain = _encoding_divisor(rr.vload_broadcast(scalar, 0), mask)
            # Both division modes write +0 to inactive lanes, including for a -0 scale.
            divide_mask = rr.mask_not(rr.veqs(scale, 0.0, mask=mask), exec_mask=mask)
            for offset in range(0, width, VECTOR_FLOAT_ELEMENTS):
                if dsl.const_expr(values is None):
                    # Enumerate the 65536 BF16 encodings in UNPACK2 layout. Keep
                    # the same BF16 conversion, division and RNA cast as direct Q encoding.
                    codes = rr.varange(offset, dtypes.int32)
                    unpacked = rr.vreinterpret_lanes(codes, dtypes.bfloat16)
                    source = rr.vcast(unpacked, dtypes.float32, mask=mask)
                else:
                    source = self.storage.load(values, offset)
                value = rr.vdiv(
                    rr.vmul(source, gain, mask=divide_mask),
                    scale,
                    mask=divide_mask,
                    precision_mode=self.precision_mode,
                )
                encoded = _quantize_cast(value, mask, True)
                rr.vstore_pack(
                    payload,
                    offset,
                    rr.vreinterpret(encoded, dtypes.float8_e4m3fn),
                    mask,
                    pack_mode=rr.PackMode.B32_TO_B8,
                )
            if dsl.const_expr(values is None):
                # Publish the completed LUT once. Every batch gathers from the same read-only table.
                rr.vmem_bar("vst_vld")


@jit
def _bf16_sat_input(value, mask):
    zero = rr.vdups(0.0, dtypes.float32, mask=mask)
    value = rr.vselect(value, zero, cond_mask=rr.veq(value, value, mask=mask))
    return rr.vmins(
        rr.vmaxs(value, -BF16_MAX_VALUE, mask=mask), BF16_MAX_VALUE, mask=mask
    )


@jit
def _store_bf16(value, destination, offset, mask):
    encoded = rr.vcast(
        value,
        dtypes.bfloat16,
        mask=mask,
        rounding=RoundingMode.RN,
        reg_layout=RegLayout.ZERO,
    )
    rr.vstore_pack(destination, offset, encoded, mask, pack_mode=rr.PackMode.B32_TO_B16)


@jit
def _store_rope_part(value, output, offset, mask, cache_sat, quant_mode, cache_scale):
    rounded = rr.vcast(
        value,
        dtypes.bfloat16,
        mask=mask,
        rounding=RoundingMode.RN,
        saturate=cache_sat,
        reg_layout=RegLayout.ZERO,
    )
    if dsl.const_expr(quant_mode in (2, 3)):
        # Cache KR is rounded to BF16 before applying its FP8/HiF8 scale.
        value = rr.vmuls(
            rr.vcast(rounded, dtypes.float32, mask=mask), cache_scale, mask=mask
        )
        encoded = _quantize_cast(value, mask, quant_mode == 3)
        rr.vstore_pack(
            output,
            offset,
            rr.vreinterpret(encoded, dtypes.float8_e4m3fn),
            mask,
            pack_mode=rr.PackMode.B32_TO_B8,
        )
    else:
        rr.vstore_pack(output, offset, rounded, mask, pack_mode=rr.PackMode.B32_TO_B16)


@jit
def _store_rope(
    values,
    rope_sin,
    rope_cos,
    coefficient,
    output,
    offset,
    rope_mode,
    cache_sat=False,
    quant_mode=0,
    cache_scale=1.0,
):
    full = rr.full_mask()
    if dsl.const_expr(rope_mode == 0):
        _store_rope_part(
            values, output, offset, full, cache_sat, quant_mode, cache_scale
        )
    else:
        half = rr.update_mask(VECTOR_FLOAT_ELEMENTS // 2, elem_bits=32)[0]
        upper_idx = None
        if dsl.const_expr(rope_mode == 1):
            first, second = rr.vdeinterleave(values, values)
        else:
            positions = rr.varange(0, dtypes.uint32)
            upper_idx = rr.vadds(positions, VECTOR_FLOAT_ELEMENTS // 2, mask=full)
            first = values
            second = rr.vgather_reg(values, upper_idx)
        sin_values = rr.vcast(
            rr.vload_unpack(rope_sin, coefficient, unpack_mode=rr.UnpackMode.UNPACK2),
            dtypes.float32,
            mask=full,
        )
        cos_values = rr.vcast(
            rr.vload_unpack(rope_cos, coefficient, unpack_mode=rr.UnpackMode.UNPACK2),
            dtypes.float32,
            mask=full,
        )
        if dsl.const_expr(rope_mode == 1):
            # Deinterleaving the row with itself repeats each set of 32 lanes.
            # Each half uses its own coefficients and keeps the original operand order.
            even_product = rr.vmul(
                first, rr.vselect(cos_values, sin_values, cond_mask=half), mask=full
            )
            odd_product = rr.vmul(
                second, rr.vselect(sin_values, cos_values, cond_mask=half), mask=full
            )
            lower = rr.vsub(even_product, odd_product, mask=half)
            upper = rr.vadd(even_product, odd_product, mask=full)
            _store_rope_part(
                rr.vselect(lower, upper, cond_mask=half),
                output,
                offset,
                full,
                cache_sat,
                quant_mode,
                cache_scale,
            )
        else:
            lower = rr.vsub(
                rr.vmul(first, cos_values, mask=half),
                rr.vmul(second, sin_values, mask=half),
                mask=half,
            )
            upper = rr.vadd(
                rr.vmul(first, rr.vgather_reg(sin_values, upper_idx), mask=half),
                rr.vmul(second, rr.vgather_reg(cos_values, upper_idx), mask=half),
                mask=half,
            )
            _store_rope_part(
                lower, output, offset, half, cache_sat, quant_mode, cache_scale
            )
            _store_rope_part(
                upper,
                output,
                offset + VECTOR_FLOAT_ELEMENTS // 2,
                half,
                cache_sat,
                quant_mode,
                cache_scale,
            )


@jit
def _convert_head(
    values,
    hif,
    scales,
    activation_scale,
    nope,
    sin,
    cos,
    rope,
    rows,
    dn,
    dr,
    rope_mode,
    valid,
):
    # MM4 consumes [N1, M, N0=16] BF16. Write the physical NZ order in UB
    # so the UB->L1 copy is contiguous and performs no layout conversion.
    lanes = FRACTAL_BYTES // BF16_BYTES
    with vf(mode="simd"):
        mask = rr.full_mask()
        packed_mask = rr.update_mask(VECTOR_FLOAT_ELEMENTS, elem_bits=16)[0]
        scale = (
            rr.vload_broadcast(activation_scale, 0)
            if dsl.const_expr(hif)
            else rr.vdups(1.0, dtypes.float32, mask=mask)
        )
        # All supported heads have 3 or 4 vectors of NoPE and RoPE channels combined.
        # Keep their HiF8 scales in registers while consuming FP32 results in row order.
        channel0 = rr.vload(scales, 0) if dsl.const_expr(hif) else scale
        channel1 = (
            rr.vload(scales, VECTOR_FLOAT_ELEMENTS) if dsl.const_expr(hif) else scale
        )
        channel2 = (
            rr.vload(scales, 2 * VECTOR_FLOAT_ELEMENTS)
            if dsl.const_expr(hif)
            else scale
        )
        channel3 = (
            rr.vload(scales, 3 * VECTOR_FLOAT_ELEMENTS)
            if dsl.const_expr(hif and dn + dr == 4 * VECTOR_FLOAT_ELEMENTS)
            else scale
        )
        if dsl.const_expr(hif):
            zero = rr.vdups(0, dtypes.uint16, mask=packed_mask)
            for row in range(valid, rows):
                for col in range(0, dn, VECTOR_FLOAT_ELEMENTS):
                    rr.vstore_strided(
                        nope,
                        col * rows + row * lanes,
                        rr.vreinterpret(zero, dtypes.bfloat16),
                        packed_mask,
                        block_stride=rows,
                    )
        for row in range(valid):
            if dsl.const_expr(hif):
                for group in dsl.range_constexpr(dn // VECTOR_FLOAT_ELEMENTS):
                    col = group * VECTOR_FLOAT_ELEMENTS
                    channel = channel0
                    if dsl.const_expr(group == 1):
                        channel = channel1
                    elif dsl.const_expr(group == 2):
                        channel = channel2
                    elif dsl.const_expr(group == 3):
                        channel = channel3
                    value = rr.vmul(
                        rr.vload(values, row * (dn + dr) + col), channel, mask=mask
                    )
                    encoded = rr.vcast(
                        rr.vmul(value, scale, mask=mask),
                        dtypes.bfloat16,
                        mask=mask,
                        rounding=RoundingMode.RN,
                        reg_layout=RegLayout.ZERO,
                    )
                    packed = rr.vpack(
                        rr.vreinterpret_lanes(encoded, dtypes.uint32),
                        dtypes.uint16,
                        part="lower",
                    )
                    rr.vstore_strided(
                        nope,
                        col * rows + row * lanes,
                        rr.vreinterpret(packed, dtypes.bfloat16),
                        packed_mask,
                        block_stride=rows,
                    )
            if dsl.const_expr(dr):
                if dsl.const_expr(hif):
                    channel = (
                        channel2
                        if dsl.const_expr(dn == 2 * VECTOR_FLOAT_ELEMENTS)
                        else channel3
                    )
                    value = rr.vmul(
                        rr.vload(values, row * (dn + dr) + dn), channel, mask=mask
                    )
                    value = rr.vmul(value, scale, mask=mask)
                else:
                    value = rr.vload(values, row * dr)
                _store_rope(value, sin, cos, row * dr, rope, row * dr, rope_mode)


@jit
def _mm3_tile(accumulator, rows, columns, part, column_tile, valid_rows):
    # FIXPIPE uses the parent M pitch for every NZ column block. Take the
    # origin in the original accumulator before narrowing the transfer domain.
    tile = tile_slice(accumulator, (rows, columns), (part, column_tile))
    return _view(
        tile, shape=(valid_rows, columns), physical_layout=accumulator.physical_layout
    )


@jit
def _load_wkb_in_mm3_slot(slots, head_weights, panel):
    shape = (64, KV_ELEMENTS)
    dst = _view(
        slots.next_write(), dtype=dtypes.bfloat16, shape=shape, data_format="nz"
    )
    _copy(dst, tile_slice(head_weights, shape, (panel, 0)))
    return _view(
        slots.next_read(), dtype=dtypes.bfloat16, shape=shape, data_format="nz"
    )


def _full_wqb_l1_bytes(
    rows, width, reduction, panel_k, inner_rows, nope_width, nz, mx=True, qr_slots=2
):
    """Return aligned (base, full WQB) bytes without streaming B slots.

    Match the L1 wrappers: A scales and packed-NZ B scales use 16x2 E8M0
    carriers; ND B scales use ordinary 16x32 NZ storage. Round each physical
    allocation/slot to 512 bytes so this admission also covers L1 alignment.
    """
    groups = reduction // MX_GROUP_ELEMENTS
    a_panel = ((rows + 15) // 16 * 16) * ((panel_k + 31) // 32 * 32)
    a_scales = (rows + 15) // 16 * ((groups + 1) // 2) * 32
    b_scales = (
        (width + 15) // 16 * ((groups + 1) // 2) * 32
        if nz
        else ((groups + 15) // 16 * 16) * ((width + 31) // 32 * 32)
    )
    nope = ((inner_rows + 15) // 16 * 16) * ((nope_width + 15) // 16 * 16) * BF16_BYTES
    wkb = ((nope_width + 15) // 16 * 16) * KV_ELEMENTS * BF16_BYTES
    prefix_rows, prefix_cols = _weight_l1_shape(
        reduction // panel_k * width, panel_k, nz
    )
    wqb = ((prefix_rows + 15) // 16 * 16) * ((prefix_cols + 31) // 32 * 32)
    base = (
        qr_slots * _aligned_l1_bytes(a_panel)
        + _aligned_l1_bytes(nope)
        + _aligned_l1_bytes(wkb)
    )
    if mx:
        base += _aligned_l1_bytes(a_scales) + _aligned_l1_bytes(b_scales)
    return base, _aligned_l1_bytes(wqb)


class _HeadProjection:
    """Compute complete MM3 heads and feed the BF16 NoPE tile to MM4."""

    def __init__(
        self,
        heads,
        head_width,
        reduction,
        mode,
        nz,
        tile_rows,
        kv_ub_bytes,
        split_m=False,
        quantize_q=False,
        summarize_q=False,
        prefill=False,
        nope_width=0,
        reuse_head_weights=True,
        worker_q_peaks=False,
        hif_prefill=False,
        wide_mx_mm4=False,
        masked_q_encode=False,
        mx_tile_pipeline=False,
    ):
        self.rows = tile_rows
        self.inner_rows = min(tile_rows, 64)
        self.quantize_q = quantize_q
        self.summarize_q = summarize_q
        self.worker_q_peaks = worker_q_peaks
        self.heads = heads
        self.width = head_width
        self.reduction = reduction
        self.mx = mode == 1
        self.nz = nz
        self.split_m = split_m
        panel_k = 256 if self.mx or tile_rows > 64 else 512
        self.panel_k = panel_k if reduction % panel_k == 0 else PROJECTION_REDUCTION
        self.mm3_l1_bytes = tile_rows * reduction + 2 * head_width * self.panel_k
        scale_groups = reduction // MX_GROUP_ELEMENTS
        weight_scale_groups = scale_groups if nz else _ceil_div(scale_groups, 16) * 16
        if self.mx:
            # The two independent E8M0 buffers each get an aligned L1 address.
            self.mm3_l1_bytes += _aligned_l1_bytes(
                tile_rows * scale_groups
            ) + _aligned_l1_bytes(head_width * weight_scale_groups)
        # Cache encoding and MM3/MM4 allocate UB in the same stage.
        max_dr = VECTOR_FLOAT_ELEMENTS
        fixed_ub = 2 * tile_rows * max_dr * BF16_BYTES
        bytes_per_row = max_dr * BF16_BYTES
        if self.mx:
            bytes_per_row += max_dr * FLOAT_BYTES
        else:
            fixed_ub += head_width * FLOAT_BYTES + FRACTAL_BYTES
            bytes_per_row += head_width * (FLOAT_BYTES + BF16_BYTES)
        if quantize_q or summarize_q:
            bytes_per_row += KV_ELEMENTS * BF16_BYTES
        if quantize_q:
            bytes_per_row += KV_ELEMENTS + max_dr + FRACTAL_BYTES
        if worker_q_peaks:
            fixed_ub += VECTOR_BF16_ELEMENTS * BF16_BYTES + FRACTAL_BYTES
        elif summarize_q:
            bytes_per_row += MAXIMUM_PARTIAL_ELEMENTS * FLOAT_BYTES // PROJECTION_ROWS
        usable_ub = min(
            dsl.get_mem_size("ub") or ARCH92_USABLE_UB_BYTES, ARCH92_USABLE_UB_BYTES
        )
        while (
            self.inner_rows > PROJECTION_ROWS
            and kv_ub_bytes + fixed_ub + self.inner_rows * bytes_per_row > usable_ub
        ):
            self.inner_rows //= 2

        self.prefill = self.mx and prefill
        # Add a C2V receive slot only after selecting the original inner M.
        # Cache and head buffers share this UB epoch; never shrink M to fit it.
        self.nope_slots = 1
        self.result_slots = 1
        self.output_slots = 1
        if (self.prefill and quantize_q) or hif_prefill:
            ub_bytes = kv_ub_bytes + fixed_ub + self.inner_rows * bytes_per_row
            double_nope_bytes = ub_bytes + self.inner_rows * KV_ELEMENTS * BF16_BYTES
            if double_nope_bytes <= usable_ub:
                self.nope_slots = 2
                # Payload and its FP32 scale must rotate together. The original
                # inner M and Cache epoch stay unchanged; max_dr is conservative
                # for the no-RoPE case, and each scale row occupies a DMA block.
                extra_output_bytes = self.inner_rows * (
                    KV_ELEMENTS + max_dr + FRACTAL_BYTES
                )
                if quantize_q and double_nope_bytes + extra_output_bytes <= usable_ub:
                    self.output_slots = 2
                if (
                    hif_prefill
                    and self.rows == 2 * self.inner_rows
                    and double_nope_bytes + self.inner_rows * head_width * FLOAT_BYTES
                    <= usable_ub
                ):
                    self.result_slots = 2
        self.wide_mm4 = self.prefill or hif_prefill
        self.l0b_columns = max(head_width, 256) if self.wide_mm4 else head_width
        self.head_major = (
            self.prefill
            and tile_rows == 128
            and not split_m
            and heads >= 64
            and nope_width > 0
            and reuse_head_weights
        )
        # Admit head-major with two QR panels. Only extend the ring after
        # reserving the complete resident WQB, WKB and M128 NoPE storage.
        self.qr_slots = 2
        self.prefill_l1_bytes = (
            2 * (tile_rows + head_width) * self.panel_k
            + tile_rows * scale_groups
            + head_width * weight_scale_groups
            + (self.inner_rows + KV_ELEMENTS) * nope_width * BF16_BYTES
        )
        self.head_major = self.head_major and self.prefill_l1_bytes <= ARCH92_L1_BYTES
        self.cached_panels = (
            min(
                reduction // self.panel_k,
                (ARCH92_L1_BYTES - self.prefill_l1_bytes)
                // (head_width * self.panel_k),
            )
            if self.head_major
            else 0
        )
        if self.head_major:
            full_base, full_weight = _full_wqb_l1_bytes(
                tile_rows,
                head_width,
                reduction,
                self.panel_k,
                self.inner_rows,
                nope_width,
                nz,
            )
            if full_base + full_weight <= ARCH92_L1_BYTES:
                # Full WQB replaces both the prefix and the now-unused B ring.
                # Keep the original head-major admission; only storage changes.
                self.prefill_l1_bytes = full_base
                self.cached_panels = reduction // self.panel_k

        self.mx_mm4_m128 = False
        self.mx_mm4_stream_wkb_tail = False
        self.masked_q_encode = mx_tile_pipeline and quantize_q
        mx_nz_output = self.mx and nz and (quantize_q or mx_tile_pipeline)
        if mx_nz_output and (tile_rows, self.inner_rows) == (128, 64):
            stripe_columns = KV_ELEMENTS // 2
            stripe_bytes = tile_rows * stripe_columns * BF16_BYTES
            rope_bytes = tile_rows * max_dr * (3 * BF16_BYTES + FLOAT_BYTES)
            output_bytes = (
                self.inner_rows
                * (KV_ELEMENTS + max_dr + FRACTAL_BYTES)
                * self.output_slots
            )
            wide_ub = kv_ub_bytes + rope_bytes
            if quantize_q:
                wide_ub += output_bytes + (self.nope_slots + 1) * stripe_bytes
            row_major_prefill = self.prefill and not self.head_major and not split_m
            wide_prefill = row_major_prefill and (heads == 128 or mx_tile_pipeline)
            if (wide_mx_mm4 or mx_tile_pipeline) and (nope_width, head_width) == (
                128,
                192,
            ):
                wide_l1 = (
                    self.mm3_l1_bytes
                    + (tile_rows + KV_ELEMENTS) * nope_width * BF16_BYTES
                )
                if self.head_major:
                    # Smaller QR panels leave room for both M64 NoPE halves in L1.
                    panel = PROJECTION_REDUCTION
                    base, wqb = _full_wqb_l1_bytes(
                        tile_rows,
                        head_width,
                        reduction,
                        panel,
                        tile_rows,
                        nope_width,
                        nz,
                    )
                    wide_l1 = base + wqb
                if wide_l1 <= ARCH92_L1_BYTES and wide_ub <= usable_ub:
                    self.mx_mm4_m128 = True
                    if self.head_major:
                        self.panel_k = panel
                        self.prefill_l1_bytes = base
                        self.cached_panels = reduction // panel
                        self.masked_q_encode = self.masked_q_encode or masked_q_encode
                        if mx_tile_pipeline and reduction == 1536:
                            triple_base, wqb = _full_wqb_l1_bytes(
                                tile_rows,
                                head_width,
                                reduction,
                                panel,
                                tile_rows,
                                nope_width,
                                nz,
                                qr_slots=3,
                            )
                            if triple_base + wqb <= ARCH92_L1_BYTES:
                                self.qr_slots = 3
                                self.prefill_l1_bytes = triple_base
            elif wide_prefill and (nope_width, head_width, reduction, self.panel_k) == (
                192,
                256,
                2048,
                256,
            ):
                # Reuse the two MM3 B slots for K0/K1. The private slot holds
                # only the current N256 stripe of the third WKB K64 slab.
                wide_l1 = (
                    self.mm3_l1_bytes
                    + (tile_rows * nope_width + 64 * stripe_columns) * BF16_BYTES
                )
                if wide_l1 <= ARCH92_L1_BYTES and wide_ub <= usable_ub:
                    self.mx_mm4_m128 = True
                    self.mx_mm4_stream_wkb_tail = True
        # L0C reuse depends on the M/N tile, independent of whether L1 holds
        # the head weights or the activation. Dn192 already has an N256 slot.
        self.reuse_mm3_l0c = (
            self.mx_mm4_m128
            and mx_tile_pipeline
            and head_width <= KV_ELEMENTS // 2
            and tile_rows * KV_ELEMENTS * FLOAT_BYTES <= ARCH92_L0C_BYTES
        )
        self.mm3_acc_columns = KV_ELEMENTS // 2 if self.reuse_mm3_l0c else head_width
        if hif_prefill and nz and reuse_head_weights:
            # HiF uses per-channel FP32 scales in UB. Admit the head-major
            # route only if all WQB panels and WKB stay in L1 across M tiles.
            full_base, full_weight = _full_wqb_l1_bytes(
                tile_rows,
                head_width,
                reduction,
                self.panel_k,
                self.inner_rows,
                nope_width,
                nz,
                mx=False,
            )
            if full_base + full_weight <= ARCH92_L1_BYTES:
                self.head_major = True
                self.prefill_l1_bytes = full_base
                self.cached_panels = reduction // self.panel_k

        self.mm4_m128 = False
        hif_row_major = (
            hif_prefill and nz and not self.head_major and not split_m and not self.mx
        )
        collect_peaks = (
            hif_row_major and summarize_q and worker_q_peaks and not quantize_q
        )
        if (
            collect_peaks
            and self.result_slots == 2
            and (tile_rows, self.inner_rows, nope_width, head_width, reduction)
            == (128, 64, 192, 256, 2048)
        ):
            # Combine two M64 NoPE tiles in L1. The three K64 WKB slabs use
            # the existing MM3 B slots and one private slab. UB keeps both RoPE halves.
            wide_l1 = (
                self.mm3_l1_bytes
                + (tile_rows * nope_width + 64 * KV_ELEMENTS) * BF16_BYTES
            )
            wide_ub = double_nope_bytes + self.inner_rows * (
                head_width * FLOAT_BYTES + max_dr * BF16_BYTES
            )
            self.mm4_m128 = wide_l1 <= ARCH92_L1_BYTES and wide_ub <= usable_ub

    @jit
    def run(
        self,
        x,
        weight,
        scale_x,
        scale_weight,
        prepare,
        rope_sin,
        rope_cos,
        wkb,
        query,
        q_scales,
        q_summaries,
        weight_l2_ctl,
    ):
        if dsl.const_expr(self.head_major):
            self._run_prefill(
                x,
                weight,
                scale_x,
                scale_weight,
                prepare,
                rope_sin,
                rope_cos,
                wkb,
                query,
                q_scales,
                q_summaries,
                weight_l2_ctl,
            )
        else:
            self._run_general(
                x,
                weight,
                scale_x,
                scale_weight,
                prepare,
                rope_sin,
                rope_cos,
                wkb,
                query,
                q_scales,
                q_summaries,
                weight_l2_ctl,
            )

    @jit
    def _load_prefill_qr(
        self, x, scale_x, a_l1, sa, row_tile, valid, first_panel=False
    ):
        if dsl.const_expr(first_panel):
            _copy(
                a_l1.next_write()[:valid, None],
                tile_slice(x, (self.rows, self.panel_k), (row_tile, 0)),
            )
        _copy(
            sa.next_write()[:valid, None],
            tile_slice(
                scale_x,
                dsl.make_tiler(
                    (self.rows, self.reduction // 64, 2), alignment=(self.rows, 2, 2)
                ),
                (row_tile, 0, 0),
            ),
            plan="mx_scale_and",
        )

    @jit
    def _run_prefill(
        self,
        x,
        weight,
        scale_x,
        scale_weight,
        prepare,
        rope_sin,
        rope_cos,
        wkb,
        query,
        q_scales,
        q_summaries,
        weight_l2_ctl,
    ):
        # A worker owns a contiguous head-major interval. Prefix weights and
        # complete WKB stay live until the last M consumer for that head.
        dtype = dtypes.float8_e4m3fn if self.mx else dtypes.uint8
        cube_dtype = dtypes.float8_e4m3fn if self.mx else dtypes.hifloat8
        a_l1 = _ring_buffer(
            MemLoc.L1,
            (self.rows, self.panel_k),
            dtype,
            depth=self.qr_slots,
            data_format="nz",
        )
        b_l1 = None
        weight_shape = _weight_l1_shape(self.width, self.panel_k, self.nz)
        if dsl.const_expr(self.cached_panels < self.reduction // self.panel_k):
            b_l1 = _ring_buffer(
                MemLoc.L1, weight_shape, dtype, depth=2, data_format="nz"
            )
        prefix = None
        prefix_read = None
        if dsl.const_expr(self.cached_panels):
            prefix_columns = self.cached_panels * self.width
            prefix = _buffer(
                MemLoc.L1,
                _weight_l1_shape(prefix_columns, self.panel_k, self.nz),
                dtype,
                data_format="nz",
            )
            prefix_read = _weight_for_cube(
                prefix, prefix_columns, self.panel_k, self.nz, not self.mx
            )
        a_l0 = _ring_buffer(
            MemLoc.L0A,
            (self.rows, PROJECTION_REDUCTION),
            cube_dtype,
            depth=2,
            data_format="nz",
        )
        b_l0 = _ring_buffer(
            MemLoc.L0B,
            (self.l0b_columns, PROJECTION_REDUCTION),
            cube_dtype,
            depth=2,
            data_format="nz",
        )
        c_l0 = _ring_buffer(
            MemLoc.L0C, (self.rows, self.mm3_acc_columns), dtypes.float32, depth=1
        )
        left_acc_ring = c_l0 if dsl.const_expr(self.reuse_mm3_l0c) else None
        sa = None
        sb = None
        if dsl.const_expr(self.mx):
            sa = _ring_buffer(
                MemLoc.L1,
                (self.rows, self.reduction // MX_GROUP_ELEMENTS),
                dtypes.float8_e8m0,
                depth=1,
                data_format="zn",
            )
            sb = _ring_buffer(
                MemLoc.L1,
                (self.reduction // MX_GROUP_ELEMENTS, self.width),
                dtypes.float8_e8m0,
                depth=1,
                data_format="nz",
                raw_bytes=self.nz,
            )
        mm4_rows = self.rows if dsl.const_expr(self.mx_mm4_m128) else self.inner_rows
        mm4_columns = (
            KV_ELEMENTS // 2 if dsl.const_expr(self.mx_mm4_m128) else KV_ELEMENTS
        )
        nope_l1 = _ring_buffer(
            MemLoc.L1,
            (mm4_rows, prepare.Dn),
            dtypes.bfloat16,
            depth=1,
            data_format="nz",
        )
        absorb_b = _buffer(
            MemLoc.L1, (prepare.Dn, KV_ELEMENTS), dtypes.bfloat16, data_format="nz"
        )
        absorb_c = _buffer(MemLoc.L0C, (mm4_rows, mm4_columns), dtypes.float32)
        result_ub = None
        wave_sin = None
        wave_cos = None
        local_rope = None
        if dsl.const_expr(not self.mx or prepare.Dr):
            vector_width = prepare.Dr if self.mx else self.width
            result_ub = _ring_buffer(
                MemLoc.UB,
                (mm4_rows, vector_width),
                dtypes.float32,
                depth=self.result_slots,
            )
        if dsl.const_expr(prepare.Dr):
            local_rope = _buffer(MemLoc.UB, (mm4_rows, prepare.Dr), dtypes.bfloat16)
            if dsl.const_expr(prepare.rope_mode):
                wave_sin = _buffer(MemLoc.UB, (self.rows, prepare.Dr), dtypes.bfloat16)
                wave_cos = _buffer(MemLoc.UB, (self.rows, prepare.Dr), dtypes.bfloat16)
        q_width = KV_ELEMENTS + prepare.Dr
        packed_nope = None
        head_scales = None
        activation_scale = None
        partials = None
        if dsl.const_expr(self.worker_q_peaks):
            packed_nope = _buffer(
                MemLoc.UB, (self.inner_rows, prepare.Dn), dtypes.bfloat16
            )
            head_scales = _buffer(MemLoc.UB, (1, self.width), dtypes.float32)
            activation_scale = _buffer(MemLoc.UB, (1,), dtypes.float32)
            _copy(activation_scale, scale_x)
            partials = _buffer(MemLoc.UB, (VECTOR_BF16_ELEMENTS,), dtypes.uint16)
            with vf(mode="simd"):
                mask16 = rr.full_mask(elem_bits=16)
                rr.vstore(partials, 0, rr.vdups(0, dtypes.uint16, mask=mask16), mask16)
        nope_ub = None
        right_ub = None
        q_payload = None
        scale_ub = None
        q_heads = None
        q_matrix = None
        scale_matrix = None
        if dsl.const_expr(self.mx_mm4_m128 and self.quantize_q):
            nope_ub = _ring_buffer(
                MemLoc.UB,
                (mm4_rows, mm4_columns),
                dtypes.bfloat16,
                depth=self.nope_slots,
            )
            right_ub = _ring_buffer(
                MemLoc.UB, (mm4_rows, mm4_columns), dtypes.bfloat16, depth=1
            )
        elif dsl.const_expr(self.quantize_q or self.worker_q_peaks):
            nope_ub = _ring_buffer(
                MemLoc.UB,
                (self.inner_rows, KV_ELEMENTS),
                dtypes.bfloat16,
                depth=self.nope_slots,
            )
        if dsl.const_expr(self.quantize_q):
            if dsl.const_expr(self.output_slots > 1):
                q_payload = _ring_buffer(
                    MemLoc.UB,
                    (self.inner_rows, q_width),
                    dtype,
                    depth=self.output_slots,
                )
                scale_ub = _ring_buffer(
                    MemLoc.UB,
                    (self.inner_rows, FRACTAL_BYTES // FLOAT_BYTES),
                    dtypes.float32,
                    depth=self.output_slots,
                )
            else:
                q_payload = _buffer(MemLoc.UB, (self.inner_rows, q_width), dtype)
                scale_ub = _buffer(
                    MemLoc.UB,
                    (self.inner_rows, FRACTAL_BYTES // FLOAT_BYTES),
                    dtypes.float32,
                )
            q_matrix = query.view((x.shape[0], self.heads * q_width))
            scale_matrix = q_scales.view((x.shape[0], self.heads))
        else:
            q_heads = query.view((x.shape[0], self.heads, q_width)).permute(1, 0, 2)
        overlap_rows = not self.mx and self.result_slots == 2 and prepare.Dn == 128
        # On arch92 MMAD and Fixpipe use CTRL[48]. Both sides of the old
        # HiF8/BF16 switch had bit 48 clear; toggling bit 60 drained the
        # Cube pipes between otherwise independent MM3 and MM4 tiles.
        switch_ctrl = not self.mx and not overlap_rows
        cube_ctrl = None
        if dsl.const_expr(switch_ctrl):
            cube_ctrl = get_ctrl()
        panels = self.reduction // self.panel_k
        prefetch_qr = (
            self.mx_mm4_m128
            and (self.heads == 128 or self.qr_slots == 3)
            and self.reduction == 1536
            and self.cached_panels == panels
        )
        defer_wkb = self.qr_slots == 3 and self.cached_panels == 12
        scales = (head_scales, activation_scale)
        rope = (wave_sin, wave_cos, local_rope)
        matrices = (q_heads, q_matrix, scale_matrix, None)
        operands = (nope_l1, absorb_b, absorb_c, a_l0, b_l0)
        scratch = (packed_nope, result_ub, nope_ub, q_payload, scale_ub, partials)
        rows = x.shape[0]
        row_tiles = (rows + self.rows - 1) // self.rows
        tasks = self.heads * row_tiles
        begin = tasks * get_block_idx() // get_block_num()
        end = tasks * (get_block_idx() + 1) // get_block_num()
        if begin < end:
            first_head = begin // row_tiles
            last_head = (end + row_tiles - 1) // row_tiles
            for head in range(first_head, last_head):
                head_weights = wkb[head, None, None].view((prepare.Dn, KV_ELEMENTS))
                mm4_weights = (head_weights, absorb_b, absorb_b)
                if dsl.const_expr(not defer_wkb):
                    _copy(absorb_b, head_weights, l2_cache_ctl=weight_l2_ctl)
                b_scales = None
                if dsl.const_expr(not self.mx):
                    _copy(
                        head_scales,
                        tile_slice(scale_weight, (1, self.width), (0, head)),
                    )
                elif dsl.const_expr(self.nz):
                    packed_width = self.reduction // 64 * 16 * 2
                    packed = scale_weight.view(
                        (self.heads * self.width // 16, packed_width)
                    )
                    _copy(
                        _view(
                            sb.next_write_raw(),
                            shape=(self.width // 16, packed_width),
                            data_format="nd",
                        ),
                        tile_slice(packed, (self.width // 16, packed_width), (head, 0)),
                    )
                else:
                    _copy(
                        sb.next_write(),
                        tile_slice(
                            scale_weight,
                            dsl.make_tiler(
                                (self.width, self.reduction // 64, 2),
                                alignment=(self.width, 2, 2),
                            ),
                            (head, 0, 0),
                        ),
                        plan="mx_scale_bdn",
                    )
                if dsl.const_expr(self.mx):
                    b_scales = sb.next_read()
                for panel in dsl.range_constexpr(self.cached_panels):
                    # MM3 releases WQB before MM4 finishes reading the single WKB slot.
                    # Issue the scale and half of WQB ahead of the WKB reuse wait.
                    if dsl.const_expr(defer_wkb and panel == self.cached_panels // 2):
                        _copy(absorb_b, head_weights, l2_cache_ctl=weight_l2_ctl)
                    _copy_weight(
                        tile_slice(
                            prefix,
                            weight_shape,
                            (0, panel) if dsl.const_expr(self.nz) else (panel, 0),
                        ),
                        weight,
                        self.width,
                        self.panel_k,
                        head,
                        panel,
                        self.nz,
                        l2_cache_ctl=weight_l2_ctl,
                    )
                first_row = max(0, begin - head * row_tiles)
                last_row = min(row_tiles, end - head * row_tiles)
                if dsl.const_expr(prefetch_qr):
                    first_valid = min(self.rows, rows - first_row * self.rows)
                    self._load_prefill_qr(
                        x, scale_x, a_l1, sa, first_row, first_valid, first_panel=True
                    )
                for row_tile in range(first_row, last_row):
                    valid = min(self.rows, rows - row_tile * self.rows)
                    if dsl.const_expr(
                        prepare.Dr and prepare.rope_mode and not overlap_rows
                    ):
                        _copy(
                            wave_sin[:valid, None],
                            tile_slice(
                                rope_sin, (self.rows, prepare.Dr), (row_tile, 0)
                            ),
                        )
                        _copy(
                            wave_cos[:valid, None],
                            tile_slice(
                                rope_cos, (self.rows, prepare.Dr), (row_tile, 0)
                            ),
                        )
                    a_scales = None
                    if dsl.const_expr(self.mx):
                        if dsl.const_expr(not prefetch_qr):
                            self._load_prefill_qr(x, scale_x, a_l1, sa, row_tile, valid)
                        a_scales = sa.next_read()[:valid, None]
                    acc = c_l0.next_write()
                    if dsl.const_expr(self.mm3_acc_columns != self.width):
                        acc = tile_slice(acc, (self.rows, self.width), (0, 0))
                    for panel in dsl.range_constexpr(panels + 1):
                        # K0 is already staged on the three-slot path. Load K1
                        # and K2 before consuming K0, then keep two panels ahead.
                        load_panel = panel + self.qr_slots - 2
                        if dsl.const_expr(
                            load_panel < panels and (load_panel != 0 or not prefetch_qr)
                        ):
                            _copy(
                                a_l1.next_write()[:valid, None],
                                tile_slice(
                                    x, (self.rows, self.panel_k), (row_tile, load_panel)
                                ),
                            )
                        if dsl.const_expr(
                            panel < panels and panel >= self.cached_panels
                        ):
                            _copy_weight(
                                b_l1.next_write(),
                                weight,
                                self.width,
                                self.panel_k,
                                head,
                                panel,
                                self.nz,
                                l2_cache_ctl=weight_l2_ctl,
                            )
                        if dsl.const_expr(panel > 0):
                            activation = a_l1.next_read()
                            if dsl.const_expr(not self.mx):
                                activation = _hif8_l1(
                                    activation, self.rows, self.panel_k
                                )
                            if dsl.const_expr(panel - 1 < self.cached_panels):
                                weights = tile_slice(
                                    prefix_read,
                                    (self.width, self.panel_k),
                                    (panel - 1, 0),
                                )
                            else:
                                weights = _weight_for_cube(
                                    b_l1.next_read(),
                                    self.width,
                                    self.panel_k,
                                    self.nz,
                                    not self.mx,
                                )
                            for part in dsl.range_constexpr(
                                self.panel_k // PROJECTION_REDUCTION
                            ):
                                kt = (panel - 1) * (
                                    self.panel_k // PROJECTION_REDUCTION
                                ) + part
                                a = tile_slice(
                                    activation,
                                    (self.rows, PROJECTION_REDUCTION),
                                    (0, part),
                                )
                                b = tile_slice(
                                    weights,
                                    (self.width, PROJECTION_REDUCTION),
                                    (0, part),
                                )
                                a_dest = a_l0.next_write()[:valid, None]
                                b_dest = _view(
                                    b_l0.next_write(),
                                    shape=(self.width, PROJECTION_REDUCTION),
                                    data_format="nz",
                                )
                                if dsl.const_expr(self.mx):
                                    _copy(
                                        a_dest,
                                        a,
                                        mx_scale=tile_slice(
                                            a_scales,
                                            (
                                                self.rows,
                                                PROJECTION_REDUCTION
                                                // MX_GROUP_ELEMENTS,
                                            ),
                                            (0, kt),
                                        ),
                                    )
                                    _copy(
                                        b_dest,
                                        b,
                                        mx_scale=tile_slice(
                                            b_scales,
                                            (
                                                PROJECTION_REDUCTION
                                                // MX_GROUP_ELEMENTS,
                                                self.width,
                                            ),
                                            (kt, 0),
                                        ),
                                    )
                                else:
                                    _copy(a_dest, a)
                                    _copy(b_dest, b)
                                matmul(
                                    acc,
                                    a_l0.next_read(),
                                    _view(
                                        b_l0.next_read(),
                                        shape=(self.width, PROJECTION_REDUCTION),
                                        data_format="nz",
                                    ),
                                    init=kt == 0,
                                    mx_mode=self.mx,
                                )
                    if dsl.const_expr(switch_ctrl):
                        _sync_set_cube_ctrl(cube_ctrl & ~GLOBAL_SATURATION_CTRL)
                    if dsl.const_expr(prefetch_qr):
                        # The current MM3 has finished issuing QR reads. Use
                        # those L1 slots to supply the next M tile during MM4.
                        next_row = row_tile + 1
                        if next_row < last_row:
                            next_valid = min(self.rows, rows - next_row * self.rows)
                            self._load_prefill_qr(
                                x,
                                scale_x,
                                a_l1,
                                sa,
                                next_row,
                                next_valid,
                                first_panel=True,
                            )
                    if dsl.const_expr(self.mx_mm4_m128):
                        self._finish_mx_mm4_m128(
                            c_l0.next_read(),
                            row_tile,
                            head,
                            prepare,
                            rope,
                            matrices,
                            operands,
                            (result_ub, nope_ub, right_ub, q_payload, scale_ub),
                            masked_q_encode=self.masked_q_encode,
                            left_acc_ring=left_acc_ring,
                        )
                    elif dsl.const_expr(overlap_rows):
                        # Keep this MM3 in its own accumulator while Vector consumes the previous
                        # M128 from UB. MM4 writes absorb_c, so it cannot overwrite this result.
                        if row_tile > first_row:
                            self._finish_staged_prefill(
                                rows,
                                row_tile - 1,
                                head,
                                prepare,
                                rope_sin,
                                rope_cos,
                                scales,
                                rope,
                                matrices,
                                operands,
                                scratch,
                                mm4_weights,
                                weight_l2_ctl,
                            )
                        self._stage_head_result(c_l0.next_read(), valid, result_ub)
                    else:
                        self._finish_head(
                            c_l0.next_read(),
                            valid,
                            row_tile,
                            head,
                            prepare,
                            scales,
                            rope,
                            matrices,
                            operands,
                            scratch,
                            mm4_weights,
                            (True, False, 256),
                            weight_l2_ctl,
                        )
                    if dsl.const_expr(switch_ctrl):
                        _sync_set_cube_ctrl(cube_ctrl)
                if dsl.const_expr(overlap_rows):
                    # Consume this owner's final UB tile before loading the next head's weights.
                    self._finish_staged_prefill(
                        rows,
                        last_row - 1,
                        head,
                        prepare,
                        rope_sin,
                        rope_cos,
                        scales,
                        rope,
                        matrices,
                        operands,
                        scratch,
                        mm4_weights,
                        weight_l2_ctl,
                    )

        if dsl.const_expr(self.worker_q_peaks):
            record = tile_slice(
                q_summaries, (1, MAXIMUM_PARTIAL_ELEMENTS), (get_block_idx(), 0)
            )
            _publish_bf16_peak(partials, record)

    @jit
    def _finish_mx_mm4_m128(
        self,
        result,
        row_tile,
        head,
        prepare,
        rope,
        matrices,
        operands,
        scratch,
        valid=None,
        wkb_slabs=None,
        masked_q_encode=False,
        left_acc_ring=None,
    ):
        wave_sin, wave_cos, local_rope = rope
        q_heads, q_matrix, scale_matrix, _ = matrices
        nope_l1, absorb_b, absorb_c, a_l0, b_l0 = operands
        result_ub, left_ub, right_ub, q_payload, scale_ub = scratch
        valid_rows = self.rows if dsl.const_expr(valid is None) else valid
        _copy(
            nope_l1.next_write(),
            _mm3_tile(result, self.rows, prepare.Dn, 0, 0, self.rows),
        )
        _copy(
            result_ub.next_write()[:valid_rows, None],
            _mm3_tile(
                result, self.rows, prepare.Dr, 0, prepare.Dn // prepare.Dr, valid_rows
            ),
        )
        _convert_head(
            result_ub.next_read(),
            False,
            None,
            None,
            None,
            wave_sin,
            wave_cos,
            local_rope,
            self.rows,
            prepare.Dn,
            prepare.Dr,
            prepare.rope_mode,
            valid_rows,
        )
        if dsl.const_expr(q_heads is not None):
            rope_out = q_heads[head, None, KV_ELEMENTS : KV_ELEMENTS + prepare.Dr]
            _store_head_rows(
                tile_slice(rope_out, (self.rows, prepare.Dr), (row_tile, 0)),
                local_rope,
                valid_rows,
                prepare.Dr,
            )
        activation = nope_l1.next_read()
        columns = KV_ELEMENTS // 2
        a_shape = (self.rows, 64)
        b_shape = (columns, 64)
        # Each transposed WKB stripe now serves all M128 rows.
        for stripe in dsl.range_constexpr(2):
            # Both MM3 FIX reads precede the left stripe. Its FIX can overlap
            # the right MMAD, whose own FIX can still overlap the next MM3.
            reuse_left = stripe == 0 and left_acc_ring is not None
            stripe_acc = (
                left_acc_ring.next_write() if dsl.const_expr(reuse_left) else absorb_c
            )
            if dsl.const_expr(self.mx_mm4_stream_wkb_tail and stripe == 1):
                # The first stripe was prefetched during MM3. Its final MTE1
                # read retires before MTE2 can refill this private L1 slot.
                _copy(absorb_b, tile_slice(wkb_slabs[0], (64, columns), (2, stripe)))
            for kt in dsl.range_constexpr(prepare.Dn // 64):
                if dsl.const_expr(not self.mx_mm4_stream_wkb_tail):
                    weights = tile_slice(absorb_b, (64, columns), (kt, stripe))
                elif dsl.const_expr(kt == 2):
                    weights = absorb_b
                else:
                    weights = tile_slice(wkb_slabs[kt + 1], (64, columns), (0, stripe))
                _copy(
                    _view(
                        a_l0.next_write(),
                        dtype=dtypes.bfloat16,
                        shape=a_shape,
                        data_format="nz",
                    ),
                    tile_slice(activation, a_shape, (0, kt)),
                )
                _copy(
                    _view(
                        b_l0.next_write(),
                        dtype=dtypes.bfloat16,
                        shape=b_shape,
                        data_format="nz",
                    ),
                    weights,
                    transpose=True,
                )
                matmul(
                    stripe_acc,
                    _view(
                        a_l0.next_read(),
                        dtype=dtypes.bfloat16,
                        shape=a_shape,
                        data_format="nz",
                    ),
                    _view(
                        b_l0.next_read(),
                        dtype=dtypes.bfloat16,
                        shape=b_shape,
                        data_format="nz",
                    ),
                    init=kt == 0,
                )
            stripe_result = (
                left_acc_ring.next_read() if dsl.const_expr(reuse_left) else stripe_acc
            )
            if dsl.const_expr(q_heads is not None):
                # BF16 output goes directly through FIXPIPE. The destination
                # keeps the full GM head stride and clips the final M tile.
                output = tile_slice(
                    q_heads[head, None, 0:KV_ELEMENTS],
                    (self.rows, columns),
                    (row_tile, stripe),
                )
                _copy(output, stripe_result)
            else:
                destination = left_ub if dsl.const_expr(stripe == 0) else right_ub
                _copy(
                    destination.next_write()[:valid_rows, None],
                    stripe_result[:valid_rows, None],
                )
        if dsl.const_expr(q_heads is not None):
            return
        left = left_ub.next_read()
        right = right_ub.next_read()
        q_width = KV_ELEMENTS + prepare.Dr
        stripe_shape = (self.inner_rows, columns)
        for part in dsl.range_constexpr(2):
            count = min(self.inner_rows, valid_rows - part * self.inner_rows)
            if count > 0:
                output_tile = row_tile * 2 + part
                rope_tile = tile_slice(
                    local_rope, (self.inner_rows, prepare.Dr), (part, 0)
                )
                q_tile = tile_slice(
                    q_matrix, (self.inner_rows, q_width), (output_tile, head)
                )
                scale_tile = tile_slice(
                    scale_matrix, (self.inner_rows, 1), (output_tile, head)
                )
                _quantize_mx_head(
                    tile_slice(left, stripe_shape, (part, 0)),
                    rope_tile,
                    q_tile,
                    scale_tile,
                    q_payload,
                    scale_ub,
                    prepare.Dr,
                    count,
                    self.output_slots,
                    nope_right=tile_slice(right, stripe_shape, (part, 0)),
                    allow_tail=not dsl.const_expr(valid is None),
                    masked_q_encode=masked_q_encode,
                )

    @jit
    def _run_general(
        self,
        x,
        weight,
        scale_x,
        scale_weight,
        prepare,
        rope_sin,
        rope_cos,
        wkb,
        query,
        q_scales,
        q_summaries,
        weight_l2_ctl,
    ):
        dtype = dtypes.float8_e4m3fn if self.mx else dtypes.uint8
        cube_dtype = dtypes.float8_e4m3fn if self.mx else dtypes.hifloat8
        wide_mm4 = dsl.const_expr(self.mm4_m128 or self.mx_mm4_m128)
        # The HiF8 M128 route also uses the same Cube CTRL[48] throughout.
        switch_ctrl = not self.mx and not self.mm4_m128
        cube_ctrl = None
        if dsl.const_expr(switch_ctrl):
            cube_ctrl = get_ctrl()
        mm4_rows = self.rows if dsl.const_expr(wide_mm4) else self.inner_rows
        output_columns = KV_ELEMENTS // 2 if dsl.const_expr(wide_mm4) else KV_ELEMENTS
        a_l1 = _buffer(MemLoc.L1, (self.rows, self.reduction), dtype, data_format="nz")
        b_l1 = _ring_buffer(
            MemLoc.L1,
            _weight_l1_shape(self.width, self.panel_k, self.nz),
            dtype,
            depth=2,
            data_format="nz",
        )
        a_l0 = _ring_buffer(
            MemLoc.L0A,
            (self.rows, PROJECTION_REDUCTION),
            cube_dtype,
            depth=2,
            data_format="nz",
        )
        b_l0 = _ring_buffer(
            MemLoc.L0B,
            (self.l0b_columns, PROJECTION_REDUCTION),
            cube_dtype,
            depth=2,
            data_format="nz",
        )
        c_l0 = _ring_buffer(
            MemLoc.L0C, (self.rows, self.mm3_acc_columns), dtypes.float32, depth=1
        )
        left_acc_ring = c_l0 if dsl.const_expr(self.reuse_mm3_l0c) else None
        result_ub = None
        if dsl.const_expr(not self.mx or prepare.Dr):
            vector_width = prepare.Dr if self.mx else self.width
            rope_rows = (
                self.rows if dsl.const_expr(self.mx_mm4_m128) else self.inner_rows
            )
            result_ub = _ring_buffer(
                MemLoc.UB,
                (rope_rows, vector_width),
                dtypes.float32,
                depth=self.result_slots,
            )
        wave_sin = None
        wave_cos = None
        local_rope = None
        if dsl.const_expr(prepare.Dr):
            local_rope = _buffer(MemLoc.UB, (mm4_rows, prepare.Dr), dtypes.bfloat16)
            if dsl.const_expr(prepare.rope_mode):
                wave_sin = _buffer(MemLoc.UB, (self.rows, prepare.Dr), dtypes.bfloat16)
                wave_cos = _buffer(MemLoc.UB, (self.rows, prepare.Dr), dtypes.bfloat16)
        packed_nope = None
        head_scales = None
        activation_scale = None
        if dsl.const_expr(not self.mx):
            packed_nope = _buffer(
                MemLoc.UB, (self.inner_rows, prepare.Dn), dtypes.bfloat16
            )
            head_scales = _buffer(MemLoc.UB, (1, self.width), dtypes.float32)
            # QR scale was published by a Vector DMA in this kernel.
            activation_scale = _buffer(MemLoc.UB, (1,), dtypes.float32)
            _copy(activation_scale, scale_x)
        q_heads = None
        nope_ub = None
        right_ub = None
        q_matrix = None
        scale_matrix = None
        q_payload = None
        scale_ub = None
        partials = None
        summary_matrix = None
        if dsl.const_expr(self.worker_q_peaks):
            partials = _buffer(MemLoc.UB, (VECTOR_BF16_ELEMENTS,), dtypes.uint16)
            with vf(mode="simd"):
                mask16 = rr.full_mask(elem_bits=16)
                rr.vstore(partials, 0, rr.vdups(0, dtypes.uint16, mask=mask16), mask16)
        elif dsl.const_expr(self.summarize_q):
            partials = _buffer(
                MemLoc.UB,
                (self.inner_rows // PROJECTION_ROWS, MAXIMUM_PARTIAL_ELEMENTS),
                dtypes.float32,
            )
            summary_matrix = q_summaries.view(
                (
                    q_summaries.shape[0] // self.heads,
                    self.heads * MAXIMUM_PARTIAL_ELEMENTS,
                ),
            )
        q_width = KV_ELEMENTS + prepare.Dr
        if dsl.const_expr(self.quantize_q or self.summarize_q):
            nope_ub = _ring_buffer(
                MemLoc.UB,
                (mm4_rows, output_columns),
                dtypes.bfloat16,
                depth=self.nope_slots,
            )
        if dsl.const_expr(self.mx_mm4_m128 and self.quantize_q):
            right_ub = _ring_buffer(
                MemLoc.UB, (mm4_rows, output_columns), dtypes.bfloat16, depth=1
            )
        if dsl.const_expr(self.quantize_q):
            if dsl.const_expr(self.output_slots > 1):
                q_payload = _ring_buffer(
                    MemLoc.UB,
                    (self.inner_rows, q_width),
                    dtypes.float8_e4m3fn,
                    depth=self.output_slots,
                )
                scale_ub = _ring_buffer(
                    MemLoc.UB,
                    (self.inner_rows, FRACTAL_BYTES // FLOAT_BYTES),
                    dtypes.float32,
                    depth=self.output_slots,
                )
            else:
                q_payload = _buffer(
                    MemLoc.UB, (self.inner_rows, q_width), dtypes.float8_e4m3fn
                )
                scale_ub = _buffer(
                    MemLoc.UB,
                    (self.inner_rows, FRACTAL_BYTES // FLOAT_BYTES),
                    dtypes.float32,
                )
            q_matrix = query.view((x.shape[0], self.heads * q_width))
            scale_matrix = q_scales.view((x.shape[0], self.heads))
        else:
            q_heads = query.view((x.shape[0], self.heads, q_width)).permute(1, 0, 2)
        # MM4 reuses the MM3 L0A/B slots. Its accumulator and UB work on
        # one subtile at a time, so M128 keeps both accumulators within 256 KiB.
        nope_l1 = _ring_buffer(
            MemLoc.L1,
            (mm4_rows, prepare.Dn),
            dtypes.bfloat16,
            depth=1,
            data_format="nz",
        )
        # Each head owns its WKB regardless of how M was assigned. Load the complete
        # Dn128/192 head before MM4 when its K64 slabs fit alongside live MM3 data.
        keep_wkb = not self.mx_mm4_stream_wkb_tail and (
            self.mx_mm4_m128
            or (
                (self.rows > self.inner_rows or prepare.Dn in (128, 192))
                and self.mm3_l1_bytes
                + (self.inner_rows + KV_ELEMENTS) * prepare.Dn * BF16_BYTES
                <= ARCH92_L1_BYTES
            )
        )
        # After MM3, its two FP8 B slots are free until the next head. Each
        # can hold one BF16 K64 slab if its physical byte capacity permits.
        reuse_b_slots = (
            self.rows > self.inner_rows
            and not keep_wkb
            and self.width * self.panel_k >= 64 * KV_ELEMENTS * BF16_BYTES
        )
        wkb_rows = prepare.Dn if dsl.const_expr(keep_wkb) else 64
        wkb_columns = (
            output_columns
            if dsl.const_expr(self.mx_mm4_stream_wkb_tail)
            else KV_ELEMENTS
        )
        absorb_b = _buffer(
            MemLoc.L1, (wkb_rows, wkb_columns), dtypes.bfloat16, data_format="nz"
        )
        absorb_c = _buffer(MemLoc.L0C, (mm4_rows, output_columns), dtypes.float32)
        # Dn192+Dr64 gives each MM3 L0B slot 256*128 FP8 bytes, enough for a BF16 N256/K64 stripe.
        mm4_columns = (
            256
            if dsl.const_expr(prepare.Dn == 192 or self.wide_mm4)
            else WKB_TILE_COLUMNS
        )
        sa = None
        sb = None
        if dsl.const_expr(self.mx):
            sa = _ring_buffer(
                MemLoc.L1,
                (self.rows, self.reduction // MX_GROUP_ELEMENTS),
                dtypes.float8_e8m0,
                depth=1,
                data_format="zn",
            )
            sb = _ring_buffer(
                MemLoc.L1,
                (self.reduction // MX_GROUP_ELEMENTS, self.width),
                dtypes.float8_e8m0,
                depth=1,
                data_format="nz",
                raw_bytes=self.nz,
            )
        rows = x.shape[0]
        row_tiles = (rows + self.rows - 1) // self.rows
        block = get_block_idx()
        blocks = get_block_num()
        if dsl.const_expr(self.split_m):
            task_begin, task_end, _ = _task_range(rows, self.heads, True, self.split_m)
        else:
            tasks = row_tiles * self.heads
            task_begin = tasks * block // blocks
            task_end = tasks * (block + 1) // blocks
        if task_begin < task_end:
            for row_tile in range(
                task_begin // self.heads, (task_end + self.heads - 1) // self.heads
            ):
                valid = min(self.rows, rows - row_tile * self.rows)
                if dsl.const_expr(prepare.Dr and prepare.rope_mode):
                    # All local heads in this M tile use the same RoPE coefficients.
                    _copy(
                        wave_sin[:valid, None],
                        tile_slice(rope_sin, (self.rows, prepare.Dr), (row_tile, 0)),
                    )
                    _copy(
                        wave_cos[:valid, None],
                        tile_slice(rope_cos, (self.rows, prepare.Dr), (row_tile, 0)),
                    )
                a_rows = a_l1[:valid, None]
                _copy(a_rows, tile_slice(x, (self.rows, self.reduction), (row_tile, 0)))
                if dsl.const_expr(not self.mx):
                    a_rows = _hif8_l1(a_l1, self.rows, self.reduction)[:valid, None]
                a_scales = None
                if dsl.const_expr(self.mx):
                    _copy(
                        sa.next_write()[:valid, None],
                        tile_slice(
                            scale_x,
                            dsl.make_tiler(
                                (self.rows, self.reduction // 64, 2),
                                alignment=(self.rows, 2, 2),
                            ),
                            (row_tile, 0, 0),
                        ),
                        plan="mx_scale_and",
                    )
                    a_scales = sa.next_read()[:valid, None]
                first_head = max(0, task_begin - row_tile * self.heads)
                last_head = min(self.heads, task_end - row_tile * self.heads)
                for head in range(first_head, last_head):
                    b_scales = None
                    if dsl.const_expr(self.mx):
                        if dsl.const_expr(self.nz):
                            packed_width = self.reduction // 64 * 16 * 2
                            packed = scale_weight.view(
                                (self.heads * self.width // 16, packed_width)
                            )
                            _copy(
                                _view(
                                    sb.next_write_raw(),
                                    shape=(self.width // 16, packed_width),
                                    data_format="nd",
                                ),
                                tile_slice(
                                    packed, (self.width // 16, packed_width), (head, 0)
                                ),
                            )
                        else:
                            _copy(
                                sb.next_write(),
                                tile_slice(
                                    scale_weight,
                                    dsl.make_tiler(
                                        (self.width, self.reduction // 64, 2),
                                        alignment=(self.width, 2, 2),
                                    ),
                                    (head, 0, 0),
                                ),
                                plan="mx_scale_bdn",
                            )
                        b_scales = sb.next_read()
                    acc = c_l0.next_write()
                    if dsl.const_expr(self.mm3_acc_columns != self.width):
                        acc = tile_slice(acc, (self.rows, self.width), (0, 0))
                    panels = self.reduction // self.panel_k
                    head_weights = wkb[head, None, None].view((prepare.Dn, KV_ELEMENTS))
                    # The reduction is specialized at build time. Keep K-panel
                    # coordinates static for both the NZ data and its MX scales.
                    for panel in dsl.range_constexpr(panels + 1):
                        if dsl.const_expr(panel < panels):
                            _copy_weight(
                                b_l1.next_write(),
                                weight,
                                self.width,
                                self.panel_k,
                                head,
                                panel,
                                self.nz,
                                l2_cache_ctl=weight_l2_ctl,
                            )
                        if dsl.const_expr(panel == panels - 1):
                            # Queue MM4's private L1 buffer after the last WQB DMA.
                            # The two shared B slots still feed the final MM3 panels.
                            if dsl.const_expr(keep_wkb):
                                _copy(
                                    absorb_b,
                                    head_weights,
                                    l2_cache_ctl=0
                                    if self.rows > self.inner_rows
                                    else weight_l2_ctl,
                                )
                            elif dsl.const_expr(reuse_b_slots and prepare.Dn == 192):
                                _copy(
                                    absorb_b,
                                    tile_slice(head_weights, (64, wkb_columns), (2, 0)),
                                )
                            elif dsl.const_expr(not reuse_b_slots):
                                _copy(
                                    absorb_b,
                                    tile_slice(head_weights, (64, KV_ELEMENTS), (0, 0)),
                                    l2_cache_ctl=0
                                    if self.rows > self.inner_rows
                                    else weight_l2_ctl,
                                )
                        if dsl.const_expr(panel > 0):
                            weights = _weight_for_cube(
                                b_l1.next_read(),
                                self.width,
                                self.panel_k,
                                self.nz,
                                not self.mx,
                            )
                            for part in dsl.range_constexpr(
                                self.panel_k // PROJECTION_REDUCTION
                            ):
                                kt = (panel - 1) * (
                                    self.panel_k // PROJECTION_REDUCTION
                                ) + part
                                a = tile_slice(
                                    a_rows, (self.rows, PROJECTION_REDUCTION), (0, kt)
                                )
                                b = tile_slice(
                                    weights,
                                    (self.width, PROJECTION_REDUCTION),
                                    (0, part),
                                )
                                a_dest = a_l0.next_write()[:valid, None]
                                if dsl.const_expr(self.mx):
                                    _copy(
                                        a_dest,
                                        a,
                                        mx_scale=tile_slice(
                                            a_scales,
                                            (
                                                self.rows,
                                                PROJECTION_REDUCTION
                                                // MX_GROUP_ELEMENTS,
                                            ),
                                            (0, kt),
                                        ),
                                    )
                                    _copy(
                                        _view(
                                            b_l0.next_write(),
                                            shape=(self.width, PROJECTION_REDUCTION),
                                            data_format="nz",
                                        ),
                                        b,
                                        mx_scale=tile_slice(
                                            b_scales,
                                            (
                                                PROJECTION_REDUCTION
                                                // MX_GROUP_ELEMENTS,
                                                self.width,
                                            ),
                                            (kt, 0),
                                        ),
                                    )
                                else:
                                    _copy(a_dest, a)
                                    _copy(
                                        _view(
                                            b_l0.next_write(),
                                            shape=(self.width, PROJECTION_REDUCTION),
                                            data_format="nz",
                                        ),
                                        b,
                                    )
                                matmul(
                                    acc,
                                    a_l0.next_read(),
                                    _view(
                                        b_l0.next_read(),
                                        shape=(self.width, PROJECTION_REDUCTION),
                                        data_format="nz",
                                    ),
                                    init=kt == 0,
                                    mx_mode=self.mx,
                                )
                    if dsl.const_expr(switch_ctrl):
                        _sync_set_cube_ctrl(cube_ctrl & ~GLOBAL_SATURATION_CTRL)
                    result = c_l0.next_read()
                    first_wkb = absorb_b
                    second_wkb = absorb_b
                    if dsl.const_expr(reuse_b_slots):
                        first_wkb = _load_wkb_in_mm3_slot(b_l1, head_weights, 0)
                        second_wkb = _load_wkb_in_mm3_slot(b_l1, head_weights, 1)
                    if dsl.const_expr(not self.mx):
                        _copy(
                            head_scales,
                            tile_slice(scale_weight, (1, self.width), (0, head)),
                        )
                    if dsl.const_expr(self.mx_mm4_m128):
                        wkb_slabs = (
                            (head_weights, first_wkb, second_wkb)
                            if dsl.const_expr(self.mx_mm4_stream_wkb_tail)
                            else None
                        )
                        self._finish_mx_mm4_m128(
                            result,
                            row_tile,
                            head,
                            prepare,
                            (wave_sin, wave_cos, local_rope),
                            (q_heads, q_matrix, scale_matrix, summary_matrix),
                            (nope_l1, absorb_b, absorb_c, a_l0, b_l0),
                            (result_ub, nope_ub, right_ub, q_payload, scale_ub),
                            valid=valid,
                            wkb_slabs=wkb_slabs,
                            masked_q_encode=self.masked_q_encode,
                            left_acc_ring=left_acc_ring,
                        )
                    elif dsl.const_expr(self.mm4_m128):
                        self._finish_mm4_m128(
                            result,
                            valid,
                            row_tile,
                            head,
                            prepare,
                            head_scales,
                            activation_scale,
                            wave_sin,
                            wave_cos,
                            local_rope,
                            q_heads,
                            packed_nope,
                            result_ub,
                            nope_ub,
                            partials,
                            nope_l1,
                            (first_wkb, second_wkb, absorb_b),
                            absorb_c,
                            a_l0,
                            b_l0,
                        )
                    else:
                        self._finish_head(
                            result,
                            valid,
                            row_tile,
                            head,
                            prepare,
                            (head_scales, activation_scale),
                            (wave_sin, wave_cos, local_rope),
                            (q_heads, q_matrix, scale_matrix, summary_matrix),
                            (nope_l1, absorb_b, absorb_c, a_l0, b_l0),
                            (
                                packed_nope,
                                result_ub,
                                nope_ub,
                                q_payload,
                                scale_ub,
                                partials,
                            ),
                            (head_weights, first_wkb, second_wkb),
                            (keep_wkb, reuse_b_slots, mm4_columns),
                            weight_l2_ctl,
                        )
                    if dsl.const_expr(switch_ctrl):
                        _sync_set_cube_ctrl(cube_ctrl)
        if dsl.const_expr(self.worker_q_peaks):
            # Empty workers publish zero as well. Each (window, block) owns one record.
            record = tile_slice(q_summaries, (1, MAXIMUM_PARTIAL_ELEMENTS), (block, 0))
            _publish_bf16_peak(partials, record)

    @jit
    def _finish_mm4_m128(
        self,
        result,
        valid,
        row_tile,
        head,
        prepare,
        head_scales,
        activation_scale,
        wave_sin,
        wave_cos,
        local_rope,
        q_heads,
        packed_nope,
        result_ub,
        nope_ub,
        partials,
        nope_l1,
        wkb_slabs,
        accumulator,
        a_l0,
        b_l0,
    ):
        self._stage_head_result(result, valid, result_ub)
        packed_tile = nope_l1.next_write()
        for part in dsl.range_constexpr(2):
            count = min(self.inner_rows, valid - part * self.inner_rows)
            if count > 0:
                sin = wave_sin
                cos = wave_cos
                if dsl.const_expr(prepare.rope_mode):
                    sin = tile_slice(wave_sin, (self.inner_rows, prepare.Dr), (part, 0))
                    cos = tile_slice(wave_cos, (self.inner_rows, prepare.Dr), (part, 0))
                _convert_head(
                    result_ub.next_read(),
                    True,
                    head_scales,
                    activation_scale,
                    packed_nope,
                    sin,
                    cos,
                    tile_slice(local_rope, (self.inner_rows, prepare.Dr), (part, 0)),
                    self.inner_rows,
                    prepare.Dn,
                    prepare.Dr,
                    prepare.rope_mode,
                    count,
                )
            # The NZ destination keeps its parent M128 pitch between N16 planes.
            # For an empty second half the previous image fills padding; only valid rows retire.
            _copy(
                tile_slice(packed_tile, (self.inner_rows, prepare.Dn), (part, 0)),
                _view(
                    packed_nope, shape=(self.inner_rows, prepare.Dn), data_format="nz"
                ),
            )
        activation_tile = nope_l1.next_read()
        rope_output = q_heads[head, None, KV_ELEMENTS : KV_ELEMENTS + prepare.Dr]
        _store_head_rows(
            tile_slice(rope_output, (self.rows, prepare.Dr), (row_tile, 0)),
            local_rope,
            valid,
            prepare.Dr,
        )
        output = q_heads[head, None, 0:KV_ELEMENTS]
        columns = KV_ELEMENTS // 2
        # MM3 left the three K64 WKB slabs in separate L1 slots. Reuse each
        # transposed B stripe across all 128 rows, restarting L0C for the next N256.
        for stripe in dsl.range_constexpr(2):
            for kt in dsl.range_constexpr(3):
                _copy(
                    _view(
                        a_l0.next_write(),
                        dtype=dtypes.bfloat16,
                        shape=(self.rows, 64),
                        data_format="nz",
                    ),
                    tile_slice(activation_tile, (self.rows, 64), (0, kt)),
                )
                _copy(
                    _view(
                        b_l0.next_write(),
                        dtype=dtypes.bfloat16,
                        shape=(columns, 64),
                        data_format="nz",
                    ),
                    tile_slice(wkb_slabs[kt], (64, columns), (0, stripe)),
                    transpose=True,
                )
                matmul(
                    accumulator,
                    _view(
                        a_l0.next_read(),
                        dtype=dtypes.bfloat16,
                        shape=(self.rows, 64),
                        data_format="nz",
                    ),
                    _view(
                        b_l0.next_read(),
                        dtype=dtypes.bfloat16,
                        shape=(columns, 64),
                        data_format="nz",
                    ),
                    init=kt == 0,
                )
            _copy(nope_ub.next_write()[:valid, None], accumulator[:valid, None])
            stripe_values = nope_ub.next_read()
            _store_head_rows(
                tile_slice(output, (self.rows, columns), (row_tile, stripe)),
                stripe_values,
                valid,
                columns,
            )
            if dsl.const_expr(stripe == 0):
                _accumulate_head_peak(
                    stripe_values, local_rope, partials, columns, prepare.Dr, valid
                )
            else:
                _accumulate_head_peak(stripe_values, None, partials, columns, 0, valid)

    @jit
    def _stage_head_result(self, result, valid, result_ub):
        for part in dsl.range_constexpr(self.rows // self.inner_rows):
            count = min(self.inner_rows, valid - part * self.inner_rows)
            if count > 0:
                _copy(
                    result_ub.next_write()[:count, None],
                    _mm3_tile(result, self.inner_rows, self.width, part, 0, count),
                )

    @jit
    def _finish_staged_prefill(
        self,
        rows,
        row_tile,
        head,
        prepare,
        rope_sin,
        rope_cos,
        scales,
        rope,
        matrices,
        operands,
        scratch,
        weights,
        weight_l2_ctl,
    ):
        valid = min(self.rows, rows - row_tile * self.rows)
        if dsl.const_expr(prepare.Dr and prepare.rope_mode):
            wave_sin, wave_cos, _ = rope
            _copy(
                wave_sin[:valid, None],
                tile_slice(rope_sin, (self.rows, prepare.Dr), (row_tile, 0)),
            )
            _copy(
                wave_cos[:valid, None],
                tile_slice(rope_cos, (self.rows, prepare.Dr), (row_tile, 0)),
            )
        self._finish_head(
            None,
            valid,
            row_tile,
            head,
            prepare,
            scales,
            rope,
            matrices,
            operands,
            scratch,
            weights,
            (True, False, 256),
            weight_l2_ctl,
        )

    @jit
    def _finish_head(
        self,
        result,
        valid,
        row_tile,
        head,
        prepare,
        scales,
        rope,
        matrices,
        operands,
        scratch,
        weights,
        flags,
        weight_l2_ctl,
    ):
        head_scales, activation_scale = scales
        wave_sin, wave_cos, local_rope = rope
        q_heads, q_matrix, scale_matrix, summary_matrix = matrices
        nope_l1, absorb_b, absorb_c, a_l0, b_l0 = operands
        packed_nope, result_ub, nope_ub, q_payload, scale_ub, partials = scratch
        head_weights, first_wkb, second_wkb = weights
        keep_wkb, reuse_b_slots, mm4_columns = flags
        q_width = KV_ELEMENTS + prepare.Dr
        if dsl.const_expr(self.result_slots == 2 and result is not None):
            self._stage_head_result(result, valid, result_ub)
        for part in dsl.range_constexpr(self.rows // self.inner_rows):
            count = min(self.inner_rows, valid - part * self.inner_rows)
            if count > 0:
                output_tile = row_tile * (self.rows // self.inner_rows) + part
                sin = wave_sin
                cos = wave_cos
                if dsl.const_expr(prepare.Dr and prepare.rope_mode):
                    sin = tile_slice(wave_sin, (self.inner_rows, prepare.Dr), (part, 0))
                    cos = tile_slice(wave_cos, (self.inner_rows, prepare.Dr), (part, 0))
                if dsl.const_expr(self.mx):
                    _copy(
                        nope_l1.next_write(),
                        _mm3_tile(
                            result,
                            self.inner_rows,
                            prepare.Dn,
                            part,
                            0,
                            self.inner_rows,
                        ),
                    )
                    if dsl.const_expr(prepare.Dr):
                        _copy(
                            result_ub.next_write()[:count, None],
                            _mm3_tile(
                                result,
                                self.inner_rows,
                                prepare.Dr,
                                part,
                                prepare.Dn // prepare.Dr,
                                count,
                            ),
                        )
                elif dsl.const_expr(self.result_slots == 1):
                    _copy(
                        result_ub.next_write()[:count, None],
                        _mm3_tile(result, self.inner_rows, self.width, part, 0, count),
                    )
                if dsl.const_expr(not self.mx or prepare.Dr):
                    _convert_head(
                        result_ub.next_read(),
                        not self.mx,
                        head_scales,
                        activation_scale,
                        packed_nope,
                        sin,
                        cos,
                        local_rope,
                        self.inner_rows,
                        prepare.Dn,
                        prepare.Dr,
                        prepare.rope_mode,
                        count,
                    )
                if dsl.const_expr(not self.mx):
                    # The VF filled the physical NZ order, including invalid M lanes.
                    _copy(
                        nope_l1.next_write(),
                        _view(
                            packed_nope,
                            shape=(self.inner_rows, prepare.Dn),
                            data_format="nz",
                        ),
                    )
                if dsl.const_expr(prepare.Dr and not self.quantize_q):
                    head_rope = q_heads[head, None, KV_ELEMENTS:q_width]
                    rope_tile = tile_slice(
                        head_rope, (self.inner_rows, prepare.Dr), (output_tile, 0)
                    )
                    _store_head_rows(rope_tile, local_rope, count, prepare.Dr)
                mm4_input = nope_l1.next_read()
                for kt in dsl.range_constexpr(prepare.Dn // 64):
                    if dsl.const_expr(keep_wkb):
                        weights = tile_slice(absorb_b, (64, KV_ELEMENTS), (kt, 0))
                    elif dsl.const_expr(reuse_b_slots and kt < 2):
                        weights = first_wkb if dsl.const_expr(kt == 0) else second_wkb
                    elif dsl.const_expr(reuse_b_slots and prepare.Dn == 192):
                        weights = absorb_b
                    else:
                        if dsl.const_expr(part != 0 or kt != 0):
                            _copy(
                                absorb_b,
                                tile_slice(head_weights, (64, KV_ELEMENTS), (kt, 0)),
                                l2_cache_ctl=0
                                if self.rows > self.inner_rows
                                else weight_l2_ctl,
                            )
                        weights = absorb_b
                    _copy(
                        _view(
                            a_l0.next_write(),
                            dtype=dtypes.bfloat16,
                            shape=(self.inner_rows, 64),
                            data_format="nz",
                        ),
                        tile_slice(mm4_input, (self.inner_rows, 64), (0, kt)),
                    )
                    activation = _view(
                        a_l0.next_read(),
                        dtype=dtypes.bfloat16,
                        shape=(self.inner_rows, 64),
                        data_format="nz",
                    )
                    for stripe in dsl.range_constexpr(KV_ELEMENTS // mm4_columns):
                        _copy(
                            _view(
                                b_l0.next_write(),
                                dtype=dtypes.bfloat16,
                                shape=(mm4_columns, 64),
                                data_format="nz",
                            ),
                            tile_slice(weights, (64, mm4_columns), (0, stripe)),
                            transpose=True,
                        )
                        matmul(
                            tile_slice(
                                absorb_c, (self.inner_rows, mm4_columns), (0, stripe)
                            ),
                            activation,
                            _view(
                                b_l0.next_read(),
                                dtype=dtypes.bfloat16,
                                shape=(mm4_columns, 64),
                                data_format="nz",
                            ),
                            init=kt == 0,
                        )
                nope_values = None
                if dsl.const_expr(self.quantize_q or self.summarize_q):
                    _copy(nope_ub.next_write()[:count, None], absorb_c[:count, None])
                    nope_values = nope_ub.next_read()
                if dsl.const_expr(self.quantize_q):
                    q_tile = tile_slice(
                        q_matrix, (self.inner_rows, q_width), (output_tile, head)
                    )
                    scale_tile = tile_slice(
                        scale_matrix, (self.inner_rows, 1), (output_tile, head)
                    )
                    _quantize_mx_head(
                        nope_values,
                        local_rope,
                        q_tile,
                        scale_tile,
                        q_payload,
                        scale_ub,
                        prepare.Dr,
                        count,
                        self.output_slots,
                        masked_q_encode=self.masked_q_encode,
                    )
                else:
                    head_output = q_heads[head, None, 0:KV_ELEMENTS]
                    output = tile_slice(
                        head_output, (self.inner_rows, KV_ELEMENTS), (output_tile, 0)
                    )
                    if dsl.const_expr(self.summarize_q):
                        _store_head_rows(output, nope_values, count, KV_ELEMENTS)
                        if dsl.const_expr(self.worker_q_peaks):
                            _accumulate_head_peak(
                                nope_values,
                                local_rope,
                                partials,
                                KV_ELEMENTS,
                                prepare.Dr,
                                count,
                            )
                        else:
                            records = tile_slice(
                                summary_matrix,
                                (
                                    self.inner_rows // PROJECTION_ROWS,
                                    MAXIMUM_PARTIAL_ELEMENTS,
                                ),
                                (output_tile, head),
                            )
                            _summarize_q_head(
                                nope_values,
                                local_rope,
                                prepare.Dr,
                                partials,
                                records,
                                count,
                            )
                    else:
                        _copy(output, absorb_c)


class _QueryPrepare:
    def __init__(self, N, Dn, Dr, w_qr_quant_mode, rope_mode, k_groups):
        self.k_groups = k_groups
        self.N = N
        self.Dn = Dn
        self.Dr = Dr
        self.w_qr_quant_mode = w_qr_quant_mode
        self.rope_mode = rope_mode

    @jit
    def run(
        self,
        wqb_matmul_fp32: Tensor,
        descale_qr: Tensor,
        descale_wqb: Tensor,
        rope_sin: Tensor,
        rope_cos: Tensor,
        q_nope_bf16: Tensor,
        q_rope_bf16: Tensor,
    ):
        width = self.Dn + self.Dr
        input_rows = _ProjectionRows(width, self.N * width, self.k_groups, 0)
        nope_rows = _ring_buffer(MemLoc.UB, (1, self.Dn), dtypes.bfloat16, depth=2)
        channel_scales = None
        activation_scale = None
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            scale_rows = self.N if dsl.const_expr(self.N <= 4) else 1
            channel_scales = _buffer(MemLoc.UB, (scale_rows, width), dtypes.float32)
            activation_scale = _buffer(MemLoc.UB, (1,), dtypes.float32)
            _copy(activation_scale, descale_qr)
        rope_rows = None
        rope_sin_buffer = None
        rope_cos_buffer = None
        if dsl.const_expr(self.Dr):
            rope_rows = _ring_buffer(MemLoc.UB, (1, self.Dr), dtypes.bfloat16, depth=2)
            if dsl.const_expr(self.rope_mode):
                rope_sin_buffer = _buffer(MemLoc.UB, (1, self.Dr), dtypes.bfloat16)
                rope_cos_buffer = _buffer(MemLoc.UB, (1, self.Dr), dtypes.bfloat16)
        tasks = q_nope_bf16.shape[0]
        begin = tasks * get_block_idx() // get_block_num()
        end = tasks * (get_block_idx() + 1) // get_block_num()
        reuse_channel_scales = False
        if dsl.const_expr(self.w_qr_quant_mode == 2 and self.N <= 4):
            # At least two complete head cycles amortize the table load, even
            # when this worker starts midway through a token's head sequence.
            reuse_channel_scales = end - begin >= 2 * self.N
            if reuse_channel_scales:
                _copy(channel_scales, descale_wqb.view((self.N, width)))
        for task in range(begin, end):
            row = task // self.N
            head = task % self.N
            values = input_rows.read(wqb_matmul_fp32, row, head)
            scale_offset = 0
            if dsl.const_expr(self.w_qr_quant_mode == 2):
                if reuse_channel_scales:
                    scale_offset = head * width
                else:
                    _copy(
                        channel_scales[:1, None],
                        tile_slice(descale_wqb, (1, width), (0, head)),
                    )
            nope = nope_rows.next_write()
            rope = None
            if dsl.const_expr(self.Dr):
                rope = rope_rows.next_write()
                if dsl.const_expr(self.rope_mode):
                    _copy(rope_sin_buffer, tile_slice(rope_sin, (1, self.Dr), (row, 0)))
                    _copy(rope_cos_buffer, tile_slice(rope_cos, (1, self.Dr), (row, 0)))
            with vf(mode="simd"):
                mask = rr.full_mask()
                scale = (
                    rr.vload_broadcast(activation_scale, 0)
                    if dsl.const_expr(self.w_qr_quant_mode == 2)
                    else rr.vdups(1.0, dtypes.float32, mask=mask)
                )
                for col in range(0, self.Dn, VECTOR_FLOAT_ELEMENTS):
                    value = rr.vload(values, col)
                    if dsl.const_expr(self.w_qr_quant_mode == 2):
                        value = rr.vmul(
                            value,
                            rr.vload(channel_scales, scale_offset + col),
                            mask=mask,
                        )
                        value = rr.vmul(value, scale, mask=mask)
                    _store_bf16(value, nope, col, mask)
                if dsl.const_expr(self.Dr):
                    value = rr.vload(values, self.Dn)
                    if dsl.const_expr(self.w_qr_quant_mode == 2):
                        value = rr.vmul(
                            value,
                            rr.vload(channel_scales, scale_offset + self.Dn),
                            mask=mask,
                        )
                        value = rr.vmul(value, scale, mask=mask)
                    _store_rope(
                        value,
                        rope_sin_buffer,
                        rope_cos_buffer,
                        0,
                        rope,
                        0,
                        self.rope_mode,
                    )
            _copy(
                tile_slice(q_nope_bf16, (1, self.Dn), (task, 0)), nope_rows.next_read()
            )
            if dsl.const_expr(self.Dr):
                _copy(
                    tile_slice(q_rope_bf16, (1, self.Dr), (task, 0)),
                    rope_rows.next_read(),
                )


@jit
def _encode_cache_group(first, second, payload, scales, group, mask):
    # A 128-element group fits in two FP32 registers. Keep both for the cast after amax.
    zero = rr.vdups(0.0, dtypes.float32, mask=mask)
    one = rr.vdups(1.0, dtypes.float32, mask=mask)
    maximum = rr.vmax(rr.vabs(first, mask=mask), rr.vabs(second, mask=mask), mask=mask)
    has_nan = rr.vmax(
        rr.vselect(one, zero, cond_mask=rr.vne(first, first, mask=mask)),
        rr.vselect(one, zero, cond_mask=rr.vne(second, second, mask=mask)),
        mask=mask,
    )
    amax = rr.vdup(rr.vreduce_max(maximum, mask=mask), mask=mask)
    nan_seen = rr.vdup(rr.vreduce_max(has_nan, mask=mask), mask=mask)
    scale = rr.vdiv(
        rr.vmaxs(amax, CACHE_AMAX_FLOOR, mask=mask),
        rr.vdups(E4M3_MAX_VALUE, dtypes.float32, mask=mask),
        mask=mask,
        precision_mode=True,
    )
    nan = rr.vreinterpret(
        rr.vdups(2143289344, dtypes.uint32, mask=mask), dtypes.float32
    )
    scale = rr.vselect(nan, scale, cond_mask=rr.vgts(nan_seen, 0.0, mask=mask))
    rr.vstore_first(scales, group, scale)
    offset = group * GROUP_ELEMENTS
    encoded = _quantize_cast(
        rr.vdiv(first, scale, mask=mask, precision_mode=True), mask, False
    )
    rr.vstore_pack(payload, offset, encoded, mask, pack_mode=rr.PackMode.B32_TO_B8)
    encoded = _quantize_cast(
        rr.vdiv(second, scale, mask=mask, precision_mode=True), mask, False
    )
    rr.vstore_pack(
        payload,
        offset + VECTOR_FLOAT_ELEMENTS,
        encoded,
        mask,
        pack_mode=rr.PackMode.B32_TO_B8,
    )


@jit
def _cache_rope_input(values, weight_scales, activation_scale, mask, kr_partials=None):
    if dsl.const_expr(kr_partials is not None):
        # Two CKV groups precede [K group, route, channel]. Merge the two
        # K2048 sums of each route before combining the four HiF8 lanes.
        start = 2 * KV_ELEMENTS
        stride = 4 * VECTOR_FLOAT_ELEMENTS
        value = rr.vadd(
            rr.vload(kr_partials, start),
            rr.vload(kr_partials, start + stride),
            mask=mask,
        )
        for route in dsl.range_constexpr(1, 4):
            offset = start + route * VECTOR_FLOAT_ELEMENTS
            pair = rr.vadd(
                rr.vload(kr_partials, offset),
                rr.vload(kr_partials, offset + stride),
                mask=mask,
            )
            value = rr.vadd(value, pair, mask=mask)
    else:
        value = rr.vload(values, KV_ELEMENTS)
    if dsl.const_expr(weight_scales is not None):
        value = rr.vmul(value, rr.vload(weight_scales, KV_ELEMENTS), mask=mask)
        value = rr.vmuls(value, activation_scale, mask=mask)
    return value


@jit
def _sum_roundoff(a, b, total, mask):
    # TwoSum recovers the low bits lost in total = RN(a + b).
    b_part = rr.vsub(total, a, mask=mask)
    a_part = rr.vsub(total, b_part, mask=mask)
    return rr.vadd(
        rr.vsub(a, a_part, mask=mask), rr.vsub(b, b_part, mask=mask), mask=mask
    )


@jit
def _kr_sum_error(partials, total, mask):
    width = KV_ELEMENTS + VECTOR_FLOAT_ELEMENTS
    a = rr.vload(partials, KV_ELEMENTS)
    b = rr.vload(partials, width + KV_ELEMENTS)
    c = rr.vload(partials, 2 * width + KV_ELEMENTS)
    pair = rr.vadd(a, b, mask=mask)
    first_error = _sum_roundoff(a, b, pair, mask)
    last_error = _sum_roundoff(pair, c, total, mask)
    return rr.vadd(first_error, last_error, mask=mask)


@jit
def _rotate_kr(value, cosine, signed_sine, partner, mask):
    direct = rr.vmul(value, cosine, mask=mask)
    cross = rr.vmul(rr.vgather_reg(value, partner), signed_sine, mask=mask)
    return rr.vadd(direct, cross, mask=mask)


@jit
def _store_compact_kr(
    value,
    partials,
    rope_sin,
    rope_cos,
    output,
    mask,
    weight_scales=None,
    activation_scale=1.0,
):
    error = _kr_sum_error(partials, value, mask)
    # RoPE mode 2 pairs lane i with i xor 32. Negate sine only in the lower half.
    half = VECTOR_FLOAT_ELEMENTS // 2
    lower = rr.update_mask(half, elem_bits=32)[0]
    partner = rr.vbitwise_xor(
        rr.varange(0, dtypes.uint32),
        rr.vdups(half, dtypes.uint32, mask=mask),
        mask=mask,
    )
    sine = rr.vcast(
        rr.vload_unpack(rope_sin, 0, unpack_mode=rr.UnpackMode.UNPACK2),
        dtypes.float32,
        mask=mask,
    )
    cosine = rr.vcast(
        rr.vload_unpack(rope_cos, 0, unpack_mode=rr.UnpackMode.UNPACK2),
        dtypes.float32,
        mask=mask,
    )
    signed_sine = rr.vselect(rr.vneg(sine, mask=mask), sine, cond_mask=lower)
    if dsl.const_expr(weight_scales is not None):
        # HiF8 can lose the low bits again if added before dequantization.
        # Rotate them separately so they survive cancellation in the main sum.
        scales = rr.vload(weight_scales, KV_ELEMENTS)
        main = rr.vmuls(rr.vmul(value, scales, mask=mask), activation_scale, mask=mask)
        low = rr.vmuls(rr.vmul(error, scales, mask=mask), activation_scale, mask=mask)
        original = _rotate_kr(main, cosine, signed_sine, partner, mask)
        corrected = rr.vadd(
            original, _rotate_kr(low, cosine, signed_sine, partner, mask), mask=mask
        )
    else:
        original = _rotate_kr(value, cosine, signed_sine, partner, mask)
        corrected = _rotate_kr(
            rr.vadd(value, error, mask=mask), cosine, signed_sine, partner, mask
        )
    # Preserve the existing result unless the rotation amplifies the change
    # beyond BF16 unit roundoff. A strict comparison also retains NaN/Inf.
    magnitude = rr.vmax(
        rr.vabs(original, mask=mask), rr.vabs(corrected, mask=mask), mask=mask
    )
    change = rr.vabs(rr.vsub(corrected, original, mask=mask), mask=mask)
    use_corrected = rr.vgt(
        change, rr.vmuls(magnitude, BF16_UNIT_ROUNDOFF, mask=mask), mask=mask
    )
    result = rr.vselect(corrected, original, cond_mask=use_corrected)
    _store_rope_part(result, output, 0, mask, True, 1, 1.0)


@jit
def _kr_product_parts(value, residual, coefficient, mask):
    # The leading 16 significand bits times a BF16 coefficient fit in FP32
    # for normal, finite products. Carry the rest through cancellation.
    bits = rr.vreinterpret(value, dtypes.uint32)
    top = rr.vreinterpret(
        rr.vshl(rr.vshr(bits, 8, mask=mask), 8, mask=mask), dtypes.float32
    )
    tail = rr.vadd(rr.vsub(value, top, mask=mask), residual, mask=mask)
    return rr.vmul(top, coefficient, mask=mask), rr.vmul(tail, coefficient, mask=mask)


@jit
def _store_mx_kr(partials, start, parts, rope_sin, rope_cos, output, mask, rope_mode):
    high = rr.vload(partials, start)
    low = rr.vdups(0.0, dtypes.float32, mask=mask)
    for part in range(1, parts):
        rhs = rr.vload(partials, start + part * VECTOR_FLOAT_ELEMENTS)
        total = rr.vadd(high, rhs, mask=mask)
        low = rr.vadd(low, _sum_roundoff(high, rhs, total, mask), mask=mask)
        high = total

    # Both halves use the same channel pairs with their own coefficients.
    half = rr.update_mask(VECTOR_FLOAT_ELEMENTS // 2, elem_bits=32)[0]
    sin = rr.vcast(
        rr.vload_unpack(rope_sin, 0, unpack_mode=rr.UnpackMode.UNPACK2),
        dtypes.float32,
        mask=mask,
    )
    cos = rr.vcast(
        rr.vload_unpack(rope_cos, 0, unpack_mode=rr.UnpackMode.UNPACK2),
        dtypes.float32,
        mask=mask,
    )
    left = rr.vselect(cos, sin, cond_mask=half)
    right = rr.vselect(rr.vneg(sin, mask=mask), cos, cond_mask=half)
    if dsl.const_expr(rope_mode == 2):
        # Pair j with j + 32 in both the main sum and its rounding residual.
        half_width = VECTOR_FLOAT_ELEMENTS // 2
        first = rr.vbitwise_and(
            rr.varange(0, dtypes.uint32),
            rr.vdups(half_width - 1, dtypes.uint32, mask=mask),
            mask=mask,
        )
        second = rr.vadds(first, half_width, mask=mask)
        hi_a, hi_b = rr.vgather_reg(high, first), rr.vgather_reg(high, second)
        lo_a, lo_b = rr.vgather_reg(low, first), rr.vgather_reg(low, second)
    else:
        hi_a, hi_b = rr.vdeinterleave(high, high)
        lo_a, lo_b = rr.vdeinterleave(low, low)
    main_a, tail_a = _kr_product_parts(hi_a, lo_a, left, mask)
    main_b, tail_b = _kr_product_parts(hi_b, lo_b, right, mask)
    result = rr.vadd(
        rr.vadd(main_a, main_b, mask=mask),
        rr.vadd(tail_a, tail_b, mask=mask),
        mask=mask,
    )
    _store_rope_part(result, output, 0, mask, True, 1, 1.0)


class _Cache:
    """Reduce one KVA row, normalize its KV columns, and scatter the encoded cache payload."""

    def __init__(
        self,
        Dr,
        w_qr_quant_mode,
        qkv_quant_mode,
        cache_mode,
        rope_mode,
        k_groups,
        split_m,
        hif_prefill=False,
        compact_window=False,
        kr_parts=0,
    ):
        self.kr_parts = kr_parts
        self.input_width = KV_ELEMENTS if kr_parts else KV_ELEMENTS + Dr
        self.Dr = Dr
        self.k_groups = k_groups
        self.split_m = split_m
        self.w_qr_quant_mode = w_qr_quant_mode
        self.qkv_quant_mode = qkv_quant_mode
        self.cache_mode = cache_mode
        self.rope_mode = rope_mode
        compact_split = compact_window and k_groups == 3 and Dr == VECTOR_FLOAT_ELEMENTS
        self.compensate_kr = compact_split and (
            w_qr_quant_mode,
            qkv_quant_mode,
            rope_mode,
        ) in ((1, 1, 2), (2, 0, 2))
        self.fuse_cache_rope = (
            hif_prefill
            and (Dr, rope_mode, w_qr_quant_mode) == (64, 1, 2)
            and qkv_quant_mode in (0, 3)
        )
        self.payload_bytes = cache_row_bytes(Dr, qkv_quant_mode)
        # Projection inputs and, for split K, their sums each have two UB slots.
        row_bytes = self.input_width * FLOAT_BYTES
        payload_slot = (
            (self.payload_bytes + FRACTAL_BYTES - 1) // FRACTAL_BYTES * FRACTAL_BYTES
        )
        self.ub_bytes = 2 * (k_groups + int(k_groups > 1)) * row_bytes
        self.ub_bytes += 2 * kr_parts * Dr * FLOAT_BYTES
        self.ub_bytes += 2 * payload_slot + KV_ELEMENTS * FLOAT_BYTES
        if w_qr_quant_mode == 2:
            self.ub_bytes += (KV_ELEMENTS + Dr) * FLOAT_BYTES
        if rope_mode:
            self.ub_bytes += 2 * Dr * BF16_BYTES

    @jit
    def run(
        self,
        kva_matmul_fp32: Tensor,
        norm_weight: Tensor,
        descale_x: Tensor,
        descale_wkva: Tensor,
        rope_sin: Tensor,
        rope_cos: Tensor,
        quant_scale_kv: Tensor,
        kv_cache: Tensor,
        cache_index: Tensor,
        norm_eps: float,
        kvr_scale: float,
        token_span=None,
    ):
        width = KV_ELEMENTS + self.Dr
        input_rows = _ProjectionRows(
            self.input_width,
            self.input_width,
            self.k_groups,
            0,
            self.kr_parts * self.Dr,
        )
        gamma = _buffer(MemLoc.UB, (1, KV_ELEMENTS), dtypes.float32)
        payload_rows = _ring_buffer(
            MemLoc.UB, (1, self.payload_bytes), dtypes.uint8, depth=2
        )
        cache_scale = 1.0
        activation_scale = 1.0
        weight_scales = None
        rope_sin_buffer = None
        rope_cos_buffer = None
        if dsl.const_expr(self.qkv_quant_mode in (2, 3)):
            cache_scale = quant_scale_kv[0]
        if dsl.const_expr(self.w_qr_quant_mode == 2):
            weight_scales = _buffer(MemLoc.UB, (1, width), dtypes.float32)
            activation_scale = descale_x[0]
        if dsl.const_expr(self.Dr and self.rope_mode):
            rope_sin_buffer = _buffer(MemLoc.UB, (1, self.Dr), dtypes.bfloat16)
            rope_cos_buffer = _buffer(MemLoc.UB, (1, self.Dr), dtypes.bfloat16)
        begin, end, token_stride = _task_range(
            kva_matmul_fp32.shape[0], 1, False, self.split_m
        )
        if dsl.const_expr(token_span is not None):
            # The split is a multiple of the MIX grid. Keep global token IDs
            # for KVA, RoPE and cache_index, including skipped cache slots.
            begin = begin + token_span[0]
            end = token_span[1]
        if begin < end:
            _copy(gamma, norm_weight)
            if dsl.const_expr(self.w_qr_quant_mode == 2):
                _copy(weight_scales, descale_wkva)
        for token in range(begin, end, token_stride):
            slot = cache_index[token]
            if slot >= 0 and slot < kv_cache.shape[0] * kv_cache.shape[1]:
                # Split KR partials follow the CKV groups and bypass RMSNorm.
                partials = input_rows.load_partials(kva_matmul_fp32, token)
                values = input_rows.sum_partials(partials)
                if dsl.const_expr(self.Dr and self.rope_mode):
                    _copy(
                        rope_sin_buffer, tile_slice(rope_sin, (1, self.Dr), (token, 0))
                    )
                    _copy(
                        rope_cos_buffer, tile_slice(rope_cos, (1, self.Dr), (token, 0))
                    )
                payload = payload_rows.next_write()
                kv_target = payload
                group_scales = None
                if dsl.const_expr(self.qkv_quant_mode == 0):
                    kv_target = _view(payload, dtype=dtypes.bfloat16, shape=(1, width))
                elif dsl.const_expr(self.qkv_quant_mode == 1):
                    group_scales = _view(
                        payload,
                        dtype=dtypes.float32,
                        shape=(1, GROUP_COUNT),
                        offset=KV_ELEMENTS + BF16_BYTES * self.Dr,
                    )
                with vf(mode="simd"):
                    mask = rr.full_mask()
                    denominator = _rms_denominator(
                        values,
                        KV_ELEMENTS,
                        weight_scales,
                        activation_scale,
                        norm_eps,
                        mask,
                    )
                    if dsl.const_expr(self.qkv_quant_mode == 1):
                        for group in range(GROUP_COUNT):
                            offset = group * GROUP_ELEMENTS
                            first = _normalized_vector(
                                values, gamma, offset, denominator, kvr_scale, mask
                            )
                            second = _normalized_vector(
                                values,
                                gamma,
                                offset + VECTOR_FLOAT_ELEMENTS,
                                denominator,
                                kvr_scale,
                                mask,
                            )
                            _encode_cache_group(
                                first, second, kv_target, group_scales, group, mask
                            )
                    else:
                        for offset in range(0, KV_ELEMENTS, VECTOR_FLOAT_ELEMENTS):
                            value = _normalized_vector(
                                values, gamma, offset, denominator, kvr_scale, mask
                            )
                            if dsl.const_expr(self.qkv_quant_mode == 0):
                                encoded = rr.vcast(
                                    _bf16_sat_input(value, mask),
                                    dtypes.bfloat16,
                                    mask=mask,
                                    rounding=RoundingMode.RN,
                                    reg_layout=RegLayout.ZERO,
                                )
                                rr.vstore_pack(
                                    kv_target,
                                    offset,
                                    encoded,
                                    mask,
                                    pack_mode=rr.PackMode.B32_TO_B16,
                                )
                            else:
                                value = rr.vmuls(value, cache_scale, mask=mask)
                                encoded = _quantize_cast(
                                    value, mask, self.qkv_quant_mode == 3
                                )
                                rr.vstore_pack(
                                    kv_target,
                                    offset,
                                    rr.vreinterpret(encoded, dtypes.float8_e4m3fn),
                                    mask,
                                    pack_mode=rr.PackMode.B32_TO_B8,
                                )
                    if dsl.const_expr(self.fuse_cache_rope):
                        kr = _cache_rope_input(
                            values, weight_scales, activation_scale, mask
                        )
                        _store_rope(
                            kr,
                            rope_sin_buffer,
                            rope_cos_buffer,
                            0,
                            kv_target,
                            KV_ELEMENTS,
                            self.rope_mode,
                            cache_sat=True,
                            quant_mode=self.qkv_quant_mode,
                            cache_scale=cache_scale,
                        )
                if dsl.const_expr(self.Dr != 0 and not self.fuse_cache_rope):
                    kr_target = payload
                    kr_offset = KV_ELEMENTS
                    if dsl.const_expr(self.qkv_quant_mode in (0, 1)):
                        kr_offset_bytes = (
                            KV_ELEMENTS * BF16_BYTES
                            if self.qkv_quant_mode == 0
                            else KV_ELEMENTS
                        )
                        kr_target = _view(
                            payload,
                            dtype=dtypes.bfloat16,
                            shape=(1, self.Dr),
                            offset=kr_offset_bytes,
                        )
                        kr_offset = 0
                    with vf(mode="simd"):
                        mask = rr.full_mask()
                        if dsl.const_expr(self.kr_parts and self.w_qr_quant_mode == 1):
                            _store_mx_kr(
                                partials,
                                self.k_groups * KV_ELEMENTS,
                                self.kr_parts,
                                rope_sin_buffer,
                                rope_cos_buffer,
                                kr_target,
                                mask,
                                self.rope_mode,
                            )
                        elif dsl.const_expr(self.compensate_kr):
                            _store_compact_kr(
                                rr.vload(values, KV_ELEMENTS),
                                partials,
                                rope_sin_buffer,
                                rope_cos_buffer,
                                kr_target,
                                mask,
                                weight_scales,
                                activation_scale,
                            )
                        else:
                            value = _cache_rope_input(
                                values,
                                weight_scales,
                                activation_scale,
                                mask,
                                partials if dsl.const_expr(self.kr_parts) else None,
                            )
                            _store_rope(
                                value,
                                rope_sin_buffer,
                                rope_cos_buffer,
                                0,
                                kr_target,
                                kr_offset,
                                self.rope_mode,
                                cache_sat=True,
                                quant_mode=self.qkv_quant_mode,
                                cache_scale=cache_scale,
                            )
                block_size = kv_cache.shape[1]
                row = slot % block_size
                # Anchor the page before reshaping its packed bytes: stride(0) may include padding.
                page = tile_slice(
                    kv_cache,
                    dsl.make_tiler(
                        (1, block_size, 1, self.payload_bytes), alignment=(1, 1, 1, 16)
                    ),
                    (slot // block_size, 0, 0, 0),
                )
                if dsl.const_expr(self.cache_mode == 0):
                    cache_rows = page.view((block_size, self.payload_bytes))
                    _copy(
                        tile_slice(cache_rows, (1, self.payload_bytes), (row, 0)),
                        payload_rows.next_read(),
                    )
                else:
                    planes = self.payload_bytes // FRACTAL_BYTES
                    plane_rows = page.view((planes, block_size * FRACTAL_BYTES))
                    _copy(
                        tile_slice(plane_rows, (planes, FRACTAL_BYTES), (0, row)),
                        _view(payload_rows.next_read(), shape=(planes, FRACTAL_BYTES)),
                    )


@jit
def _accumulate_head_peak(nope, rope, peak, width, dr, count):
    # NoPE widths are multiples of 256. With the sign bit cleared, BF16 bit
    # patterns sort by magnitude, with every NaN above infinity.
    with vf(mode="simd"):
        mask16 = rr.full_mask(elem_bits=16)
        rr.vmem_bar("vst_vld")
        magnitude = rr.vdups(BF16_MAGNITUDE_MASK, dtypes.uint16, mask=mask16)
        even = rr.vload(peak, 0)
        odd = even
        for pair in range(count * width // (2 * VECTOR_BF16_ELEMENTS)):
            offset = pair * 2 * VECTOR_BF16_ELEMENTS
            a = rr.vreinterpret(rr.vload(nope, offset), dtypes.uint16)
            b = rr.vreinterpret(
                rr.vload(nope, offset + VECTOR_BF16_ELEMENTS), dtypes.uint16
            )
            even = rr.vmax(
                even, rr.vbitwise_and(a, magnitude, mask=mask16), mask=mask16
            )
            odd = rr.vmax(odd, rr.vbitwise_and(b, magnitude, mask=mask16), mask=mask16)
        if dsl.const_expr(dr):
            for segment in range(count * dr // VECTOR_BF16_ELEMENTS):
                r = rr.vreinterpret(
                    rr.vload(rope, segment * VECTOR_BF16_ELEMENTS), dtypes.uint16
                )
                even = rr.vmax(
                    even, rr.vbitwise_and(r, magnitude, mask=mask16), mask=mask16
                )
            if count % 2 != 0:
                # One 64-element RoPE row remains. UNPACK2 zero-fills the other lanes.
                tail = rr.vload_unpack(
                    rope, (count - 1) * dr, unpack_mode=rr.UnpackMode.UNPACK2
                )
                absolute = rr.vbitwise_and(
                    rr.vreinterpret(tail, dtypes.uint16), magnitude, mask=mask16
                )
                odd = rr.vmax(odd, absolute, mask=mask16)
        rr.vstore(peak, 0, rr.vmax(even, odd, mask=mask16), mask16)


@jit
def _publish_bf16_peak(peak, destination):
    record = _buffer(MemLoc.UB, (1, MAXIMUM_PARTIAL_ELEMENTS), dtypes.float32)
    with vf(mode="simd"):
        mask16 = rr.full_mask(elem_bits=16)
        mask = rr.full_mask()
        rr.vmem_bar("vst_vld")
        largest = rr.vdup(rr.vreduce_max(rr.vload(peak, 0), mask=mask16), mask=mask16)
        # Both halves hold the broadcast BF16 peak. Moving the low half to bits 31:16 gives its FP32 encoding.
        fp32_bits = rr.vshl(
            rr.vreinterpret_lanes(largest, dtypes.uint32), 16, mask=mask
        )
        nan = rr.vgts(fp32_bits, FP32_INFINITY_BITS, mask=mask)
        value = rr.vreinterpret(fp32_bits, dtypes.float32)
        zero = rr.vdups(0.0, dtypes.float32, mask=mask)
        maximum = rr.vselect(zero, value, cond_mask=nan)
        has_nan = rr.vselect(
            rr.vdups(1.0, dtypes.float32, mask=mask), zero, cond_mask=nan
        )
        lanes = rr.varange(0, dtypes.int32)
        packed = rr.vselect(maximum, zero, cond_mask=rr.veqs(lanes, 0, mask=mask))
        packed = rr.vselect(has_nan, packed, cond_mask=rr.veqs(lanes, 1, mask=mask))
        rr.vstore(
            record, 0, packed, rr.update_mask(MAXIMUM_PARTIAL_ELEMENTS, elem_bits=32)[0]
        )
    _copy(destination, record)


@jit
def _q_segment_amax(values, base, width, maximum, nan_flags, zero, one, mask):
    storage = _Bfloat16Storage()
    for offset in range(0, width, VECTOR_FLOAT_ELEMENTS):
        value = storage.load(values, base + offset)
        maximum = rr.vmax(maximum, rr.vabs(value, mask=mask), mask=mask)
        is_nan = rr.vne(value, value, mask=mask)
        nan_flags = rr.vmax(
            nan_flags, rr.vselect(one, zero, cond_mask=is_nan), mask=mask
        )
    return maximum, nan_flags


@jit
def _summarize_q_head(nope, rope, dr, partials, records, count):
    # Each 16-token group writes one 32-byte DMA block per head.
    # Consume the BF16 values rounded by MM4 FIXPIPE and RoPE.
    group_rows = PROJECTION_ROWS
    groups = (count + group_rows - 1) // group_rows
    with vf(mode="simd"):
        if dsl.const_expr(dr):
            rr.vmem_bar("vst_vld")
        mask = rr.full_mask()
        record_mask = rr.update_mask(MAXIMUM_PARTIAL_ELEMENTS, elem_bits=32)[0]
        zero = rr.vdups(0.0, dtypes.float32, mask=mask)
        one = rr.vdups(1.0, dtypes.float32, mask=mask)
        lanes = rr.varange(0, dtypes.int32)
        for group in range(groups):
            maximum = zero
            nan_flags = zero
            for row in range(group * group_rows, min((group + 1) * group_rows, count)):
                maximum, nan_flags = _q_segment_amax(
                    nope,
                    row * KV_ELEMENTS,
                    KV_ELEMENTS,
                    maximum,
                    nan_flags,
                    zero,
                    one,
                    mask,
                )
                if dsl.const_expr(dr):
                    maximum, nan_flags = _q_segment_amax(
                        rope, row * dr, dr, maximum, nan_flags, zero, one, mask
                    )
            group_max = rr.vdup(rr.vreduce_max(maximum, mask=mask), mask=mask)
            group_nan = rr.vdup(rr.vreduce_max(nan_flags, mask=mask), mask=mask)
            packed = rr.vselect(group_max, zero, cond_mask=rr.veqs(lanes, 0, mask=mask))
            packed = rr.vselect(
                group_nan, packed, cond_mask=rr.veqs(lanes, 1, mask=mask)
            )
            rr.vstore(partials, group * MAXIMUM_PARTIAL_ELEMENTS, packed, record_mask)
    _store_head_rows(records, partials, groups, MAXIMUM_PARTIAL_ELEMENTS)


@jit
def _encode_q_segment(
    values,
    base,
    width,
    payload,
    destination,
    denominator,
    gain,
    is_zero,
    zero,
    mask,
    divide_mask=None,
):
    storage = _Bfloat16Storage()
    active = mask if dsl.const_expr(divide_mask is None) else divide_mask
    for offset in range(0, width, VECTOR_FLOAT_ELEMENTS):
        value = storage.load(values, base + offset)
        normalized = rr.vdiv(
            rr.vmul(value, gain, mask=active),
            denominator,
            mask=active,
            precision_mode=False,
        )
        if dsl.const_expr(divide_mask is None):
            normalized = rr.vselect(zero, normalized, cond_mask=is_zero)
        encoded = _quantize_cast(normalized, mask, False)
        rr.vstore_pack(
            payload,
            destination + offset,
            encoded,
            mask,
            pack_mode=rr.PackMode.B32_TO_B8,
        )


@jit
def _quantize_q_row(values, width, rope, dr, payload, scales, row, nope_right=None):
    mask = rr.full_mask()
    zero = rr.vdups(0.0, dtypes.float32, mask=mask)
    one = rr.vdups(1.0, dtypes.float32, mask=mask)
    columns = width if dsl.const_expr(nope_right is None) else width // 2
    offset = row * columns
    maximum, nan_flags = _q_segment_amax(
        values, offset, columns, zero, zero, zero, one, mask
    )
    if dsl.const_expr(nope_right is not None):
        maximum, nan_flags = _q_segment_amax(
            nope_right, offset, columns, maximum, nan_flags, zero, one, mask
        )
    if dsl.const_expr(dr):
        maximum, nan_flags = _q_segment_amax(
            rope, row * dr, dr, maximum, nan_flags, zero, one, mask
        )
    amax = rr.vdup(rr.vreduce_max(maximum, mask=mask), mask=mask)
    scale = _dynamic_descale(amax, mask, False)
    has_nan = rr.vdup(rr.vreduce_max(nan_flags, mask=mask), mask=mask)
    quiet_nan = rr.vreinterpret(
        rr.vdups(FP32_QUIET_NAN_BITS, dtypes.uint32, mask=mask), dtypes.float32
    )
    scale = rr.vselect(quiet_nan, scale, cond_mask=rr.vgts(has_nan, 0.0, mask=mask))
    rr.vstore_first(scales, row * scales.stride[0], scale)
    scale, gain = _encoding_divisor(scale, mask)
    is_zero = rr.veq(scale, zero, mask=mask)
    denominator = rr.vselect(one, scale, cond_mask=is_zero)
    destination = row * (width + dr)
    _encode_q_segment(
        values,
        offset,
        columns,
        payload,
        destination,
        denominator,
        gain,
        is_zero,
        zero,
        mask,
    )
    if dsl.const_expr(nope_right is not None):
        _encode_q_segment(
            nope_right,
            offset,
            columns,
            payload,
            destination + columns,
            denominator,
            gain,
            is_zero,
            zero,
            mask,
        )
    if dsl.const_expr(dr):
        _encode_q_segment(
            rope,
            row * dr,
            dr,
            payload,
            destination + width,
            denominator,
            gain,
            is_zero,
            zero,
            mask,
        )


@jit
def _q_bf16_row_absmax(
    values,
    width,
    rope,
    dr,
    row,
    magnitude_mask,
    mask16,
    mask32,
    nope_right=None,
    seed_from_data=False,
):
    # Positive BF16 encodings sort by magnitude. Every NaN sorts above +Inf,
    # so the unsigned maximum also carries the NaN flag through the reduction.
    packed_lanes = 2 * VECTOR_FLOAT_ELEMENTS
    even = rr.vdups(0, dtypes.uint16, mask=mask16)
    odd = even
    stripe_width = width if dsl.const_expr(nope_right is None) else width // 2
    stripe_segments = stripe_width // packed_lanes
    for segment in dsl.range_constexpr(width // packed_lanes):
        stripe = values if dsl.const_expr(segment < stripe_segments) else nope_right
        offset = row * stripe_width + segment % stripe_segments * packed_lanes
        raw = rr.vreinterpret(rr.vload(stripe, offset), dtypes.uint16)
        magnitude = rr.vbitwise_and(raw, magnitude_mask, mask=mask16)
        # The first two unsigned magnitudes can seed the two independent
        # reduction chains directly, including for signed zero and NaN.
        if dsl.const_expr(seed_from_data and segment == 0):
            even = magnitude
        elif dsl.const_expr(seed_from_data and segment == 1):
            odd = magnitude
        elif dsl.const_expr(segment % 2 == 0):
            even = rr.vmax(even, magnitude, mask=mask16)
        else:
            odd = rr.vmax(odd, magnitude, mask=mask16)
    if dsl.const_expr(dr or width % packed_lanes):
        # RoPE is 64 BF16s, either separate or appended to the 512 NoPEs.
        # UNPACK2 loads just those 64 elements and zero-fills the other lanes.
        if dsl.const_expr(dr):
            tail = rr.vload_unpack(rope, row * dr, unpack_mode=rr.UnpackMode.UNPACK2)
        else:
            tail = rr.vload_unpack(
                values,
                row * width + width - VECTOR_FLOAT_ELEMENTS,
                unpack_mode=rr.UnpackMode.UNPACK2,
            )
        magnitude = rr.vbitwise_and(
            rr.vreinterpret(tail, dtypes.uint16), magnitude_mask, mask=mask16
        )
        even = rr.vmax(even, magnitude, mask=mask16)
    largest = rr.vmax(even, odd, mask=mask16)
    bits = rr.vdup(rr.vreduce_max(largest, mask=mask16), mask=mask16)
    return rr.vcast(rr.vreinterpret(bits, dtypes.bfloat16), dtypes.float32, mask=mask32)


@jit
def _store_q_scale_batch(values, width, rope, dr, scales, first, nope_right, full_rows):
    # A full prefill tile has at most 64 rows. Pack its peaks densely for
    # one precise division, leaving the 32-byte UB pitch to the final scatter.
    rows = Q_SCALE_BATCH_ROWS if dsl.const_expr(full_rows is None) else full_rows
    lane_stride = scales.stride[0] if dsl.const_expr(full_rows is None) else 1
    mask = rr.full_mask()
    mask16 = rr.full_mask(elem_bits=16)
    magnitude_mask = rr.vdups(BF16_MAGNITUDE_MASK, dtypes.uint16, mask=mask16)
    zero = rr.vdups(0.0, dtypes.float32, mask=mask)
    lanes = rr.varange(0, dtypes.int32)
    maxima = zero
    for offset in range(rows):
        row = first + offset
        row_max = _q_bf16_row_absmax(
            values,
            width,
            rope,
            dr,
            row,
            magnitude_mask,
            mask16,
            mask,
            nope_right,
            dsl.const_expr(full_rows is not None),
        )
        lane = rr.veqs(lanes, offset * lane_stride, mask=mask)
        maxima = rr.vselect(row_max, maxima, cond_mask=lane)
    packed = _dynamic_descale(maxima, mask, False)
    quiet_nan = rr.vreinterpret(
        rr.vdups(FP32_QUIET_NAN_BITS, dtypes.uint32, mask=mask), dtypes.float32
    )
    packed = rr.vselect(quiet_nan, packed, cond_mask=rr.vne(maxima, maxima, mask=mask))
    if dsl.const_expr(full_rows is None):
        scale_mask = rr.update_mask(
            Q_SCALE_BATCH_ROWS * scales.stride[0], elem_bits=32
        )[0]
        rr.vstore(scales, first * scales.stride[0], packed, scale_mask)
    else:
        indices = rr.vmuls(
            rr.vadds(lanes, first, mask=mask), scales.stride[0], mask=mask
        )
        rr.vscatter(
            scales,
            packed,
            rr.vreinterpret(indices, dtypes.uint32),
            mask=rr.update_mask(rows, elem_bits=32)[0],
        )
    return _encoding_divisor(packed, mask)


@jit
def _quantize_q_batch(
    values,
    width,
    rope,
    dr,
    payload,
    scales,
    first,
    nope_right=None,
    masked_q_encode=False,
    full_rows=None,
):
    rows = Q_SCALE_BATCH_ROWS if dsl.const_expr(full_rows is None) else full_rows
    divisors, gains = _store_q_scale_batch(
        values, width, rope, dr, scales, first, nope_right, full_rows
    )
    lane_stride = scales.stride[0] if dsl.const_expr(full_rows is None) else 1
    mask = rr.full_mask()
    zero = rr.vdups(0.0, dtypes.float32, mask=mask)
    one = rr.vdups(1.0, dtypes.float32, mask=mask)
    for offset in range(rows):
        row = first + offset
        # Reuse the parameters computed for the whole register. The UB
        # scatter above is for the public output only, no reload is needed.
        lane = rr.vreinterpret(
            rr.vdups(offset * lane_stride, dtypes.int32, mask=mask), dtypes.uint32
        )
        scale = rr.vgather_reg(divisors, lane)
        gain = rr.vgather_reg(gains, lane)
        if dsl.const_expr(masked_q_encode):
            # asc_div zeroes inactive lanes. Reuse the row mask for all Q segments.
            divide_mask = rr.vne(scale, zero, mask=mask)
            denominator = scale
            is_zero = None
        else:
            divide_mask = None
            is_zero = rr.veq(scale, zero, mask=mask)
            denominator = rr.vselect(one, scale, cond_mask=is_zero)
        destination = row * (width + dr)
        if dsl.const_expr(nope_right is None):
            _encode_q_segment(
                values,
                row * width,
                width,
                payload,
                destination,
                denominator,
                gain,
                is_zero,
                zero,
                mask,
                divide_mask,
            )
        else:
            columns = width // 2
            _encode_q_segment(
                values,
                row * columns,
                columns,
                payload,
                destination,
                denominator,
                gain,
                is_zero,
                zero,
                mask,
                divide_mask,
            )
            _encode_q_segment(
                nope_right,
                row * columns,
                columns,
                payload,
                destination + columns,
                denominator,
                gain,
                is_zero,
                zero,
                mask,
                divide_mask,
            )
        if dsl.const_expr(dr):
            _encode_q_segment(
                rope,
                row * dr,
                dr,
                payload,
                destination + width,
                denominator,
                gain,
                is_zero,
                zero,
                mask,
                divide_mask,
            )


@jit
def _quantize_mx_head(
    nope,
    rope,
    q_tile,
    scale_tile,
    payload,
    scales,
    dr,
    valid_rows,
    output_slots=1,
    nope_right=None,
    allow_tail=False,
    masked_q_encode=False,
):
    payload_ring = payload
    scale_ring = scales
    if dsl.const_expr(output_slots > 1):
        payload = payload_ring.next_write()
        scales = scale_ring.next_write()
    with vf(mode="simd"):
        if dsl.const_expr(dr):
            rr.vmem_bar("vst_vld")
        full_rows = valid_rows // Q_SCALE_BATCH_ROWS * Q_SCALE_BATCH_ROWS
        if dsl.const_expr(masked_q_encode):
            _quantize_q_batch(
                nope,
                KV_ELEMENTS,
                rope,
                dr,
                payload,
                scales,
                0,
                nope_right,
                True,
                full_rows,
            )
        else:
            for first in range(0, full_rows, Q_SCALE_BATCH_ROWS):
                _quantize_q_batch(
                    nope, KV_ELEMENTS, rope, dr, payload, scales, first, nope_right
                )
        if dsl.const_expr(nope_right is None or allow_tail):
            for row in range(full_rows, valid_rows):
                _quantize_q_row(
                    nope, KV_ELEMENTS, rope, dr, payload, scales, row, nope_right
                )
    if dsl.const_expr(output_slots > 1):
        # Select the same generation for both MTE3 stores, including a scale
        # view with an unaligned GM head stride. No ring advances in VF.
        payload = payload_ring.next_read()
        scales = scale_ring.next_read()
    _store_head_rows(q_tile, payload, valid_rows, KV_ELEMENTS + dr)
    # UB rows retain their 32-byte pitch, while GM uses the exact head stride.
    # UB->GM copies only one FP32 value per row; alignment padding must not
    # overwrite neighboring heads, including a non-32-byte GM row pitch.
    _store_head_rows(scale_tile, scales, valid_rows, 1)


@jit
def _quantize_q_rows(
    source: Tensor, q: Tensor, descale_q: Tensor, width: int, heads: int, split_m=False
):
    batch_rows = Q_SCALE_BATCH_ROWS
    rows = _ring_buffer(MemLoc.UB, (batch_rows, width), dtypes.bfloat16, depth=2)
    payloads = _ring_buffer(
        MemLoc.UB, (batch_rows, width), dtypes.float8_e4m3fn, depth=2
    )
    scales = _buffer(MemLoc.UB, (batch_rows, 1), dtypes.float32)
    if dsl.const_expr(split_m):
        begin, end, _ = _task_range(source.shape[0] // heads, heads, False, split_m)
    else:
        # Assign contiguous head rows while retaining every available worker
        # for decode. The first row need not be aligned to the batch size.
        begin = source.shape[0] * get_block_idx() // get_block_num()
        end = source.shape[0] * (get_block_idx() + 1) // get_block_num()
    for first in range(begin, end, batch_rows):
        last = min(first + batch_rows, end)
        count = last - first
        _copy(rows.next_write()[:count, None], source[first:last, None])
        values = rows.next_read()
        payload = payloads.next_write()
        with vf(mode="simd"):
            if count == batch_rows:
                _quantize_q_batch(values, width, None, 0, payload, scales, 0)
            else:
                for row in range(count):
                    _quantize_q_row(values, width, None, 0, payload, scales, row)
        _copy(descale_q[first:last, None], scales[:count, None])
        _copy(q[first:last, None], payloads.next_read()[:count, None])


# Shared order for Kernel binding, Host launch, and compiled TensorSpecs.
_KERNEL_FIELDS = (
    ("x", Tensor),
    ("wqa", Tensor),
    ("wqb", Tensor),
    ("wkva", Tensor),
    ("wkb", Tensor),
    ("descale_x", Tensor),
    ("descale_wqa", Tensor),
    ("descale_wqb", Tensor),
    ("descale_wkva", Tensor),
    ("norm_weight_qa", Tensor),
    ("norm_weight_kva", Tensor),
    ("kv_cache", Tensor),
    ("cache_index", Tensor),
    ("quant_scale_kv", Tensor),
    ("rope_sin", Tensor),
    ("rope_cos", Tensor),
    ("qa_matmul_fp32", Tensor),
    ("kva_matmul_fp32", Tensor),
    ("qa_norm_fp32", Tensor),
    ("qr_summaries", Tensor),
    ("qr", Tensor),
    ("descale_qr", Tensor),
    ("wqb_matmul_fp32", Tensor),
    ("q_nope_bf16", Tensor),
    ("q_bf16", Tensor),
    ("q", Tensor),
    ("descale_q", Tensor),
    ("norm_eps", dtypes.float32),
    ("qr_scale", dtypes.float32),
    ("kvr_scale", dtypes.float32),
)
_HOST_FIELDS = (
    ("kernel_config", dsl.Constexpr[tuple]),
    *_KERNEL_FIELDS,
    ("core_num", dtypes.int64),
)


def _surface_signature(fields):
    def decorate(function):
        parameters = [
            _inspect.Parameter("self", _inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        parameters.extend(
            _inspect.Parameter(
                name, _inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=annotation
            )
            for name, annotation in fields
        )
        function.__signature__ = _inspect.Signature(parameters)
        function.__annotations__ = dict(fields)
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
class _QuantMlaPrologKernel:
    def __init__(
        self,
        dim,
        q_lora,
        N,
        Dn,
        Dr,
        w_qr_quant_mode,
        qkv_quant_mode,
        weight_is_nz,
        cache_mode,
        rope_mode,
        schedule,
        split_m,
        hif_profile,
        prefill_cache=False,
        staged_hif_decode=False,
    ):
        (
            qa_tiling,
            kva_tiling,
            qb_tiling,
            self.wkb_columns,
            tile_rows,
            keep_b,
            self.tail_rows,
            self.window_rows,
            self.single_window,
        ) = schedule
        self.hif_profile = hif_profile
        self.qr_resident_rows = (
            HIF_QR_PREFILL_ROWS
            if hif_profile == QR_PREFILL_RESIDENT
            else HIF_QR_RESIDENT_ROWS
        )
        self.resident_qr_batch_rows = _hif_resident_qr_batch_rows(
            q_lora, qa_tiling[1], self.window_rows, hif_profile
        )
        self.staged_hif_decode = staged_hif_decode
        if staged_hif_decode:
            # Each of the 64 workers owns two contiguous rows with one shared scale.
            self.resident_qr_batch_rows = 2
        qa_rows, kva_rows, self.head_rows = tile_rows[:3]
        qb_rows = tile_rows[3] if len(tile_rows) > 3 else PROJECTION_ROWS
        self.head_waves = _uses_head_waves(schedule)
        self.summarize_q = _summarize_hif_q(hif_profile, qkv_quant_mode, schedule)
        self.worker_q_peaks = _use_worker_q_peaks(
            hif_profile, qkv_quant_mode, N, schedule
        )
        self.prefill_worker_records = (
            self.worker_q_peaks and self.window_rows >= HIF_PREFILL_WINDOW_ROWS
        )
        self.quantize_q = _local_q(qkv_quant_mode, schedule)
        self.qr_mode = w_qr_quant_mode
        self.qkv_mode = qkv_quant_mode
        self.q_lora = q_lora
        self.Dr = Dr
        self.heads = N
        self.split_m = self.head_rows if split_m else 0
        self.qa = _Projection(
            q_lora,
            dim,
            w_qr_quant_mode,
            weight_is_nz,
            qa_tiling,
            self.split_m,
            front_kn=not split_m,
            tile_rows=qa_rows,
            resident_b=keep_b[0],
        )
        self.kr_parts = _mx_kr_parts(kva_tiling)
        self.kr_routed = _mx_kr_routed(kva_tiling)
        self.ckv_routes = _mx_ckv_routes(kva_tiling)
        self.kr_begin = KV_ELEMENTS * kva_tiling[1]
        self.kr_end = _kva_row_width(kva_tiling, Dr)
        if self.kr_parts:
            routes = kva_tiling[4]
            # HiF8 uses ordinary K128 MMADs accumulated into two K2048 groups.
            mx = w_qr_quant_mode == 1
            self.kr = _Projection(
                Dr * routes,
                dim,
                w_qr_quant_mode,
                weight_is_nz,
                (Dr, dim // MX_KR_LOAD_K if mx else kva_tiling[1]),
                front_kn=True,
                tile_rows=64,
                kr_panel_k=dim * routes // self.kr_parts if mx else 0,
            )
        self.kva = _Projection(
            KV_ELEMENTS if self.kr_parts else KV_ELEMENTS + Dr,
            dim,
            w_qr_quant_mode,
            weight_is_nz,
            kva_tiling,
            self.split_m,
            front_kn=not split_m,
            tile_rows=kva_rows,
            resident_b=keep_b[1],
        )
        # QR works on independent pairs of MX32 groups. Head ownership and
        # the available M tile determine which of the Cube optimizations fit.
        mx_tile_pipeline = (
            self.window_rows >= FEW_HEAD_WINDOW_ROWS
            and weight_is_nz
            and (w_qr_quant_mode, cache_mode, rope_mode) == (1, 0, 1)
            and qkv_quant_mode in (0, 2)
            and (dim, q_lora, Dn, Dr) in MX_PREFILL_SHAPES
        )
        # Preserve the original encoder for other cache/RoPE modes at T2048.
        mx_encode = mx_tile_pipeline or (
            self.single_window
            and self.window_rows == MX_PREFILL_WINDOW_ROWS
            and (dim, q_lora, N, Dn, Dr) == (7168, 1536, 128, 128, 64)
            and self.quantize_q
            and weight_is_nz
            and not split_m
        )
        # N192 for L1536 and N256 for L2048 both produce eight QA tasks
        # per M128. Only merged windows are guaranteed full inside a loop.
        self.mx_qa_wave_rows = 0
        mx_head_wave = mx_tile_pipeline and self.head_waves and not split_m and N == 128
        full_qa_window = mx_head_wave and (
            (self.single_window and self.window_rows == MX_PREFILL_WINDOW_ROWS)
            or self.window_rows == 2 * MX_PREFILL_WINDOW_ROWS
        )
        paired_projections = full_qa_window and qa_tiling == (
            q_lora // 8,
            1,
            q_lora // 8,
        )
        if (
            paired_projections
            and kva_tiling == (96, 1)
            and (qa_rows, kva_rows) == (128, 64)
        ):
            self.mx_qa_wave_rows = self.window_rows // 2
        self.wkb_k = 64 if Dn == 192 else 128
        self.cache = _Cache(
            Dr,
            w_qr_quant_mode,
            qkv_quant_mode,
            cache_mode,
            rope_mode,
            kva_tiling[1] * self.ckv_routes,
            self.split_m,
            hif_prefill=self.prefill_worker_records or prefill_cache,
            compact_window=self.window_rows == 128,
            kr_parts=self.kr_parts,
        )
        if self.head_waves:
            self.qb = _HeadProjection(
                N,
                Dn + Dr,
                q_lora,
                w_qr_quant_mode,
                weight_is_nz,
                self.head_rows,
                self.cache.ub_bytes,
                self.split_m,
                quantize_q=self.quantize_q,
                summarize_q=self.summarize_q,
                prefill=(self.window_rows >= 256 or bool(split_m)),
                nope_width=Dn,
                reuse_head_weights=keep_b[2] if len(keep_b) > 2 else True,
                worker_q_peaks=self.worker_q_peaks,
                hif_prefill=(self.prefill_worker_records and Dn in (128, 192)),
                wide_mx_mm4=split_m
                or (self.single_window and self.window_rows >= MX_PREFILL_WINDOW_ROWS),
                masked_q_encode=mx_encode and self.quantize_q,
                mx_tile_pipeline=mx_tile_pipeline,
            )
        else:
            self.qb = _Projection(
                N * (Dn + Dr),
                q_lora,
                w_qr_quant_mode,
                weight_is_nz,
                qb_tiling,
                # One task per core: keep QR in L1 and stream two K1024 WQB
                # panels without changing the K128 MMAD accumulation order.
                front_kn=staged_hif_decode,
                tile_rows=qb_rows,
            )
        self.qa_tail, self.kva_tail, self.qb_tail = self.qa, self.kva, self.qb
        if self.tail_rows:
            self.qa_tail = _Projection(
                q_lora,
                dim,
                w_qr_quant_mode,
                weight_is_nz,
                qa_tiling,
                front_kn=True,
                tile_rows=min(qa_rows, self.tail_rows),
            )
            self.kva_tail = _Projection(
                KV_ELEMENTS if self.kr_parts else KV_ELEMENTS + Dr,
                dim,
                w_qr_quant_mode,
                weight_is_nz,
                kva_tiling,
                front_kn=True,
                tile_rows=min(kva_rows, self.tail_rows),
            )
            if self.head_waves:
                self.qb_tail = _HeadProjection(
                    N,
                    Dn + Dr,
                    q_lora,
                    w_qr_quant_mode,
                    weight_is_nz,
                    min(self.head_rows, self.tail_rows),
                    self.cache.ub_bytes,
                    quantize_q=self.quantize_q,
                    summarize_q=self.summarize_q,
                    worker_q_peaks=self.worker_q_peaks,
                )
        self.qa_norm = _Normalize(
            q_lora,
            w_qr_quant_mode,
            q_lora,
            qa_tiling[1],
            self.split_m,
            # Short single-window rows also contain complete pairs of MX32 groups.
            paired_mx_groups=mx_encode
            or (
                w_qr_quant_mode == 1
                and self.single_window
                and self.window_rows < FEW_HEAD_WINDOW_ROWS
            ),
        )
        self.prepare = _QueryPrepare(
            N, Dn, Dr, w_qr_quant_mode, rope_mode, qb_tiling[1]
        )
        self.qr_max = _GlobalMaximum()
        self.qr_hif = _Hif8Quantize(q_lora, batch_qr=self.prefill_worker_records)
        self.q_max = _GlobalMaximum(_Bfloat16Storage())
        # A resident worker owns at most 16 QR tokens. Small head counts can
        # rule out LUT amortization before allocating any table storage.
        check_table_work = (
            hif_profile == QR_PREFILL_RESIDENT
            and qkv_quant_mode == 3
            and HIF_QR_PREFILL_ROWS * N * (KV_ELEMENTS + Dr)
            >= HIF_Q_MIN_LOOKUP_ELEMENTS
        )
        # In merged NZ prefill windows, stream BF16 Q through the native SAT/RNA cast.
        # The direct encoder uses the same division and narrowing as table construction.
        direct_q = (
            self.prefill_worker_records
            and weight_is_nz
            and self.window_rows >= HIF_HEAD_WINDOW_ROWS
        )
        use_q_table = (self.prefill_worker_records and not direct_q) or check_table_work
        self.q_hif = _Hif8Quantize(
            KV_ELEMENTS + Dr,
            False,
            _Bfloat16Storage(),
            use_q_table,
            check_table_work=check_table_work,
            prefetch_input=direct_q,
        )
        self.hif_q_batch_rows = _hif_output_batch_rows(
            q_lora, Dr, HIF_Q_TABLE_BYTES if use_q_table else 0
        )

    @_surface_signature(_KERNEL_FIELDS)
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
            qr_summaries,
            qr,
            descale_qr,
            wqb_matmul_fp32,
            q_nope_bf16,
            q_bf16,
            q,
            descale_q,
            norm_eps,
            qr_scale,
            kvr_scale,
        ) = args
        ctrl = get_ctrl()
        if is_aiv():
            set_ctrl(ctrl & ~GLOBAL_SATURATION_CTRL)
        if dsl.const_expr(self.qr_mode == 2):
            if is_aic():
                # QA, KVA and QB share the HiF8 input mode. The fused prefill
                # paths also keep CTRL[48] clear through BF16 MM4 and Fixpipe.
                set_ctrl((ctrl | GLOBAL_SATURATION_CTRL) & ~FLOAT_NON_SATURATION_CTRL)
        tokens = x.shape[0]
        window = qa_matmul_fp32.shape[0]
        full_end = tokens
        if dsl.const_expr(self.tail_rows):
            full_end = tokens // window * window
        if dsl.const_expr(self.hif_profile == QR_GLOBAL_PREPASS):
            # Publish all normalized rows before reducing their shared HiF8 scale.
            prepass_rows = window
            qa_workspace = qa_matmul_fp32
            if dsl.const_expr(self.prefill_worker_records):
                width = self.qa.k_groups * self.q_lora
                if dsl.const_expr(self.qa.rows == HIF_QR_WIDE_TILE_ROWS):
                    prepass_rows = HIF_QR_PREPASS_ROWS
                else:
                    # Short or uneven sequences use the original 512-row owner period.
                    tasks = (
                        HIF_PREFILL_WINDOW_ROWS
                        // self.qa.rows
                        * self.qa.front_tasks_per_m
                    )
                    blocks = get_block_num()
                    if HIF_PREFILL_WINDOW_ROWS % blocks == 0 and tasks % blocks == 0:
                        groups = min(
                            HIF_QR_PREPASS_ROWS // HIF_PREFILL_WINDOW_ROWS,
                            HIF_QR_PREPASS_PARTIAL_BYTES
                            // (HIF_PREFILL_WINDOW_ROWS * width * FLOAT_BYTES),
                        )
                        prepass_rows = HIF_PREFILL_WINDOW_ROWS * groups
                # Multi-window inputs have at least window_rows + 1 tokens. Keep
                # the fixed scratch shape when even that minimum can back 48 MiB.
                if dsl.const_expr(
                    (self.window_rows + 1) * self.heads * (KV_ELEMENTS + self.Dr)
                    < HIF_QR_PREPASS_PARTIAL_BYTES
                ):
                    prepass_rows = min(prepass_rows, tokens)
                qa_workspace = _view(
                    q,
                    dtype=dtypes.float32,
                    shape=(prepass_rows, width),
                    data_format="nd",
                )
            if dsl.const_expr(self.single_window):
                self._collect_qr_window(
                    0,
                    tokens,
                    self.qa,
                    x,
                    wqa,
                    descale_x,
                    descale_wqa,
                    norm_weight_qa,
                    qa_matmul_fp32,
                    qa_norm_fp32,
                    qr_summaries,
                    norm_eps,
                    qr_scale,
                )
            else:
                for start in range(0, full_end, prepass_rows):
                    self._collect_qr_window(
                        start,
                        min(start + prepass_rows, full_end),
                        self.qa,
                        x,
                        wqa,
                        descale_x,
                        descale_wqa,
                        norm_weight_qa,
                        qa_workspace,
                        qa_norm_fp32,
                        qr_summaries,
                        norm_eps,
                        qr_scale,
                    )
                    _stage_boundary()
            # A cut inside the loop does not dominate later declarations. A
            # multi-window loop is nonempty and its last boundary already
            # drained every pipeline; retain only the enclosing allocator cut.
            if dsl.const_expr(self.single_window):
                _stage_boundary()
            else:
                onchip_rewind()
            if dsl.const_expr(self.tail_rows):
                self._collect_qr_window(
                    full_end,
                    tokens,
                    self.qa_tail,
                    x,
                    wqa,
                    descale_x,
                    descale_wqa,
                    norm_weight_qa,
                    qa_matmul_fp32,
                    qa_norm_fp32,
                    qr_summaries,
                    norm_eps,
                    qr_scale,
                )
                _stage_boundary()
            capacity = self.q_lora // MAXIMUM_PARTIAL_ELEMENTS
            # A single prepass already published one [amax, NaN] record per worker.
            # Block zero can consume those records after the producer's grid barrier.
            direct_records = (
                tokens <= prepass_rows and get_block_num() <= capacity
                if dsl.const_expr(self.prefill_worker_records and not self.tail_rows)
                else False
            )
            if direct_records:
                self.qr_max.finish_partials(
                    qr_summaries, descale_qr, get_block_num(), capacity
                )
            else:
                if dsl.const_expr(self.prefill_worker_records):
                    qr_record_count = (
                        (tokens + prepass_rows - 1) // prepass_rows
                    ) * get_block_num()
                    qr_records = qr_summaries[:qr_record_count, None]
                else:
                    qr_records = qr_summaries[:tokens, None]
                workers = self.qr_max.collect_summaries(
                    qr_records, qa_matmul_fp32, capacity
                )
                _stage_boundary()
                self.qr_max.finish_partials(
                    qa_matmul_fp32, descale_qr, workers, capacity
                )
            _stage_boundary()
            if dsl.const_expr(self.kr_routed):
                # BF16 Q needs no further summaries. The retired QR records
                # cover the four KR weight copies for all subsequent windows.
                _route_mx_kr_k4(wkva, qr_summaries, self.kr.reduction, self.kr.nz)
                _stage_boundary()

        weights = (wqa, wqb, wkva, wkb, norm_weight_qa, norm_weight_kva)
        descales = (descale_x, descale_wqa, descale_wqb, descale_wkva)
        cache_rope = (kv_cache, cache_index, quant_scale_kv, rope_sin, rope_cos)
        scratch = (
            qa_matmul_fp32,
            kva_matmul_fp32,
            qa_norm_fp32,
            qr_summaries,
            wqb_matmul_fp32,
            q_nope_bf16,
            q_bf16,
        )
        outputs = (qr, descale_qr, q, descale_q)
        factors = (norm_eps, qr_scale, kvr_scale)
        if dsl.const_expr(self.single_window):
            # No loop feedback edge: each stage can retire its predecessor's buffer IDs.
            self._run_window(
                0,
                tokens,
                0,
                x,
                weights,
                descales,
                cache_rope,
                scratch,
                outputs,
                factors,
            )
        else:
            for start in range(0, full_end, window):
                self._run_window(
                    start,
                    min(start + window, full_end),
                    0,
                    x,
                    weights,
                    descales,
                    cache_rope,
                    scratch,
                    outputs,
                    factors,
                )
                # Close every runtime iteration before another can reuse the workspace and IDs.
                _stage_boundary()
            if dsl.const_expr(self.tail_rows):
                # The nonempty main loop already joined its final iteration.
                # Keep the enclosing cut for the tail's declarations.
                onchip_rewind()
                self._run_window(
                    full_end,
                    tokens,
                    1,
                    x,
                    weights,
                    descales,
                    cache_rope,
                    scratch,
                    outputs,
                    factors,
                )
        if dsl.const_expr(self.qkv_mode == 3):
            if dsl.const_expr(self.single_window or self.tail_rows):
                _stage_boundary()
            else:
                # The last main-window boundary already published every Q row.
                onchip_rewind()
            rows = q_bf16.shape[0]
            width = KV_ELEMENTS + self.Dr
            q_records = qr_summaries
            if dsl.const_expr(self.worker_q_peaks):
                total_records = (
                    (tokens + self.window_rows - 1) // self.window_rows
                ) * get_block_num()
                q_records = qr_summaries[:total_records, None]
            elif dsl.const_expr(self.summarize_q):
                total_records = ((tokens + 15) // 16) * self.heads
                q_records = qr_summaries[:total_records, None]
            # The global scale is unchanged; only contiguous encoding rows are
            # grouped. Keep enough independent groups for every Vector worker.
            batch_rows = self.hif_q_batch_rows
            if rows % batch_rows == 0 and rows >= batch_rows * get_block_num():
                shape = (rows // batch_rows, width * batch_rows)
                self._finish_hif_q(
                    q_bf16.view(shape),
                    q.view(shape),
                    descale_q,
                    qa_matmul_fp32,
                    q_records,
                    width * batch_rows,
                )
            elif rows % 16 == 0 and rows >= 16 * get_block_num():
                shape = (rows // 16, width * 16)
                self._finish_hif_q(
                    q_bf16.view(shape),
                    q.view(shape),
                    descale_q,
                    qa_matmul_fp32,
                    q_records,
                    width * 16,
                )
            elif rows % 8 == 0 and rows >= 8 * get_block_num():
                shape = (rows // 8, width * 8)
                self._finish_hif_q(
                    q_bf16.view(shape),
                    q.view(shape),
                    descale_q,
                    qa_matmul_fp32,
                    q_records,
                    width * 8,
                )
            elif rows < get_block_num():
                shape = (rows * (width // VECTOR_FLOAT_ELEMENTS), VECTOR_FLOAT_ELEMENTS)
                self._finish_hif_q(
                    q_bf16.view(shape),
                    q.view(shape),
                    descale_q,
                    qa_matmul_fp32,
                    q_records,
                    VECTOR_FLOAT_ELEMENTS,
                )
            else:
                self._finish_hif_q(
                    q_bf16, q, descale_q, qa_matmul_fp32, q_records, width
                )
        if is_aiv():
            vec_sync_pipe(PIPE.V)
            set_ctrl(ctrl)
        if dsl.const_expr(self.qr_mode == 2):
            _sync_set_cube_ctrl(ctrl)

    @jit
    def _collect_qr_window(
        self,
        start,
        end,
        qa_op,
        x,
        wqa,
        descale_x,
        descale_wqa,
        norm_weight_qa,
        qa_matmul_fp32,
        qa_norm_fp32,
        qr_summaries,
        norm_eps,
        qr_scale,
    ):
        qa = qa_matmul_fp32[: end - start, None]
        qa_op.project(x[start:end, None], wqa, descale_x, descale_wqa, qa)
        _stage_boundary()
        if dsl.const_expr(self.prefill_worker_records):
            index = start // qa_matmul_fp32.shape[0] * get_block_num() + get_block_idx()
            record = tile_slice(qr_summaries, (1, MAXIMUM_PARTIAL_ELEMENTS), (index, 0))
            self.qa_norm.run(
                qa,
                norm_weight_qa,
                descale_x,
                descale_wqa,
                qa_norm_fp32[start:end, None],
                norm_eps,
                qr_scale,
                worker_record=record,
            )
        else:
            self.qa_norm.run(
                qa,
                norm_weight_qa,
                descale_x,
                descale_wqa,
                qa_norm_fp32[start:end, None],
                norm_eps,
                qr_scale,
                row_summaries=qr_summaries[start:end, None],
            )

    @jit
    def _run_window(
        self,
        start,
        end,
        segment,
        x,
        weights,
        descales,
        cache_rope,
        scratch,
        outputs,
        factors,
    ):
        wqa, wqb, wkva, wkb, norm_weight_qa, norm_weight_kva = weights
        descale_x, descale_wqa, descale_wqb, descale_wkva = descales
        kv_cache, cache_index, quant_scale_kv, rope_sin, rope_cos = cache_rope
        (
            qa_matmul_fp32,
            kva_matmul_fp32,
            qa_norm_fp32,
            qr_summaries,
            wqb_matmul_fp32,
            q_nope_bf16,
            q_bf16,
        ) = scratch
        qr, descale_qr, q, descale_q = outputs
        norm_eps, qr_scale, kvr_scale = factors
        tokens = x.shape[0]
        rows = end - start
        first_head = start * self.heads
        last_head = end * self.heads
        head_rows = rows * self.heads
        query = q[first_head:last_head, None]
        projection_out = query
        q_scale = descale_q
        if dsl.const_expr(self.qkv_mode == 2):
            if dsl.const_expr(not self.quantize_q):
                projection_out = q_bf16[:head_rows, None]
            q_scale = descale_q[first_head:last_head, None]
        elif dsl.const_expr(self.qkv_mode == 3):
            projection_out = q_bf16[first_head:last_head, None]
        nope = q_nope_bf16
        if dsl.const_expr(not self.head_waves):
            nope = q_nope_bf16[:head_rows, None]
        sin = nope
        cos = nope
        if dsl.const_expr(self.Dr and self.prepare.rope_mode):
            sin = rope_sin[start:end, None]
            cos = rope_cos[start:end, None]
        qr_start = start if qr.shape[0] == tokens else 0
        qa = qa_matmul_fp32[:rows, None]
        qa_norm = qa
        activation_scale = descale_x
        qr_descale = descale_qr
        if dsl.const_expr(self.qr_mode == 1):
            activation_scale = descale_x[start:end, None, None]
            qr_descale = descale_qr[qr_start : qr_start + rows, None]
        elif dsl.const_expr(
            self.hif_profile
            not in (QR_UB_RESIDENT, QR_PARALLEL_RESIDENT, QR_PREFILL_RESIDENT)
        ):
            qa_norm = qa_norm_fp32[start:end, None]
        qb_raw = wqb_matmul_fp32
        if dsl.const_expr(not self.head_waves):
            qb_raw = wqb_matmul_fp32[:rows, None]
        q_summaries = qr_summaries
        if dsl.const_expr(self.worker_q_peaks):
            first_record = start // self.window_rows * get_block_num()
            q_summaries = qr_summaries[
                first_record : first_record + get_block_num(), None
            ]
        elif dsl.const_expr(self.summarize_q):
            # QR may need one record per token even when Q has fewer than 16 heads.
            # The stage join retires those QR readers before MM4 writes its own view.
            first_record = start // 16 * self.heads
            last_record = ((end + 15) // 16) * self.heads
            q_summaries = qr_summaries[first_record:last_record, None]
        if dsl.const_expr(self.ckv_routes > 1 and segment == 0):
            if start == 0:
                _route_mx_ckv_weights(wkva, qr_summaries, self.kva.reduction)
        elif dsl.const_expr(self.kr_routed and self.qr_mode == 1 and segment == 0):
            # Only the first window packs weights. Its existing QA barrier
            # publishes the copies before any Cube reads the KR workspace.
            if start == 0:
                if dsl.const_expr(self.kr.width == 4 * VECTOR_FLOAT_ELEMENTS):
                    _route_mx_kr_k4(wkva, qr_summaries, self.kr.reduction, self.kr.nz)
                else:
                    _route_mx_kr_weights(wkva, qr_summaries, self.kr.reduction)
        self._run_batch(
            x[start:end, None],
            wqa,
            wqb,
            wkva,
            wkb,
            activation_scale,
            descale_wqa,
            descale_wqb,
            descale_wkva,
            norm_weight_qa,
            norm_weight_kva,
            kv_cache,
            cache_index[start:end,],
            quant_scale_kv,
            sin,
            cos,
            qa,
            kva_matmul_fp32[:rows, None],
            qa_norm,
            qr_summaries,
            q_summaries,
            qr[qr_start : qr_start + rows, None],
            qr_descale,
            qb_raw,
            nope,
            projection_out,
            query,
            q_scale,
            norm_eps,
            qr_scale,
            kvr_scale,
            segment,
        )

    @jit
    def _finish_hif_q(self, values, q, descale_q, scratch, records, width):
        capacity = self.q_lora // MAXIMUM_PARTIAL_ELEMENTS
        count = min(capacity, min(get_block_num(), values.shape[0]))
        if dsl.const_expr(self.summarize_q):
            count = self.q_max.collect_summaries(records, scratch, capacity)
        else:
            self.q_max.write_partials(values, scratch, count, width)
        _stage_boundary()
        # All encoders read the same completed summaries. Block zero publishes
        # the public scale while its peers start encoding with their local copy.
        scalar = _buffer(MemLoc.UB, (1,), dtypes.float32)
        self.q_max.reduce_partials(scratch, scalar, count, capacity)
        if get_block_idx() == 0:
            _copy(descale_q, scalar)
        self.q_hif.run_with_scale(values, q, scalar, width)

    @jit
    def _resident_qr(
        self,
        projection,
        gamma,
        descale_x,
        descale_wqa,
        qr,
        descale_qr,
        records,
        norm_eps,
        qr_scale,
    ):
        rows = projection.shape[0]
        workers = min(get_block_num(), rows)
        worker = get_block_idx()
        first = rows * worker // workers
        last = rows * (worker + 1) // workers
        values = _buffer(
            MemLoc.UB, (self.qr_resident_rows, self.q_lora), dtypes.float32
        )
        if worker < workers:
            lanes = _buffer(MemLoc.UB, (2 * VECTOR_FLOAT_ELEMENTS,), dtypes.float32)
            with vf(mode="simd"):
                mask = rr.full_mask()
                zero = rr.vdups(0.0, dtypes.float32, mask=mask)
                rr.vstore(lanes, 0, zero, mask)
                rr.vstore(lanes, VECTOR_FLOAT_ELEMENTS, zero, mask)
            self.qa_norm.run(
                projection[first:last, None],
                gamma,
                descale_x,
                descale_wqa,
                values,
                norm_eps,
                qr_scale,
                lanes,
            )
            record = _buffer(MemLoc.UB, (1, MAXIMUM_PARTIAL_ELEMENTS), dtypes.float32)
            _store_maximum_record(lanes, record)
            _copy(
                tile_slice(records, (1, MAXIMUM_PARTIAL_ELEMENTS), (worker, 0)), record
            )
        # Each active Vector retains its FP32 rows across this grid join.
        # Rewinding here would let the scale reduction overwrite those rows.
        global_sync_all(flag_ids=(13, 14, 15))
        cube_sync_all()
        vec_sync_all()
        if worker < workers:
            scalar = _buffer(MemLoc.UB, (1,), dtypes.float32)
            self.qr_max.reduce_partials(records, scalar, workers, self.window_rows)
            if worker == 0:
                _copy(descale_qr, scalar)
            self.qr_hif.encode_resident(
                values, qr, scalar, first, last, self.resident_qr_batch_rows
            )

    @jit
    def _run_batch(
        self,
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
        qr_summaries,
        q_summaries,
        qr,
        descale_qr,
        wqb_matmul_fp32,
        q_nope_bf16,
        projection_out,
        q,
        descale_q,
        norm_eps,
        qr_scale,
        kvr_scale,
        segment,
    ):
        qa_op = self.qa_tail if dsl.const_expr(segment == 1) else self.qa
        kva_op = self.kva_tail if dsl.const_expr(segment == 1) else self.kva
        qb_op = self.qb_tail if dsl.const_expr(segment == 1) else self.qb
        wave = self.mx_qa_wave_rows
        if dsl.const_expr(wave):
            qa_op.project(
                x[:wave, None],
                wqa,
                descale_x[:wave, None, None],
                descale_wqa,
                qa_matmul_fp32[:wave, None],
            )
            _stage_boundary()
            # Disjoint GM rows. The first join publishes every N tile of QA0.
            qa_op.project(
                x[wave : self.window_rows, None],
                wqa,
                descale_x[wave : self.window_rows, None, None],
                descale_wqa,
                qa_matmul_fp32[wave : self.window_rows, None],
            )
            self.qa_norm.run_mx_quantized(
                qa_matmul_fp32[:wave, None],
                norm_weight_qa,
                qr[:wave, None],
                descale_qr[:wave, None],
                norm_eps,
                qr_scale,
            )
            _stage_boundary()
        elif dsl.const_expr(self.hif_profile != QR_GLOBAL_PREPASS):
            qa_op.project(x, wqa, descale_x, descale_wqa, qa_matmul_fp32)
            _stage_boundary(self.split_m)
        # MM2 consumes X on Cube while the paired Vector normalizes MM1.
        if dsl.const_expr(wave):
            # Six N96 tasks per M64. Publish two thirds of KVA first. Only
            # complete M tiles in this prefix may be consumed before the next join.
            kva_op.project(
                x,
                wkva,
                descale_x,
                descale_wkva,
                kva_matmul_fp32,
                task_span=(0, wave // 8),
            )
        elif dsl.const_expr(self.ckv_routes > 1):
            # Each projection keeps its original K groups. Cache sums both routes.
            stride = kva_op.width * kva_op.k_groups
            for route in dsl.range_constexpr(self.ckv_routes):
                weight = _view(
                    qr_summaries,
                    dtype=dtypes.float8_e4m3fn,
                    shape=(kva_op.reduction, kva_op.width),
                    data_format="nz",
                    offset=route * kva_op.width * kva_op.reduction,
                )
                kva_op.project(
                    x,
                    weight,
                    descale_x,
                    descale_wkva,
                    kva_matmul_fp32[None, route * stride : (route + 1) * stride],
                )
        elif dsl.const_expr(self.kr_parts):
            # Both producers finish at the existing joint barrier before Cache.
            kva_op.project(
                x, wkva, descale_x, descale_wkva, kva_matmul_fp32[None, : self.kr_begin]
            )
            kr_weight = wkva
            if dsl.const_expr(self.kr_routed):
                kr_weight = _view(
                    qr_summaries,
                    dtype=dtypes.uint8
                    if dsl.const_expr(self.qr_mode == 2)
                    else dtypes.float8_e4m3fn,
                    shape=_weight_l1_shape(
                        self.kr.width, self.kr.reduction, self.kr.nz
                    ),
                    data_format="nz" if dsl.const_expr(self.kr.nz) else "nd",
                )
            self.kr.project(
                x,
                kr_weight,
                descale_x,
                descale_wkva,
                kva_matmul_fp32[None, self.kr_begin : self.kr_end],
            )
        else:
            kva_op.project(x, wkva, descale_x, descale_wkva, kva_matmul_fp32)
        scales = descale_qr
        if dsl.const_expr(self.qr_mode == 1):
            if dsl.const_expr(wave):
                self.qa_norm.run_mx_quantized(
                    qa_matmul_fp32[wave : self.window_rows, None],
                    norm_weight_qa,
                    qr[wave : self.window_rows, None],
                    descale_qr[wave : self.window_rows, None],
                    norm_eps,
                    qr_scale,
                )
            else:
                self.qa_norm.run_mx_quantized(
                    qa_matmul_fp32,
                    norm_weight_qa,
                    qr,
                    descale_qr,
                    norm_eps,
                    qr_scale,
                )
            scales = descale_qr.view((x.shape[0], self.q_lora // 64, 2))
        else:
            if dsl.const_expr(self.hif_profile == QR_UB_RESIDENT):
                self.qa_norm.run_hif_resident(
                    qa_matmul_fp32,
                    norm_weight_qa,
                    descale_x,
                    descale_wqa,
                    qr,
                    descale_qr,
                    norm_eps,
                    qr_scale,
                )
            elif dsl.const_expr(
                self.hif_profile in (QR_PARALLEL_RESIDENT, QR_PREFILL_RESIDENT)
            ):
                self._resident_qr(
                    qa_matmul_fp32,
                    norm_weight_qa,
                    descale_x,
                    descale_wqa,
                    qr,
                    descale_qr,
                    qr_summaries,
                    norm_eps,
                    qr_scale,
                )
            else:
                if dsl.const_expr(self.hif_profile == QR_SINGLE_WINDOW):
                    self.qa_norm.run(
                        qa_matmul_fp32,
                        norm_weight_qa,
                        descale_x,
                        descale_wqa,
                        qa_norm_fp32,
                        norm_eps,
                        qr_scale,
                        row_summaries=qr_summaries,
                    )
                    _stage_boundary()
                    self.qr_max.finish_partials(
                        qr_summaries, descale_qr, qr.shape[0], self.window_rows
                    )
                    _stage_boundary()
                self.qr_hif.run(qa_norm_fp32, qr, descale_qr)
        _stage_boundary(self.split_m)
        cache_tail = None
        if dsl.const_expr(wave):
            # Keep the 13/32 Cache prefix for both 2048 and 4096 row windows.
            cache_rows = 13 * wave // 16
            kva_op.project(
                x,
                wkva,
                descale_x,
                descale_wkva,
                kva_matmul_fp32,
                task_span=(wave // 8, 3 * wave // 16),
            )
            self.cache.run(
                kva_matmul_fp32,
                norm_weight_kva,
                descale_x,
                descale_wkva,
                rope_sin,
                rope_cos,
                quant_scale_kv,
                kv_cache,
                cache_index,
                norm_eps,
                kvr_scale,
                token_span=(0, cache_rows),
            )
            _stage_boundary()
            cache_tail = (cache_rows, self.window_rows)
        rope = projection_out
        if dsl.const_expr(self.Dr != 0 and not self.quantize_q):
            rope = projection_out[None, KV_ELEMENTS : KV_ELEMENTS + self.Dr]
        # Each window and each M tile revisits the same head weights. Bypass
        # L2 only for a single split-N window covered by one M tile.
        weight_l2_ctl = 0
        if dsl.const_expr(self.single_window and not self.split_m):
            weight_l2_ctl = dtypes.int32(
                STREAM_WEIGHT_L2_CACHE_CTL if x.shape[0] <= self.head_rows else 0
            )
        if dsl.const_expr(not self.head_waves):
            qb_op.project(qr, wqb, scales, descale_wqb, wqb_matmul_fp32)
            _stage_boundary()
            self.prepare.run(
                wqb_matmul_fp32,
                descale_qr,
                descale_wqb,
                rope_sin,
                rope_cos,
                q_nope_bf16,
                rope,
            )
            # Striped MM4 reads NoPE prepared by other MIX pairs.
            _stage_boundary()
        # Cache encoding can overlap whole-head MM3 or striped MM4 on Cube.
        self.cache.run(
            kva_matmul_fp32,
            norm_weight_kva,
            descale_x,
            descale_wkva,
            rope_sin,
            rope_cos,
            quant_scale_kv,
            kv_cache,
            cache_index,
            norm_eps,
            kvr_scale,
            token_span=cache_tail,
        )
        if dsl.const_expr(self.head_waves):
            qb_op.run(
                qr,
                wqb,
                scales,
                descale_wqb,
                self.prepare,
                rope_sin,
                rope_cos,
                wkb,
                projection_out,
                descale_q,
                q_summaries,
                weight_l2_ctl,
            )
        else:
            wkb_ctrl = None
            if dsl.const_expr(self.qr_mode == 2):
                # The prepare boundary drained Cube. Only Vector cache work intervened.
                wkb_ctrl = get_ctrl()
                if is_aic():
                    # Mode 3 needs MMAD and Fixpipe to preserve NaN/Inf for the Q scale.
                    if dsl.const_expr(self.qkv_mode == 3):
                        set_ctrl(
                            (wkb_ctrl & ~GLOBAL_SATURATION_CTRL)
                            | FLOAT_NON_SATURATION_CTRL
                        )
                    else:
                        set_ctrl(wkb_ctrl & ~GLOBAL_SATURATION_CTRL)
            _absorb_query(
                q_nope_bf16,
                wkb,
                projection_out,
                self.wkb_k,
                self.wkb_columns,
                weight_l2_ctl,
                self.split_m,
                self.head_rows,
            )
            # Single-window BF16 decode exits directly through the final CTRL fence.
            if dsl.const_expr(self.qr_mode == 2 and not self.staged_hif_decode):
                _sync_set_cube_ctrl(wkb_ctrl)
        if dsl.const_expr(self.qkv_mode == 2 and not self.quantize_q):
            # Q quantization reads MM4 output. Split-M keeps the same row
            # owner, while split-N needs the full grid before reading it.
            _stage_boundary(self.split_m)
            _quantize_q_rows(
                projection_out,
                q,
                descale_q,
                KV_ELEMENTS + self.Dr,
                self.heads,
                self.split_m,
            )


__all__ = [
    "quant_mla_prolog",
    "quant_mla_prolog_native",
    "WQrQuantMode",
    "QkvQuantMode",
    "CacheMode",
    "RopeMode",
]

_CUBE_MATH_PIPE = getattr(PIPE, "M", getattr(PIPE, "CUBE", None))

_WINDOW_RELEASE_EVENT = 7

FRONT_VEC_JOIN_FLAG = 2

WINDOW_KVA_RELEASE_FLAG = 4

ADVANCE_QA_FLAG = 5

HIF4_MODE = WQrQuantMode.A4W4_HIFLOAT4.value

HIF4_SCALE_BYTES = 4

HIF4_NZ_WEIGHT_C0 = 64
# Tuning parameters for HiF4 prefill, independent of the Native export quota.
HIF4_PREFILL_ROWS = 1024
HIF4_PREFILL_CORES = 64

HIF4_E6M2_MIN = 2.0**-48

# E6M2 reserves 0xFF for NaN. The largest finite base scale is 0xFE.
HIF4_E6M2_MAX = 1.5 * 2.0**15

HIF4_QR_ABS_MAX = 1.75 * HIF4_E6M2_MAX * 4.0

_HIF4_F32_I2U_BIAS = 12582912.0

LOCAL_FRONT_ROWS = 16


def _hif4_common_ring_buffer(
    mem_loc,
    shape,
    dtype,
    *,
    depth,
    capacity=None,
    data_format=None,
    raw_bytes=False,
):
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
    packed_scale = view_format == "zn" or (raw_bytes and view_format == "nz")
    if packed_scale and dtype == dtypes.float8_e8m0 and mem_loc == MemLoc.L1:
        storage_shape = capacity if capacity is not None else logical_shape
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
        return _RingBufferView(ring, logical_shape, dtype, view_format)
    physical_layout = None
    layout = make_layout(shape)
    if capacity is not None:
        if data_format == "nd" or (data_format is None and mem_loc == MemLoc.UB):
            physical_layout = make_layout(capacity)
            layout = make_layout(shape, stride=_packed_strides(capacity))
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


@jit
def _hif4_quantize_cast(value, mask, hif, mx_group=False):
    dtype = dtypes.float8_e4m3fn
    rounding = RoundingMode.RN
    if dsl.const_expr(hif):
        dtype = dtypes.hifloat8
        rounding = RoundingMode.RNA
    if dsl.const_expr(mx_group):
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


@jit
def _hif4_store_rope_part(
    value, output, offset, mask, cache_sat, quant_mode, cache_scale, hif4_sat=False
):
    if dsl.const_expr(hif4_sat):
        value = _bf16_sat_input(value, mask)
    rounded = rr.vcast(
        value,
        dtypes.bfloat16,
        mask=mask,
        rounding=RoundingMode.RN,
        saturate=cache_sat,
        reg_layout=RegLayout.ZERO,
    )
    if dsl.const_expr(quant_mode in (2, 3)):
        # Cache KR is rounded to BF16 before applying its FP8/HiF8 scale.
        value = rr.vmuls(
            rr.vcast(rounded, dtypes.float32, mask=mask), cache_scale, mask=mask
        )
        encoded = _hif4_quantize_cast(value, mask, quant_mode == 3, mx_group=hif4_sat)
        rr.vstore_pack(
            output,
            offset,
            rr.vreinterpret(encoded, dtypes.float8_e4m3fn),
            mask,
            pack_mode=rr.PackMode.B32_TO_B8,
        )
    else:
        rr.vstore_pack(output, offset, rounded, mask, pack_mode=rr.PackMode.B32_TO_B16)


@jit
def _hif4_store_rope(
    values,
    rope_sin,
    rope_cos,
    coefficient,
    output,
    offset,
    rope_mode,
    cache_sat=False,
    quant_mode=0,
    cache_scale=1.0,
    full_interleave=False,
    hif4_sat=False,
):
    full = rr.full_mask()
    if dsl.const_expr(rope_mode == 0):
        _hif4_store_rope_part(
            values, output, offset, full, cache_sat, quant_mode, cache_scale, hif4_sat
        )
    else:
        half = rr.update_mask(VECTOR_FLOAT_ELEMENTS // 2, elem_bits=32)[0]
        upper_idx = None
        if dsl.const_expr(rope_mode != 1 or not full_interleave):
            positions = rr.varange(0, dtypes.uint32)
            upper_idx = rr.vadds(positions, VECTOR_FLOAT_ELEMENTS // 2, mask=full)
        if dsl.const_expr(rope_mode == 1):
            first, second = rr.vdeinterleave(values, values)
        else:
            first = values
            second = rr.vgather_reg(values, upper_idx)
        sin_values = rr.vcast(
            rr.vload_unpack(rope_sin, coefficient, unpack_mode=rr.UnpackMode.UNPACK2),
            dtypes.float32,
            mask=full,
        )
        cos_values = rr.vcast(
            rr.vload_unpack(rope_cos, coefficient, unpack_mode=rr.UnpackMode.UNPACK2),
            dtypes.float32,
            mask=full,
        )
        if dsl.const_expr(rope_mode == 1 and full_interleave):
            # Deinterleaving the row with itself repeats each set of 32 lanes.
            # Each half uses its own coefficients and keeps the original operand order.
            even_product = rr.vmul(
                first, rr.vselect(cos_values, sin_values, cond_mask=half), mask=full
            )
            odd_product = rr.vmul(
                second, rr.vselect(sin_values, cos_values, cond_mask=half), mask=full
            )
            lower = rr.vsub(even_product, odd_product, mask=half)
            upper = rr.vadd(even_product, odd_product, mask=full)
            _hif4_store_rope_part(
                rr.vselect(lower, upper, cond_mask=half),
                output,
                offset,
                full,
                cache_sat,
                quant_mode,
                cache_scale,
                hif4_sat,
            )
        else:
            lower = rr.vsub(
                rr.vmul(first, cos_values, mask=half),
                rr.vmul(second, sin_values, mask=half),
                mask=half,
            )
            upper = rr.vadd(
                rr.vmul(first, rr.vgather_reg(sin_values, upper_idx), mask=half),
                rr.vmul(second, rr.vgather_reg(cos_values, upper_idx), mask=half),
                mask=half,
            )
            _hif4_store_rope_part(
                lower,
                output,
                offset,
                half,
                cache_sat,
                quant_mode,
                cache_scale,
                hif4_sat,
            )
            _hif4_store_rope_part(
                upper,
                output,
                offset + VECTOR_FLOAT_ELEMENTS // 2,
                half,
                cache_sat,
                quant_mode,
                cache_scale,
                hif4_sat,
            )


@jit
def _hif4_q_segment_amax(
    values, base, width, maximum, nan_flags, zero, one, mask, hif4_sat=False
):
    storage = _Bfloat16Storage()
    for offset in range(0, width, VECTOR_FLOAT_ELEMENTS):
        value = storage.load(values, base + offset)
        if dsl.const_expr(hif4_sat):
            value = _bf16_sat_input(value, mask)
        maximum = rr.vmax(maximum, rr.vabs(value, mask=mask), mask=mask)
        if dsl.const_expr(not hif4_sat):
            is_nan = rr.vne(value, value, mask=mask)
            nan_flags = rr.vmax(
                nan_flags, rr.vselect(one, zero, cond_mask=is_nan), mask=mask
            )
    return maximum, nan_flags


@jit
def _hif4_encode_q_segment(
    values,
    base,
    width,
    payload,
    destination,
    denominator,
    is_zero,
    zero,
    mask,
    divide_mask=None,
    hif4_sat=False,
):
    storage = _Bfloat16Storage()
    active = mask if dsl.const_expr(divide_mask is None) else divide_mask
    for offset in range(0, width, VECTOR_FLOAT_ELEMENTS):
        value = storage.load(values, base + offset)
        if dsl.const_expr(hif4_sat):
            value = _bf16_sat_input(value, active)
        normalized = rr.vdiv(value, denominator, mask=active, precision_mode=False)
        if dsl.const_expr(divide_mask is None):
            normalized = rr.vselect(zero, normalized, cond_mask=is_zero)
        else:
            # Skipped division lanes represent zero even with per-instruction SAT.
            normalized = rr.vselect(normalized, zero, cond_mask=active)
        encoded = _hif4_quantize_cast(normalized, mask, False, mx_group=hif4_sat)
        rr.vstore_pack(
            payload,
            destination + offset,
            encoded,
            mask,
            pack_mode=rr.PackMode.B32_TO_B8,
        )


@jit
def _hif4_quantize_q_row(
    values, width, rope, dr, payload, scales, row, nope_right=None, hif4_sat=False
):
    mask = rr.full_mask()
    zero = rr.vdups(0.0, dtypes.float32, mask=mask)
    one = rr.vdups(1.0, dtypes.float32, mask=mask)
    columns = width if dsl.const_expr(nope_right is None) else width // 2
    offset = row * columns
    maximum, nan_flags = _hif4_q_segment_amax(
        values, offset, columns, zero, zero, zero, one, mask, hif4_sat=hif4_sat
    )
    if dsl.const_expr(nope_right is not None):
        maximum, nan_flags = _hif4_q_segment_amax(
            nope_right,
            offset,
            columns,
            maximum,
            nan_flags,
            zero,
            one,
            mask,
            hif4_sat=hif4_sat,
        )
    if dsl.const_expr(dr):
        maximum, nan_flags = _hif4_q_segment_amax(
            rope, row * dr, dr, maximum, nan_flags, zero, one, mask, hif4_sat=hif4_sat
        )
    amax = rr.vdup(rr.vreduce_max(maximum, mask=mask), mask=mask)
    scale = rr.vdiv(
        amax,
        rr.vdups(E4M3_MAX_VALUE, dtypes.float32, mask=mask),
        mask=mask,
        precision_mode=True,
    )
    has_nan = rr.vdup(rr.vreduce_max(nan_flags, mask=mask), mask=mask)
    quiet_nan = rr.vreinterpret(
        rr.vdups(0x7FC00000, dtypes.uint32, mask=mask), dtypes.float32
    )
    scale = rr.vselect(quiet_nan, scale, cond_mask=rr.vgts(has_nan, 0.0, mask=mask))
    rr.vstore_first(scales, row * scales.stride[0], scale)
    is_zero = rr.veq(scale, zero, mask=mask)
    denominator = rr.vselect(one, scale, cond_mask=is_zero)
    destination = row * (width + dr)
    _hif4_encode_q_segment(
        values,
        offset,
        columns,
        payload,
        destination,
        denominator,
        is_zero,
        zero,
        mask,
        hif4_sat=hif4_sat,
    )
    if dsl.const_expr(nope_right is not None):
        _hif4_encode_q_segment(
            nope_right,
            offset,
            columns,
            payload,
            destination + columns,
            denominator,
            is_zero,
            zero,
            mask,
            hif4_sat=hif4_sat,
        )
    if dsl.const_expr(dr):
        _hif4_encode_q_segment(
            rope,
            row * dr,
            dr,
            payload,
            destination + width,
            denominator,
            is_zero,
            zero,
            mask,
            hif4_sat=hif4_sat,
        )


class _Hif4Policy(_NamedTuple):
    prefill_reuse: str = "all"
    split_policy: str = "split_n"
    split_m: bool = True


def _hif4_ring_buffer(
    mem_loc, shape, dtype, *, depth, capacity=None, data_format=None, raw_bytes=False
):
    # The scale and payload have different fractal widths. All other buffers
    # follow the same physical layout rules as the FP8 kernels.
    packed = data_format == "zn" or (raw_bytes and data_format == "nz")
    if mem_loc == MemLoc.L1 and packed and dtype in (dtypes.hif4_scale, dtypes.hif4x2):
        rows, columns = capacity if capacity is not None else shape
        if data_format == "nz":
            rows, columns = columns, rows
        if dtype == dtypes.hif4_scale:
            size = _ceil_div(rows, 16) * 16 * columns * HIF4_SCALE_BYTES
        else:
            size = (
                _ceil_div(rows, 64)
                * 64
                * _ceil_div(columns, 16)
                * 16
                // HIF4_E1M2_VALUES_PER_BYTE
            )
        ring = RingBuffer(
            mem_loc, dtypes.uint8, make_layout((size,)), depth=depth, data_format="nd"
        )
        return _RingBufferView(ring, shape, dtype, data_format)
    return _hif4_common_ring_buffer(
        mem_loc,
        shape,
        dtype,
        depth=depth,
        capacity=capacity,
        data_format=data_format,
        raw_bytes=raw_bytes,
    )


def _head_l0_ring(mem_loc, rows, dtype, bf16_rows):
    shape = (rows, PROJECTION_REDUCTION)
    packed_bytes = (
        _ceil_div(rows, 16) * 16 * PROJECTION_REDUCTION // HIF4_E1M2_VALUES_PER_BYTE
    )
    bf16_bytes = _ceil_div(bf16_rows, 16) * 16 * 64 * BF16_BYTES
    if bf16_bytes > packed_bytes:
        ring = _hif4_ring_buffer(
            mem_loc, (bf16_rows, 64), dtypes.bfloat16, depth=2, data_format="nz"
        )
        return _RingBufferView(ring, shape, dtype, "nz")
    return _hif4_ring_buffer(mem_loc, shape, dtype, depth=2, data_format="nz")


def _projection_l0_ring(mem_loc, rows, panel_k, dtype, hif4_front):
    shape = (rows, panel_k)
    if hif4_front:
        storage = _hif4_ring_buffer(
            mem_loc, (2 * rows, panel_k), dtype, depth=2, data_format="nz"
        )
        return _RingBufferView(storage, shape, dtype, "nz")
    return _hif4_ring_buffer(mem_loc, shape, dtype, depth=2, data_format="nz")


class _Hif4MxSlots:
    def __init__(self, ring, rows, panel_k):
        # Pin the two payload views once. Each scale address then follows a
        # physical slot even when an outer runtime loop restarts at panel zero.
        self.payload = (ring.next_write(), ring.next_write())
        self.scale_bytes = (
            _ceil_div(rows, 16) * 16 * _ceil_div(panel_k, HIF4_GROUP) * HIF4_SCALE_BYTES
        )

    def select(self, panel):
        slot = panel % 2
        return self.payload[slot], slot * self.scale_bytes


def _hif4_copy(
    destination, source, *, plan=None, transpose=False, mx_scale=None, l2_cache_ctl=None
):
    if source.memloc == MemLoc.L0C and destination.memloc == MemLoc.UB:
        source = _view(
            source, shape=destination.shape, physical_layout=source.physical_layout
        )
    if dsl.const_expr(
        source.memloc == MemLoc.L0C and destination.dtype == dtypes.bfloat16
    ):
        ctrl = get_ctrl()
        _sync_set_cube_ctrl(
            (ctrl | GLOBAL_SATURATION_CTRL) & ~FLOAT_NON_SATURATION_CTRL
        )
        _copy(
            destination,
            source,
            plan=plan,
            transpose=transpose,
            mx_scale=mx_scale,
            l2_cache_ctl=l2_cache_ctl,
        )
        _sync_set_cube_ctrl(ctrl)
    else:
        _copy(
            destination,
            source,
            plan=plan,
            transpose=transpose,
            mx_scale=mx_scale,
            l2_cache_ctl=l2_cache_ctl,
        )


@jit
def _window_qa_reuse():
    cube_sync_notify(PIPE.MTE1, PIPE.MTE2, _WINDOW_RELEASE_EVENT)
    cube_sync_notify(_CUBE_MATH_PIPE, PIPE.MTE1, _WINDOW_RELEASE_EVENT)
    cube_sync_notify(PIPE.MTE2, PIPE.MTE1, _WINDOW_RELEASE_EVENT)
    cube_sync_notify(PIPE.FIXPIPE, _CUBE_MATH_PIPE, _WINDOW_RELEASE_EVENT)
    onchip_rewind(reset_sync_id=False)
    cube_sync_wait(PIPE.MTE1, PIPE.MTE2, _WINDOW_RELEASE_EVENT)
    cube_sync_wait(_CUBE_MATH_PIPE, PIPE.MTE1, _WINDOW_RELEASE_EVENT)
    cube_sync_wait(PIPE.MTE2, PIPE.MTE1, _WINDOW_RELEASE_EVENT)
    cube_sync_wait(PIPE.FIXPIPE, _CUBE_MATH_PIPE, _WINDOW_RELEASE_EVENT)


@jit
def _front_cube_ready(flag_id, rewind=True):
    cube_sync_intra_arrive(PIPE.FIXPIPE, flag_id)
    cube_sync_all()
    if dsl.const_expr(rewind):
        onchip_rewind()


@jit
def _front_vector_join(arrive_pipe):
    vec_sync_block_arrive(arrive_pipe, FRONT_VEC_JOIN_FLAG, mode=0)
    vec_sync_block_wait(PIPE.S, FRONT_VEC_JOIN_FLAG, mode=0)


@jit
def _front_vector_wait(flag_id, split_m):
    vec_sync_intra_wait(PIPE.MTE2, flag_id)
    if dsl.const_expr(not split_m):
        _front_vector_join(PIPE.MTE2)


@jit
def _front_qr_ready(split_m, join_kva=False):
    if dsl.const_expr(split_m):
        vec_sync_intra_arrive(PIPE.MTE3, 3)
    else:
        if dsl.const_expr(join_kva):
            vec_sync_intra_wait(PIPE.MTE3, 1)
        _front_vector_join(PIPE.MTE3)
        vec_sync_intra_arrive(PIPE.MTE2, 3)
    vec_sync_all()
    onchip_rewind()


@jit
def _front_qr_wait(split_m):
    cube_sync_intra_wait(PIPE.MTE2, 3)


@jit
def _hif4_e6m2_encode(amax, mask):
    # Clamp the value first so exponent rebias cannot underflow and a
    # mantissa carry cannot wrap past the largest encoded scale.
    amax = rr.vmins(rr.vmaxs(amax, HIF4_E6M2_MIN, mask=mask), HIF4_E6M2_MAX, mask=mask)
    bits = rr.vreinterpret(amax, dtypes.uint32)
    field = rr.vbitwise_and(
        rr.vshr(bits, FP32_EXPONENT_SHIFT, mask=mask),
        rr.vdups(FP32_EXPONENT_MASK, dtypes.uint32, mask=mask),
        mask=mask,
    )
    mant = rr.vbitwise_and(bits, rr.vdups(8388607, dtypes.uint32, mask=mask), mask=mask)
    mant = rr.vadd(mant, rr.vdups(2097151, dtypes.uint32, mask=mask), mask=mask)
    m_code = rr.vshr(mant, 21, mask=mask)
    carry = rr.vshr(m_code, 2, mask=mask)
    m_code = rr.vbitwise_and(m_code, rr.vdups(3, dtypes.uint32, mask=mask), mask=mask)
    bias79 = rr.vdups(79, dtypes.uint32, mask=mask)
    e_code = rr.vadd(rr.vsub(field, bias79, mask=mask), carry, mask=mask)
    code = rr.vbitwise_or(rr.vshl(e_code, 2, mask=mask), m_code, mask=mask)
    val_bits = rr.vbitwise_or(
        rr.vshl(rr.vadd(e_code, bias79, mask=mask), FP32_EXPONENT_SHIFT, mask=mask),
        rr.vshl(m_code, 21, mask=mask),
        mask=mask,
    )
    return (code, rr.vreinterpret(val_bits, dtypes.float32))


@jit
def _hif4_group_max(absolute, idx_xor1, idx_xor2, mask):
    pair = rr.vmax(absolute, rr.vgather_reg(absolute, idx_xor1), mask=mask)
    quad = rr.vmax(pair, rr.vgather_reg(pair, idx_xor2), mask=mask)
    octet = rr.vreduce_max_datablock(absolute, mask=mask)
    return (quad, octet)


@jit
def _hif4_payload_code(
    value, absolute, mask, u32_mask_bits, u32_sub_bias, f32_zero, u32_zero
):
    scaled = rr.vmuls(absolute, 4.0, mask=mask)
    scaled = rr.vmins(scaled, 7.0, mask=mask)
    rounded = rr.vround(scaled, mask=mask)
    bits = rr.vreinterpret(
        rr.vadds(rounded, _HIF4_F32_I2U_BIAS, mask=mask), dtypes.uint32
    )
    code = rr.vsub(
        rr.vbitwise_and(bits, u32_mask_bits, mask=mask), u32_sub_bias, mask=mask
    )
    ordered = rr.vge(rounded, f32_zero, mask=mask)
    code = rr.vselect(code, u32_zero, cond_mask=ordered)
    sign_bits = rr.vreinterpret(value, dtypes.uint32)
    sign = rr.vshr(sign_bits, 31, mask=mask)
    return rr.vbitwise_or(code, rr.vshl(sign, 3, mask=mask), mask=mask)


@jit
def _hif4_pack_nibbles(code, xor1, xor2, xor4, octet_starts, mask):
    pair = rr.vbitwise_or(
        code, rr.vshl(rr.vgather_reg(code, xor1), 4, mask=mask), mask=mask
    )
    quad = rr.vbitwise_or(
        pair, rr.vshl(rr.vgather_reg(pair, xor2), 8, mask=mask), mask=mask
    )
    octet = rr.vbitwise_or(
        quad, rr.vshl(rr.vgather_reg(quad, xor4), 16, mask=mask), mask=mask
    )
    return rr.vgather_reg(octet, octet_starts)


@jit
def _hif4_quantize_normalized(
    values,
    weights,
    denominator,
    scale,
    payload_u32,
    descale_u32,
    group_count,
    amax_scratch,
    normalized_scratch,
    scale_b8,
    scale_b16,
    reciprocal=False,
    first_group=0,
):
    mask = rr.full_mask()
    payload_mask = rr.update_mask(HIF4_GROUP // 8, elem_bits=32)[0]
    scale_mask = rr.update_mask(group_count, elem_bits=32)[0]
    octet_index = rr.vshr(rr.varange(0, dtypes.uint32), 3, mask=mask)
    ps_idx = rr.varange(0, dtypes.uint32)
    ps_zero_f32 = rr.vdups(0.0, dtypes.float32, mask=mask)
    ps_w8 = rr.vreinterpret(
        rr.vshl(rr.vadds(ps_idx, 127, mask=mask), 23, mask=mask), dtypes.float32
    )
    ps_w16 = rr.vreinterpret(
        rr.vshl(rr.vadds(rr.vshr(ps_idx, 2, mask=mask), 125, mask=mask), 23, mask=mask),
        dtypes.float32,
    )
    gm_one = rr.vdups(1, dtypes.uint32, mask=mask)
    gm_two = rr.vdups(2, dtypes.uint32, mask=mask)
    gm_xor1 = rr.vbitwise_xor(ps_idx, gm_one, mask=mask)
    gm_xor2 = rr.vbitwise_xor(ps_idx, gm_two, mask=mask)
    pack_xor4 = rr.vbitwise_xor(
        ps_idx, rr.vdups(4, dtypes.uint32, mask=mask), mask=mask
    )
    octet_starts = rr.vshl(
        rr.vbitwise_and(ps_idx, rr.vdups(7, dtypes.uint32, mask=mask), mask=mask),
        3,
        mask=mask,
    )
    pc_mask_bits = rr.vdups(8388607, dtypes.uint32, mask=mask)
    pc_sub_bias = rr.vdups(4194304, dtypes.uint32, mask=mask)
    pc_f32_zero = rr.vdups(0.0, dtypes.float32, mask=mask)
    pc_u32_zero = rr.vdups(0, dtypes.uint32, mask=mask)
    width = group_count - group_count % 2
    if dsl.const_expr(reciprocal):
        denominator = rr.vdiv(
            rr.vdups(1.0, dtypes.float32, mask=mask),
            denominator,
            mask=mask,
            precision_mode=True,
        )
    for g in range(group_count):
        normalized = _hif4_normalized_vector(
            values,
            weights,
            (first_group + g) * HIF4_GROUP,
            denominator,
            scale,
            mask,
            reciprocal,
        )
        normalized = rr.vselect(
            normalized, pc_f32_zero, cond_mask=rr.veq(normalized, normalized, mask=mask)
        )
        # The largest E6M2 scale and both doubling flags bound the QR range.
        normalized = rr.vmins(normalized, HIF4_QR_ABS_MAX, mask=mask)
        normalized = rr.vmaxs(normalized, -HIF4_QR_ABS_MAX, mask=mask)
        rr.vstore(normalized_scratch, g * HIF4_GROUP, normalized, mask)
        absolute = rr.vabs(normalized, mask=mask)
        rr.vstore_first(amax_scratch, g, rr.vreduce_max(absolute, mask=mask))
    rr.vmem_bar("vst_vld")
    # A rounded reciprocal can push an exact E6M2 boundary to the next code.
    scale_candidates = rr.vdiv(
        rr.vload(amax_scratch),
        rr.vdups(7.0, dtypes.float32, mask=mask),
        mask=mask,
        precision_mode=True,
    )
    code_batch, value_batch = _hif4_e6m2_encode(scale_candidates, mask)
    for g in range(0, width, 2):
        eav0 = rr.vgather_reg(value_batch, rr.vdups(g, dtypes.uint32))
        eav1 = rr.vgather_reg(value_batch, rr.vdups(g + 1, dtypes.uint32))
        v0 = rr.vload(normalized_scratch, g * HIF4_GROUP)
        a0 = rr.vabs(v0, mask=mask)
        q0, o0 = _hif4_group_max(a0, gm_xor1, gm_xor2, mask)
        v1 = rr.vload(normalized_scratch, (g + 1) * HIF4_GROUP)
        a1 = rr.vabs(v1, mask=mask)
        q1, o1 = _hif4_group_max(a1, gm_xor1, gm_xor2, mask)
        b8_0 = rr.vge(o0, rr.vmuls(eav0, 4.0, mask=mask), mask=payload_mask)
        b8_0b_c = rr.vselect(rr.vmuls(eav0, 2.0, mask=mask), eav0, cond_mask=b8_0)
        b8_0b = rr.vgather_reg(b8_0b_c, octet_index)
        dbl8_0 = rr.vmuls(b8_0b, 2.0, mask=mask)
        b16_0 = rr.vge(q0, dbl8_0, mask=mask)
        f0 = rr.vselect(dbl8_0, b8_0b, cond_mask=b16_0)
        b8_1 = rr.vge(o1, rr.vmuls(eav1, 4.0, mask=mask), mask=payload_mask)
        b8_1b_c = rr.vselect(rr.vmuls(eav1, 2.0, mask=mask), eav1, cond_mask=b8_1)
        b8_1b = rr.vgather_reg(b8_1b_c, octet_index)
        dbl8_1 = rr.vmuls(b8_1b, 2.0, mask=mask)
        b16_1 = rr.vge(q1, dbl8_1, mask=mask)
        f1 = rr.vselect(dbl8_1, b8_1b, cond_mask=b16_1)
        n0 = rr.vdiv(v0, f0, mask=mask, precision_mode=True)
        n0_abs = rr.vabs(n0, mask=mask)
        c0 = _hif4_payload_code(
            n0, n0_abs, mask, pc_mask_bits, pc_sub_bias, pc_f32_zero, pc_u32_zero
        )
        p0 = _hif4_pack_nibbles(c0, gm_xor1, gm_xor2, pack_xor4, octet_starts, mask)
        rr.vstore(payload_u32, g * (HIF4_GROUP // 8), p0, payload_mask)
        rr.vstore_first(
            scale_b8,
            g,
            rr.vreduce_sum(rr.vselect(ps_w8, ps_zero_f32, cond_mask=b8_0), mask=mask),
        )
        rr.vstore_first(
            scale_b16,
            g,
            rr.vreduce_sum(rr.vselect(ps_w16, ps_zero_f32, cond_mask=b16_0), mask=mask),
        )
        n1 = rr.vdiv(v1, f1, mask=mask, precision_mode=True)
        n1_abs = rr.vabs(n1, mask=mask)
        c1 = _hif4_payload_code(
            n1, n1_abs, mask, pc_mask_bits, pc_sub_bias, pc_f32_zero, pc_u32_zero
        )
        p1 = _hif4_pack_nibbles(c1, gm_xor1, gm_xor2, pack_xor4, octet_starts, mask)
        rr.vstore(payload_u32, (g + 1) * (HIF4_GROUP // 8), p1, payload_mask)
        rr.vstore_first(
            scale_b8,
            g + 1,
            rr.vreduce_sum(rr.vselect(ps_w8, ps_zero_f32, cond_mask=b8_1), mask=mask),
        )
        rr.vstore_first(
            scale_b16,
            g + 1,
            rr.vreduce_sum(rr.vselect(ps_w16, ps_zero_f32, cond_mask=b16_1), mask=mask),
        )
    for group in range(width, group_count):
        value = rr.vload(normalized_scratch, group * HIF4_GROUP)
        absolute = rr.vabs(value, mask=mask)
        quad, octet = _hif4_group_max(absolute, gm_xor1, gm_xor2, mask)
        ea_val = rr.vgather_reg(value_batch, rr.vdups(group, dtypes.uint32))
        b8 = rr.vge(octet, rr.vmuls(ea_val, 4.0, mask=mask), mask=payload_mask)
        base8_c = rr.vselect(rr.vmuls(ea_val, 2.0, mask=mask), ea_val, cond_mask=b8)
        base8 = rr.vgather_reg(base8_c, octet_index)
        dbl8 = rr.vmuls(base8, 2.0, mask=mask)
        b16 = rr.vge(quad, dbl8, mask=mask)
        factor = rr.vselect(dbl8, base8, cond_mask=b16)
        normalized = rr.vdiv(value, factor, mask=mask, precision_mode=True)
        normalized_abs = rr.vabs(normalized, mask=mask)
        code = _hif4_payload_code(
            normalized,
            normalized_abs,
            mask,
            pc_mask_bits,
            pc_sub_bias,
            pc_f32_zero,
            pc_u32_zero,
        )
        packed = _hif4_pack_nibbles(
            code, gm_xor1, gm_xor2, pack_xor4, octet_starts, mask
        )
        rr.vstore(payload_u32, group * (HIF4_GROUP // 8), packed, payload_mask)
        rr.vstore_first(
            scale_b8,
            group,
            rr.vreduce_sum(rr.vselect(ps_w8, ps_zero_f32, cond_mask=b8), mask=mask),
        )
        rr.vstore_first(
            scale_b16,
            group,
            rr.vreduce_sum(rr.vselect(ps_w16, ps_zero_f32, cond_mask=b16), mask=mask),
        )
    rr.vmem_bar("vst_vld")
    raised8 = rr.vshl(
        rr.vreinterpret(
            rr.vadds(rr.vload(scale_b8), 8388608.0, mask=mask), dtypes.uint32
        ),
        8,
        mask=mask,
    )
    raised16 = rr.vshl(
        rr.vreinterpret(
            rr.vadds(rr.vload(scale_b16), 8388608.0, mask=mask), dtypes.uint32
        ),
        16,
        mask=mask,
    )
    scale_word = rr.vbitwise_or(
        rr.vbitwise_or(code_batch, raised8, mask=mask), raised16, mask=mask
    )
    rr.vstore(descale_u32, 0, scale_word, scale_mask)


class _Hif4SplitScales:
    def __init__(self, rows, groups, prefix_groups, second_groups=0, prefix=None):
        self.groups = groups
        self.prefix_groups = prefix_groups
        self.second_groups = second_groups
        self.prefix = (
            prefix
            if prefix is not None
            else _buffer(
                MemLoc.L1, (prefix_groups, rows), dtypes.hif4_scale, data_format="nz"
            ).permute(1, 0)
        )
        if second_groups:
            self.second = _buffer(
                MemLoc.L1, (second_groups, rows), dtypes.hif4_scale, data_format="nz"
            ).permute(1, 0)
        self.remainder = _buffer(
            MemLoc.L1,
            (groups - prefix_groups - second_groups, rows),
            dtypes.hif4_scale,
            data_format="nz",
        ).permute(1, 0)

    @jit
    def load(self, source, valid_rows, first, second=False):
        if dsl.const_expr(first):
            _hif4_copy(
                self.prefix[:valid_rows, None],
                source[:valid_rows, : self.prefix_groups],
            )
        elif dsl.const_expr(second):
            _hif4_copy(
                self.second[:valid_rows, None],
                source[
                    :valid_rows,
                    self.prefix_groups : self.prefix_groups + self.second_groups,
                ],
            )
        else:
            _hif4_copy(
                self.remainder[:valid_rows, None],
                source[
                    :valid_rows, self.prefix_groups + self.second_groups : self.groups
                ],
            )

    @jit
    def panel(self, valid_rows, start, end, first_row=0):
        if dsl.const_expr(start < self.prefix_groups):
            return self.prefix[first_row:valid_rows, start:end]
        elif dsl.const_expr(start < self.prefix_groups + self.second_groups):
            return self.second[
                first_row:valid_rows,
                start - self.prefix_groups : end - self.prefix_groups,
            ]
        else:
            base = self.prefix_groups + self.second_groups
            return self.remainder[first_row:valid_rows, start - base : end - base]


@jit
def _hif4_weight_view(storage, nz):
    if dsl.const_expr(nz):
        return storage.permute(1, 0)
    return storage


def _hif4_weight_buffer(columns, reduction, nz):
    shape = _weight_l1_shape(columns, reduction, nz)
    storage = _buffer(MemLoc.L1, shape, dtypes.hif4x2, data_format="nz")
    return _hif4_weight_view(storage, nz)


class _Hif4WeightRing:
    def __init__(self, columns, reduction, nz, depth=2):
        shape = _weight_l1_shape(columns, reduction, nz)
        self.ring = _hif4_ring_buffer(
            MemLoc.L1, shape, dtypes.hif4x2, depth=depth, data_format="nz"
        )
        self.nz = nz

    def next_write(self):
        return _hif4_weight_view(self.ring.next_write(), self.nz)

    def next_read(self):
        return _hif4_weight_view(self.ring.next_read(), self.nz)


@jit
def _hif4_copy_weight(destination, weight, shape, coordinates, nz, l2_cache_ctl=None):
    if dsl.const_expr(nz):
        source = tile_slice(
            weight, (shape[1], shape[0]), (coordinates[1], coordinates[0])
        )
        _hif4_copy(destination.permute(1, 0), source, l2_cache_ctl=l2_cache_ctl)
    else:
        _hif4_copy(
            destination,
            tile_slice(weight, shape, coordinates),
            l2_cache_ctl=l2_cache_ctl,
        )


@jit
def _hif4_load_nz_scale(destination, scale, columns, groups, first_column, first_group):
    # FRACTAL_NZ f32 stores each pair in the first two words of an 8-word row.
    # Pack one 16-column fractal at a time into the HiF4 split-half layout.
    outputs = scale.shape[1] // HIF4_NZ_SCALE_C0
    if dsl.const_expr(groups == 2 and columns <= 256):
        # One aligned pair fills the complete destination K extent. Its compact
        # DN2NZ stride is also the stride between destination column fractals.
        source_word = ((first_group // 2) * outputs + first_column) * HIF4_NZ_SCALE_C0
        source = _view(
            scale,
            layout=make_layout((columns, 2), stride=(HIF4_NZ_SCALE_C0, 1)),
            offset=source_word * HIF4_SCALE_BYTES,
        )
        _hif4_copy(destination, source)
        return
    words = 2 if dsl.const_expr(groups % 2 == 0) else 1
    for block in range(columns // 16):
        row = first_column + block * 16
        for group in range(0, groups, words):
            g = first_group + group
            source_word = ((g // 2) * outputs + row) * HIF4_NZ_SCALE_C0 + g % 2
            source = _view(
                scale,
                layout=make_layout((16, words), stride=(HIF4_NZ_SCALE_C0, 1)),
                offset=source_word * HIF4_SCALE_BYTES,
            )
            # Each K group occupies two adjacent 32-byte b16 fractals.
            target_word = (block * groups + group) * 16
            target = _view(
                destination,
                shape=(words, 16),
                data_format="nz",
                offset=target_word * HIF4_SCALE_BYTES,
            ).permute(1, 0)
            _hif4_copy(target, source)


class _Hif4WeightScales:
    def __init__(self, width, group_k, columns, nz):
        self.width = width
        self.groups = group_k // HIF4_GROUP
        self.columns = columns
        self.nz = nz
        self.tile = _buffer(
            MemLoc.L1, (self.groups, columns), dtypes.hif4_scale, data_format="nz"
        )

    @jit
    def load(self, scale, column_tile, group):
        start = column_tile * self.columns
        if dsl.const_expr(self.width % self.columns):
            start = min(start, self.width - self.columns)
        if dsl.const_expr(self.nz):
            _hif4_load_nz_scale(
                self.read(),
                scale,
                self.columns,
                self.groups,
                start,
                group * self.groups,
            )
        else:
            if dsl.const_expr(self.width % self.columns):
                scale = scale[start : start + self.columns, None]
                column_tile = 0
            _hif4_copy(
                self.read(),
                tile_slice(scale, (self.columns, self.groups), (column_tile, group)),
            )

    @jit
    def read(self):
        return self.tile.permute(1, 0)


class _Hif4Projection:
    def __init__(
        self,
        width,
        reduction,
        mode,
        nz,
        tiling,
        split_m=False,
        front_kn=False,
        tile_rows=PROJECTION_ROWS,
        resident_b=False,
        local_rows=False,
        l2_policy=-1,
        slot_tiles=8,
        hif4_front=False,
        qa_projection=False,
        qa_scale_prefix=True,
    ):
        self.qa_projection = qa_projection
        self.shared_columns = 1
        self.qa_scale_prefix = qa_scale_prefix
        self.rows = tile_rows
        self.local_rows = local_rows
        self.l2_policy = l2_policy
        self.head_major = False
        self.width = width
        self.reduction = reduction
        single_n, self.k_groups = tiling[:2]
        self.group_k = reduction // self.k_groups
        self.panel_k = 256 if split_m else _math.gcd(PROJECTION_REDUCTION, self.group_k)
        self.columns = tiling[2] if len(tiling) == 3 else _front_columns(single_n)
        self.n_tiles_per_group = single_n // self.columns
        self.n_groups = _ceil_div(width, single_n)
        self.split_m = split_m
        self.front_kn = front_kn
        self.resident_a = split_m or (
            front_kn and self.rows * self.group_k <= FRONT_RESIDENT_BYTES
        )
        self.resident_b = front_kn and resident_b
        if hif4_front and split_m:
            self.resident_a = self.rows * self.group_k <= FRONT_RESIDENT_BYTES
        self.load_k = self.panel_k
        front_search = front_kn or (split_m and self.resident_a)
        if front_search and (not (self.resident_a and self.resident_b)):
            fixed_rows = (self.rows if self.resident_a else 0) + (
                self.columns if self.resident_b else 0
            )
            stream_rows = self.rows + self.columns - fixed_rows
            scale_bytes = 0
            resident_bytes = fixed_rows * self.group_k
            a_scale_rows = self.rows if self.resident_a else 2 * self.rows
            scale_bytes = (
                (a_scale_rows + self.columns)
                * (self.group_k // HIF4_GROUP)
                * HIF4_SCALE_BYTES
            )
            resident_bytes = fixed_rows * self.group_k // 2
            free_bytes = ARCH92_L1_BYTES - resident_bytes - scale_bytes
            max_tiles = min(
                slot_tiles,
                self.group_k // self.panel_k,
                free_bytes // (2 * stream_rows * self.panel_k),
            )
            for tiles in range(max_tiles, 1, -1):
                if self.group_k % (tiles * self.panel_k) == 0:
                    self.load_k = tiles * self.panel_k
                    break
        aligned_kn = (
            front_kn
            and not split_m
            and self.group_k % 256 == 0
            and self.load_k % 256 == 0
        )
        small_kn = aligned_kn and self.rows <= 64
        if (
            small_kn
            and 2 * ((self.rows + 15) // 16 * 16) * 256 <= ARCH92_L0A_BYTES
            and 2 * ((self.columns + 15) // 16 * 16) * 256 <= ARCH92_L0B_BYTES
        ):
            self.panel_k = 256
        self.mode = mode
        self.hif4_front = hif4_front
        if self.hif4_front:
            self.panel_k = min(256, self.group_k)
            self.load_k = next(
                (
                    k
                    for k in range(self.load_k // 256 * 256, 0, -256)
                    if self.group_k % k == 0
                ),
                self.panel_k,
            )
        self.nz = nz

    @jit
    def shared_prefix(self, include_weight=True):
        b_bytes = 3 * 96 * 256 // 2
        a_bytes = self.rows * self.load_k // 2
        groups = self.load_k // HIF4_GROUP
        qa_bytes = a_bytes + self.rows * groups * HIF4_SCALE_BYTES
        size = qa_bytes + b_bytes if dsl.const_expr(include_weight) else qa_bytes
        raw = _buffer(MemLoc.L1, (size,), dtypes.uint8, data_format="nd")
        a = _view(
            raw, dtype=dtypes.hif4x2, shape=(self.rows, self.load_k), data_format="nz"
        )
        sa = _view(
            raw,
            dtype=dtypes.hif4_scale,
            shape=(groups, self.rows),
            offset=a_bytes,
            data_format="nz",
        ).permute(1, 0)
        b = None
        if dsl.const_expr(include_weight):
            b = _view(
                raw,
                dtype=dtypes.hif4x2,
                shape=(288, 256),
                offset=qa_bytes,
                data_format="nz",
            )
        return (a, sa, b)

    @jit
    def window_slots(self):
        if dsl.const_expr(self.shared_columns == 2):
            slots = self.shared_prefix()
        else:
            a = _buffer(
                MemLoc.L1, (self.rows, self.load_k), dtypes.hif4x2, data_format="nz"
            )
            b = _hif4_weight_buffer(self.columns, self.load_k, self.nz)
            sa = _buffer(
                MemLoc.L1,
                (self.group_k // HIF4_GROUP, self.rows),
                dtypes.hif4_scale,
                data_format="nz",
            )
            sb = _Hif4WeightScales(self.width, self.group_k, self.columns, self.nz)
            slots = (a, b, sa, sb)
        return slots

    @jit
    def first_weight_slot(self):
        return _hif4_weight_buffer(self.columns, self.load_k, self.nz)

    @jit
    def prefetch_first_weight(self, slot, weight, rows):
        block = get_block_idx()
        column_tiles = self.width // self.columns
        if block < (rows + self.rows - 1) // self.rows * column_tiles * self.k_groups:
            group = block // self.n_groups % self.k_groups
            tile = block // (self.n_groups * self.k_groups)
            col = (
                block % self.n_groups * self.n_tiles_per_group
                + tile % self.n_tiles_per_group
            )
            _hif4_copy(
                slot,
                tile_slice(
                    weight,
                    (self.columns, self.load_k),
                    (col, group * (self.group_k // self.load_k)),
                ),
                l2_cache_ctl=None if self.l2_policy < 0 else self.l2_policy,
            )

    @jit
    def load_window_slots(self, slots, inputs):
        x, weight, sx, sw, start, end = inputs
        rows = end - start
        task = get_block_idx()
        if dsl.const_expr(self.shared_columns == 2):
            bundles = self.width // (2 * self.columns)
            if task < (rows + self.rows - 1) // self.rows * bundles * self.k_groups:
                row = task // (bundles * self.k_groups)
                group = task // bundles % self.k_groups
                valid = min(self.rows, rows - row * self.rows)
                _hif4_copy(
                    slots[0][:valid, None],
                    tile_slice(
                        x[start:end, None],
                        (self.rows, self.load_k),
                        (row, group * (self.group_k // self.load_k)),
                    ),
                )
                scale = tile_slice(
                    sx[start:end, None],
                    (self.rows, self.group_k // HIF4_GROUP),
                    (row, group),
                )
                _hif4_copy(
                    slots[1][:valid, None], scale[:valid, : self.load_k // HIF4_GROUP]
                )
            return
        if (
            task
            < (rows + self.rows - 1)
            // self.rows
            * (self.width // self.columns)
            * self.k_groups
        ):
            group = task // self.n_groups % self.k_groups
            tile = task // (self.n_groups * self.k_groups)
            row = tile // self.n_tiles_per_group
            col = (
                task % self.n_groups * self.n_tiles_per_group
                + tile % self.n_tiles_per_group
            )
            valid = min(self.rows, rows - row * self.rows)
            k = group * (self.group_k // self.load_k)
            a, b, sa, sb = slots
            x_window = x[start:end, None]
            if dsl.const_expr(self.nz and self.group_k % self.load_k):
                first_k = group * self.group_k
                x_window = x_window[None, first_k : first_k + self.group_k]
                weight = weight[first_k : first_k + self.group_k, None]
                k = 0
            _hif4_copy(
                a[:valid, None],
                tile_slice(x_window, (self.rows, self.load_k), (row, k)),
            )
            _hif4_copy_weight(
                b,
                weight,
                (self.columns, self.load_k),
                (col, k),
                self.nz,
                l2_cache_ctl=None if self.l2_policy < 0 else self.l2_policy,
            )
            _hif4_copy(
                sa.permute(1, 0)[:valid, None],
                tile_slice(
                    sx[start:end, None],
                    (self.rows, self.group_k // HIF4_GROUP),
                    (row, group),
                ),
            )
            sb.load(sw, col, group)

    @jit
    def project(
        self,
        x: Tensor,
        weight: Tensor,
        descale_activation: Tensor,
        descale_weight: Tensor,
        output: Tensor,
        first_weight=None,
        use_first_weight=False,
        window_slots=None,
        next_weight=None,
    ):
        if dsl.const_expr(self.shared_columns > 1):
            self.project_shared_columns(
                x,
                weight,
                descale_activation,
                descale_weight,
                output,
                window_slots,
                first_weight,
                next_weight,
            )
            return
        dtype = dtypes.hif4x2
        activation_l1 = None
        resident_a = None
        if dsl.const_expr(self.resident_a):
            resident_a = _buffer(
                MemLoc.L1, (self.rows, self.group_k), dtype, data_format="nz"
            )
        else:
            activation_l1 = _hif4_ring_buffer(
                MemLoc.L1, (self.rows, self.load_k), dtype, depth=2, data_format="nz"
            )
        weight_l1 = None
        resident_b = None
        if dsl.const_expr(self.resident_b):
            resident_b = _hif4_weight_buffer(self.columns, self.group_k, self.nz)
        else:
            weight_l1 = _Hif4WeightRing(self.columns, self.load_k, self.nz)
        activation_l0 = _projection_l0_ring(
            MemLoc.L0A, self.rows, self.panel_k, dtype, self.hif4_front
        )
        weight_l0 = _projection_l0_ring(
            MemLoc.L0B, self.columns, self.panel_k, dtype, self.hif4_front
        )
        activation_l0 = _Hif4MxSlots(activation_l0, self.rows, self.panel_k)
        weight_l0 = _Hif4MxSlots(weight_l0, self.columns, self.panel_k)
        result_l0 = _hif4_ring_buffer(
            MemLoc.L0C, (self.rows, self.columns), dtypes.float32, depth=1
        )
        resident_a_read = resident_a
        resident_b_read = resident_b
        activation_scales = None
        resident_scales = None
        weight_scales = None
        stream_qa = (
            self.qa_projection
            and self.hif4_front
            and self.front_kn
            and (not self.resident_a)
            and (not self.resident_b)
            and (self.load_k == self.panel_k)
            and (first_weight is None)
            and (window_slots is None)
            and (self.group_k // self.load_k >= 3)
        )
        split_scales = (
            stream_qa
            and self.qa_scale_prefix
            and (not self.nz)
            and (self.width % self.columns == 0)
        )
        if dsl.const_expr(window_slots is not None):
            resident_scales, weight_scales = (window_slots[2], window_slots[3])
        elif dsl.const_expr(split_scales):
            groups = self.group_k // HIF4_GROUP
            prefix = 2 * self.panel_k // HIF4_GROUP
            resident_scales = _Hif4SplitScales(self.rows, groups, prefix)
            weight_scales = _Hif4SplitScales(self.columns, groups, prefix)
        else:
            if dsl.const_expr(self.resident_a):
                resident_scales = _buffer(
                    MemLoc.L1,
                    (self.group_k // HIF4_GROUP, self.rows),
                    dtypes.hif4_scale,
                    data_format="nz",
                )
            else:
                activation_scales = _hif4_ring_buffer(
                    MemLoc.L1,
                    (self.group_k // HIF4_GROUP, self.rows),
                    dtypes.hif4_scale,
                    depth=2,
                    data_format="nz",
                )
            weight_scales = _Hif4WeightScales(
                self.width, self.group_k, self.columns, self.nz
            )
        rows = x.shape[0]
        column_tiles = _ceil_div(self.width, self.columns)
        block = get_block_idx()
        if dsl.const_expr(self.local_rows):
            begin, end, step = (
                0,
                (rows + self.rows - 1) // self.rows * column_tiles * self.k_groups,
                1,
            )
        elif dsl.const_expr(self.front_kn):
            m_tiles = (rows + self.rows - 1) // self.rows
            begin, end, step = (
                block,
                m_tiles * column_tiles * self.k_groups,
                get_block_num(),
            )
        else:
            begin, end, step = _task_range(
                rows, column_tiles * self.k_groups, True, self.split_m
            )
        for task in range(begin, end, step):
            if dsl.const_expr(self.front_kn):
                group = task // self.n_groups % self.k_groups
                tile_in_group = task // (self.n_groups * self.k_groups)
                row_tile = tile_in_group // self.n_tiles_per_group
                column_tile = (
                    task % self.n_groups * self.n_tiles_per_group
                    + tile_in_group % self.n_tiles_per_group
                )
            else:
                group = task % self.k_groups
                row_tile = task // (column_tiles * self.k_groups)
                column_tile = task // self.k_groups % column_tiles
            valid_rows = min(self.rows, rows - row_tile * self.rows)
            b_source = weight
            b_index = column_tile
            if dsl.const_expr(self.width % self.columns):
                b_start = min(column_tile * self.columns, self.width - self.columns)
                b_source = weight[b_start : b_start + self.columns, None]
                b_index = 0
            acc = result_l0.next_write()
            reload_b = True
            if dsl.const_expr(self.resident_b):
                reload_b = task == begin or step % (column_tiles * self.k_groups) != 0
                if reload_b:
                    _hif4_copy_weight(
                        resident_b,
                        b_source,
                        (self.columns, self.group_k),
                        (b_index, group),
                        self.nz,
                        l2_cache_ctl=None if self.l2_policy < 0 else self.l2_policy,
                    )
            reload_a = True
            if dsl.const_expr(self.resident_a):
                if dsl.const_expr(self.split_m):
                    reload_a = column_tile == 0
                else:
                    previous = max(task - step, 0)
                    previous_row = previous // (column_tiles * self.k_groups)
                    previous_group = previous // self.n_groups % self.k_groups
                    reload_a = (
                        task == begin
                        or row_tile != previous_row
                        or group != previous_group
                    )
                if reload_a:
                    _hif4_copy(
                        resident_a[:valid_rows, None],
                        tile_slice(x, (self.rows, self.group_k), (row_tile, group)),
                    )
            activation_scale_tile = None
            scale_sources = None
            if dsl.const_expr(window_slots is not None):
                activation_scale_tile = resident_scales.permute(1, 0)[:valid_rows, None]
                if task != begin:
                    _hif4_copy(
                        activation_scale_tile,
                        tile_slice(
                            descale_activation,
                            (self.rows, self.group_k // HIF4_GROUP),
                            (row_tile, group),
                        ),
                    )
                reload_b = task != begin
            elif dsl.const_expr(split_scales):
                activation_scale_tile = resident_scales
                groups = self.group_k // HIF4_GROUP
                scale_sources = (
                    tile_slice(
                        descale_activation, (self.rows, groups), (row_tile, group)
                    ),
                    tile_slice(
                        descale_weight, (self.columns, groups), (column_tile, group)
                    ),
                )
            elif dsl.const_expr(self.resident_a):
                activation_scale_tile = resident_scales.permute(1, 0)[:valid_rows, None]
                if reload_a:
                    _hif4_copy(
                        activation_scale_tile,
                        tile_slice(
                            descale_activation,
                            (self.rows, self.group_k // HIF4_GROUP),
                            (row_tile, group),
                        ),
                    )
            else:
                _hif4_copy(
                    activation_scales.next_write().permute(1, 0)[:valid_rows, None],
                    tile_slice(
                        descale_activation,
                        (self.rows, self.group_k // HIF4_GROUP),
                        (row_tile, group),
                    ),
                )
                activation_scale_tile = activation_scales.next_read().permute(1, 0)[
                    :valid_rows, None
                ]
            if dsl.const_expr(not split_scales):
                if reload_b:
                    weight_scales.load(descale_weight, column_tile, group)
            loads = self.group_k // self.load_k
            inner_tiles = self.load_k // self.panel_k
            x_group = x
            b_group = b_source
            first_load = group * loads
            if dsl.const_expr(self.group_k % self.load_k):
                x_group = x[None, group * self.group_k : (group + 1) * self.group_k]
                if dsl.const_expr(self.nz):
                    first_k = group * self.group_k
                    b_group = b_source[first_k : first_k + self.group_k, None]
                else:
                    b_group = b_source[
                        None, group * self.group_k : (group + 1) * self.group_k
                    ]
                first_load = 0
            if dsl.const_expr(stream_qa):
                self._stream_qa_panels(
                    x_group,
                    b_group,
                    first_load,
                    row_tile,
                    b_index,
                    valid_rows,
                    activation_scale_tile,
                    weight_scales,
                    activation_l1,
                    weight_l1,
                    activation_l0,
                    weight_l0,
                    acc,
                    scale_sources,
                )
            else:
                early_first = (
                    self.hif4_front
                    and self.front_kn
                    and (not self.resident_a)
                    and (not self.resident_b)
                    and (first_weight is None)
                    and (window_slots is None)
                    and (loads > 1)
                )
                for load in range(loads + 1):
                    if load < loads:
                        if dsl.const_expr(not self.resident_a):
                            if (
                                dsl.const_expr(window_slots is None)
                                or task != begin
                                or load != 0
                            ):
                                _hif4_copy(
                                    activation_l1.next_write()[:valid_rows, None],
                                    tile_slice(
                                        x_group,
                                        (self.rows, self.load_k),
                                        (row_tile, first_load + load),
                                    ),
                                )
                        if dsl.const_expr(not self.resident_b):
                            prefetched = False
                            if dsl.const_expr(first_weight is not None):
                                prefetched = (
                                    use_first_weight and task == begin and (load == 0)
                                )
                            if dsl.const_expr(window_slots is not None):
                                prefetched = task == begin and load == 0
                            if not prefetched:
                                _hif4_copy_weight(
                                    weight_l1.next_write(),
                                    b_group,
                                    (self.columns, self.load_k),
                                    (b_index, first_load + load),
                                    self.nz,
                                    l2_cache_ctl=None
                                    if self.l2_policy < 0
                                    else self.l2_policy,
                                )
                    if dsl.const_expr(early_first):
                        if load == 0:
                            self.multiply_load(
                                activation_l1.next_read(),
                                weight_l1.next_read(),
                                activation_scale_tile,
                                weight_scales,
                                activation_l0,
                                weight_l0,
                                acc,
                                1,
                                inner_tiles,
                                valid_rows,
                            )
                    if load > (1 if dsl.const_expr(early_first) else 0):
                        if dsl.const_expr(window_slots is not None):
                            if task == begin and load == 1:
                                self.multiply_load(
                                    window_slots[0],
                                    window_slots[1],
                                    activation_scale_tile,
                                    weight_scales,
                                    activation_l0,
                                    weight_l0,
                                    acc,
                                    load,
                                    inner_tiles,
                                    valid_rows,
                                )
                            else:
                                self.multiply_load(
                                    activation_l1.next_read(),
                                    weight_l1.next_read(),
                                    activation_scale_tile,
                                    weight_scales,
                                    activation_l0,
                                    weight_l0,
                                    acc,
                                    load,
                                    inner_tiles,
                                    valid_rows,
                                )
                        else:
                            if dsl.const_expr(self.resident_a):
                                a_load = resident_a_read
                            else:
                                a_load = activation_l1.next_read()
                            if dsl.const_expr(first_weight is not None):
                                if use_first_weight and task == begin and (load == 1):
                                    self.multiply_load(
                                        a_load,
                                        first_weight,
                                        activation_scale_tile,
                                        weight_scales,
                                        activation_l0,
                                        weight_l0,
                                        acc,
                                        load,
                                        inner_tiles,
                                        valid_rows,
                                    )
                                else:
                                    self.multiply_load(
                                        a_load,
                                        weight_l1.next_read(),
                                        activation_scale_tile,
                                        weight_scales,
                                        activation_l0,
                                        weight_l0,
                                        acc,
                                        load,
                                        inner_tiles,
                                        valid_rows,
                                    )
                            else:
                                if dsl.const_expr(self.resident_b):
                                    b_load = resident_b_read
                                else:
                                    b_load = weight_l1.next_read()
                                self.multiply_load(
                                    a_load,
                                    b_load,
                                    activation_scale_tile,
                                    weight_scales,
                                    activation_l0,
                                    weight_l0,
                                    acc,
                                    load,
                                    inner_tiles,
                                    valid_rows,
                                )
            if dsl.const_expr(self.group_k % self.load_k):
                offset = loads * self.load_k
                tail = self.group_k - offset
                if dsl.const_expr(self.resident_a):
                    a_tail = resident_a_read[:valid_rows, offset : self.group_k]
                else:
                    _hif4_copy(
                        activation_l1.next_write()[:valid_rows, :tail],
                        tile_slice(
                            x_group[None, offset : self.group_k],
                            (self.rows, tail),
                            (row_tile, 0),
                        ),
                    )
                    a_tail = activation_l1.next_read()[:valid_rows, :tail]
                if dsl.const_expr(self.resident_b):
                    b_tail = resident_b_read[None, offset : self.group_k]
                else:
                    if dsl.const_expr(self.nz):
                        b_tail_source = b_group[offset : self.group_k, None]
                    else:
                        b_tail_source = b_group[None, offset : self.group_k]
                    _hif4_copy_weight(
                        weight_l1.next_write()[None, :tail],
                        b_tail_source,
                        (self.columns, tail),
                        (b_index, 0),
                        self.nz,
                        l2_cache_ctl=None if self.l2_policy < 0 else self.l2_policy,
                    )
                    b_tail = weight_l1.next_read()[None, :tail]
                scale_start = offset // HIF4_GROUP
                scale_end = self.group_k // HIF4_GROUP
                a_shape = (self.rows, tail)
                b_shape = (self.columns, tail)
                if dsl.const_expr(split_scales):
                    tail_a_scale = activation_scale_tile.panel(
                        valid_rows, scale_start, scale_end
                    )
                    tail_b_scale = weight_scales.panel(
                        self.columns, scale_start, scale_end
                    )
                else:
                    tail_a_scale = activation_scale_tile[
                        :valid_rows, scale_start:scale_end
                    ]
                    tail_b_scale = weight_scales.read()[None, scale_start:scale_end]
                # Tail views reuse slot zero's MX addresses with a different K shape.
                cube_sync_all()
                a_slot, scale_a = activation_l0.select(0)
                b_slot, scale_b = weight_l0.select(0)
                a_dest = _view(a_slot, shape=a_shape, data_format="nz")
                b_dest = _view(b_slot, shape=b_shape, data_format="nz")
                _hif4_copy(a_dest, a_tail, mx_scale=tail_a_scale)
                _hif4_copy(b_dest, b_tail, mx_scale=tail_b_scale)
                matmul(
                    acc,
                    a_dest,
                    b_dest,
                    init=False,
                    mx_mode=True,
                    scale_a=scale_a,
                    scale_b=scale_b,
                )
            if dsl.const_expr(self.width % self.columns):
                valid_cols = min(self.columns, self.width - column_tile * self.columns)
                start = group * self.width + column_tile * self.columns
                row = row_tile * self.rows
                _hif4_copy(
                    output[row : row + valid_rows, start : start + valid_cols],
                    result_l0.next_read()[
                        :valid_rows, self.columns - valid_cols : self.columns
                    ],
                )
            else:
                dest = tile_slice(
                    output,
                    (self.rows, self.columns),
                    (row_tile, group * column_tiles + column_tile),
                )
                _hif4_copy(dest, result_l0.next_read())

    @jit
    def project_shared_columns(
        self,
        x,
        weight,
        sx,
        sw,
        output,
        window_slots=None,
        first_weight=None,
        next_weight=None,
    ):
        m, n, k = (self.rows, self.columns, self.panel_k)
        load = self.load_k
        sides = self.shared_columns
        columns = sides * n
        bundles = self.width // columns
        groups = self.group_k // HIF4_GROUP
        loads = self.group_k // load
        a1 = _hif4_ring_buffer(
            MemLoc.L1, (m, load), dtypes.hif4x2, depth=2, data_format="nz"
        )
        b1 = _hif4_ring_buffer(
            MemLoc.L1, (columns, load), dtypes.hif4x2, depth=2, data_format="nz"
        )
        if dsl.const_expr(window_slots is not None):
            sa = _Hif4SplitScales(m, groups, load // HIF4_GROUP, prefix=window_slots[1])
        else:
            sa = _Hif4SplitScales(m, groups, load // HIF4_GROUP)
        sb = _Hif4SplitScales(columns, groups, load // HIF4_GROUP)
        a0 = _projection_l0_ring(MemLoc.L0A, m, k, dtypes.hif4x2, True)
        b0 = _projection_l0_ring(MemLoc.L0B, n, k, dtypes.hif4x2, True)
        a0 = _Hif4MxSlots(a0, m, k)
        b0 = _Hif4MxSlots(b0, n, k)
        left = _buffer(MemLoc.L0C, (m, n), dtypes.float32)
        right = _buffer(MemLoc.L0C, (m, n), dtypes.float32)
        third = None
        if dsl.const_expr(sides == 3):
            third = _buffer(MemLoc.L0C, (m, n), dtypes.float32)
        accumulators = (left, right, third)
        tasks = (x.shape[0] + m - 1) // m * self.k_groups * bundles
        for task in range(get_block_idx(), tasks, get_block_num()):
            row = task // (bundles * self.k_groups)
            group = task // bundles % self.k_groups
            bundle = task % bundles
            valid = min(m, x.shape[0] - row * m)
            sx_tile = tile_slice(sx, (m, groups), (row, group))
            sw_tile = tile_slice(sw, (columns, groups), (bundle, group))
            for stage in dsl.range_constexpr(loads + 1):
                if dsl.const_expr(stage < loads):
                    src_k = group * loads + stage
                    if dsl.const_expr(stage == 0 and window_slots is not None):
                        if task != get_block_idx():
                            _hif4_copy(
                                window_slots[0][:valid, None],
                                tile_slice(x, (m, load), (row, src_k)),
                            )
                    else:
                        _hif4_copy(
                            a1.next_write()[:valid, None],
                            tile_slice(x, (m, load), (row, src_k)),
                        )
                    if dsl.const_expr(stage == 0 and first_weight is not None):
                        if task != get_block_idx():
                            _hif4_copy(
                                first_weight,
                                tile_slice(weight, (columns, load), (bundle, src_k)),
                                l2_cache_ctl=None
                                if self.l2_policy < 0
                                else self.l2_policy,
                            )
                    else:
                        _hif4_copy(
                            b1.next_write(),
                            tile_slice(weight, (columns, load), (bundle, src_k)),
                            l2_cache_ctl=None if self.l2_policy < 0 else self.l2_policy,
                        )
                    if dsl.const_expr(stage == loads - 1 and next_weight is not None):
                        if task + get_block_num() >= tasks:
                            op, slot, wkva = next_weight
                            op.prefetch_shared_weight(slot, wkva, x.shape[0])
                if dsl.const_expr(stage < 2):
                    if (
                        dsl.const_expr(stage != 0 or window_slots is None)
                        or task != get_block_idx()
                    ):
                        sa.load(sx_tile, valid, stage == 0)
                    sb.load(sw_tile, columns, stage == 0)
                if dsl.const_expr(stage == 0 or stage >= 2):
                    panel = 0 if dsl.const_expr(stage == 0) else stage - 1
                    a = (
                        window_slots[0]
                        if dsl.const_expr(panel == 0 and window_slots is not None)
                        else a1.next_read()
                    )
                    b = (
                        first_weight
                        if dsl.const_expr(panel == 0 and first_weight is not None)
                        else b1.next_read()
                    )
                    for inner in dsl.range_constexpr(load // k):
                        kt = panel * (load // k) + inner
                        g = kt * (k // HIF4_GROUP)
                        activation, scale_a = a0.select(kt)
                        _hif4_copy(
                            activation,
                            tile_slice(a, (m, k), (0, inner))[:valid, None],
                            mx_scale=sa.panel(valid, g, g + k // HIF4_GROUP),
                        )
                        for side in dsl.range_constexpr(sides):
                            weight_dest, scale_b = b0.select(kt * sides + side)
                            _hif4_copy(
                                weight_dest,
                                tile_slice(b, (n, k), (side, inner)),
                                mx_scale=sb.panel(
                                    (side + 1) * n,
                                    g,
                                    g + k // HIF4_GROUP,
                                    first_row=side * n,
                                ),
                            )
                            matmul(
                                accumulators[side],
                                activation,
                                weight_dest,
                                init=kt == 0,
                                mx_mode=True,
                                scale_a=scale_a,
                                scale_b=scale_b,
                            )
            for side in dsl.range_constexpr(sides):
                col = (group * bundles + bundle) * sides + side
                _hif4_copy(tile_slice(output, (m, n), (row, col)), accumulators[side])

    @jit
    def prefetch_shared_weight(self, slot, weight, rows):
        task = get_block_idx()
        columns = self.columns * self.shared_columns
        bundles = self.width // columns
        if task < (rows + self.rows - 1) // self.rows * self.k_groups * bundles:
            group = task // bundles % self.k_groups
            _hif4_copy(
                slot,
                tile_slice(
                    weight,
                    (columns, self.load_k),
                    (task % bundles, group * (self.group_k // self.load_k)),
                ),
                l2_cache_ctl=None if self.l2_policy < 0 else self.l2_policy,
            )

    @jit
    def shared_weight_slot(self):
        return _buffer(
            MemLoc.L1,
            (self.shared_columns * self.columns, self.load_k),
            dtypes.hif4x2,
            data_format="nz",
        )

    @jit
    def _stream_qa_panels(
        self,
        x,
        weight,
        first_load,
        row_tile,
        column_tile,
        valid_rows,
        a_scales,
        b_scales,
        a_l1,
        b_l1,
        a_l0,
        b_l0,
        acc,
        scale_sources=None,
    ):
        panels = self.group_k // self.panel_k
        scales_per_panel = self.panel_k // HIF4_GROUP
        advance_second = scale_sources is not None
        for stage in dsl.range_constexpr(panels + (1 if advance_second else 2)):
            if dsl.const_expr(stage < panels):
                _hif4_copy(
                    a_l1.next_write()[:valid_rows, None],
                    tile_slice(
                        x, (self.rows, self.panel_k), (row_tile, first_load + stage)
                    ),
                )
                _hif4_copy_weight(
                    b_l1.next_write(),
                    weight,
                    (self.columns, self.panel_k),
                    (column_tile, first_load + stage),
                    self.nz,
                    l2_cache_ctl=None if self.l2_policy < 0 else self.l2_policy,
                )
            if dsl.const_expr(scale_sources is not None and (stage == 0 or stage == 2)):
                a_scales.load(scale_sources[0], valid_rows, stage == 0)
                b_scales.load(scale_sources[1], self.columns, stage == 0)
            if dsl.const_expr(
                advance_second
                and stage < panels
                or (not advance_second and (stage == 0 or 2 <= stage <= panels))
            ):
                panel = (
                    stage if dsl.const_expr(advance_second or stage == 0) else stage - 1
                )
                if dsl.const_expr(scale_sources is not None):
                    start = panel * scales_per_panel
                    a_scale = a_scales.panel(
                        valid_rows, start, start + scales_per_panel
                    )
                    b_scale = b_scales.panel(
                        self.columns, start, start + scales_per_panel
                    )
                else:
                    a_scale = tile_slice(
                        a_scales, (self.rows, scales_per_panel), (0, panel)
                    )
                    b_scale = tile_slice(
                        b_scales.read(), (self.columns, scales_per_panel), (0, panel)
                    )
                _hif4_copy(
                    a_l0.payload[panel % 2],
                    a_l1.next_read()[:valid_rows, None],
                    mx_scale=a_scale,
                )
                _hif4_copy(b_l0.payload[panel % 2], b_l1.next_read(), mx_scale=b_scale)
            if dsl.const_expr(stage == 0 or stage >= (2 if advance_second else 3)):
                consumed = (
                    0
                    if dsl.const_expr(stage == 0)
                    else stage - (1 if advance_second else 2)
                )
                slot = consumed % 2
                matmul(
                    acc,
                    a_l0.payload[slot],
                    b_l0.payload[slot],
                    init=stage == 0,
                    mx_mode=True,
                    scale_a=slot * a_l0.scale_bytes,
                    scale_b=slot * b_l0.scale_bytes,
                )

    @jit
    def multiply_load(
        self,
        a_load,
        b_load,
        activation_scale_tile,
        weight_scales,
        activation_l0,
        weight_l0,
        acc,
        load,
        inner_tiles,
        valid_rows,
    ):
        for inner in dsl.range_constexpr(inner_tiles):
            kt = (load - 1) * inner_tiles + inner
            if dsl.const_expr(self.resident_a):
                activation_panel = tile_slice(
                    a_load, (self.rows, self.panel_k), (0, kt)
                )
            elif dsl.const_expr(inner_tiles > 1):
                activation_panel = tile_slice(
                    a_load, (self.rows, self.panel_k), (0, inner)
                )
            else:
                activation_panel = a_load
            if dsl.const_expr(self.resident_b):
                weight_panel = tile_slice(b_load, (self.columns, self.panel_k), (0, kt))
            elif dsl.const_expr(inner_tiles > 1):
                weight_panel = tile_slice(
                    b_load, (self.columns, self.panel_k), (0, inner)
                )
            else:
                weight_panel = b_load
            a_dest, scale_a = activation_l0.select(inner)
            b_dest, scale_b = weight_l0.select(inner)
            _hif4_copy(
                a_dest,
                activation_panel[:valid_rows, : self.panel_k],
                mx_scale=tile_slice(
                    activation_scale_tile,
                    (self.rows, self.panel_k // HIF4_GROUP),
                    (0, kt),
                ),
            )
            _hif4_copy(
                b_dest,
                weight_panel,
                mx_scale=tile_slice(
                    weight_scales.read(),
                    (self.columns, self.panel_k // HIF4_GROUP),
                    (0, kt),
                ),
            )
            matmul(
                acc,
                a_dest,
                b_dest,
                init=kt == 0,
                mx_mode=True,
                scale_a=scale_a,
                scale_b=scale_b,
            )


def _hif4_front_l1_bytes(op):
    groups = op.group_k // HIF4_GROUP

    def payload_slots(rows, columns, depth):
        per_slot = (columns + 63) // 64 * 64 * ((rows + 15) // 16) * 16 // 2
        return depth * per_slot

    def scale_slots(rows, depth):
        return depth * ((rows + 15) // 16) * groups * 16 * HIF4_SCALE_BYTES

    if op.shared_columns > 1:
        columns = op.shared_columns * op.columns
        return (
            payload_slots(op.rows, op.load_k, 2)
            + payload_slots(columns, op.load_k, 2)
            + scale_slots(op.rows, 1)
            + scale_slots(columns, 1)
        )
    if op.resident_a:
        total = payload_slots(op.rows, op.group_k, 1) + scale_slots(op.rows, 1)
    else:
        total = payload_slots(op.rows, op.load_k, 2) + scale_slots(op.rows, 2)
    if op.resident_b:
        total += payload_slots(op.columns, op.group_k, 1)
    else:
        total += payload_slots(op.columns, op.load_k, 2)
    total += (op.columns + 15) // 16 * groups * 16 * HIF4_SCALE_BYTES
    return int(total)


@jit
def _hif4_absorb_query(
    q_nope: Tensor,
    wkb: Tensor,
    q: Tensor,
    tile_k: int,
    columns: int,
    weight_l2_ctl: int,
    split_m=False,
    tile_rows=PROJECTION_ROWS,
):
    inner_n = min(columns, WKB_TILE_COLUMNS)
    stripes = KV_ELEMENTS // columns
    heads = wkb.shape[0]
    reduction = wkb.shape[1]
    rows = q_nope.shape[0] // heads
    a_l1 = _hif4_ring_buffer(
        MemLoc.L1, (tile_rows, reduction), dtypes.bfloat16, depth=2
    )
    l1_bytes = (tile_rows + columns) * reduction * BF16_BYTES
    b_depth = 2 if dsl.const_expr(2 * l1_bytes <= ARCH92_L1_BYTES) else 1
    b_l1 = _hif4_ring_buffer(
        MemLoc.L1, (reduction, columns), dtypes.bfloat16, depth=b_depth
    )
    a_l0 = _hif4_ring_buffer(MemLoc.L0A, (tile_rows, tile_k), dtypes.bfloat16, depth=2)
    b_l0 = _hif4_ring_buffer(
        MemLoc.L0B, (tile_k, inner_n), dtypes.bfloat16, depth=2, data_format="zn"
    )
    c_l0 = _hif4_ring_buffer(
        MemLoc.L0C,
        (tile_rows, columns),
        dtypes.float32,
        depth=1 if tile_rows >= 64 else 2,
    )
    input_heads = q_nope.view((rows, heads, reduction)).permute(1, 0, 2)
    output_heads = q.view((rows, heads, q.shape[1])).permute(1, 0, 2)
    begin, end, step = _task_range(rows, heads * stripes, True, split_m, tile_rows)
    for task in range(begin, end, step):
        row_tile = task // (heads * stripes)
        head = task // stripes % heads
        stripe = 0 if dsl.const_expr(stripes == 1) else task % stripes
        head_weight = wkb[head, None, None].view((reduction, KV_ELEMENTS))
        head_output = output_heads[head, None, 0:KV_ELEMENTS]
        valid = min(tile_rows, rows - row_tile * tile_rows)
        _hif4_copy(
            a_l1.next_write()[:valid, None],
            tile_slice(
                input_heads[head, None, None], (tile_rows, reduction), (row_tile, 0)
            ),
        )
        _hif4_copy(
            b_l1.next_write(),
            tile_slice(head_weight, (reduction, columns), (0, stripe)),
            l2_cache_ctl=weight_l2_ctl,
        )
        inputs = a_l1.next_read()
        weights = b_l1.next_read()
        acc = c_l0.next_write()
        for kt in dsl.range_constexpr(reduction // tile_k):
            _hif4_copy(
                a_l0.next_write(), tile_slice(inputs, (tile_rows, tile_k), (0, kt))
            )
            activation = a_l0.next_read()
            for n_tile in dsl.range_constexpr(columns // inner_n):
                _hif4_copy(
                    b_l0.next_write(),
                    tile_slice(weights, (tile_k, inner_n), (kt, n_tile)),
                    transpose=True,
                )
                matmul(
                    tile_slice(acc, (tile_rows, inner_n), (0, n_tile)),
                    activation,
                    b_l0.next_read(),
                    init=kt == 0,
                )
        _hif4_copy(
            tile_slice(head_output, (tile_rows, columns), (row_tile, stripe)),
            c_l0.next_read(),
        )


@jit
def _sum_projection_vector(partials, offset, width, k_groups, mask):
    value = rr.vadd(
        rr.vload(partials, offset), rr.vload(partials, width + offset), mask=mask
    )
    for pair in dsl.range_constexpr(1, k_groups // 2):
        second = rr.vadd(
            rr.vload(partials, 2 * pair * width + offset),
            rr.vload(partials, (2 * pair + 1) * width + offset),
            mask=mask,
        )
        value = rr.vadd(value, second, mask=mask)
    if dsl.const_expr(k_groups % 2):
        tail = rr.vload(partials, (k_groups - 1) * width + offset)
        value = rr.vadd(value, tail, mask=mask)
    return value


class _Hif4ProjectionRows:
    def __init__(self, width, projection_width, k_groups, column_tile, local=False):
        self.width = width
        self.projection_width = projection_width
        self.k_groups = k_groups
        self.column_tile = column_tile
        self.local = local
        self.inputs = (
            None
            if local
            else _hif4_ring_buffer(
                MemLoc.UB, (k_groups, width), dtypes.float32, depth=2
            )
        )
        if k_groups > 1:
            self.sums = _hif4_ring_buffer(
                MemLoc.UB, (1, width), dtypes.float32, depth=2
            )

    @jit
    def issue(self, source, row, head=0):
        grouped = source.view((source.shape[0] * self.k_groups, self.projection_width))
        _hif4_copy(
            self.inputs.next_write(),
            tile_slice(
                grouped, (self.k_groups, self.width), (row, self.column_tile + head)
            ),
        )

    @jit
    def consume(self):
        partials = self.inputs.next_read()
        if dsl.const_expr(self.k_groups > 1):
            summed = self.sums.next_write()
            with vf(mode="simd"):
                mask = rr.full_mask()
                for offset in range(0, self.width, VECTOR_FLOAT_ELEMENTS):
                    value = _sum_projection_vector(
                        partials, offset, self.width, self.k_groups, mask
                    )
                    rr.vstore(summed, offset, value, mask)
                rr.vmem_bar("vst_vld")
            return self.sums.next_read()
        return partials

    @jit
    def read(self, source, row, head=0):
        if dsl.const_expr(self.local):
            return tile_slice(source, (1, self.width), (row, self.column_tile + head))
        self.issue(source, row, head)
        return self.consume()


@jit
def _hif4_normalized_vector(
    values, weights, offset, denominator, scale, mask, reciprocal=False
):
    value = rr.vload(values, offset)
    if dsl.const_expr(reciprocal):
        value = rr.vmul(value, denominator, mask=mask)
    else:
        value = rr.vdiv(value, denominator, mask=mask, precision_mode=True)
    value = rr.vmul(value, rr.vload(weights, offset), mask=mask)
    return rr.vmuls(value, scale, mask=mask)


class _Hif4Normalize:
    def __init__(
        self,
        width,
        w_qr_quant_mode,
        projection_width,
        k_groups,
        split_m,
        reciprocal=False,
    ):
        self.reciprocal = reciprocal
        if width > VECTOR_FLOAT_ELEMENTS * HIF4_GROUP:
            raise ValueError("HiF4 row wider than the batched group-scale lane budget")
        self.width = width
        self.projection_width = projection_width
        self.k_groups = k_groups
        self.split_m = split_m
        self.w_qr_quant_mode = w_qr_quant_mode

    @jit
    def run_hif4_quantized(
        self,
        projection_fp32: Tensor,
        norm_weight: Tensor,
        qr: Tensor,
        descale_qr: Tensor,
        norm_eps: float,
        post_norm_scale: float,
        local_rows=False,
        batch_rows=1,
        pair_rows=False,
    ):
        partial_groups = 1 if dsl.const_expr(local_rows) else self.k_groups
        grouped = projection_fp32
        input_rows = None
        if dsl.const_expr(not local_rows):
            grouped = projection_fp32.view(
                (projection_fp32.shape[0] * partial_groups, self.projection_width)
            )
            input_rows = _hif4_ring_buffer(
                MemLoc.UB,
                (batch_rows * partial_groups, self.width),
                dtypes.float32,
                depth=2,
            )
        payload_words = self.width // HIF4_GROUP * (HIF4_GROUP // 8)
        payload_rows = _hif4_ring_buffer(
            MemLoc.UB, (batch_rows, payload_words), dtypes.uint32, depth=2
        )
        scale_rows = _hif4_ring_buffer(
            MemLoc.UB, (batch_rows, self.width // HIF4_GROUP), dtypes.uint32, depth=2
        )
        norm_weight_buffer = _buffer(MemLoc.UB, (1, self.width), dtypes.float32)
        amax_scratch = _buffer(MemLoc.UB, (1, VECTOR_FLOAT_ELEMENTS), dtypes.float32)
        normalized_scratch = _buffer(MemLoc.UB, (1, self.width), dtypes.float32)
        scale_b8 = _buffer(MemLoc.UB, (1, VECTOR_FLOAT_ELEMENTS), dtypes.float32)
        scale_b16 = _buffer(MemLoc.UB, (1, VECTOR_FLOAT_ELEMENTS), dtypes.float32)
        group_count = (self.width + HIF4_GROUP - 1) // HIF4_GROUP
        scratch = (amax_scratch, normalized_scratch, scale_b8, scale_b16)
        if dsl.const_expr(pair_rows):
            rows = qr.shape[0]
            block = get_block_idx()
            for side in dsl.range_constexpr(2):
                if side * rows <= block and block < (side + 1) * rows:
                    row = block - side * rows
                    first_group = side * 16
                    groups = 16 if dsl.const_expr(side == 0) else 8
                    self._issue_hif4_rows(input_rows, grouped, row, 1)
                    _hif4_copy(norm_weight_buffer, norm_weight)
                    self._encode_hif4_row(
                        input_rows.next_read(),
                        norm_weight_buffer,
                        norm_eps,
                        post_norm_scale,
                        payload_rows.next_write(),
                        scale_rows.next_write(),
                        groups,
                        scratch,
                        partial_groups,
                        first_group,
                    )
                    byte_start = first_group * (HIF4_GROUP // 2)
                    byte_count = groups * (HIF4_GROUP // 2)
                    _hif4_copy(
                        qr[row : row + 1, byte_start : byte_start + byte_count],
                        _view(
                            payload_rows.next_read(),
                            dtype=qr.dtype,
                            shape=(1, byte_count),
                        ),
                    )
                    _hif4_copy(
                        descale_qr[row : row + 1, first_group : first_group + groups],
                        _view(
                            scale_rows.next_read(),
                            dtype=descale_qr.dtype,
                            shape=(1, groups),
                        ),
                    )
            return
        if dsl.const_expr(batch_rows > 1):
            rows = qr.shape[0]
            batches = (rows + batch_rows - 1) // batch_rows
            first, last, stride = _task_range(batches, 1, False, 0)
            if first < last:
                first_row = first * batch_rows
                self._issue_hif4_rows(
                    input_rows, grouped, first_row, min(batch_rows, rows - first_row)
                )
                _hif4_copy(norm_weight_buffer, norm_weight)
            for batch in range(first, last, stride):
                start = batch * batch_rows
                valid = min(batch_rows, rows - start)
                if batch + stride < last:
                    next_row = (batch + stride) * batch_rows
                    self._issue_hif4_rows(
                        input_rows, grouped, next_row, min(batch_rows, rows - next_row)
                    )
                inputs = input_rows.next_read()
                packed = payload_rows.next_write()
                scales = scale_rows.next_write()
                for lane in dsl.range_constexpr(batch_rows):
                    if lane < valid:
                        values = inputs[
                            lane * partial_groups : (lane + 1) * partial_groups, None
                        ]
                        payload = _view(
                            packed,
                            shape=(1, payload_words),
                            offset=lane * payload_words * 4,
                            data_format="nd",
                        )
                        scale_record = _view(
                            scales,
                            shape=(1, group_count),
                            offset=lane * group_count * 4,
                            data_format="nd",
                        )
                        self._encode_hif4_row(
                            values,
                            norm_weight_buffer,
                            norm_eps,
                            post_norm_scale,
                            payload,
                            scale_record,
                            group_count,
                            scratch,
                            partial_groups,
                        )
                byte_width = self.width // HIF4_E1M2_VALUES_PER_BYTE
                _hif4_copy(
                    qr[start : start + valid, None],
                    _view(
                        payload_rows.next_read(),
                        dtype=qr.dtype,
                        shape=(valid, byte_width),
                        data_format="nd",
                    ),
                )
                _hif4_copy(
                    descale_qr[start : start + valid, None],
                    _view(
                        scale_rows.next_read(),
                        dtype=descale_qr.dtype,
                        shape=(valid, group_count),
                        data_format="nd",
                    ),
                )
            return
        if dsl.const_expr(local_rows):
            begin, end, step = (0, qr.shape[0], 1)
        else:
            begin, end, step = _task_range(qr.shape[0], 1, False, self.split_m)
        if begin < end:
            if dsl.const_expr(not local_rows):
                self._issue_hif4_rows(input_rows, grouped, begin, 1)
            _hif4_copy(norm_weight_buffer, norm_weight)
        for row in range(begin, end, step):
            if dsl.const_expr(not local_rows):
                if row + step < end:
                    self._issue_hif4_rows(input_rows, grouped, row + step, 1)
                values = input_rows.next_read()
            else:
                values = tile_slice(projection_fp32, (1, self.width), (row, 0))
            payload = payload_rows.next_write()
            scale_record = scale_rows.next_write()
            self._encode_hif4_row(
                values,
                norm_weight_buffer,
                norm_eps,
                post_norm_scale,
                payload,
                scale_record,
                group_count,
                scratch,
                partial_groups,
            )
            _hif4_copy(
                tile_slice(qr, (1, self.width // HIF4_E1M2_VALUES_PER_BYTE), (row, 0)),
                _view(
                    payload_rows.next_read(),
                    dtype=qr.dtype,
                    shape=(1, self.width // HIF4_E1M2_VALUES_PER_BYTE),
                ),
            )
            _hif4_copy(
                tile_slice(descale_qr, (1, self.width // HIF4_GROUP), (row, 0)),
                _view(
                    scale_rows.next_read(),
                    dtype=descale_qr.dtype,
                    shape=(1, self.width // HIF4_GROUP),
                ),
            )

    @jit
    def _issue_hif4_rows(self, ring, grouped, first, valid):
        start = first * self.k_groups
        count = valid * self.k_groups
        _hif4_copy(
            ring.next_write()[:count, None],
            grouped[start : start + count, : self.width],
        )

    @jit
    def _encode_hif4_row(
        self,
        values,
        norm_weight_buffer,
        norm_eps,
        post_norm_scale,
        payload,
        scale_record,
        group_count,
        scratch,
        partial_groups,
        first_group=0,
    ):
        amax_scratch, normalized_scratch, scale_b8, scale_b16 = scratch
        with vf(mode="simd"):
            mask = rr.full_mask()
            rr.vmem_bar("vst_vld")
            squared_sum = rr.vdups(0.0, dtypes.float32, mask=mask)
            for offset in range(0, self.width, VECTOR_FLOAT_ELEMENTS):
                if dsl.const_expr(partial_groups > 1):
                    value = _sum_projection_vector(
                        values, offset, self.width, partial_groups, mask
                    )
                    rr.vstore(normalized_scratch, offset, value, mask)
                else:
                    value = rr.vload(values, offset)
                squared_sum = rr.vadd(
                    squared_sum,
                    rr.vreduce_sum(rr.vmul(value, value, mask=mask), mask=mask),
                    mask=mask,
                )
            total = rr.vdup(squared_sum, mask=mask)
            mean_square = rr.vdiv(
                total,
                rr.vdups(float(self.width), dtypes.float32, mask=mask),
                mask=mask,
                precision_mode=True,
            )
            denominator = rr.vsqrt(
                rr.vadds(mean_square, norm_eps, mask=mask), mask=mask
            )
            source = values
            if dsl.const_expr(partial_groups > 1):
                rr.vmem_bar("vst_vld")
                source = normalized_scratch
            _hif4_quantize_normalized(
                source,
                norm_weight_buffer,
                denominator,
                post_norm_scale,
                payload,
                scale_record,
                group_count,
                amax_scratch,
                normalized_scratch,
                scale_b8,
                scale_b16,
                self.reciprocal,
                first_group,
            )


@jit
def _hif4_convert_head(
    values,
    hif,
    scales,
    activation_scale,
    nope,
    sin,
    cos,
    rope,
    rows,
    dn,
    dr,
    rope_mode,
    valid,
):
    lanes = FRACTAL_BYTES // BF16_BYTES
    with vf(mode="simd"):
        mask = rr.full_mask()
        packed_mask = rr.update_mask(VECTOR_FLOAT_ELEMENTS, elem_bits=16)[0]
        scale = (
            rr.vload_broadcast(activation_scale, 0)
            if dsl.const_expr(hif)
            else rr.vdups(1.0, dtypes.float32, mask=mask)
        )
        channel0 = rr.vload(scales, 0) if dsl.const_expr(hif) else scale
        channel1 = (
            rr.vload(scales, VECTOR_FLOAT_ELEMENTS) if dsl.const_expr(hif) else scale
        )
        channel2 = (
            rr.vload(scales, 2 * VECTOR_FLOAT_ELEMENTS)
            if dsl.const_expr(hif)
            else scale
        )
        channel3 = (
            rr.vload(scales, 3 * VECTOR_FLOAT_ELEMENTS)
            if dsl.const_expr(hif and dn + dr == 4 * VECTOR_FLOAT_ELEMENTS)
            else scale
        )
        if dsl.const_expr(hif):
            zero = rr.vdups(0, dtypes.uint16, mask=packed_mask)
            for row in range(valid, rows):
                for col in range(0, dn, VECTOR_FLOAT_ELEMENTS):
                    rr.vstore_strided(
                        nope,
                        col * rows + row * lanes,
                        rr.vreinterpret(zero, dtypes.bfloat16),
                        packed_mask,
                        block_stride=rows,
                    )
        for row in range(valid):
            if dsl.const_expr(hif):
                for group in dsl.range_constexpr(dn // VECTOR_FLOAT_ELEMENTS):
                    col = group * VECTOR_FLOAT_ELEMENTS
                    channel = channel0
                    if dsl.const_expr(group == 1):
                        channel = channel1
                    elif dsl.const_expr(group == 2):
                        channel = channel2
                    elif dsl.const_expr(group == 3):
                        channel = channel3
                    value = rr.vmul(
                        rr.vload(values, row * (dn + dr) + col), channel, mask=mask
                    )
                    encoded = rr.vcast(
                        rr.vmul(value, scale, mask=mask),
                        dtypes.bfloat16,
                        mask=mask,
                        rounding=RoundingMode.RN,
                        reg_layout=RegLayout.ZERO,
                    )
                    packed = rr.vpack(
                        rr.vreinterpret_lanes(encoded, dtypes.uint32),
                        dtypes.uint16,
                        part="lower",
                    )
                    rr.vstore_strided(
                        nope,
                        col * rows + row * lanes,
                        rr.vreinterpret(packed, dtypes.bfloat16),
                        packed_mask,
                        block_stride=rows,
                    )
            if dsl.const_expr(dr):
                if dsl.const_expr(hif):
                    channel = (
                        channel2
                        if dsl.const_expr(dn == 2 * VECTOR_FLOAT_ELEMENTS)
                        else channel3
                    )
                    value = rr.vmul(
                        rr.vload(values, row * (dn + dr) + dn), channel, mask=mask
                    )
                    value = rr.vmul(value, scale, mask=mask)
                else:
                    value = rr.vload(values, row * dr)
                _hif4_store_rope(
                    value, sin, cos, row * dr, rope, row * dr, rope_mode, hif4_sat=True
                )


class _Hif4HeadProjection:
    def __init__(
        self,
        heads,
        head_width,
        reduction,
        mode,
        nz,
        tile_rows,
        kv_ub_bytes,
        split_m=False,
        quantize_q=False,
        summarize_q=False,
        output_slots=1,
        l2_policy=-1,
        dno=0,
        local_front=False,
        qr_load_k=256,
        prefill_stripes=False,
        kn_tail=False,
    ):
        self.rows = tile_rows
        self.kn_tail = kn_tail
        self.inner_rows = min(tile_rows, 64)
        self.quantize_q = quantize_q
        self.summarize_q = False
        self.output_slots = output_slots
        self.l2_policy = l2_policy
        self.heads = heads
        self.width = head_width
        self.reduction = reduction
        self.qr_load_k = qr_load_k
        self.stripe_slots = 2
        self.nz = nz
        self.split_m = split_m
        panel_k = 256
        self.panel_k = panel_k if reduction % panel_k == 0 else PROJECTION_REDUCTION
        self.mm3_l1_bytes = (
            tile_rows * reduction // 2
            + head_width * self.panel_k
            + 2
            * (tile_rows + head_width)
            * (reduction // HIF4_GROUP)
            * HIF4_SCALE_BYTES
        )
        max_dr = VECTOR_FLOAT_ELEMENTS
        fixed_ub = 2 * tile_rows * max_dr * BF16_BYTES
        bytes_per_row = max_dr * BF16_BYTES
        bytes_per_row += max_dr * FLOAT_BYTES
        if quantize_q or summarize_q:
            bytes_per_row += output_slots * KV_ELEMENTS * BF16_BYTES
        if quantize_q:
            bytes_per_row += KV_ELEMENTS + max_dr + FRACTAL_BYTES
        if summarize_q:
            bytes_per_row += MAXIMUM_PARTIAL_ELEMENTS * FLOAT_BYTES // PROJECTION_ROWS
        usable_ub = min(
            dsl.get_mem_size("ub") or ARCH92_USABLE_UB_BYTES, ARCH92_USABLE_UB_BYTES
        )
        while (
            self.inner_rows > PROJECTION_ROWS
            and kv_ub_bytes + fixed_ub + self.inner_rows * bytes_per_row > usable_ub
        ):
            self.inner_rows //= 2
        self.prefill_stripes = (
            prefill_stripes
            and (not split_m)
            and (not quantize_q)
            and (not summarize_q)
            and (tile_rows == 128)
            and (self.inner_rows == 64)
            and (dno == 128)
            and (
                self.mm3_l1_bytes
                + (2 * self.inner_rows + KV_ELEMENTS) * dno * BF16_BYTES
                <= ARCH92_L1_BYTES
            )
        )
        mm4_c_width = 2 * WKB_TILE_COLUMNS if self.prefill_stripes else KV_ELEMENTS
        self.head_pipeline = (
            2 * tile_rows * head_width * FLOAT_BYTES
            + self.inner_rows * mm4_c_width * FLOAT_BYTES
            <= ARCH92_L0C_BYTES
            and kv_ub_bytes
            + fixed_ub
            + self.inner_rows * bytes_per_row
            + (
                self.inner_rows * max_dr * FLOAT_BYTES
                if self.prefill_stripes
                else bytes_per_row
            )
            <= usable_ub
        )
        dr = head_width - dno
        self.head_major = (
            (split_m or kn_tail)
            and (not nz)
            and (not local_front)
            and (tile_rows <= 64 or kn_tail)
            and (
                head_width * reduction // 2
                + reduction // HIF4_GROUP * head_width * HIF4_SCALE_BYTES
                + dno * KV_ELEMENTS * BF16_BYTES
                + tile_rows * reduction // 2
                + 2 * (reduction // HIF4_GROUP) * tile_rows * HIF4_SCALE_BYTES
                + (2 if self.head_pipeline else 1) * self.inner_rows * dno * BF16_BYTES
                + (4 * tile_rows * dr * BF16_BYTES if dr else 0)
                <= ARCH92_L1_BYTES
            )
        )
        self.qr_panel_k = 0
        if self.head_major:
            if tile_rows >= 64 and reduction % 512 == 0:
                self.qr_panel_k = 512
            elif tile_rows >= 32 and reduction % 768 == 0:
                self.qr_panel_k = 768
        self.prefetch_panels = 1
        if not self.head_major:
            panels = reduction // self.panel_k
            nope_rows = 2 * self.inner_rows if self.head_pipeline else self.inner_rows
            absorb_worst = max(dno, 2 * 64) * KV_ELEMENTS * BF16_BYTES
            fixed = (
                self.mm3_l1_bytes
                + nope_rows * dno * BF16_BYTES
                + absorb_worst
                + 8 * 1024
            )
            extra = max(0, ARCH92_L1_BYTES - fixed)
            self.prefetch_panels = min(panels, 1 + extra // (head_width * self.panel_k))

    @jit
    def _load_head_scale(self, destination, weight_scale, head):
        groups = self.reduction // HIF4_GROUP
        if dsl.const_expr(self.nz):
            _hif4_load_nz_scale(
                destination, weight_scale, self.width, groups, head * self.width, 0
            )
        else:
            _hif4_copy(
                destination, tile_slice(weight_scale, (self.width, groups), (head, 0))
            )

    @jit
    def _write_mm4_stripes(
        self,
        mm4_input,
        absorb_b,
        stripe_acc,
        a_l0,
        b_l0,
        head_out,
        output_tile,
        mm4_columns,
        count,
        part,
        valid,
        result,
        prepare,
        nope_l1,
        result_ub,
        wide=False,
    ):
        a_shape = (self.rows if dsl.const_expr(wide) else self.inner_rows, 64)
        b_shape = (mm4_columns, 64)
        for kt in dsl.range_constexpr(2):
            _hif4_copy(
                _view(
                    a_l0.next_write(),
                    dtype=dtypes.bfloat16,
                    shape=a_shape,
                    data_format="nz",
                ),
                tile_slice(mm4_input, a_shape, (0, kt)),
            )
        first_a = _view(
            a_l0.next_read(), dtype=dtypes.bfloat16, shape=a_shape, data_format="nz"
        )
        second_a = _view(
            a_l0.next_read(), dtype=dtypes.bfloat16, shape=a_shape, data_format="nz"
        )
        for stripe in dsl.range_constexpr(KV_ELEMENTS // mm4_columns):
            acc4 = stripe_acc.next_write()
            for kt in dsl.range_constexpr(2):
                _hif4_copy(
                    _view(
                        b_l0.next_write(),
                        dtype=dtypes.bfloat16,
                        shape=b_shape,
                        data_format="nz",
                    ),
                    tile_slice(absorb_b, (64, mm4_columns), (kt, stripe)),
                    transpose=True,
                )
                matmul(
                    acc4,
                    first_a if dsl.const_expr(kt == 0) else second_a,
                    _view(
                        b_l0.next_read(),
                        dtype=dtypes.bfloat16,
                        shape=b_shape,
                        data_format="nz",
                    ),
                    init=kt == 0,
                )
            dest = tile_slice(
                head_out, (a_shape[0], mm4_columns), (output_tile, stripe)
            )
            _hif4_copy(dest[:count, None], stripe_acc.next_read())
            if dsl.const_expr(not wide and part == 0 and (stripe == 0)):
                if valid > self.inner_rows:
                    _hif4_copy(
                        nope_l1.next_write(),
                        _mm3_tile(
                            result, self.inner_rows, prepare.Dn, 1, 0, self.inner_rows
                        ),
                    )
            if dsl.const_expr(
                not wide
                and part == 0
                and prepare.Dr
                and (stripe == KV_ELEMENTS // mm4_columns - 1)
            ):
                if valid > self.inner_rows:
                    tail = valid - self.inner_rows
                    _hif4_copy(
                        result_ub.next_write()[:tail, None],
                        _mm3_tile(
                            result,
                            self.inner_rows,
                            prepare.Dr,
                            1,
                            prepare.Dn // prepare.Dr,
                            tail,
                        ),
                    )

    @jit
    def _fill_qr_panel(self, rows, scales, x, scale_x, row_tile, valid, first):
        end = min(first + self.qr_load_k, self.reduction)
        x_tile = tile_slice(x, (self.rows, self.reduction), (row_tile, 0))
        _hif4_copy(rows[None, first:end], x_tile[:valid, first:end])
        if dsl.const_expr(first <= 2 * self.qr_load_k):
            s_tile = tile_slice(
                scale_x, (self.rows, self.reduction // HIF4_GROUP), (row_tile, 0)
            )
            scales.load(
                s_tile,
                valid,
                first == 0,
                first == self.qr_load_k and self.reduction > 2 * self.qr_load_k,
            )

    @jit
    def prefetch_b(self, rows, weight, weight_scale, weight_l2_ctl):
        panels = self.prefetch_panels
        slots = _Hif4WeightRing(self.width, self.panel_k, self.nz, depth=max(2, panels))
        scales = _hif4_ring_buffer(
            MemLoc.L1,
            (self.reduction // HIF4_GROUP, self.width),
            dtypes.hif4_scale,
            depth=2,
            data_format="nz",
        )
        tasks = (rows + self.rows - 1) // self.rows * self.heads
        begin = tasks * get_block_idx() // get_block_num()
        end = tasks * (get_block_idx() + 1) // get_block_num()
        if begin < end:
            head = begin % self.heads
            self._load_head_scale(scales.next_write().permute(1, 0), weight_scale, head)
            for panel in dsl.range_constexpr(panels):
                _hif4_copy_weight(
                    slots.next_write(),
                    weight,
                    (self.width, self.panel_k),
                    (head, panel),
                    self.nz,
                    l2_cache_ctl=weight_l2_ctl,
                )
        return (slots, scales)

    @jit
    def run(
        self,
        x,
        weight,
        scale_x,
        scale_weight,
        prepare,
        rope_sin,
        rope_cos,
        wkb,
        query,
        q_scales,
        q_summaries,
        weight_l2_ctl,
        prefetched_b=None,
        cache_op=None,
        cache_stage=None,
        window_qa=None,
        next_slots=None,
        next_inputs=None,
    ):
        # MM3 reads packed QR and WQB. Its NoPE result feeds MM4 on the same MIX pair.
        reused_weight_l2_ctl = weight_l2_ctl
        if dsl.const_expr(self.l2_policy < 0 and self.rows > self.inner_rows):
            reused_weight_l2_ctl = 0
        x = _view(x, dtype=dtypes.hif4x2, shape=(x.shape[0], self.reduction))
        dtype = dtypes.hif4x2
        if dsl.const_expr(self.head_major):
            if dsl.const_expr(self.qr_panel_k):
                a_l1 = _hif4_ring_buffer(
                    MemLoc.L1,
                    (self.rows, self.qr_panel_k),
                    dtype,
                    depth=2,
                    data_format="nz",
                )
            else:
                a_l1 = _buffer(
                    MemLoc.L1, (self.rows, self.reduction), dtype, data_format="nz"
                )
            b_l1 = _hif4_weight_buffer(self.width, self.reduction, self.nz)
        else:
            a_l1 = _buffer(
                MemLoc.L1, (self.rows, self.reduction), dtype, data_format="nz"
            )
            if dsl.const_expr(prefetched_b is None):
                b_l1 = _Hif4WeightRing(self.width, self.panel_k, self.nz)
            else:
                b_l1 = prefetched_b[0]
        mm4_columns = 256 if dsl.const_expr(prepare.Dn == 192) else WKB_TILE_COLUMNS
        wide = (
            self.kn_tail
            and prepare.Dn == 128
            and (self.rows == 2 * self.inner_rows)
            and (not self.quantize_q)
        )
        stripe_rows = self.rows if wide else self.inner_rows
        if wide:
            mm4_columns = WKB_TILE_COLUMNS * self.inner_rows // stripe_rows
        head_pipeline = self.head_pipeline
        if dsl.const_expr(
            not head_pipeline
            and self.stripe_slots == 2
            and (not self.head_major)
            and (not self.split_m)
            and (prepare.Dn == 128)
            and (self.rows == 2 * self.inner_rows)
            and (not self.quantize_q)
            and (next_slots is None or self.prefill_stripes)
            and (
                2 * self.rows * self.width * FLOAT_BYTES
                + self.stripe_slots * self.inner_rows * mm4_columns * FLOAT_BYTES
                <= ARCH92_L0C_BYTES
            )
        ):
            head_pipeline = True
        a_l0 = _head_l0_ring(
            MemLoc.L0A,
            self.rows,
            dtype,
            self.inner_rows if dsl.const_expr(not self.head_major) else 0,
        )
        b_l0 = _head_l0_ring(MemLoc.L0B, self.width, dtype, mm4_columns)
        a_mx = _Hif4MxSlots(a_l0, self.rows, PROJECTION_REDUCTION)
        b_mx = _Hif4MxSlots(b_l0, self.width, PROJECTION_REDUCTION)
        c_l0 = _hif4_ring_buffer(
            MemLoc.L0C,
            (self.rows, self.width),
            dtypes.float32,
            depth=2 if head_pipeline else 1,
        )
        mm4_a_l0 = a_l0
        if dsl.const_expr(self.head_major):
            mm4_a_l0 = _hif4_ring_buffer(
                MemLoc.L0A,
                (stripe_rows, 64),
                dtypes.bfloat16,
                depth=2,
                data_format="nz",
            )
        result_ub = None
        if dsl.const_expr(prepare.Dr):
            vector_width = prepare.Dr
            result_ub = _hif4_ring_buffer(
                MemLoc.UB,
                (self.inner_rows, vector_width),
                dtypes.float32,
                depth=2 if head_pipeline else 1,
            )
        wave_sin = None
        wave_cos = None
        local_rope = None
        if dsl.const_expr(prepare.Dr):
            local_rope = _buffer(
                MemLoc.UB, (self.inner_rows, prepare.Dr), dtypes.bfloat16
            )
            if dsl.const_expr(prepare.rope_mode):
                if dsl.const_expr(self.head_major):
                    wave_sin = _hif4_ring_buffer(
                        MemLoc.UB, (self.rows, prepare.Dr), dtypes.bfloat16, depth=2
                    )
                    wave_cos = _hif4_ring_buffer(
                        MemLoc.UB, (self.rows, prepare.Dr), dtypes.bfloat16, depth=2
                    )
                else:
                    wave_sin = _buffer(
                        MemLoc.UB, (self.rows, prepare.Dr), dtypes.bfloat16
                    )
                    wave_cos = _buffer(
                        MemLoc.UB, (self.rows, prepare.Dr), dtypes.bfloat16
                    )
        packed_nope = None
        head_scales = None
        activation_scale = None
        q_heads = None
        nope_ub = None
        q_matrix = None
        scale_matrix = None
        q_payload = None
        scale_ub = None
        q_width = KV_ELEMENTS + prepare.Dr
        if dsl.const_expr(self.quantize_q):
            nope_ub = _hif4_ring_buffer(
                MemLoc.UB,
                (self.inner_rows, KV_ELEMENTS),
                dtypes.bfloat16,
                depth=self.output_slots,
            )
        if dsl.const_expr(self.quantize_q):
            q_payload = _buffer(
                MemLoc.UB, (self.inner_rows, q_width), dtypes.float8_e4m3fn
            )
            scale_ub = _buffer(
                MemLoc.UB,
                (self.inner_rows, FRACTAL_BYTES // FLOAT_BYTES),
                dtypes.float32,
            )
            q_matrix = query.view((x.shape[0], self.heads * q_width))
            scale_matrix = q_scales.view((x.shape[0], self.heads))
        else:
            q_heads = query.view((x.shape[0], self.heads, q_width)).permute(1, 0, 2)
        nope_l1 = _hif4_ring_buffer(
            MemLoc.L1,
            (stripe_rows, prepare.Dn),
            dtypes.bfloat16,
            depth=2 if self.head_pipeline else 1,
            data_format="nz",
        )
        # Budget WKB residency after reserving the live MM3 and NoPE slots.
        nope_rows = 2 * self.inner_rows if self.head_pipeline else self.inner_rows
        wkb_budget = (
            self.mm3_l1_bytes + (nope_rows + KV_ELEMENTS) * prepare.Dn * BF16_BYTES
        )
        keep_wkb = self.head_major or (
            (self.rows > self.inner_rows or prepare.Dn == 192)
            and wkb_budget <= ARCH92_L1_BYTES
        )
        wkb_ring = (
            not keep_wkb
            and self.mm3_l1_bytes
            + 2 * 64 * KV_ELEMENTS * BF16_BYTES
            + (nope_rows + KV_ELEMENTS) * prepare.Dn * BF16_BYTES
            <= ARCH92_L1_BYTES
        )
        wkb_rows = prepare.Dn if dsl.const_expr(keep_wkb) else 64
        if dsl.const_expr(wkb_ring):
            absorb_b = _hif4_ring_buffer(
                MemLoc.L1, (64, KV_ELEMENTS), dtypes.bfloat16, depth=2, data_format="nz"
            )
        else:
            absorb_b = _buffer(
                MemLoc.L1, (wkb_rows, KV_ELEMENTS), dtypes.bfloat16, data_format="nz"
            )
        striped_fix = (
            not self.split_m
            and prepare.Dn == 128
            and (self.rows == 2 * self.inner_rows)
            and keep_wkb
            and (not self.quantize_q)
            and (next_slots is None or self.prefill_stripes)
        )
        next_prefetch_panels = 1 if striped_fix and (not self.prefill_stripes) else 0
        prefetch_skip = next_prefetch_panels or (1 if self.prefill_stripes else 0)
        absorb_c = None
        stripe_acc = None
        if dsl.const_expr(striped_fix):
            stripe_acc = _hif4_ring_buffer(
                MemLoc.L0C,
                (stripe_rows, mm4_columns),
                dtypes.float32,
                depth=self.stripe_slots,
            )
        else:
            absorb_c = _buffer(
                MemLoc.L0C, (self.inner_rows, KV_ELEMENTS), dtypes.float32
            )
        sa = None
        sb = None
        qr_scale_l1 = None
        split_qr = (
            not self.split_m
            and prefetched_b is not None
            and (0 < self.qr_load_k < self.reduction)
        )
        if dsl.const_expr(self.head_major):
            sa = _hif4_ring_buffer(
                MemLoc.L1,
                (self.reduction // HIF4_GROUP, self.rows),
                dtypes.hif4_scale,
                depth=2,
                data_format="nz",
            )
            sb = _buffer(
                MemLoc.L1,
                (self.reduction // HIF4_GROUP, self.width),
                dtypes.hif4_scale,
                data_format="nz",
            )
        else:
            if dsl.const_expr(split_qr):
                qr_scale_l1 = _Hif4SplitScales(
                    self.rows,
                    self.reduction // HIF4_GROUP,
                    self.qr_load_k // HIF4_GROUP,
                    self.qr_load_k // HIF4_GROUP
                    if self.reduction > 2 * self.qr_load_k
                    else 0,
                )
            else:
                sa = _hif4_ring_buffer(
                    MemLoc.L1,
                    (self.reduction // HIF4_GROUP, self.rows),
                    dtypes.hif4_scale,
                    depth=2,
                    data_format="nz",
                )
            if dsl.const_expr(prefetched_b is not None):
                sb = prefetched_b[1]
            else:
                sb = _hif4_ring_buffer(
                    MemLoc.L1,
                    (self.reduction // HIF4_GROUP, self.width),
                    dtypes.hif4_scale,
                    depth=2,
                    data_format="nz",
                )
        rows = x.shape[0]
        row_tiles = (rows + self.rows - 1) // self.rows
        block = get_block_idx()
        blocks = get_block_num()
        if dsl.const_expr(self.head_major):
            # Head-major order keeps the head's weights in L1 across QR row tiles.
            cache_count = cache_chunk = 0
            head_count = 0
            if dsl.const_expr(cache_stage is not None):
                cache_count = (
                    cache_stage.last - cache_stage.first + cache_stage.stride - 1
                ) // cache_stage.stride
                head_count = (self.heads - block + blocks - 1) // blocks
                iterations = head_count * row_tiles
                if iterations < 1:
                    iterations = 1
                if cache_stage.use_pair:
                    cache_chunk = cache_count
                else:
                    cache_chunk = (cache_count + iterations - 1) // iterations
            for head in range(block, self.heads, blocks):
                b_scales = sb.permute(1, 0)
                head_weights = wkb[head, None, None].view((prepare.Dn, KV_ELEMENTS))
                for panel in dsl.range_constexpr(self.reduction // self.panel_k):
                    _hif4_copy_weight(
                        tile_slice(b_l1, (self.width, self.panel_k), (0, panel)),
                        weight,
                        (self.width, self.panel_k),
                        (head, panel),
                        self.nz,
                        l2_cache_ctl=weight_l2_ctl,
                    )
                self._load_head_scale(b_scales, scale_weight, head)
                _hif4_copy(absorb_b, head_weights, l2_cache_ctl=reused_weight_l2_ctl)
                for row_tile in range(row_tiles):
                    if dsl.const_expr(cache_stage is not None):
                        ordinal = (head - block) // blocks * row_tiles + row_tile
                        chunk_first = ordinal * cache_chunk
                        chunk_last = min(chunk_first + cache_chunk, cache_count)
                        if chunk_first < chunk_last:
                            cache_op.step(cache_stage, chunk_first, chunk_last)
                    valid = min(self.rows, rows - row_tile * self.rows)
                    if dsl.const_expr(prepare.Dr and prepare.rope_mode):
                        _hif4_copy(
                            wave_sin.next_write()[:valid, None],
                            tile_slice(
                                rope_sin, (self.rows, prepare.Dr), (row_tile, 0)
                            ),
                        )
                        _hif4_copy(
                            wave_cos.next_write()[:valid, None],
                            tile_slice(
                                rope_cos, (self.rows, prepare.Dr), (row_tile, 0)
                            ),
                        )
                    if dsl.const_expr(self.qr_panel_k):
                        _hif4_copy(
                            a_l1.next_write()[:valid, None],
                            tile_slice(x, (self.rows, self.qr_panel_k), (row_tile, 0)),
                        )
                    else:
                        _hif4_copy(
                            a_l1[:valid, None],
                            tile_slice(x, (self.rows, self.reduction), (row_tile, 0)),
                        )
                    _hif4_copy(
                        sa.next_write().permute(1, 0),
                        tile_slice(
                            scale_x,
                            (self.rows, self.reduction // HIF4_GROUP),
                            (row_tile, 0),
                        ),
                    )
                    a_scales = sa.next_read().permute(1, 0)[:valid, None]
                    acc = c_l0.next_write()
                    if dsl.const_expr(self.qr_panel_k):
                        qr_panels = self.reduction // self.qr_panel_k
                        for panel in dsl.range_constexpr(qr_panels):
                            if dsl.const_expr(panel + 1 < qr_panels):
                                _hif4_copy(
                                    a_l1.next_write()[:valid, None],
                                    tile_slice(
                                        x,
                                        (self.rows, self.qr_panel_k),
                                        (row_tile, panel + 1),
                                    ),
                                )
                            a_rows = a_l1.next_read()[:valid, None]
                            for part in dsl.range_constexpr(
                                self.qr_panel_k // PROJECTION_REDUCTION
                            ):
                                kt = (
                                    panel * (self.qr_panel_k // PROJECTION_REDUCTION)
                                    + part
                                )
                                a = tile_slice(
                                    a_rows, (self.rows, PROJECTION_REDUCTION), (0, part)
                                )
                                b = tile_slice(
                                    b_l1, (self.width, PROJECTION_REDUCTION), (0, kt)
                                )
                                a_dest, scale_a = a_mx.select(kt)
                                b_dest, scale_b = b_mx.select(kt)
                                _hif4_copy(
                                    a_dest,
                                    a,
                                    mx_scale=tile_slice(
                                        a_scales,
                                        (self.rows, PROJECTION_REDUCTION // HIF4_GROUP),
                                        (0, kt),
                                    ),
                                )
                                _hif4_copy(
                                    b_dest,
                                    b,
                                    mx_scale=tile_slice(
                                        b_scales,
                                        (
                                            self.width,
                                            PROJECTION_REDUCTION // HIF4_GROUP,
                                        ),
                                        (0, kt),
                                    ),
                                )
                                matmul(
                                    acc,
                                    a_dest,
                                    b_dest,
                                    init=kt == 0,
                                    mx_mode=True,
                                    scale_a=scale_a,
                                    scale_b=scale_b,
                                )
                    else:
                        a_rows = a_l1[:valid, None]
                        panels = self.reduction // self.panel_k
                        for panel in dsl.range_constexpr(panels):
                            weights = tile_slice(
                                b_l1, (self.width, self.panel_k), (0, panel)
                            )
                            for part in dsl.range_constexpr(
                                self.panel_k // PROJECTION_REDUCTION
                            ):
                                kt = (
                                    panel * (self.panel_k // PROJECTION_REDUCTION)
                                    + part
                                )
                                a = tile_slice(
                                    a_rows, (self.rows, PROJECTION_REDUCTION), (0, kt)
                                )
                                b = tile_slice(
                                    weights,
                                    (self.width, PROJECTION_REDUCTION),
                                    (0, part),
                                )
                                a_dest, scale_a = a_mx.select(kt)
                                b_dest, scale_b = b_mx.select(kt)
                                _hif4_copy(
                                    a_dest,
                                    a,
                                    mx_scale=tile_slice(
                                        a_scales,
                                        (self.rows, PROJECTION_REDUCTION // HIF4_GROUP),
                                        (0, kt),
                                    ),
                                )
                                _hif4_copy(
                                    b_dest,
                                    b,
                                    mx_scale=tile_slice(
                                        b_scales,
                                        (
                                            self.width,
                                            PROJECTION_REDUCTION // HIF4_GROUP,
                                        ),
                                        (0, kt),
                                    ),
                                )
                                matmul(
                                    acc,
                                    a_dest,
                                    b_dest,
                                    init=kt == 0,
                                    mx_mode=True,
                                    scale_a=scale_a,
                                    scale_b=scale_b,
                                )
                    result = c_l0.next_read()
                    for part in dsl.range_constexpr(self.rows // self.inner_rows):
                        count = min(self.inner_rows, valid - part * self.inner_rows)
                        if count > 0:
                            output_tile = (
                                row_tile * (self.rows // self.inner_rows) + part
                            )
                            sin = wave_sin
                            cos = wave_cos
                            if dsl.const_expr(prepare.Dr and prepare.rope_mode):
                                sin = tile_slice(
                                    wave_sin.next_read(),
                                    (self.inner_rows, prepare.Dr),
                                    (part, 0),
                                )
                                cos = tile_slice(
                                    wave_cos.next_read(),
                                    (self.inner_rows, prepare.Dr),
                                    (part, 0),
                                )
                            if dsl.const_expr(not striped_fix or part == 0):
                                _hif4_copy(
                                    nope_l1.next_write(),
                                    _mm3_tile(
                                        result,
                                        self.inner_rows,
                                        prepare.Dn,
                                        part,
                                        0,
                                        self.rows
                                        if dsl.const_expr(wide)
                                        else self.inner_rows,
                                    ),
                                )
                            if dsl.const_expr(not striped_fix or wide or part == 0):
                                if dsl.const_expr(prepare.Dr):
                                    _hif4_copy(
                                        result_ub.next_write()[:count, None],
                                        _mm3_tile(
                                            result,
                                            self.inner_rows,
                                            prepare.Dr,
                                            part,
                                            prepare.Dn // prepare.Dr,
                                            count,
                                        ),
                                    )
                            if dsl.const_expr(prepare.Dr):
                                _hif4_convert_head(
                                    result_ub.next_read(),
                                    False,
                                    head_scales,
                                    activation_scale,
                                    packed_nope,
                                    sin,
                                    cos,
                                    local_rope,
                                    self.inner_rows,
                                    prepare.Dn,
                                    prepare.Dr,
                                    prepare.rope_mode,
                                    count,
                                )
                            if dsl.const_expr(prepare.Dr and (not self.quantize_q)):
                                head_rope = q_heads[head, None, KV_ELEMENTS:q_width]
                                rope_tile = tile_slice(
                                    head_rope,
                                    (self.inner_rows, prepare.Dr),
                                    (output_tile, 0),
                                )
                                _store_head_rows(
                                    rope_tile, local_rope, count, prepare.Dr
                                )
                            mm4_input = None
                            if dsl.const_expr(not wide or part == 0):
                                mm4_input = nope_l1.next_read()
                            if dsl.const_expr(striped_fix):
                                if dsl.const_expr(not wide or part == 0):
                                    self._write_mm4_stripes(
                                        mm4_input,
                                        absorb_b,
                                        stripe_acc,
                                        mm4_a_l0,
                                        b_l0,
                                        q_heads[head, None, 0:KV_ELEMENTS],
                                        row_tile
                                        if dsl.const_expr(wide)
                                        else output_tile,
                                        mm4_columns,
                                        valid if dsl.const_expr(wide) else count,
                                        part,
                                        valid,
                                        result,
                                        prepare,
                                        nope_l1,
                                        result_ub,
                                        wide,
                                    )
                            else:
                                for kt in dsl.range_constexpr(prepare.Dn // 64):
                                    weights = tile_slice(
                                        absorb_b, (64, KV_ELEMENTS), (kt, 0)
                                    )
                                    _hif4_copy(
                                        mm4_a_l0.next_write(),
                                        tile_slice(
                                            mm4_input, (self.inner_rows, 64), (0, kt)
                                        ),
                                    )
                                    activation = mm4_a_l0.next_read()
                                    for stripe in dsl.range_constexpr(
                                        KV_ELEMENTS // mm4_columns
                                    ):
                                        _hif4_copy(
                                            _view(
                                                b_l0.next_write(),
                                                dtype=dtypes.bfloat16,
                                                shape=(mm4_columns, 64),
                                                data_format="nz",
                                            ),
                                            tile_slice(
                                                weights, (64, mm4_columns), (0, stripe)
                                            ),
                                            transpose=True,
                                        )
                                        matmul(
                                            tile_slice(
                                                absorb_c,
                                                (self.inner_rows, mm4_columns),
                                                (0, stripe),
                                            ),
                                            activation,
                                            _view(
                                                b_l0.next_read(),
                                                dtype=dtypes.bfloat16,
                                                shape=(mm4_columns, 64),
                                                data_format="nz",
                                            ),
                                            init=kt == 0,
                                        )
                            nope_values = None
                            if dsl.const_expr(not striped_fix):
                                if dsl.const_expr(self.quantize_q):
                                    _hif4_copy(
                                        nope_ub.next_write()[:count, None],
                                        absorb_c[:count, None],
                                    )
                                    nope_values = nope_ub.next_read()
                                if dsl.const_expr(self.quantize_q):
                                    q_tile = tile_slice(
                                        q_matrix,
                                        (self.inner_rows, q_width),
                                        (output_tile, head),
                                    )
                                    scale_tile = tile_slice(
                                        scale_matrix,
                                        (self.inner_rows, 1),
                                        (output_tile, head),
                                    )
                                    _hif4_quantize_mx_head(
                                        nope_values,
                                        local_rope,
                                        q_tile,
                                        scale_tile,
                                        q_payload,
                                        scale_ub,
                                        prepare.Dr,
                                        count,
                                        self.heads,
                                    )
                                else:
                                    head_output = q_heads[head, None, 0:KV_ELEMENTS]
                                    output = tile_slice(
                                        head_output,
                                        (self.inner_rows, KV_ELEMENTS),
                                        (output_tile, 0),
                                    )
                                    _hif4_copy(output, absorb_c)
            if dsl.const_expr(cache_stage is not None):
                covered = head_count * row_tiles * cache_chunk
                if covered > cache_count:
                    covered = cache_count
                if dsl.const_expr(next_slots is not None):
                    window_qa.load_window_slots(next_slots, next_inputs)
                return covered
            if dsl.const_expr(next_slots is not None):
                window_qa.load_window_slots(next_slots, next_inputs)
            return 0
        else:
            # Row-major order reuses each QR tile and its scales across the assigned heads.
            if dsl.const_expr(self.split_m):
                task_begin, task_end, _ = _task_range(
                    rows, self.heads, True, self.split_m
                )
            else:
                tasks = row_tiles * self.heads
                task_begin = tasks * block // blocks
                task_end = tasks * (block + 1) // blocks
            cache_count = cache_chunk = 0
            if dsl.const_expr(cache_stage is not None):
                cache_count = (
                    cache_stage.last - cache_stage.first + cache_stage.stride - 1
                ) // cache_stage.stride
                iterations = task_end - task_begin
                if iterations < 1:
                    iterations = 1
                if cache_stage.use_pair:
                    cache_chunk = cache_count
                else:
                    cache_chunk = (cache_count + iterations - 1) // iterations
            if task_begin < task_end:
                for row_tile in range(
                    task_begin // self.heads, (task_end + self.heads - 1) // self.heads
                ):
                    valid = min(self.rows, rows - row_tile * self.rows)
                    if dsl.const_expr(prepare.Dr and prepare.rope_mode):
                        _hif4_copy(
                            wave_sin[:valid, None],
                            tile_slice(
                                rope_sin, (self.rows, prepare.Dr), (row_tile, 0)
                            ),
                        )
                        _hif4_copy(
                            wave_cos[:valid, None],
                            tile_slice(
                                rope_cos, (self.rows, prepare.Dr), (row_tile, 0)
                            ),
                        )
                    a_rows = a_l1[:valid, None]
                    if dsl.const_expr(not split_qr):
                        _hif4_copy(
                            a_rows,
                            tile_slice(x, (self.rows, self.reduction), (row_tile, 0)),
                        )
                    a_scales = None
                    if dsl.const_expr(split_qr):
                        a_scales = qr_scale_l1
                        self._fill_qr_panel(
                            a_rows, a_scales, x, scale_x, row_tile, valid, 0
                        )
                        self._fill_qr_panel(
                            a_rows,
                            a_scales,
                            x,
                            scale_x,
                            row_tile,
                            valid,
                            self.qr_load_k,
                        )
                    else:
                        _hif4_copy(
                            sa.next_write().permute(1, 0),
                            tile_slice(
                                scale_x,
                                (self.rows, self.reduction // HIF4_GROUP),
                                (row_tile, 0),
                            ),
                        )
                        a_scales = sa.next_read().permute(1, 0)[:valid, None]
                    first_head = max(0, task_begin - row_tile * self.heads)
                    last_head = min(self.heads, task_end - row_tile * self.heads)
                    for head in range(first_head, last_head):
                        if dsl.const_expr(cache_stage is not None):
                            ordinal = row_tile * self.heads + head - task_begin
                            chunk_first = ordinal * cache_chunk
                            chunk_last = min(chunk_first + cache_chunk, cache_count)
                            if chunk_first < chunk_last:
                                cache_op.step(cache_stage, chunk_first, chunk_last)
                        b_scales = None
                        if (
                            dsl.const_expr(prefetched_b is None)
                            or row_tile * self.heads + head != task_begin
                        ) and (
                            dsl.const_expr(
                                not self.prefill_stripes and prefetch_skip == 0
                            )
                            or head == first_head
                        ):
                            self._load_head_scale(
                                sb.next_write().permute(1, 0), scale_weight, head
                            )
                        b_scales = sb.next_read().permute(1, 0)
                        acc = c_l0.next_write()
                        panels = self.reduction // self.panel_k
                        head_weights = wkb[head, None, None].view(
                            (prepare.Dn, KV_ELEMENTS)
                        )
                        for panel in dsl.range_constexpr(panels + 1):
                            if dsl.const_expr(panel < panels):
                                if (
                                    dsl.const_expr(
                                        prefetched_b is None
                                        or panel >= self.prefetch_panels
                                    )
                                    or row_tile * self.heads + head != task_begin
                                ):
                                    if (
                                        dsl.const_expr(
                                            prefetch_skip == 0 or panel >= prefetch_skip
                                        )
                                        or head == first_head
                                    ):
                                        _hif4_copy_weight(
                                            b_l1.next_write(),
                                            weight,
                                            (self.width, self.panel_k),
                                            (head, panel),
                                            self.nz,
                                            l2_cache_ctl=weight_l2_ctl,
                                        )
                            if dsl.const_expr(panel == panels - 1):
                                if dsl.const_expr(split_qr):
                                    last_qr = (
                                        (self.reduction - 1)
                                        // self.qr_load_k
                                        * self.qr_load_k
                                    )
                                    if dsl.const_expr(
                                        last_qr >= 2 * self.qr_load_k
                                        and last_qr - 2 * self.qr_load_k
                                        >= (panels - 2) * self.panel_k
                                    ):
                                        if head == first_head:
                                            self._fill_qr_panel(
                                                a_rows,
                                                a_scales,
                                                x,
                                                scale_x,
                                                row_tile,
                                                valid,
                                                last_qr,
                                            )
                                if dsl.const_expr(keep_wkb):
                                    _hif4_copy(
                                        absorb_b,
                                        head_weights,
                                        l2_cache_ctl=reused_weight_l2_ctl,
                                    )
                                else:
                                    _hif4_copy(
                                        absorb_b.next_write() if wkb_ring else absorb_b,
                                        tile_slice(
                                            head_weights, (64, KV_ELEMENTS), (0, 0)
                                        ),
                                        l2_cache_ctl=reused_weight_l2_ctl,
                                    )
                            if dsl.const_expr(panel > 0):
                                weights = b_l1.next_read()
                                for part in dsl.range_constexpr(
                                    self.panel_k // PROJECTION_REDUCTION
                                ):
                                    kt = (panel - 1) * (
                                        self.panel_k // PROJECTION_REDUCTION
                                    ) + part
                                    a = tile_slice(
                                        a_rows,
                                        (self.rows, PROJECTION_REDUCTION),
                                        (0, kt),
                                    )
                                    b = tile_slice(
                                        weights,
                                        (self.width, PROJECTION_REDUCTION),
                                        (0, part),
                                    )
                                    a_dest, scale_a = a_mx.select(kt)
                                    b_dest, scale_b = b_mx.select(kt)
                                    if dsl.const_expr(split_qr):
                                        scale_width = PROJECTION_REDUCTION // HIF4_GROUP
                                        start = kt * scale_width
                                        a_scale = a_scales.panel(
                                            valid, start, start + scale_width
                                        )
                                    else:
                                        a_scale = tile_slice(
                                            a_scales,
                                            (
                                                self.rows,
                                                PROJECTION_REDUCTION // HIF4_GROUP,
                                            ),
                                            (0, kt),
                                        )
                                    _hif4_copy(a_dest, a, mx_scale=a_scale)
                                    _hif4_copy(
                                        b_dest,
                                        b,
                                        mx_scale=tile_slice(
                                            b_scales,
                                            (
                                                self.width,
                                                PROJECTION_REDUCTION // HIF4_GROUP,
                                            ),
                                            (0, kt),
                                        ),
                                    )
                                    matmul(
                                        acc,
                                        a_dest,
                                        b_dest,
                                        init=kt == 0,
                                        mx_mode=True,
                                        scale_a=scale_a,
                                        scale_b=scale_b,
                                    )
                                    if dsl.const_expr(split_qr):
                                        offset = kt * PROJECTION_REDUCTION
                                        next_k = offset + 2 * self.qr_load_k
                                        queued_last = (
                                            next_k + self.qr_load_k >= self.reduction
                                            and offset >= (panels - 2) * self.panel_k
                                        )
                                        if dsl.const_expr(
                                            offset % self.qr_load_k == 0
                                            and next_k < self.reduction
                                            and (not queued_last)
                                        ):
                                            if head == first_head:
                                                self._fill_qr_panel(
                                                    a_rows,
                                                    a_scales,
                                                    x,
                                                    scale_x,
                                                    row_tile,
                                                    valid,
                                                    next_k,
                                                )
                        result = c_l0.next_read()
                        for part in dsl.range_constexpr(self.rows // self.inner_rows):
                            count = min(self.inner_rows, valid - part * self.inner_rows)
                            if count > 0:
                                output_tile = (
                                    row_tile * (self.rows // self.inner_rows) + part
                                )
                                sin = wave_sin
                                cos = wave_cos
                                if dsl.const_expr(prepare.Dr and prepare.rope_mode):
                                    sin = tile_slice(
                                        wave_sin,
                                        (self.inner_rows, prepare.Dr),
                                        (part, 0),
                                    )
                                    cos = tile_slice(
                                        wave_cos,
                                        (self.inner_rows, prepare.Dr),
                                        (part, 0),
                                    )
                                if dsl.const_expr(not striped_fix or part == 0):
                                    _hif4_copy(
                                        nope_l1.next_write(),
                                        _mm3_tile(
                                            result,
                                            self.inner_rows,
                                            prepare.Dn,
                                            part,
                                            0,
                                            self.inner_rows,
                                        ),
                                    )
                                    if dsl.const_expr(prepare.Dr):
                                        _hif4_copy(
                                            result_ub.next_write()[:count, None],
                                            _mm3_tile(
                                                result,
                                                self.inner_rows,
                                                prepare.Dr,
                                                part,
                                                prepare.Dn // prepare.Dr,
                                                count,
                                            ),
                                        )
                                if dsl.const_expr(prepare.Dr):
                                    _hif4_convert_head(
                                        result_ub.next_read(),
                                        False,
                                        head_scales,
                                        activation_scale,
                                        packed_nope,
                                        sin,
                                        cos,
                                        local_rope,
                                        self.inner_rows,
                                        prepare.Dn,
                                        prepare.Dr,
                                        prepare.rope_mode,
                                        count,
                                    )
                                if dsl.const_expr(prepare.Dr and (not self.quantize_q)):
                                    head_rope = q_heads[head, None, KV_ELEMENTS:q_width]
                                    rope_tile = tile_slice(
                                        head_rope,
                                        (self.inner_rows, prepare.Dr),
                                        (output_tile, 0),
                                    )
                                    _store_head_rows(
                                        rope_tile, local_rope, count, prepare.Dr
                                    )
                                mm4_input = nope_l1.next_read()
                                if dsl.const_expr(striped_fix):
                                    head_out = q_heads[head, None, 0:KV_ELEMENTS]
                                    if dsl.const_expr(self.prefill_stripes):
                                        if (part + 1) * self.inner_rows >= valid:
                                            if head + 1 < last_head:
                                                self._load_head_scale(
                                                    sb.next_write().permute(1, 0),
                                                    scale_weight,
                                                    head + 1,
                                                )
                                                _hif4_copy_weight(
                                                    b_l1.next_write(),
                                                    weight,
                                                    (self.width, self.panel_k),
                                                    (head + 1, 0),
                                                    self.nz,
                                                    l2_cache_ctl=weight_l2_ctl,
                                                )
                                            if dsl.const_expr(next_slots is not None):
                                                if (
                                                    row_tile * self.heads + head
                                                    == task_end - 1
                                                ):
                                                    window_qa.load_window_slots(
                                                        next_slots, next_inputs
                                                    )
                                    if dsl.const_expr(
                                        next_prefetch_panels and part == 0
                                    ):
                                        if head + 1 < last_head:
                                            self._load_head_scale(
                                                sb.next_write().permute(1, 0),
                                                scale_weight,
                                                head + 1,
                                            )
                                            _hif4_copy_weight(
                                                b_l1.next_write(),
                                                weight,
                                                (self.width, self.panel_k),
                                                (head + 1, 0),
                                                self.nz,
                                                l2_cache_ctl=weight_l2_ctl,
                                            )
                                    self._write_mm4_stripes(
                                        mm4_input,
                                        absorb_b,
                                        stripe_acc,
                                        a_l0,
                                        b_l0,
                                        head_out,
                                        output_tile,
                                        mm4_columns,
                                        count,
                                        part,
                                        valid,
                                        result,
                                        prepare,
                                        nope_l1,
                                        result_ub,
                                        wide,
                                    )
                                else:
                                    for kt in dsl.range_constexpr(prepare.Dn // 64):
                                        if dsl.const_expr(keep_wkb):
                                            weights = tile_slice(
                                                absorb_b, (64, KV_ELEMENTS), (kt, 0)
                                            )
                                        else:
                                            if dsl.const_expr(part != 0 or kt != 0):
                                                _hif4_copy(
                                                    absorb_b.next_write()
                                                    if wkb_ring
                                                    else absorb_b,
                                                    tile_slice(
                                                        head_weights,
                                                        (64, KV_ELEMENTS),
                                                        (kt, 0),
                                                    ),
                                                    l2_cache_ctl=reused_weight_l2_ctl,
                                                )
                                            weights = (
                                                absorb_b.next_read()
                                                if wkb_ring
                                                else absorb_b
                                            )
                                        _hif4_copy(
                                            _view(
                                                a_l0.next_write(),
                                                dtype=dtypes.bfloat16,
                                                shape=(self.inner_rows, 64),
                                                data_format="nz",
                                            ),
                                            tile_slice(
                                                mm4_input,
                                                (self.inner_rows, 64),
                                                (0, kt),
                                            ),
                                        )
                                        activation = _view(
                                            a_l0.next_read(),
                                            dtype=dtypes.bfloat16,
                                            shape=(self.inner_rows, 64),
                                            data_format="nz",
                                        )
                                        for stripe in dsl.range_constexpr(
                                            KV_ELEMENTS // mm4_columns
                                        ):
                                            _hif4_copy(
                                                _view(
                                                    b_l0.next_write(),
                                                    dtype=dtypes.bfloat16,
                                                    shape=(mm4_columns, 64),
                                                    data_format="nz",
                                                ),
                                                tile_slice(
                                                    weights,
                                                    (64, mm4_columns),
                                                    (0, stripe),
                                                ),
                                                transpose=True,
                                            )
                                            if dsl.const_expr(
                                                next_slots is not None
                                                and kt == prepare.Dn // 64 - 1
                                                and (
                                                    stripe
                                                    == KV_ELEMENTS // mm4_columns - 1
                                                )
                                            ):
                                                if (
                                                    row_tile * self.heads + head
                                                    == task_end - 1
                                                    and (part + 1) * self.inner_rows
                                                    >= valid
                                                ):
                                                    window_qa.load_window_slots(
                                                        next_slots, next_inputs
                                                    )
                                            matmul(
                                                tile_slice(
                                                    absorb_c,
                                                    (self.inner_rows, mm4_columns),
                                                    (0, stripe),
                                                ),
                                                activation,
                                                _view(
                                                    b_l0.next_read(),
                                                    dtype=dtypes.bfloat16,
                                                    shape=(mm4_columns, 64),
                                                    data_format="nz",
                                                ),
                                                init=kt == 0,
                                            )
                                    nope_values = None
                                    if dsl.const_expr(self.quantize_q):
                                        _hif4_copy(
                                            nope_ub.next_write()[:count, None],
                                            absorb_c[:count, None],
                                        )
                                        nope_values = nope_ub.next_read()
                                    if dsl.const_expr(self.quantize_q):
                                        q_tile = tile_slice(
                                            q_matrix,
                                            (self.inner_rows, q_width),
                                            (output_tile, head),
                                        )
                                        scale_tile = tile_slice(
                                            scale_matrix,
                                            (self.inner_rows, 1),
                                            (output_tile, head),
                                        )
                                        _hif4_quantize_mx_head(
                                            nope_values,
                                            local_rope,
                                            q_tile,
                                            scale_tile,
                                            q_payload,
                                            scale_ub,
                                            prepare.Dr,
                                            count,
                                            self.heads,
                                        )
                                    else:
                                        head_output = q_heads[head, None, 0:KV_ELEMENTS]
                                        output = tile_slice(
                                            head_output,
                                            (self.inner_rows, KV_ELEMENTS),
                                            (output_tile, 0),
                                        )
                                        _hif4_copy(output, absorb_c)
            if dsl.const_expr(next_slots is not None):
                if task_begin == task_end:
                    window_qa.load_window_slots(next_slots, next_inputs)
            if dsl.const_expr(cache_stage is not None):
                covered = (task_end - task_begin) * cache_chunk
                if covered > cache_count:
                    covered = cache_count
                return covered
            return 0


class _Hif4QueryPrepare:
    def __init__(self, N, Dn, Dr, w_qr_quant_mode, rope_mode, k_groups):
        self.k_groups = k_groups
        self.N = N
        self.Dn = Dn
        self.Dr = Dr
        self.w_qr_quant_mode = w_qr_quant_mode
        self.rope_mode = rope_mode

    @jit
    def run(
        self,
        wqb_matmul_fp32: Tensor,
        descale_qr: Tensor,
        descale_wqb: Tensor,
        rope_sin: Tensor,
        rope_cos: Tensor,
        q_nope_bf16: Tensor,
        q_rope_bf16: Tensor,
    ):
        width = self.Dn + self.Dr
        input_rows = _Hif4ProjectionRows(width, self.N * width, self.k_groups, 0)
        nope_rows = _hif4_ring_buffer(MemLoc.UB, (1, self.Dn), dtypes.bfloat16, depth=2)
        rope_rows = None
        rope_sin_buffer = None
        rope_cos_buffer = None
        if dsl.const_expr(self.Dr):
            rope_rows = _hif4_ring_buffer(
                MemLoc.UB, (1, self.Dr), dtypes.bfloat16, depth=2
            )
            if dsl.const_expr(self.rope_mode):
                rope_sin_buffer = _buffer(MemLoc.UB, (1, self.Dr), dtypes.bfloat16)
                rope_cos_buffer = _buffer(MemLoc.UB, (1, self.Dr), dtypes.bfloat16)
        tasks = q_nope_bf16.shape[0]
        begin = tasks * get_block_idx() // get_block_num()
        end = tasks * (get_block_idx() + 1) // get_block_num()
        for task in range(begin, end):
            row = task // self.N
            head = task % self.N
            values = input_rows.read(wqb_matmul_fp32, row, head)
            nope = nope_rows.next_write()
            rope = None
            if dsl.const_expr(self.Dr):
                rope = rope_rows.next_write()
                if dsl.const_expr(self.rope_mode):
                    _hif4_copy(
                        rope_sin_buffer, tile_slice(rope_sin, (1, self.Dr), (row, 0))
                    )
                    _hif4_copy(
                        rope_cos_buffer, tile_slice(rope_cos, (1, self.Dr), (row, 0))
                    )
            with vf(mode="simd"):
                mask = rr.full_mask()
                for col in range(0, self.Dn, VECTOR_FLOAT_ELEMENTS):
                    value = rr.vload(values, col)
                    _store_bf16(_bf16_sat_input(value, mask), nope, col, mask)
                if dsl.const_expr(self.Dr):
                    value = rr.vload(values, self.Dn)
                    _hif4_store_rope(
                        value,
                        rope_sin_buffer,
                        rope_cos_buffer,
                        0,
                        rope,
                        0,
                        self.rope_mode,
                        hif4_sat=True,
                    )
            _hif4_copy(
                tile_slice(q_nope_bf16, (1, self.Dn), (task, 0)), nope_rows.next_read()
            )
            if dsl.const_expr(self.Dr):
                _hif4_copy(
                    tile_slice(q_rope_bf16, (1, self.Dr), (task, 0)),
                    rope_rows.next_read(),
                )


class _CacheStage:
    def __init__(
        self,
        projection,
        input_rows,
        kv_cache,
        cache_index,
        gamma,
        weight_scales,
        activation_scale,
        cache_scale,
        rope_sin,
        rope_cos,
        rope_sin_buffer,
        rope_cos_buffer,
        norm_eps,
        kvr_scale,
        first,
        last,
        stride,
        use_pair,
    ):
        self.projection = projection
        self.input_rows = input_rows
        self.kv_cache = kv_cache
        self.cache_index = cache_index
        self.gamma = gamma
        self.weight_scales = weight_scales
        self.activation_scale = activation_scale
        self.cache_scale = cache_scale
        self.rope_sin = rope_sin
        self.rope_cos = rope_cos
        self.rope_sin_buffer = rope_sin_buffer
        self.rope_cos_buffer = rope_cos_buffer
        self.norm_eps = norm_eps
        self.kvr_scale = kvr_scale
        self.first = first
        self.last = last
        self.stride = stride
        self.use_pair = use_pair


class _Hif4Cache:
    def __init__(
        self,
        Dr,
        w_qr_quant_mode,
        qkv_quant_mode,
        cache_mode,
        rope_mode,
        k_groups,
        split_m,
    ):
        self.Dr = Dr
        self.k_groups = k_groups
        self.split_m = split_m
        self.w_qr_quant_mode = w_qr_quant_mode
        self.qkv_quant_mode = qkv_quant_mode
        self.cache_mode = cache_mode
        self.rope_mode = rope_mode
        self.payload_bytes = cache_row_bytes(Dr, qkv_quant_mode)
        self.pair_store = cache_mode == 0
        row_bytes = (KV_ELEMENTS + Dr) * FLOAT_BYTES
        payload_slot = (
            (self.payload_bytes + FRACTAL_BYTES - 1) // FRACTAL_BYTES * FRACTAL_BYTES
        )
        self.ub_bytes = 2 * (k_groups + int(k_groups > 1)) * row_bytes
        self.ub_bytes += 2 * payload_slot + KV_ELEMENTS * FLOAT_BYTES
        if rope_mode:
            self.ub_bytes += 2 * Dr * BF16_BYTES

    @jit
    def begin(
        self,
        kva_matmul_fp32,
        norm_weight,
        descale_x,
        descale_wkva,
        rope_sin,
        rope_cos,
        quant_scale_kv,
        kv_cache,
        cache_index,
        norm_eps,
        kvr_scale,
        local_rows=False,
    ):
        width = KV_ELEMENTS + self.Dr
        input_rows = _Hif4ProjectionRows(
            width, width, self.k_groups, 0, local=local_rows
        )
        gamma = _buffer(MemLoc.UB, (1, KV_ELEMENTS), dtypes.float32)
        cache_scale = 1.0
        activation_scale = 1.0
        weight_scales = None
        rope_sin_buffer = None
        rope_cos_buffer = None
        if dsl.const_expr(self.qkv_quant_mode in (2, 3)):
            cache_scale = quant_scale_kv[0]
        if dsl.const_expr(self.Dr and self.rope_mode):
            rope_sin_buffer = _buffer(MemLoc.UB, (1, self.Dr), dtypes.bfloat16)
            rope_cos_buffer = _buffer(MemLoc.UB, (1, self.Dr), dtypes.bfloat16)
        if dsl.const_expr(local_rows):
            first, last, stride = (0, kva_matmul_fp32.shape[0], 1)
        else:
            first, last, stride = _task_range(
                kva_matmul_fp32.shape[0], 1, False, self.split_m
            )
        use_pair = False
        if dsl.const_expr(self.pair_store and (not self.split_m) and (not local_rows)):
            if (
                get_block_num() <= kva_matmul_fp32.shape[0]
                and kva_matmul_fp32.shape[0] <= 2 * get_block_num()
            ):
                first = kva_matmul_fp32.shape[0] * get_block_idx() // get_block_num()
                last = (
                    kva_matmul_fp32.shape[0] * (get_block_idx() + 1) // get_block_num()
                )
                stride = 1
                use_pair = last - first == 2
        if first < last:
            _hif4_copy(gamma, norm_weight)
        return _CacheStage(
            kva_matmul_fp32,
            input_rows,
            kv_cache,
            cache_index,
            gamma,
            weight_scales,
            activation_scale,
            cache_scale,
            rope_sin,
            rope_cos,
            rope_sin_buffer,
            rope_cos_buffer,
            norm_eps,
            kvr_scale,
            first,
            last,
            stride,
            use_pair,
        )

    @jit
    def step(self, stage, first, last):
        token_first = stage.first + first * stage.stride
        token_last = stage.first + last * stage.stride
        if stage.use_pair:
            self._run_pairs(
                stage.projection,
                stage.input_rows,
                stage.kv_cache,
                stage.cache_index,
                token_first,
                token_last,
                1,
                stage.gamma,
                stage.weight_scales,
                stage.activation_scale,
                stage.cache_scale,
                stage.rope_sin,
                stage.rope_cos,
                stage.rope_sin_buffer,
                stage.rope_cos_buffer,
                stage.norm_eps,
                stage.kvr_scale,
            )
        else:
            self._run_rows(
                stage.projection,
                stage.input_rows,
                stage.kv_cache,
                stage.cache_index,
                token_first,
                token_last,
                stage.stride,
                stage.gamma,
                stage.weight_scales,
                stage.activation_scale,
                stage.cache_scale,
                stage.rope_sin,
                stage.rope_cos,
                stage.rope_sin_buffer,
                stage.rope_cos_buffer,
                stage.norm_eps,
                stage.kvr_scale,
            )

    @jit
    def run(
        self,
        kva_matmul_fp32: Tensor,
        norm_weight: Tensor,
        descale_x: Tensor,
        descale_wkva: Tensor,
        rope_sin: Tensor,
        rope_cos: Tensor,
        quant_scale_kv: Tensor,
        kv_cache: Tensor,
        cache_index: Tensor,
        norm_eps: float,
        kvr_scale: float,
        local_rows=False,
    ):
        stage = self.begin(
            kva_matmul_fp32,
            norm_weight,
            descale_x,
            descale_wkva,
            rope_sin,
            rope_cos,
            quant_scale_kv,
            kv_cache,
            cache_index,
            norm_eps,
            kvr_scale,
            local_rows,
        )
        count = (stage.last - stage.first + stage.stride - 1) // stage.stride
        self.step(stage, 0, count)

    @jit
    def _run_rows(
        self,
        projection,
        input_rows,
        kv_cache,
        cache_index,
        begin,
        end,
        stride,
        gamma,
        weight_scales,
        activation_scale,
        cache_scale,
        rope_sin,
        rope_cos,
        rope_sin_buffer,
        rope_cos_buffer,
        norm_eps,
        kvr_scale,
    ):
        payload_rows = _hif4_ring_buffer(
            MemLoc.UB, (1, self.payload_bytes), dtypes.uint8, depth=2
        )
        for token in range(begin, end, stride):
            slot = cache_index[token]
            if slot >= 0 and slot < kv_cache.shape[0] * kv_cache.shape[1]:
                values = input_rows.read(projection, token)
                payload = payload_rows.next_write()
                self._encode_row(
                    values,
                    payload,
                    token,
                    gamma,
                    weight_scales,
                    activation_scale,
                    cache_scale,
                    rope_sin,
                    rope_cos,
                    rope_sin_buffer,
                    rope_cos_buffer,
                    norm_eps,
                    kvr_scale,
                )
                self._scatter_payload(kv_cache, slot, payload_rows.next_read())

    @jit
    def _encode_row(
        self,
        values,
        payload,
        token,
        gamma,
        weight_scales,
        activation_scale,
        cache_scale,
        rope_sin,
        rope_cos,
        rope_sin_buffer,
        rope_cos_buffer,
        norm_eps,
        kvr_scale,
    ):
        width = KV_ELEMENTS + self.Dr
        if dsl.const_expr(self.Dr and self.rope_mode):
            _hif4_copy(rope_sin_buffer, tile_slice(rope_sin, (1, self.Dr), (token, 0)))
            _hif4_copy(rope_cos_buffer, tile_slice(rope_cos, (1, self.Dr), (token, 0)))
        kv_target = payload
        if dsl.const_expr(self.qkv_quant_mode == 0):
            kv_target = _view(payload, dtype=dtypes.bfloat16, shape=(1, width))
        with vf(mode="simd"):
            mask = rr.full_mask()
            denominator = _rms_denominator(
                values, KV_ELEMENTS, weight_scales, activation_scale, norm_eps, mask
            )
            for offset in range(0, KV_ELEMENTS, VECTOR_FLOAT_ELEMENTS):
                value = _hif4_normalized_vector(
                    values, gamma, offset, denominator, kvr_scale, mask
                )
                if dsl.const_expr(self.qkv_quant_mode == 0):
                    encoded = rr.vcast(
                        _bf16_sat_input(value, mask),
                        dtypes.bfloat16,
                        mask=mask,
                        rounding=RoundingMode.RN,
                        reg_layout=RegLayout.ZERO,
                    )
                    rr.vstore_pack(
                        kv_target,
                        offset,
                        encoded,
                        mask,
                        pack_mode=rr.PackMode.B32_TO_B16,
                    )
                else:
                    value = rr.vmuls(value, cache_scale, mask=mask)
                    encoded = _hif4_quantize_cast(value, mask, False, mx_group=True)
                    rr.vstore_pack(
                        kv_target,
                        offset,
                        rr.vreinterpret(encoded, dtypes.float8_e4m3fn),
                        mask,
                        pack_mode=rr.PackMode.B32_TO_B8,
                    )
        if dsl.const_expr(self.Dr != 0):
            kr_target = payload
            kr_offset = KV_ELEMENTS
            if dsl.const_expr(self.qkv_quant_mode in (0, 1)):
                kr_offset_bytes = (
                    KV_ELEMENTS * BF16_BYTES
                    if self.qkv_quant_mode == 0
                    else KV_ELEMENTS
                )
                kr_target = _view(
                    payload,
                    dtype=dtypes.bfloat16,
                    shape=(1, self.Dr),
                    offset=kr_offset_bytes,
                )
                kr_offset = 0
            with vf(mode="simd"):
                mask = rr.full_mask()
                value = rr.vload(values, KV_ELEMENTS)
                _hif4_store_rope(
                    value,
                    rope_sin_buffer,
                    rope_cos_buffer,
                    0,
                    kr_target,
                    kr_offset,
                    self.rope_mode,
                    True,
                    self.qkv_quant_mode,
                    cache_scale,
                    hif4_sat=True,
                )

    @jit
    def _scatter_payload(self, kv_cache, slot, payload, rows=1):
        block_size = kv_cache.shape[1]
        row = slot % block_size
        page = tile_slice(
            kv_cache,
            dsl.make_tiler(
                (1, block_size, 1, self.payload_bytes), alignment=(1, 1, 1, 16)
            ),
            (slot // block_size, 0, 0, 0),
        )
        if dsl.const_expr(self.cache_mode == 0):
            cache_rows = page.view((block_size, self.payload_bytes))
            _hif4_copy(cache_rows[row : row + rows, None], payload)
        else:
            planes = self.payload_bytes // FRACTAL_BYTES
            plane_rows = page.view((planes, block_size * FRACTAL_BYTES))
            _hif4_copy(
                tile_slice(plane_rows, (planes, FRACTAL_BYTES), (0, row)),
                _view(payload, shape=(planes, FRACTAL_BYTES)),
            )

    @jit
    def _run_pairs(
        self,
        projection,
        input_rows,
        kv_cache,
        cache_index,
        begin,
        end,
        stride,
        gamma,
        weight_scales,
        activation_scale,
        cache_scale,
        rope_sin,
        rope_cos,
        rope_sin_buffer,
        rope_cos_buffer,
        norm_eps,
        kvr_scale,
    ):
        payloads = _buffer(MemLoc.UB, (2, self.payload_bytes), dtypes.uint8)
        capacity = kv_cache.shape[0] * kv_cache.shape[1]
        first_payload = _view(payloads, shape=(1, self.payload_bytes))
        second_payload = _view(
            payloads, shape=(1, self.payload_bytes), offset=self.payload_bytes
        )
        for first in range(begin, end, 2 * stride):
            second = first + stride
            first_slot = cache_index[first]
            second_slot = -1
            if second < end:
                second_slot = cache_index[second]
            first_valid = first_slot >= 0 and first_slot < capacity
            second_valid = second_slot >= 0 and second_slot < capacity
            if first_valid:
                input_rows.issue(projection, first)
            if second_valid:
                input_rows.issue(projection, second)
            if first_valid:
                self._encode_row(
                    input_rows.consume(),
                    first_payload,
                    first,
                    gamma,
                    weight_scales,
                    activation_scale,
                    cache_scale,
                    rope_sin,
                    rope_cos,
                    rope_sin_buffer,
                    rope_cos_buffer,
                    norm_eps,
                    kvr_scale,
                )
            if second_valid:
                self._encode_row(
                    input_rows.consume(),
                    second_payload,
                    second,
                    gamma,
                    weight_scales,
                    activation_scale,
                    cache_scale,
                    rope_sin,
                    rope_cos,
                    rope_sin_buffer,
                    rope_cos_buffer,
                    norm_eps,
                    kvr_scale,
                )
            if (
                first_valid
                and second_valid
                and (second_slot == first_slot + 1)
                and (
                    first_slot // kv_cache.shape[1] == second_slot // kv_cache.shape[1]
                )
            ):
                self._scatter_payload(kv_cache, first_slot, payloads, 2)
            else:
                if first_valid:
                    self._scatter_payload(kv_cache, first_slot, first_payload)
                if second_valid:
                    self._scatter_payload(kv_cache, second_slot, second_payload)


@jit
def _hif4_quantize_mx_head(
    nope, rope, q_tile, scale_tile, payload, scales, dr, valid_rows, heads
):
    with vf(mode="simd"):
        if dsl.const_expr(dr):
            rr.vmem_bar("vst_vld")
        for row in range(valid_rows):
            _hif4_quantize_q_row(
                nope, KV_ELEMENTS, rope, dr, payload, scales, row, hif4_sat=True
            )
    _store_head_rows(q_tile, payload, valid_rows, KV_ELEMENTS + dr)
    if dsl.const_expr(heads * FLOAT_BYTES % FRACTAL_BYTES == 0):
        _store_head_rows(scale_tile, scales, valid_rows, 1)
    else:
        for row in range(valid_rows):
            dst = _view(scale_tile, shape=(1,), offset=row * heads * FLOAT_BYTES)
            src = _view(scales, shape=(1,), offset=row * FRACTAL_BYTES)
            _dsl_mem_copy(dst, src)


@jit
def _hif4_quantize_q_rows(
    source: Tensor, q: Tensor, descale_q: Tensor, width: int, heads: int, split_m=False
):
    batch_rows = 8
    rows = _hif4_ring_buffer(MemLoc.UB, (batch_rows, width), dtypes.bfloat16, depth=2)
    payloads = _hif4_ring_buffer(
        MemLoc.UB, (batch_rows, width), dtypes.float8_e4m3fn, depth=2
    )
    scales = _buffer(MemLoc.UB, (batch_rows, 1), dtypes.float32)
    if dsl.const_expr(split_m):
        begin, end, _ = _task_range(source.shape[0] // heads, heads, False, split_m)
    else:
        begin = source.shape[0] * get_block_idx() // get_block_num()
        end = source.shape[0] * (get_block_idx() + 1) // get_block_num()
    for first in range(begin, end, batch_rows):
        last = min(first + batch_rows, end)
        count = last - first
        _hif4_copy(rows.next_write()[:count, None], source[first:last, None])
        values = rows.next_read()
        payload = payloads.next_write()
        with vf(mode="simd"):
            for row in range(count):
                _hif4_quantize_q_row(
                    values, width, None, 0, payload, scales, row, hif4_sat=True
                )
        _hif4_copy(descale_q[first:last, None], scales[:count, None])
        _hif4_copy(q[first:last, None], payloads.next_read()[:count, None])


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
class _Hif4Kernel:
    def __init__(
        self,
        dim,
        q_lora,
        N,
        Dn,
        Dr,
        w_qr_quant_mode,
        qkv_quant_mode,
        weight_is_nz,
        cache_mode,
        rope_mode,
        schedule,
        split_m,
        hif_profile,
        prefill_reuse,
        qr_slots,
        tokens,
    ):
        optimization = _Hif4Policy(prefill_reuse)
        (
            qa_tiling,
            kva_tiling,
            qb_tiling,
            self.wkb_columns,
            tile_rows,
            keep_b,
            self.tail_rows,
            self.window_rows,
            self.single_window,
        ) = schedule
        self.optimization = optimization
        qa_rows, kva_rows, self.head_rows = tile_rows
        self.head_waves = _uses_head_waves(schedule)
        self.summarize_q = False
        self.quantize_q = _local_q(qkv_quant_mode, schedule)
        self.qr_mode = w_qr_quant_mode
        self.qkv_mode = qkv_quant_mode
        self.q_lora = q_lora
        self.Dr = Dr
        self.heads = N
        self.split_m = self.head_rows if split_m else 0
        self.qa = _Hif4Projection(
            q_lora,
            dim,
            w_qr_quant_mode,
            weight_is_nz,
            qa_tiling,
            qa_rows if split_m else 0,
            front_kn=not split_m,
            tile_rows=qa_rows,
            resident_b=keep_b[0],
            l2_policy=-1,
            slot_tiles=8,
            hif4_front=True,
            qa_projection=True,
            qa_scale_prefix=True,
        )
        self.kva = _Hif4Projection(
            KV_ELEMENTS + Dr,
            dim,
            w_qr_quant_mode,
            weight_is_nz,
            kva_tiling,
            kva_rows if split_m else 0,
            front_kn=not split_m,
            tile_rows=kva_rows,
            resident_b=keep_b[1],
            l2_policy=-1,
            slot_tiles=8,
            hif4_front=True,
        )
        prefill_kn = (
            qkv_quant_mode == 0
            and (not split_m)
            and (not weight_is_nz)
            and (not self.single_window)
            and (self.window_rows == HIF4_PREFILL_ROWS)
            and (dim == 7168)
            and (q_lora == 1536)
            and (Dn == 128)
            and (Dr == 64)
            and (qa_rows == 128)
            and (kva_rows == 128)
        )
        self.batch_qr = (
            prefill_kn
            and qa_tiling[1] == 1
            and (optimization.prefill_reuse in ("all", "v1"))
        )
        if (
            prefill_kn
            and optimization.prefill_reuse in ("all", "mm1")
            and (qa_tiling == (96, 1))
        ):
            self.qa.shared_columns = 2
        if (
            prefill_kn
            and optimization.prefill_reuse in ("all", "mm2")
            and (kva_tiling == (96, 4))
        ):
            self.kva.shared_columns = 3
        # A lone full window followed by a tail has no steady-state consumer
        # for the next QA counter. Use the stage fences for both windows.
        self.front_handshake = not self.split_m and (
            self.single_window
            or (
                tokens >= 2 * self.window_rows
                and (tokens >= FEW_HEAD_WINDOW_ROWS or qkv_quant_mode == 0)
            )
        )
        # Compact windows can exhaust the 32 Cube buffer IDs when the next
        # QA is emitted alongside QB. Project QA inside its own window instead.
        self.advance_window_qa = (
            self.front_handshake
            and not self.single_window
            and qkv_quant_mode == 0
            and self.window_rows == HIF4_PREFILL_ROWS
        )
        self.prefill_sync = (
            "merged"
            if self.advance_window_qa and self.window_rows == HIF4_PREFILL_ROWS
            else "off"
        )
        self.qa_local = None
        self.kva_local = None
        self.kn_tail = prefill_kn and self.head_rows == 128 and (self.heads % 64 == 0)
        self.wkb_k = 64 if Dn == 192 else 128
        self.cache = _Hif4Cache(
            Dr,
            w_qr_quant_mode,
            qkv_quant_mode,
            cache_mode,
            rope_mode,
            kva_tiling[1],
            self.split_m,
        )
        if self.head_waves:
            self.qb = _Hif4HeadProjection(
                N,
                Dn + Dr,
                q_lora,
                w_qr_quant_mode,
                weight_is_nz,
                self.head_rows,
                self.cache.ub_bytes,
                self.split_m,
                quantize_q=self.quantize_q,
                summarize_q=False,
                output_slots=2,
                l2_policy=-1,
                dno=Dn,
                local_front=False,
                kn_tail=self.kn_tail,
                prefill_stripes=prefill_kn
                and (self.qa.shared_columns == 2)
                and (self.kva.shared_columns == 3),
                qr_load_k=0,
            )
            mm3_c = (
                (2 if self.qb.head_pipeline else 1)
                * self.qb.rows
                * self.qb.width
                * FLOAT_BYTES
            )
            if (
                mm3_c + 3 * self.qb.inner_rows * WKB_TILE_COLUMNS * FLOAT_BYTES
                <= ARCH92_L0C_BYTES
            ):
                self.qb.stripe_slots = 3
        else:
            self.qb = _Hif4Projection(
                N * (Dn + Dr),
                q_lora,
                w_qr_quant_mode,
                weight_is_nz,
                qb_tiling,
                l2_policy=-1,
            )
        self.window_qa = None
        self.shared_handoff = False
        advance_heads = self.advance_window_qa and self.head_waves
        striped_front = advance_heads and self.qb.prefill_stripes
        shared_panels = (
            striped_front and self.qa.load_k == 512 and self.kva.load_k == 256
        )
        shared_panels = shared_panels and self.qa.columns == self.kva.columns == 96
        if shared_panels and self.qa.k_groups == 1 and self.kva.k_groups == 4:
            head = self.qb
            qa_prefix_bytes = self.qa.rows * (
                self.qa.load_k // 2 + self.qa.load_k // HIF4_GROUP * HIF4_SCALE_BYTES
            )
            prefix_bytes = qa_prefix_bytes + 288 * 256 // 2
            fixed = (
                head.mm3_l1_bytes
                + (2 if head.head_pipeline else 1) * head.inner_rows * Dn * BF16_BYTES
                + Dn * KV_ELEMENTS * BF16_BYTES
                + qa_prefix_bytes
                + 8192
            )
            if (
                fixed <= ARCH92_L1_BYTES
                and prefix_bytes
                + 8192
                + max(_hif4_front_l1_bytes(self.qa), _hif4_front_l1_bytes(self.kva))
                <= ARCH92_L1_BYTES
            ):
                extra_slots = (ARCH92_L1_BYTES - fixed) // (
                    head.width * head.panel_k // 2
                )
                head.prefetch_panels = min(head.prefetch_panels, 2 + extra_slots)
                self.window_qa = self.qa
                self.shared_handoff = True
        self.shared_weight = self.shared_handoff
        # The standalone window slot does not support the canonical NZ weight DMA layout.
        if advance_heads and self.qa.shared_columns == 1 and not weight_is_nz:
            head = self.qb
            tail_bytes = (
                head.mm3_l1_bytes
                + max(0, head.prefetch_panels - 2) * head.width * head.panel_k
                + (2 if head.head_pipeline else 1) * head.inner_rows * Dn * BF16_BYTES
                + max(Dn, 128) * KV_ELEMENTS * BF16_BYTES
            )
            qa = copy(self.qa)
            qa.resident_a = qa.resident_b = False
            for width in range(self.qa.load_k, qa.panel_k - 1, -qa.panel_k):
                if qa.group_k % width:
                    continue
                qa.load_k = width
                padded_rows = (
                    _ceil_div(qa.rows, 16) * 16 + _ceil_div(qa.columns, 16) * 16
                )
                prefix = padded_rows * (
                    width // 2 + qa.group_k // HIF4_GROUP * HIF4_SCALE_BYTES
                )
                peak = max(tail_bytes + prefix, _hif4_front_l1_bytes(qa) + prefix)
                if peak + 8192 <= ARCH92_L1_BYTES:
                    self.window_qa = qa
                    break
        self.window_pipe_reuse = (
            self.window_qa is not None
            and (not self.shared_handoff)
            and (cube_sync_notify is not None)
            and (_CUBE_MATH_PIPE is not None)
        )
        self.advance_front = _advance_front(schedule, split_m, w_qr_quant_mode, tokens)
        assert self.advance_front == (
            self.front_handshake
            and (not self.single_window)
            and (tokens is not None)
            and (tokens >= FEW_HEAD_WINDOW_ROWS)
        ), "HiF4 workspace and kernel window policies must agree"
        self.qa_slots = 2 if self.advance_front else 1
        self.qr_slots = qr_slots
        if self.advance_front:
            self.window_qa = None
            self.shared_handoff = False
            self.window_pipe_reuse = False
        self.qa_tail, self.kva_tail, self.qb_tail = (self.qa, self.kva, self.qb)
        tail_owner = self.tail_rows if split_m else 0
        if self.tail_rows:
            self.qa_tail = _Hif4Projection(
                q_lora,
                dim,
                w_qr_quant_mode,
                weight_is_nz,
                qa_tiling,
                tail_owner,
                front_kn=not split_m,
                tile_rows=min(qa_rows, self.tail_rows),
                l2_policy=-1,
                hif4_front=True,
                qa_projection=True,
                qa_scale_prefix=True,
            )
            self.kva_tail = _Hif4Projection(
                KV_ELEMENTS + Dr,
                dim,
                w_qr_quant_mode,
                weight_is_nz,
                kva_tiling,
                tail_owner,
                front_kn=not split_m,
                tile_rows=min(kva_rows, self.tail_rows),
                l2_policy=-1,
                hif4_front=True,
            )
            if self.head_waves:
                self.qb_tail = _Hif4HeadProjection(
                    N,
                    Dn + Dr,
                    q_lora,
                    w_qr_quant_mode,
                    weight_is_nz,
                    min(self.head_rows, self.tail_rows),
                    self.cache.ub_bytes,
                    tail_owner,
                    quantize_q=self.quantize_q,
                    summarize_q=False,
                    output_slots=2,
                    l2_policy=-1,
                    qr_load_k=0,
                )
        self.front_overlap = self.qa.shared_columns == 1 and all(
            (
                _hif4_front_l1_bytes(qa) + _hif4_front_l1_bytes(kva) + 8192
                <= ARCH92_L1_BYTES
                and 2 * (qa.rows * qa.panel_k + kva.rows * kva.panel_k)
                <= ARCH92_L0A_BYTES
                and (
                    2 * (qa.columns * qa.panel_k + kva.columns * kva.panel_k)
                    <= ARCH92_L0B_BYTES
                )
                for qa, kva in ((self.qa, self.kva), (self.qa_tail, self.kva_tail))
            )
        )
        # Use the regular KVA ring for formatted NZ weights. The standalone
        # prefix slot does not reliably lower to a canonical formatted copy.
        self.prefetch_kva_weight = (
            not weight_is_nz
            and self.front_handshake
            and self.single_window
            and (not self.front_overlap)
            and (not self.kva.resident_b)
            and (self.kva.width % self.kva.columns == 0)
            and (self.kva.group_k % self.kva.load_k == 0)
            and (
                max(_hif4_front_l1_bytes(self.qa), _hif4_front_l1_bytes(self.kva))
                + self.kva.columns * self.kva.load_k // 2
                + 8192
                <= ARCH92_L1_BYTES
            )
        )
        self.front_pipe_reuse = (
            self.prefetch_kva_weight
            and self.front_handshake
            and self.single_window
            and (not self.advance_window_qa)
            and (cube_sync_notify is not None)
            and (_CUBE_MATH_PIPE is not None)
        )
        self.qa_norm = _Hif4Normalize(
            q_lora,
            w_qr_quant_mode,
            q_lora,
            qa_tiling[1],
            self.split_m,
            reciprocal=False,
        )
        self.qa_norm_tail = _Hif4Normalize(
            q_lora, w_qr_quant_mode, q_lora, qa_tiling[1], tail_owner, reciprocal=False
        )
        self.cache_tail = _Hif4Cache(
            Dr,
            w_qr_quant_mode,
            qkv_quant_mode,
            cache_mode,
            rope_mode,
            kva_tiling[1],
            tail_owner,
        )
        self.prepare = _Hif4QueryPrepare(
            N, Dn, Dr, w_qr_quant_mode, rope_mode, qb_tiling[1]
        )

    def __call__(
        self,
        x: Tensor,
        wqa: Tensor,
        wqb: Tensor,
        wkva: Tensor,
        wkb: Tensor,
        descale_x: Tensor,
        descale_wqa: Tensor,
        descale_wqb: Tensor,
        descale_wkva: Tensor,
        norm_weight_qa: Tensor,
        norm_weight_kva: Tensor,
        kv_cache: Tensor,
        cache_index: Tensor,
        quant_scale_kv: Tensor,
        rope_sin: Tensor,
        rope_cos: Tensor,
        qa_matmul_fp32: Tensor,
        kva_matmul_fp32: Tensor,
        qa_norm_fp32: Tensor,
        qr_summaries: Tensor,
        qr: Tensor,
        descale_qr: Tensor,
        wqb_matmul_fp32: Tensor,
        q_nope_bf16: Tensor,
        q_bf16: Tensor,
        q: Tensor,
        descale_q: Tensor,
        norm_eps: float,
        qr_scale: float,
        kvr_scale: float,
    ):
        tokens = x.shape[0]
        window = qa_matmul_fp32.shape[0] // self.qa_slots
        full_end = tokens
        if dsl.const_expr(self.tail_rows):
            full_end = (
                tokens // self.split_m * self.split_m
                if dsl.const_expr(self.split_m)
                else tokens // window * window
            )
        weights = (wqa, wqb, wkva, wkb, norm_weight_qa, norm_weight_kva)
        descales = (descale_x, descale_wqa, descale_wqb, descale_wkva)
        cache_rope = (kv_cache, cache_index, quant_scale_kv, rope_sin, rope_cos)
        scratch = (
            qa_matmul_fp32,
            kva_matmul_fp32,
            qa_norm_fp32,
            qr_summaries,
            wqb_matmul_fp32,
            q_nope_bf16,
            q_bf16,
        )
        outputs = (qr, descale_qr, q, descale_q)
        factors = (norm_eps, qr_scale, kvr_scale)
        if dsl.const_expr(self.single_window):
            self._run_window(
                0,
                tokens,
                0,
                x,
                weights,
                descales,
                cache_rope,
                scratch,
                outputs,
                factors,
            )
        else:
            for start in range(0, full_end, window):
                self._run_window(
                    start,
                    min(start + window, full_end),
                    0,
                    x,
                    weights,
                    descales,
                    cache_rope,
                    scratch,
                    outputs,
                    factors,
                )
                if dsl.const_expr(self.advance_front):
                    cube_sync_all()
                    vec_sync_all()
                    onchip_rewind()
                elif dsl.const_expr(self.advance_window_qa):
                    next_start = start + window
                    if next_start < full_end:
                        if dsl.const_expr(self.window_pipe_reuse):
                            _window_qa_reuse()
                        else:
                            cube_sync_all()
                            if dsl.const_expr(
                                self.prefill_sync not in ("window", "merged")
                            ):
                                vec_sync_all()
                            onchip_rewind(reset_sync_id=False)
                        next_end = min(next_start + window, full_end)
                        qa = self.qa
                        slots = None
                        if dsl.const_expr(self.window_qa is not None):
                            qa = self.window_qa
                            slots = qa.window_slots()
                        next_weight = None
                        if dsl.const_expr(self.shared_weight):
                            next_weight = (self.kva, slots[2], wkva)
                        qa.project(
                            x[next_start:next_end, None],
                            wqa,
                            descale_x[next_start:next_end, None],
                            descale_wqa,
                            qa_matmul_fp32[: next_end - next_start, None],
                            window_slots=slots,
                            next_weight=next_weight,
                        )
                        cube_sync_intra_arrive(PIPE.FIXPIPE, 0)
                        cube_sync_all()
                        vec_sync_all()
                        onchip_rewind(reset_sync_id=False)
                    elif dsl.const_expr(
                        self.prefill_sync != "off" and (not self.tail_rows)
                    ):
                        cube_sync_all()
                        vec_sync_all()
                    else:
                        _stage_boundary()
                else:
                    _stage_boundary()
            if dsl.const_expr(self.tail_rows):
                _stage_boundary()
                self._run_window(
                    full_end,
                    tokens,
                    1,
                    x,
                    weights,
                    descales,
                    cache_rope,
                    scratch,
                    outputs,
                    factors,
                )

    @jit
    def _run_window(
        self,
        start,
        end,
        segment,
        x,
        weights,
        descales,
        cache_rope,
        scratch,
        outputs,
        factors,
    ):
        wqa, wqb, wkva, wkb, norm_weight_qa, norm_weight_kva = weights
        descale_x, descale_wqa, descale_wqb, descale_wkva = descales
        kv_cache, cache_index, quant_scale_kv, rope_sin, rope_cos = cache_rope
        (
            qa_matmul_fp32,
            kva_matmul_fp32,
            qa_norm_fp32,
            qr_summaries,
            wqb_matmul_fp32,
            q_nope_bf16,
            q_bf16,
        ) = scratch
        qr, descale_qr, q, descale_q = outputs
        norm_eps, qr_scale, kvr_scale = factors
        tokens = x.shape[0]
        rows = end - start
        first_head = start * self.heads
        last_head = end * self.heads
        head_rows = rows * self.heads
        query = q[first_head:last_head, None]
        projection_out = query
        q_scale = descale_q
        if dsl.const_expr(self.qkv_mode == 2):
            if dsl.const_expr(not self.quantize_q):
                projection_out = q_bf16[:head_rows, None]
            q_scale = descale_q[first_head:last_head, None]
        nope = q_nope_bf16
        if dsl.const_expr(not self.head_waves):
            nope = q_nope_bf16[:head_rows, None]
        sin = nope
        cos = nope
        if dsl.const_expr(self.Dr and self.prepare.rope_mode):
            sin = rope_sin[start:end, None]
            cos = rope_cos[start:end, None]
        qr_start = start if qr.shape[0] == tokens else 0
        if dsl.const_expr(self.qr_slots == 2):
            qr_start = start // (qr.shape[0] // 2) % 2 * (qr.shape[0] // 2)
        qa = qa_matmul_fp32[:rows, None]
        if dsl.const_expr(self.qa_slots == 2):
            qa_window = qa_matmul_fp32.shape[0] // self.qa_slots
            qa_base = start // qa_window % 2 * qa_window
            qa = qa_matmul_fp32[qa_base : qa_base + rows, None]
        kva = kva_matmul_fp32[:rows, None]
        qa_norm = qa
        activation_scale = descale_x[start:end, None]
        qr_descale = descale_qr[qr_start : qr_start + rows, None]
        qb_raw = wqb_matmul_fp32
        if dsl.const_expr(not self.head_waves):
            qb_raw = wqb_matmul_fp32[:rows, None]
        q_summaries = qr_summaries
        next_inputs = None
        if dsl.const_expr(self.advance_front and segment == 0):
            qa_window = qa_matmul_fp32.shape[0] // self.qa_slots
            limit = (
                tokens // qa_window * qa_window
                if dsl.const_expr(self.tail_rows)
                else tokens
            )
            next_start = end
            next_end = min(end + qa_window, limit)
            other_base = (1 - start // qa_window % 2) * qa_window
            next_inputs = (
                x,
                descale_x,
                qa_matmul_fp32,
                wkva,
                next_start,
                next_end,
                other_base,
                next_start < limit,
            )
        elif dsl.const_expr(self.window_qa is not None and segment == 0):
            window = qa_matmul_fp32.shape[0]
            limit = (
                tokens // window * window if dsl.const_expr(self.tail_rows) else tokens
            )
            next_inputs = (
                x,
                wqa,
                descale_x,
                descale_wqa,
                end,
                min(end + window, limit),
            )
        self._run_batch(
            x[start:end, None],
            wqa,
            wqb,
            wkva,
            wkb,
            activation_scale,
            descale_wqa,
            descale_wqb,
            descale_wkva,
            norm_weight_qa,
            norm_weight_kva,
            kv_cache,
            cache_index[start:end,],
            quant_scale_kv,
            sin,
            cos,
            qa,
            kva,
            qa_norm,
            qr_summaries,
            q_summaries,
            qr[qr_start : qr_start + rows, None],
            qr_descale,
            qb_raw,
            nope,
            projection_out,
            query,
            q_scale,
            norm_eps,
            qr_scale,
            kvr_scale,
            segment,
            start,
            next_inputs,
        )

    @jit
    def _run_batch(
        self,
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
        qr_summaries,
        q_summaries,
        qr,
        descale_qr,
        wqb_matmul_fp32,
        q_nope_bf16,
        projection_out,
        q,
        descale_q,
        norm_eps,
        qr_scale,
        kvr_scale,
        segment,
        start,
        next_inputs,
    ):
        qa_op = self.qa_tail if dsl.const_expr(segment == 1) else self.qa
        kva_op = self.kva_tail if dsl.const_expr(segment == 1) else self.kva
        qb_op = self.qb_tail if dsl.const_expr(segment == 1) else self.qb
        ownership = (
            self.tail_rows
            if dsl.const_expr(self.split_m and segment == 1)
            else self.split_m
        )
        norm_op = (
            self.qa_norm_tail
            if dsl.const_expr(self.split_m and segment == 1)
            else self.qa_norm
        )
        cache_op = (
            self.cache_tail
            if dsl.const_expr(self.split_m and segment == 1)
            else self.cache
        )
        self._front_stages(
            x,
            wqa,
            wkva,
            descale_x,
            descale_wqa,
            descale_wkva,
            norm_weight_qa,
            qa_matmul_fp32,
            kva_matmul_fp32,
            qa_norm_fp32,
            qr_summaries,
            qr,
            descale_qr,
            norm_eps,
            qr_scale,
            qa_op,
            kva_op,
            ownership,
            norm_op,
            segment,
            start,
            next_inputs,
        )
        scales = descale_qr
        self._tail_stages(
            x,
            wqb,
            wkb,
            descale_x,
            descale_wqb,
            descale_wkva,
            norm_weight_kva,
            kv_cache,
            cache_index,
            quant_scale_kv,
            rope_sin,
            rope_cos,
            kva_matmul_fp32,
            q_summaries,
            qr,
            descale_qr,
            scales,
            wqb_matmul_fp32,
            q_nope_bf16,
            projection_out,
            q,
            descale_q,
            norm_eps,
            kvr_scale,
            qb_op,
            ownership,
            cache_op,
            next_inputs,
        )

    @jit
    def _front_stages(
        self,
        x,
        wqa,
        wkva,
        descale_x,
        descale_wqa,
        descale_wkva,
        norm_weight_qa,
        qa_matmul_fp32,
        kva_matmul_fp32,
        qa_norm_fp32,
        qr_summaries,
        qr,
        descale_qr,
        norm_eps,
        qr_scale,
        qa_op,
        kva_op,
        ownership,
        norm_op,
        segment,
        start,
        next_inputs=None,
    ):
        if dsl.const_expr(self.front_handshake):
            if dsl.const_expr(self.shared_weight and segment == 0):
                if start == 0:
                    if dsl.const_expr(self.advance_front):
                        kva_first = kva_op.shared_weight_slot()
                    else:
                        kva_first = qa_op.shared_prefix()[2]
                    qa_op.project(
                        x,
                        wqa,
                        descale_x,
                        descale_wqa,
                        qa_matmul_fp32,
                        next_weight=(kva_op, kva_first, wkva),
                    )
                    _front_cube_ready(0)
                else:
                    cube_sync_intra_wait(PIPE.FIXPIPE, WINDOW_KVA_RELEASE_FLAG)
                if dsl.const_expr(self.advance_front):
                    first_weight = kva_op.shared_weight_slot()
                else:
                    first_weight = qa_op.shared_prefix()[2]
                kva_op.project(
                    x,
                    wkva,
                    descale_x,
                    descale_wkva,
                    kva_matmul_fp32,
                    first_weight=first_weight,
                )
            elif dsl.const_expr(self.prefetch_kva_weight):
                prefix = kva_op.first_weight_slot()
                qa_op.project(x, wqa, descale_x, descale_wqa, qa_matmul_fp32)
                cube_sync_intra_arrive(PIPE.FIXPIPE, 0)
                kva_op.prefetch_first_weight(prefix, wkva, x.shape[0])
                if dsl.const_expr(self.front_pipe_reuse):
                    _window_qa_reuse()
                else:
                    cube_sync_all()
                    onchip_rewind()
                first_weight = kva_op.first_weight_slot()
                kva_op.project(
                    x,
                    wkva,
                    descale_x,
                    descale_wkva,
                    kva_matmul_fp32,
                    first_weight=first_weight,
                    use_first_weight=True,
                )
            elif dsl.const_expr(
                (self.advance_front or self.advance_window_qa) and segment == 0
            ):
                if start == 0:
                    qa_op.project(x, wqa, descale_x, descale_wqa, qa_matmul_fp32)
                    if dsl.const_expr(self.front_overlap):
                        cube_sync_intra_arrive(PIPE.FIXPIPE, 0)
                    else:
                        _front_cube_ready(0)
                else:
                    cube_sync_intra_wait(PIPE.FIXPIPE, WINDOW_KVA_RELEASE_FLAG)
            else:
                qa_op.project(x, wqa, descale_x, descale_wqa, qa_matmul_fp32)
                if dsl.const_expr(self.front_overlap):
                    cube_sync_intra_arrive(PIPE.FIXPIPE, 0)
                else:
                    _front_cube_ready(0)
            if dsl.const_expr(
                not self.prefetch_kva_weight
                and (not (self.shared_weight and segment == 0))
            ):
                if dsl.const_expr(self.front_overlap):
                    # KVA reuses the HiF4 scale slots once QA has consumed both operand scales.
                    cube_sync_all()
                kva_op.project(x, wkva, descale_x, descale_wkva, kva_matmul_fp32)
            _front_cube_ready(1)
            if dsl.const_expr(self.advance_front and segment == 0):
                nx, ndx, qa_workspace, _, next_start, next_end, other_base, has_next = (
                    next_inputs
                )
                qa_op.project(
                    nx[next_start:next_end, None],
                    wqa,
                    ndx[next_start:next_end, None],
                    descale_wqa,
                    qa_workspace[other_base : other_base + next_end - next_start, None],
                )
                if has_next:
                    cube_sync_intra_arrive(PIPE.FIXPIPE, ADVANCE_QA_FLAG)
                cube_sync_all()
                onchip_rewind()
            if dsl.const_expr(self.advance_front and segment == 0):
                if start > 0:
                    vec_sync_intra_wait(PIPE.MTE2, ADVANCE_QA_FLAG)
                    _front_vector_join(PIPE.MTE2)
                else:
                    _front_vector_wait(0, 0)
            else:
                _front_vector_wait(0, 0)
            if dsl.const_expr(
                (self.advance_front or self.advance_window_qa) and segment == 0
            ):
                if start > 0:
                    vec_sync_intra_arrive(PIPE.MTE2, WINDOW_KVA_RELEASE_FLAG)
            norm_op.run_hif4_quantized(
                qa_matmul_fp32,
                norm_weight_qa,
                qr,
                descale_qr,
                norm_eps,
                qr_scale,
                batch_rows=4 if dsl.const_expr(self.batch_qr and segment == 0) else 1,
                pair_rows=False,
            )
            _front_qr_ready(0, self.prefill_sync == "merged")
            return
        if dsl.const_expr(self.front_overlap):
            qa_op.project(x, wqa, descale_x, descale_wqa, qa_matmul_fp32)
            cube_sync_intra_arrive(PIPE.FIXPIPE, 0)
            _front_vector_wait(0, ownership if qa_op.split_m == ownership else 0)
            # KVA reuses the HiF4 scale slots once QA has consumed both operand scales.
            cube_sync_all()
            kva_op.project(x, wkva, descale_x, descale_wkva, kva_matmul_fp32)
            norm_op.run_hif4_quantized(
                qa_matmul_fp32, norm_weight_qa, qr, descale_qr, norm_eps, qr_scale
            )
            _stage_boundary(
                ownership and kva_op.split_m == ownership and (not self.qb.head_major)
            )
            return
        qa_op.project(x, wqa, descale_x, descale_wqa, qa_matmul_fp32)
        _stage_boundary(ownership if qa_op.split_m == ownership else 0)
        kva_op.project(x, wkva, descale_x, descale_wkva, kva_matmul_fp32)
        norm_op.run_hif4_quantized(
            qa_matmul_fp32, norm_weight_qa, qr, descale_qr, norm_eps, qr_scale
        )
        _stage_boundary(
            ownership and kva_op.split_m == ownership and (not self.qb.head_major)
        )

    @jit
    def _tail_stages(
        self,
        x,
        wqb,
        wkb,
        descale_x,
        descale_wqb,
        descale_wkva,
        norm_weight_kva,
        kv_cache,
        cache_index,
        quant_scale_kv,
        rope_sin,
        rope_cos,
        kva_matmul_fp32,
        q_summaries,
        qr,
        descale_qr,
        scales,
        wqb_matmul_fp32,
        q_nope_bf16,
        projection_out,
        q,
        descale_q,
        norm_eps,
        kvr_scale,
        qb_op,
        ownership,
        cache_op,
        next_inputs,
    ):
        rope = projection_out
        if dsl.const_expr(self.Dr != 0 and (not self.quantize_q)):
            rope = projection_out[None, KV_ELEMENTS : KV_ELEMENTS + self.Dr]
        weight_l2_ctl = 0
        if dsl.const_expr(self.single_window and (not self.split_m)):
            head_hint = STREAM_WEIGHT_L2_CACHE_CTL
            weight_l2_ctl = dtypes.int32(
                head_hint if x.shape[0] <= self.head_rows else 0
            )
        next_slots = None
        if dsl.const_expr(self.advance_front):
            if dsl.const_expr(self.shared_weight and next_inputs is not None):
                next_slots = self.kva.shared_weight_slot()
        elif dsl.const_expr(next_inputs is not None):
            if dsl.const_expr(self.shared_handoff):
                next_slots = self.window_qa.shared_prefix(include_weight=False)
            else:
                next_slots = self.window_qa.window_slots()
        prefetched_b = None
        if dsl.const_expr(self.front_handshake):
            if dsl.const_expr(self.head_waves and (not self.qb.head_major)):
                prefetched_b = qb_op.prefetch_b(
                    x.shape[0], wqb, descale_wqb, weight_l2_ctl
                )
            if dsl.const_expr(self.shared_weight and next_inputs is not None):
                if next_inputs[7]:
                    self.kva.prefetch_shared_weight(
                        next_slots, next_inputs[3], next_inputs[5] - next_inputs[4]
                    )
            _front_qr_wait(0)
            if dsl.const_expr(self.prefill_sync != "merged"):
                _front_vector_wait(1, 0)
        if dsl.const_expr(not self.head_waves):
            qr = _view(qr, dtype=dtypes.hif4x2, shape=(qr.shape[0], self.q_lora))
            qb_op.project(qr, wqb, scales, descale_wqb, wqb_matmul_fp32)
            _stage_boundary()
            self.prepare.run(
                wqb_matmul_fp32,
                descale_qr,
                descale_wqb,
                rope_sin,
                rope_cos,
                q_nope_bf16,
                rope,
            )
            _stage_boundary()
        cache_stage = None
        if dsl.const_expr(self.head_waves):
            cache_stage = cache_op.begin(
                kva_matmul_fp32,
                norm_weight_kva,
                descale_x,
                descale_wkva,
                rope_sin,
                rope_cos,
                quant_scale_kv,
                kv_cache,
                cache_index,
                norm_eps,
                kvr_scale,
            )
        else:
            cache_op.run(
                kva_matmul_fp32,
                norm_weight_kva,
                descale_x,
                descale_wkva,
                rope_sin,
                rope_cos,
                quant_scale_kv,
                kv_cache,
                cache_index,
                norm_eps,
                kvr_scale,
            )
        if dsl.const_expr(self.head_waves):
            covered = qb_op.run(
                qr,
                wqb,
                scales,
                descale_wqb,
                self.prepare,
                rope_sin,
                rope_cos,
                wkb,
                projection_out,
                descale_q,
                q_summaries,
                weight_l2_ctl,
                prefetched_b,
                cache_op,
                cache_stage,
                self.window_qa,
                None if dsl.const_expr(self.advance_front) else next_slots,
                next_inputs,
            )
            if dsl.const_expr(cache_stage is not None):
                count = (
                    cache_stage.last - cache_stage.first + cache_stage.stride - 1
                ) // cache_stage.stride
                if covered < count:
                    cache_op.step(cache_stage, covered, count)
        else:
            _hif4_absorb_query(
                q_nope_bf16,
                wkb,
                projection_out,
                self.wkb_k,
                self.wkb_columns,
                weight_l2_ctl,
                ownership,
                self.head_rows,
            )
        if dsl.const_expr(self.qkv_mode == 2 and (not self.quantize_q)):
            _stage_boundary(ownership)
            _hif4_quantize_q_rows(
                projection_out,
                q,
                descale_q,
                KV_ELEMENTS + self.Dr,
                self.heads,
                ownership,
            )


def _hif4_nz_scale_view(scale):
    pairs, outputs, _ = scale.shape
    elements = pairs * outputs * HIF4_NZ_SCALE_C0
    # Describe the complete physical span before exporting the DLPack alias.
    storage_view = scale.as_strided((elements,), (1,))
    raw = _from_dlpack(_to_dlpack(storage_view))
    if (
        raw.data_ptr() != scale.data_ptr()
        or _torch_npu.get_npu_format(raw) not in LINEAR_NPU_FORMATS
    ):
        raise ValueError("HiF4 NZ scale requires a zero-copy physical view")
    scale.record_stream(_torch.npu.current_stream(scale.device))
    return raw.view(pairs, outputs * HIF4_NZ_SCALE_C0)


def _hif4_split_n_window(tokens, weight_mode, dn, heads, optimization=_Hif4Policy()):
    if tokens >= FEW_HEAD_WINDOW_ROWS:
        return FEW_HEAD_WINDOW_ROWS
    window = _compact_window(tokens, weight_mode, dn)
    return max(128, window)


def _advance_front(schedule, split_m, w_qr_quant_mode, tokens):
    # QA alternates slots while the previous window consumes its QR.
    if w_qr_quant_mode != HIF4_MODE:
        return False
    window_rows, single_window = schedule[-2:]
    return (
        not split_m
        and not single_window
        and tokens is not None
        and tokens >= max(FEW_HEAD_WINDOW_ROWS, 2 * window_rows)
    )


@_lru_cache(maxsize=2048)
def _hif4_kn_candidates(
    n, k, m, dtype_bytes, mx, tile_rows, wide_columns=0, hif4_front=False
):
    m_tiles = _ceil_div(m, tile_rows)
    valid_rows = min(m, tile_rows)
    align_k = HIF4_GROUP if hif4_front else 256 if mx else 32
    candidates = []
    for ng in range(1, min(32, n // 64) + 1):
        single_n = n // ng
        if n % ng or single_n % (32 // dtype_bytes):
            continue
        if wide_columns and single_n % wide_columns:
            continue
        cols = wide_columns or _front_columns(single_n)
        for kg in range(1, SPLIT_K_PARTIAL_ROW_BYTES // (n * FLOAT_BYTES) + 1):
            group_k = k // kg
            if k % kg or group_k % align_k:
                continue
            k_bytes = dtype_bytes * group_k + (
                group_k // MX_GROUP_ELEMENTS if mx else 0
            )
            if hif4_front:
                k_bytes = (
                    group_k // HIF4_E1M2_VALUES_PER_BYTE
                    + group_k // HIF4_GROUP * HIF4_SCALE_BYTES
                )
            candidates.append(
                _KnCandidate(
                    ng,
                    kg,
                    m_tiles * (n // cols) * kg,
                    m_tiles,
                    valid_rows * k_bytes,
                    cols * k_bytes,
                    valid_rows * cols * FLOAT_BYTES,
                    tile_rows * cols * group_k // TILING_MACS_PER_BYTE,
                    tile_rows * group_k * dtype_bytes <= FRONT_RESIDENT_BYTES,
                    group_k % 256 == 0,
                    tile_rows,
                    cols * group_k * dtype_bytes <= (64 if mx else 128) * 1024,
                    cols,
                )
            )
    return candidates


@_lru_cache(maxsize=8192)
def _hif4_front_tiling(
    n_size,
    k_size,
    m_size,
    dtype_bytes,
    mx,
    cores,
    vector_cores=None,
    wide_n=False,
    hif4_front=False,
    nz=False,
    balance_nz_k=False,
):
    if vector_cores is None:
        vector_cores = cores
    if min(n_size, k_size, m_size, cores, vector_cores) <= 0 or dtype_bytes != 1:
        return None
    partial_bytes = _ceil_div(m_size, vector_cores) * n_size * FLOAT_BYTES
    best = None
    selected = None
    for c in _hif4_front_candidates(
        n_size, k_size, m_size, dtype_bytes, mx, wide_n, hif4_front
    ):
        if nz and c.columns % HIF4_NZ_WEIGHT_C0:
            continue
        groups = c.n_groups * c.k_groups
        if groups > cores:
            continue
        waves = _ceil_div(c.tasks, cores)
        a_loads = waves
        if c.resident and (c.k_groups == 1 or cores % groups == 0):
            a_loads = min(waves, c.m_tiles)
        row_tasks = c.tasks // c.m_tiles
        reuse_b = c.b_fits and cores % row_tasks == 0 and (waves > 1)
        b_loads = 1 if reuse_b else waves
        load = a_loads * c.a_bytes + b_loads * c.b_bytes
        cube = max(load, waves * c.mac_cost) + waves * c.fix_bytes
        merge = (c.k_groups - 1) * partial_bytes
        score = (cube + merge, load, c.k_groups, not c.aligned, -c.tile_rows, -groups)
        if balance_nz_k:
            group_k = k_size // c.k_groups
            scale_groups = group_k // HIF4_GROUP
            words = 2 if scale_groups % 2 == 0 else 1
            scale_copies = (
                1 if scale_groups == 2 else c.columns // 16 * (scale_groups // words)
            )
            panels = _ceil_div(group_k, 256)
            # Rank large KVA tiles by data movement and reduction, with one
            # 32-byte block per DMA issue as a cost proxy, not a measured time.
            dma_cost = 32 * (b_loads * scale_copies + waves * panels)
            cost = (
                max(load + dma_cost, waves * c.mac_cost) + waves * c.fix_bytes + merge
            )
            score = (cost, c.k_groups, -c.tasks / waves, load, -c.tile_rows)
        elif hif4_front:
            score = (-c.tasks / waves, *score)
        if best is None or score < best:
            best = score
            tiling = (n_size // c.n_groups, c.k_groups)
            if c.columns != _front_columns(tiling[0]):
                tiling += (c.columns,)
            selected = (tiling, c.tile_rows, reuse_b)
    return selected


def _hif4_front_candidates(n, k, m, dtype_bytes, mx, wide_n=False, hif4_front=False):
    if hif4_front:
        rows = min(128, _ceil_div(m, 16) * 16)
        for columns in (128, 96, 64):
            yield from _hif4_kn_candidates(
                n, k, m, dtype_bytes, mx, rows, columns, True
            )
        return
    rows = _projection_tile_rows(m)
    choices = (rows, 128) if m % 128 == 0 else (rows,)
    for tile_rows in choices:
        yield from _hif4_kn_candidates(n, k, m, dtype_bytes, mx, tile_rows)
        if wide_n:
            for columns in (192, 256):
                yield from _hif4_kn_candidates(
                    n, k, m, dtype_bytes, mx, tile_rows, columns
                )


@_lru_cache(maxsize=256)
def _hif4_schedule(
    tokens,
    dim,
    q_lora,
    heads,
    dn,
    dr,
    weight_mode,
    cores,
    split_m,
    optimization=_Hif4Policy(),
    nz=False,
):
    window = _hif4_split_n_window(tokens, weight_mode, dn, heads, optimization)
    if split_m:
        rows = next((n for n in (128, 64) if tokens >= n * cores), SPLIT_M_TILE_ROWS)
        if optimization.split_policy.startswith("split_m_"):
            rows = int(optimization.split_policy.rsplit("_", 1)[1])
        qa_cols = 128
        kv_cols = (
            PROJECTION_COLUMNS if rows == SPLIT_M_TILE_ROWS else 192 if dr else 256
        )
        tail = 0
        remainder = tokens % rows
        if optimization.split_m and 0 < remainder < rows and (tokens >= 128):
            tail = next((n for n in (16, 32, 64, 128) if remainder <= n))
            if tail >= rows:
                tail = 0
        qa_rows = 128
        kv_cols = 128
        schedule = (
            (qa_cols, 1),
            (kv_cols, 1),
            (0, 1),
            KV_ELEMENTS,
            (qa_rows, qa_rows, rows),
            (False, False),
            tail,
            window,
            tokens <= rows * cores and (not tail),
        )
        return schedule
    mx = weight_mode in (
        WQrQuantMode.A8W8_MXFP8.value,
        WQrQuantMode.A4W4_HIFLOAT4.value,
    )
    single_window = tokens <= window
    remainder = tokens % window if not single_window else 0
    tokens = min(tokens, window)
    tiles = (tokens + PROJECTION_ROWS - 1) // PROJECTION_ROWS
    head_tasks = tiles * heads
    qa_vectors = 1 if not mx and tokens <= HIF_QR_RESIDENT_ROWS else cores
    full_prefill = dn == 192 and tokens == FEW_HEAD_WINDOW_ROWS and (not remainder)
    qa_choice = _hif4_front_tiling(
        q_lora,
        dim,
        tokens,
        1,
        mx,
        cores,
        qa_vectors,
        wide_n=full_prefill,
        hif4_front=True,
        nz=nz,
    )
    kva_width = KV_ELEMENTS + dr
    kva_choice = _hif4_front_tiling(
        kva_width,
        dim,
        tokens,
        1,
        mx,
        cores,
        hif4_front=True,
        nz=nz,
        balance_nz_k=nz and tokens >= FEW_HEAD_WINDOW_ROWS,
    )
    if qa_choice is None or kva_choice is None:
        raise ValueError("No legal arch92 KN schedule for QA/KVA projections")
    near_full_head_wave = 4 * heads >= 3 * cores
    decode_wave = tiles == 1 and near_full_head_wave
    whole_heads = (
        head_tasks >= cores
        or decode_wave
        or (full_prefill and 4 * head_tasks >= 3 * cores)
    )
    if tiles == 1 and 2 * heads >= cores:
        whole_heads = True
    if tiles == 1 and 1 <= heads <= 128 and tokens >= 64:
        width = heads * (dn + dr)
        cols, groups = _hif4_qb_tiling(tokens, width, q_lora, mx, cores, nz=nz)
        qb_bytes = (dn + dr) * (
            q_lora // HIF4_E1M2_VALUES_PER_BYTE
            + q_lora // HIF4_GROUP * HIF4_SCALE_BYTES
        )
        kb_bytes = dn * KV_ELEMENTS * BF16_BYTES
        whole_bytes = _ceil_div(heads, cores) * (qb_bytes + kb_bytes)
        qb_tasks = width // cols * groups
        stripes = 1
        while heads * stripes < cores and KV_ELEMENTS // stripes > 16:
            stripes *= 2
        striped_bytes = _ceil_div(qb_tasks, cores) * (
            qb_bytes * cols // ((dn + dr) * groups) + 2 * tokens * cols * FLOAT_BYTES
        ) + _ceil_div(heads * stripes, cores) * (
            kb_bytes // stripes + 2 * tokens * dn * BF16_BYTES
        )
        whole_heads = whole_bytes <= striped_bytes
    whole_heads = whole_heads or single_window
    qb = (
        (0, 1)
        if whole_heads
        else _hif4_qb_tiling(tokens, heads * (dn + dr), q_lora, mx, cores, nz=nz)
    )
    qa, qa_rows, qa_keep_b = qa_choice
    kva, kva_rows, kva_keep_b = kva_choice
    coarsen_head_wave = (mx or dn == 192) and near_full_head_wave
    head_quota = min(heads, cores) if coarsen_head_wave else cores
    head_rows = (
        _projection_tile_rows(tokens, heads, head_quota)
        if whole_heads
        else PROJECTION_ROWS
    )
    hif_dn192 = not mx and dn == 192
    full_m128 = tokens == 128 or (hif_dn192 and tokens > 128 - PROJECTION_ROWS)
    if full_m128 and whole_heads and (heads >= head_quota):
        head_rows = 128
    reuse_heads = (
        optimization.prefill_reuse in ("all", "head")
        and whole_heads
        and cores == HIF4_PREFILL_CORES
    )
    full_windows = reuse_heads and not single_window and not remainder
    one_prefill_window = (
        full_windows and tokens == HIF4_PREFILL_ROWS and dn == 128 and dr == 64
    )
    if one_prefill_window and q_lora == 1536 and heads in (92, 128):
        head_rows = 128
    if full_prefill and whole_heads:
        busiest_rows = head_rows * _ceil_div(tokens // head_rows * heads, cores)
        for rows in (128, 64, 32):
            if rows <= head_rows:
                break
            tasks = tokens // rows * heads
            if (
                4 * tasks >= 3 * cores
                and rows * _ceil_div(tasks, cores) <= busiest_rows
            ):
                head_rows = rows
                break
    head_tasks = (tokens + head_rows - 1) // head_rows * heads
    wkb_columns = KV_ELEMENTS
    if not whole_heads:
        while head_tasks * (KV_ELEMENTS // wkb_columns) < cores and wkb_columns > 16:
            wkb_columns //= 2
    tail_rows = 0
    if remainder:
        compact_rows = _ceil_div(remainder, PROJECTION_ROWS) * PROJECTION_ROWS
        pad_tail = hif_dn192 or (mx and heads < cores)
        if head_rows == 128 and compact_rows == 48 and pad_tail:
            compact_rows = 64
        if compact_rows in (16, 32, 64) and compact_rows < max(
            qa_rows, kva_rows, head_rows
        ):
            tail_rows = compact_rows
    single_hif_window = not mx and single_window and whole_heads
    if single_hif_window and 64 < tokens <= 256 and tokens % 64:
        head_rows = 64
        tail_rows = next((rows for rows in (16, 32, 64) if tokens % 64 <= rows))
    schedule = (
        qa,
        kva,
        qb,
        wkb_columns,
        (qa_rows, kva_rows, head_rows),
        (qa_keep_b, kva_keep_b),
        tail_rows,
        window,
        single_window,
    )
    return schedule


class _Hif4Program:
    @dsl.host
    @_surface_signature(_HOST_FIELDS)
    def run(self, *args):
        _Hif4Kernel(*args[0])[args[-1]](*args[1:-1])


def _hif4_build_fused_program(
    dim,
    q_lora,
    N,
    Dn,
    Dr,
    w_qr_quant_mode,
    qkv_quant_mode,
    weight_is_nz,
    cache_mode,
    rope_mode,
    schedule,
    split_m,
    hif_profile,
    prefill_cache,
    tokens=None,
    static_qr_rows=None,
):
    qa, kva, (qb_columns, qb_groups), *_, window, single_window = schedule
    qa_groups, kva_groups = qa[1], kva[1]
    _require_arch92()
    T = dsl.Dim("tokens", min=1)
    work_rows = dsl.Dim("workspace_rows", min=1)
    qr_rows = dsl.Dim("qr_rows", min=1)
    hif4 = w_qr_quant_mode == HIF4_MODE
    if hif4:
        if not all(hasattr(dtypes, name) for name in ("hif4x2", "hif4_scale")):
            raise NotImplementedError("HiF4 requires hif4x2 and hif4_scale")
        T, work_rows, qr_rows = tokens, min(tokens, window), static_qr_rows
    if w_qr_quant_mode == 2:
        if hif_profile in (QR_GLOBAL_PREPASS, QR_PREFILL_RESIDENT):
            # A single wide window binds exactly its static token count on either QR path.
            T = window if single_window else dsl.Dim("tokens", min=window + 1)
            work_rows = window
        else:
            T = (
                dsl.Dim("tokens", min=1, max=HIF_QR_RESIDENT_ROWS)
                if hif_profile == QR_UB_RESIDENT
                else dsl.Dim("tokens", min=HIF_QR_RESIDENT_ROWS + 1, max=window)
            )
    if single_window:
        # The straight-line window consumes all T rows, including private QR storage.
        work_rows = T
        qr_rows = T
    block_number = dsl.Dim("cache_blocks", min=1)
    block_size = dsl.Dim("cache_block_size", min=16, max=1024)
    reduction = dim
    data_dtype = dtypes.float8_e4m3fn if w_qr_quant_mode == 1 else dtypes.uint8
    q_dtype = dtypes.bfloat16 if qkv_quant_mode in (0, 1) else data_dtype
    if hif4:
        data_dtype = dtypes.hif4x2
        q_dtype = dtypes.bfloat16 if qkv_quant_mode == 0 else dtypes.float8_e4m3fn
    x_spec = dsl.TensorSpec((T, reduction), data_dtype)
    weight_shapes = (
        (q_lora, reduction),
        (N * (Dn + Dr), q_lora),
        (KV_ELEMENTS + Dr, reduction),
    )
    weight_specs = tuple(
        dsl.TensorSpec(
            shape[::-1] if weight_is_nz else shape,
            data_dtype,
            storage_format="nz" if weight_is_nz else "nd",
        )
        for shape in weight_shapes
    )
    wqa_spec, wqb_spec, wkva_spec = weight_specs
    wkb_spec = dsl.TensorSpec((N, Dn, KV_ELEMENTS), dtypes.bfloat16)
    descale_x_spec = dsl.TensorSpec((T, reduction // 64, 2), dtypes.float8_e8m0)
    if w_qr_quant_mode == 2:
        descale_x_spec = dsl.TensorSpec((1,), dtypes.float32)
    if hif4:
        descale_x_spec = dsl.TensorSpec((T, reduction // HIF4_GROUP), dtypes.float32)
    descale_weight_specs = []
    for outputs, k in weight_shapes:
        shape = (1, outputs)
        dtype = dtypes.float32
        if w_qr_quant_mode == 1:
            shape = (
                (outputs // 16, k // 64, 16, 2)
                if weight_is_nz
                else (outputs, k // 64, 2)
            )
            dtype = dtypes.uint8 if weight_is_nz else dtypes.float8_e8m0
        if hif4:
            shape = (
                (k // (2 * HIF4_GROUP), outputs * HIF4_NZ_SCALE_C0)
                if weight_is_nz
                else (outputs, k // HIF4_GROUP)
            )
        descale_weight_specs.append(dsl.TensorSpec(shape, dtype))
    descale_wqa_spec, descale_wqb_spec, descale_wkva_spec = descale_weight_specs
    norm_weight_qa_spec = dsl.TensorSpec((1, q_lora), dtypes.float32)
    norm_weight_kva_spec = dsl.TensorSpec((1, KV_ELEMENTS), dtypes.float32)
    payload_bytes = cache_row_bytes(Dr, qkv_quant_mode)
    kv_cache_bytes_spec = dsl.TensorSpec(
        (block_number, block_size, 1, payload_bytes),
        dtypes.uint8,
        stride=(
            dsl.Dim("cache_stride0_bytes", min=1),
            payload_bytes,
            payload_bytes,
            1,
        ),
    )
    cache_index_spec = dsl.TensorSpec((T,), dtypes.int64)
    qa_slots = 2 if _advance_front(schedule, split_m, w_qr_quant_mode, tokens) else 1
    qa_matmul_fp32_spec = dsl.TensorSpec(
        (work_rows * qa_slots if hif4 else work_rows, qa_groups * q_lora),
        dtypes.float32,
    )
    resident_qr = hif_profile in (
        QR_UB_RESIDENT,
        QR_PARALLEL_RESIDENT,
        QR_PREFILL_RESIDENT,
    )
    summary_rows = (
        dsl.Dim("summary_records", min=1)
        if _summarize_hif_q(hif_profile, qkv_quant_mode, schedule)
        else T
    )
    qr_summaries_spec = (
        dsl.TensorSpec((summary_rows, MAXIMUM_PARTIAL_ELEMENTS), dtypes.float32)
        if w_qr_quant_mode == 2 and hif_profile != QR_UB_RESIDENT
        else norm_weight_kva_spec
    )
    qa_norm_fp32_spec = (
        dsl.TensorSpec((1 if resident_qr else T, q_lora), dtypes.float32)
        if w_qr_quant_mode == 2
        else qa_matmul_fp32_spec
    )
    kva_matmul_fp32_spec = dsl.TensorSpec(
        (work_rows, kva_groups * (KV_ELEMENTS + Dr)), dtypes.float32
    )
    quant_scale_kv_spec = (
        dsl.TensorSpec((1,), dtypes.float32)
        if qkv_quant_mode in (2, 3)
        else norm_weight_kva_spec
    )
    if hif4:
        qr_slots = qa_slots if qr_rows != T else 1
        qr_spec = dsl.TensorSpec(
            (qr_rows * qr_slots, q_lora // HIF4_E1M2_VALUES_PER_BYTE), dtypes.uint8
        )
    else:
        qr_spec = dsl.TensorSpec((qr_rows, q_lora), data_dtype)
    descale_qr_spec = (
        dsl.TensorSpec((qr_rows, q_lora // MX_GROUP_ELEMENTS), dtypes.float8_e8m0)
        if w_qr_quant_mode == 1
        else dsl.TensorSpec((1,), dtypes.float32)
    )
    if hif4:
        descale_qr_spec = dsl.TensorSpec(
            (qr_rows * qr_slots, q_lora // HIF4_GROUP), dtypes.float32
        )
    # Head waves deliver the projection through UB. Reuse an existing FP32 argument
    # for the unused workspace slot in the shared host signature.
    wqb_matmul_fp32_spec = (
        norm_weight_kva_spec
        if qb_columns == 0
        else dsl.TensorSpec((work_rows, qb_groups * N * (Dn + Dr)), dtypes.float32)
    )
    nope_rows = 1 if _uses_head_waves(schedule) else N * work_rows
    q_nope_bf16_spec = dsl.TensorSpec((nope_rows, Dn), dtypes.bfloat16)
    rope_sin_spec = (
        dsl.TensorSpec((T, Dr), dtypes.bfloat16)
        if Dr and rope_mode
        else q_nope_bf16_spec
    )
    rope_cos_spec = rope_sin_spec
    q_bf16_rows = work_rows if qkv_quant_mode == 2 else T
    q_bf16_spec = (
        q_nope_bf16_spec
        if _local_q(qkv_quant_mode, schedule)
        else dsl.TensorSpec((N * q_bf16_rows, KV_ELEMENTS + Dr), dtypes.bfloat16)
    )
    q_spec = dsl.TensorSpec((N * T, KV_ELEMENTS + Dr), q_dtype)
    descale_q_spec = (
        dsl.TensorSpec((N * T, 1), dtypes.float32)
        if qkv_quant_mode == 2
        else dsl.TensorSpec((1,), dtypes.float32)
        if qkv_quant_mode == 3
        else q_bf16_spec
    )
    # Bind the kernel constructor arguments into the exported host symbol.
    kernel_config = (
        dim,
        q_lora,
        N,
        Dn,
        Dr,
        w_qr_quant_mode,
        qkv_quant_mode,
        weight_is_nz,
        cache_mode,
        rope_mode,
        schedule,
        split_m,
        hif_profile,
    )
    # Existing long-window kernels already fuse cache RoPE. Only specialize
    # the exported host symbol when the full-token guard changes its behavior.
    if hif4:
        kernel_config += (prefill_cache, qr_slots, tokens)
    elif prefill_cache and not (
        _use_worker_q_peaks(hif_profile, qkv_quant_mode, N, schedule)
        and window >= HIF_PREFILL_WINDOW_ROWS
    ):
        kernel_config += (True,)
    bindings = dict(
        kernel_config=kernel_config,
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
        kv_cache=kv_cache_bytes_spec,
        cache_index=cache_index_spec,
        quant_scale_kv=quant_scale_kv_spec,
        rope_sin=rope_sin_spec,
        rope_cos=rope_cos_spec,
        qa_matmul_fp32=qa_matmul_fp32_spec,
        kva_matmul_fp32=kva_matmul_fp32_spec,
        qa_norm_fp32=qa_norm_fp32_spec,
        qr_summaries=qr_summaries_spec,
        qr=qr_spec,
        descale_qr=descale_qr_spec,
        wqb_matmul_fp32=wqb_matmul_fp32_spec,
        q_nope_bf16=q_nope_bf16_spec,
        q_bf16=q_bf16_spec,
        q=q_spec,
        descale_q=descale_q_spec,
        norm_eps=dtypes.float32,
        qr_scale=dtypes.float32,
        kvr_scale=dtypes.float32,
        core_num=dtypes.int64,
    )
    return dsl.compile(
        _Hif4Program().run if hif4 else _QuantMlaPrologProgram().run,
        *(bindings[name] for name, _ in _HOST_FIELDS),
    )


def _hif4_qb_tiling(tokens, width, reduction, mx, cores, nz=False):
    tiles = (tokens + PROJECTION_ROWS - 1) // PROJECTION_ROWS
    if tiles * (width // PROJECTION_COLUMNS) >= cores:
        return PROJECTION_COLUMNS, 1
    rows = min(tokens, PROJECTION_ROWS)
    rows_per_vector = (tokens + cores - 1) // cores
    best = None
    for columns, groups in _qb_candidates(width, reduction, mx):
        if nz and columns % HIF4_NZ_WEIGHT_C0:
            continue
        tasks = tiles * (width // columns) * groups
        waves = (tasks + cores - 1) // cores
        k = reduction // groups
        load_bytes = k * (rows + columns)
        fix_bytes = rows * columns * FLOAT_BYTES
        mac_bytes = rows * columns * k // TILING_MACS_PER_BYTE
        merge_bytes = rows_per_vector * (groups - 1) * width * FLOAT_BYTES
        # Populate all available cores when legal. Among such candidates account for
        # tail waves, repeated activation loads, FIX stores and Vector partial reduction.
        cost = waves * (max(load_bytes, mac_bytes) + fix_bytes) + merge_bytes
        score = (-min(tasks, cores), cost, groups, -columns)
        if best is None or score < best:
            best = score
            tiling = columns, groups
    return tiling


def _hif4_execute_async(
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
    w_qr_quant_mode,
    qkv_quant_mode,
    *,
    quant_scale_kv=None,
    rope_sin=None,
    rope_cos=None,
    norm_eps=1e-5,
    cache_mode=0,
    qr_scale=1.0,
    kvr_scale=1.0,
    rope_mode=1,
    return_qr=False,
    core_num=None,
    functional=False,
):
    T, dim, q_lora, N, Dn, Dr, weight_is_nz = validate_inputs(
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
        quant_scale_kv=quant_scale_kv,
        rope_sin=rope_sin,
        rope_cos=rope_cos,
        norm_eps=norm_eps,
        w_qr_quant_mode=w_qr_quant_mode,
        qkv_quant_mode=qkv_quant_mode,
        cache_mode=cache_mode,
        qr_scale=qr_scale,
        kvr_scale=kvr_scale,
        rope_mode=rope_mode,
        return_qr=return_qr,
    )

    def empty(shape, dtype):
        return _torch.empty(shape, dtype=dtype, device=x.device)

    output_specs = make_output_specs(
        T, N, q_lora, Dr, w_qr_quant_mode, qkv_quant_mode, return_qr
    )
    q_dtype, qr_dtype, descale_qr_dtype = (output_specs[slot][1] for slot in (0, 2, 3))
    if functional:
        kv_cache = kv_cache.clone()
    if T == 0:
        outputs = tuple(empty(shape, dtype) for shape, dtype in output_specs)
        return (*outputs, kv_cache) if functional else outputs
    selected_core_num = _cores(x.device, core_num)
    parameters = _program_parameters(
        T,
        dim,
        q_lora,
        N,
        Dn,
        Dr,
        w_qr_quant_mode,
        qkv_quant_mode,
        weight_is_nz,
        cache_mode,
        rope_mode,
        selected_core_num,
        return_qr,
    )
    # The two trailing HiF4 fields carry the token count and QR rows per slot.
    *_, schedule, split_m, hif_profile, _reuse, _tokens, qr_rows = parameters
    qa, kva, (qb_columns, qb_groups), _, tile_rows, _, _, window, _ = schedule
    hif4 = w_qr_quant_mode == HIF4_MODE
    if hif4:
        scale_view = (
            _hif4_nz_scale_view if weight_is_nz else lambda scale: scale.flatten(1)
        )
        descale_wqa, descale_wqb, descale_wkva = map(
            scale_view, (descale_wqa, descale_wqb, descale_wkva)
        )
    if split_m:
        _, _, head_rows = tile_rows
        window = selected_core_num * head_rows
    work_rows = min(T, window)
    resident_qr = hif_profile in (
        QR_UB_RESIDENT,
        QR_PARALLEL_RESIDENT,
        QR_PREFILL_RESIDENT,
    )
    qa_groups, kva_groups = qa[1], kva[1]
    descale_x_view = (
        descale_x.view(T, dim // 64, 2) if w_qr_quant_mode == 1 else descale_x
    )
    x_view = x if w_qr_quant_mode == 1 else x.view(_torch.uint8)
    wqa_view, wqb_view, wkva_view = (
        (wqa, wqb, wkva)
        if w_qr_quant_mode == 1
        else tuple(weight.view(_torch.uint8) for weight in (wqa, wqb, wkva))
    )
    if hif4:
        x_view, wqa_view, wqb_view, wkva_view = (
            a.view(_torch.int8) for a in (x, wqa, wqb, wkva)
        )
    qa_slots = 2 if _advance_front(schedule, split_m, w_qr_quant_mode, T) else 1
    qa_width = qa_groups * q_lora
    kva_width = kva_groups * (KV_ELEMENTS + Dr)
    if hif_profile == QR_GLOBAL_PREPASS:
        # All QA partials have been reduced before the first KVA matmul.
        front = empty((work_rows * max(qa_width, kva_width),), _torch.float32)
        qa_matmul_fp32 = front[: work_rows * qa_width].view(work_rows, qa_width)
        kva_matmul_fp32 = front[: work_rows * kva_width].view(work_rows, kva_width)
    else:
        qa_matmul_fp32 = empty((work_rows * qa_slots, qa_width), _torch.float32)
        kva_matmul_fp32 = empty((work_rows, kva_width), _torch.float32)
    if hif4:
        qr_rows *= qa_slots if not return_qr else 1
    qr = empty(
        (qr_rows, q_lora // HIF4_E1M2_VALUES_PER_BYTE if hif4 else q_lora), qr_dtype
    )
    descale_qr = empty(
        (qr_rows, q_lora // HIF4_GROUP)
        if hif4
        else (qr_rows, q_lora // MX_GROUP_ELEMENTS)
        if w_qr_quant_mode == 1
        else (1,),
        descale_qr_dtype,
    )
    wqb_matmul_fp32 = (
        norm_weight_kva.view(1, KV_ELEMENTS)
        if qb_columns == 0
        else empty((work_rows, qb_groups * N * (Dn + Dr)), _torch.float32)
    )
    q_nope_bf16 = (
        wkb.view(-1, Dn)[:1]
        if _uses_head_waves(schedule)
        else empty((N * work_rows, Dn), _torch.bfloat16)
    )
    q = empty((N * T, KV_ELEMENTS + Dr), q_dtype)
    q_bf16 = q
    qa_norm_fp32 = qa_matmul_fp32
    if qkv_quant_mode == 2:
        # Whole-head quantization writes Q directly. Both unused BF16 slots
        # bind the same one-row view of WKB.
        q_bf16 = (
            q_nope_bf16
            if _local_q(qkv_quant_mode, schedule)
            else empty((N * work_rows, KV_ELEMENTS + Dr), _torch.bfloat16)
        )
    qr_summaries = norm_weight_kva.view(1, KV_ELEMENTS)
    if w_qr_quant_mode == 2:
        if hif_profile != QR_UB_RESIDENT:
            records = T
            if _use_worker_q_peaks(hif_profile, qkv_quant_mode, N, schedule):
                workers_in_windows = _ceil_div(T, window) * selected_core_num
                # Full HiF prefill windows use the same per-worker layout for QR and Q.
                records = (
                    workers_in_windows
                    if window >= HIF_PREFILL_WINDOW_ROWS
                    else max(T, workers_in_windows)
                )
            elif _summarize_hif_q(hif_profile, qkv_quant_mode, schedule):
                # The QR reduction and the subsequent MM4 summaries share storage.
                records = max(records, _ceil_div(T, 16) * N)
            qr_summaries = empty((records, MAXIMUM_PARTIAL_ELEMENTS), _torch.float32)
        qa_norm_fp32 = norm_weight_qa.view(1, q_lora)
        query_width = N * (KV_ELEMENTS + Dr)
        # Keep normalized QR at the high end and write finished Q windows from the
        # low end. For any completed prefix the remaining QR rows are disjoint
        # from all preceding Q writes, even when their row widths differ.
        shared = q.view(-1)
        if qkv_quant_mode == 3:
            shared_width = (
                max(query_width, 2 * q_lora) if not resident_qr else query_width
            )
            shared = empty((T * shared_width,), _torch.bfloat16)
            q_bf16 = shared[: T * query_width].view(N * T, KV_ELEMENTS + Dr)
        if not resident_qr:
            norm_elements = T * q_lora * 2
            if shared.numel() >= norm_elements:
                qa_norm_fp32 = (
                    shared[-norm_elements:].view(_torch.float32).view(T, q_lora)
                )
            else:
                qa_norm_fp32 = empty((T, q_lora), _torch.float32)
    descale_q = empty(
        (N * T, 1) if qkv_quant_mode == 2 else (1,) if qkv_quant_mode == 3 else (0,),
        _torch.float32,
    )
    norm_weight_qa_view = norm_weight_qa.view(1, q_lora)
    norm_weight_kva_view = norm_weight_kva.view(1, KV_ELEMENTS)
    kv_cache_bytes = kv_cache.view(_torch.uint8)
    if w_qr_quant_mode == WQrQuantMode.A8W8_MXFP8.value and weight_is_nz:
        descale_wqa, descale_wqb, descale_wkva = (
            mx_weight_descale_view(scale)
            for scale in (descale_wqa, descale_wqb, descale_wkva)
        )
    program = _program(parameters)
    bindings = dict(
        x=x_view,
        wqa=wqa_view,
        wqb=wqb_view,
        wkva=wkva_view,
        wkb=wkb,
        descale_x=descale_x_view,
        descale_wqa=descale_wqa,
        descale_wqb=descale_wqb,
        descale_wkva=descale_wkva,
        norm_weight_qa=norm_weight_qa_view,
        norm_weight_kva=norm_weight_kva_view,
        kv_cache=kv_cache_bytes,
        cache_index=cache_index,
        quant_scale_kv=quant_scale_kv
        if qkv_quant_mode in (2, 3)
        else norm_weight_kva_view,
        rope_sin=rope_sin if Dr and rope_mode else q_nope_bf16,
        rope_cos=rope_cos if Dr and rope_mode else q_nope_bf16,
        qa_matmul_fp32=qa_matmul_fp32,
        kva_matmul_fp32=kva_matmul_fp32,
        qa_norm_fp32=qa_norm_fp32,
        qr_summaries=qr_summaries,
        qr=qr,
        descale_qr=descale_qr,
        wqb_matmul_fp32=wqb_matmul_fp32,
        q_nope_bf16=q_nope_bf16,
        q_bf16=q_bf16,
        q=q,
        descale_q=descale_q if qkv_quant_mode in (2, 3) else q_bf16,
        norm_eps=norm_eps,
        qr_scale=qr_scale,
        kvr_scale=kvr_scale,
        core_num=selected_core_num,
    )
    program(*(bindings[name] for name, _ in _HOST_FIELDS[1:]))
    if qkv_quant_mode == 2:
        descale_q = descale_q.view(T, N, 1)
    outputs = (
        q.view(output_specs[0][0]),
        descale_q,
        qr if return_qr else empty(*output_specs[2]),
        descale_qr if return_qr else empty(*output_specs[3]),
    )
    return (*outputs, kv_cache) if functional else outputs


class _QuantMlaPrologProgram:
    @dsl.host
    @_surface_signature(_HOST_FIELDS)
    def run(self, *args):
        _QuantMlaPrologKernel(*args[0])[args[-1]](*args[1:-1])


def _uses_head_waves(schedule):
    # Zero QB tile columns selects a whole-head projection. The producing
    # MIX pair feeds NoPE directly into its own MM4.
    return schedule[2][0] == 0


def _summarize_hif_q(hif_profile, qkv_mode, schedule):
    if qkv_mode != 3 or not _uses_head_waves(schedule):
        return False
    if hif_profile in (QR_GLOBAL_PREPASS, QR_PREFILL_RESIDENT):
        return True
    return (
        hif_profile in (QR_SINGLE_WINDOW, QR_PARALLEL_RESIDENT)
        and schedule[-1]
        and schedule[4][2] == 128
    )


def _local_q(qkv_mode, schedule):
    return qkv_mode == 2 and _uses_head_waves(schedule)


def _use_worker_q_peaks(hif_profile, qkv_mode, heads, schedule):
    return (
        hif_profile == QR_GLOBAL_PREPASS
        and qkv_mode == 3
        and not schedule[-1]
        and _uses_head_waves(schedule)
        and heads >= 64
        and schedule[4][2] == 128
    )


def _compact_window(tokens, weight_mode, dn):
    if weight_mode == 1 or dn == 128:
        return 128
    # An almost full M128 consumes the same padded M extent as two M64 tiles.
    # For a short uneven batch such as T65, keep M64 followed by its compact tail.
    return 128 if dn == 192 and tokens > 128 - PROJECTION_ROWS else 64


def _split_n_window(tokens, weight_mode, dn, heads, qkv_mode=0):
    # A complete prefill group retains head weights across adjacent M128 tiles.
    # Uneven M tails retain the established compact-window schedule.
    mx_prefill = weight_mode == 1 and tokens >= 256
    if mx_prefill and tokens % 128 == 0 and heads >= 64:
        return min(tokens, MX_PREFILL_WINDOW_ROWS)
    # For few-head prefill, distribute adjacent M tiles in the same grid wave.
    # Eight heads over 1024 rows can cover 128 pairs with whole M64 heads.
    if tokens >= FEW_HEAD_WINDOW_ROWS and heads <= 32:
        return FEW_HEAD_WINDOW_ROWS
    # Merge complete HiF8 epochs without changing the full-sequence scale.
    hif_prefill = weight_mode == 2 and tokens >= 256
    if hif_prefill and tokens % 256 == 0 and heads >= 64:
        merge_heads = qkv_mode == 3 and heads == 128 and dn in (128, 192)
        if merge_heads and tokens >= 2048 and tokens % HIF_PREFILL_WINDOW_ROWS == 0:
            return HIF_PREFILL_WINDOW_ROWS
        return 256
    # Two M128 head waves can share one QR prepass window and its stage joins.
    long_hif = tokens >= 2048 and weight_mode == 2
    if long_hif and heads == 128 and dn == 192:
        return 256
    return _compact_window(tokens, weight_mode, dn)


def _projection_search_rows(tokens, weight_mode, dn, heads, window):
    # Keep the front and head microtiles from the original 128/256-row epochs.
    hif_window = weight_mode == 2 and window in (256, HIF_PREFILL_WINDOW_ROWS)
    if hif_window and tokens % 256 == 0 and heads >= 64:
        if tokens >= 2048 and heads == 128 and dn == 192:
            return 256
        return min(tokens, _compact_window(tokens, weight_mode, dn))
    return min(tokens, window)


def _hif_profile(tokens, weight_mode, dn, cores, schedule=None):
    if weight_mode == 2:
        if tokens <= HIF_QR_RESIDENT_ROWS:
            return QR_UB_RESIDENT
        # Large windows still reduce the QR scale across the entire sequence.
        if tokens > _compact_window(tokens, weight_mode, dn):
            # All normalized rows must survive until the shared QR scale is available.
            # At the maximum q_lora, 16 FP32 rows use 128 KiB. The two split-K
            # input slots use at most 128 KiB; sums, coefficients, records and
            # encoding buffers fit in the remaining 120 KiB of the usable UB.
            single_window = schedule is not None and schedule[-1]
            if (
                single_window
                and tokens == schedule[-2] == FEW_HEAD_WINDOW_ROWS
                and tokens <= cores * HIF_QR_PREFILL_ROWS
            ):
                return QR_PREFILL_RESIDENT
            return QR_GLOBAL_PREPASS
        if tokens <= cores * HIF_QR_RESIDENT_ROWS:
            return QR_PARALLEL_RESIDENT
    return QR_SINGLE_WINDOW


def _prefill_cache(tokens, weight_mode, qkv_mode, dr, rope_mode):
    # A 512-token decode and a 1024-token prefill can share the same 256-row
    # schedule. Specialize on the full input at host dispatch, before slicing.
    return (
        tokens >= FEW_HEAD_WINDOW_ROWS
        and (weight_mode, dr, rope_mode) == (2, 64, 1)
        and qkv_mode in (0, 3)
    )


def _build_fused_program(
    dim,
    q_lora,
    N,
    Dn,
    Dr,
    w_qr_quant_mode,
    qkv_quant_mode,
    weight_is_nz,
    cache_mode,
    rope_mode,
    schedule,
    split_m,
    hif_profile,
    prefill_cache,
    tokens=None,
    static_qr_rows=None,
):
    if w_qr_quant_mode == HIF4_MODE:
        return _hif4_build_fused_program(
            dim,
            q_lora,
            N,
            Dn,
            Dr,
            w_qr_quant_mode,
            qkv_quant_mode,
            weight_is_nz,
            cache_mode,
            rope_mode,
            schedule,
            split_m,
            hif_profile,
            prefill_cache,
            tokens,
            static_qr_rows,
        )
    qa_groups = schedule[0][1]
    qb_columns, qb_groups = schedule[2]
    _require_arch92()
    T = dsl.Dim("tokens", min=1)
    work_rows = dsl.Dim("workspace_rows", min=1)
    qr_rows = dsl.Dim("qr_rows", min=1)
    if w_qr_quant_mode == 2:
        window = schedule[-2]
        if tokens is not None:
            T = tokens
        elif hif_profile in (QR_GLOBAL_PREPASS, QR_PREFILL_RESIDENT):
            # A single wide window binds exactly its static token count on either QR path.
            T = window if schedule[-1] else dsl.Dim("tokens", min=window + 1)
            work_rows = window
        else:
            T = (
                dsl.Dim("tokens", min=1, max=HIF_QR_RESIDENT_ROWS)
                if hif_profile == QR_UB_RESIDENT
                else dsl.Dim("tokens", min=HIF_QR_RESIDENT_ROWS + 1, max=window)
            )
    if schedule[-1]:  # single_window
        # The straight-line window consumes all T rows, including private QR storage.
        work_rows = T
        qr_rows = T
    block_number = dsl.Dim("cache_blocks", min=1)
    block_size = dsl.Dim("cache_block_size", min=16, max=1024)
    reduction = dim
    data_dtype = dtypes.float8_e4m3fn if w_qr_quant_mode == 1 else dtypes.uint8
    q_dtype = dtypes.bfloat16 if qkv_quant_mode in (0, 1) else data_dtype
    x_spec = dsl.TensorSpec((T, reduction), data_dtype)
    projection_shapes = (
        (q_lora, reduction),
        (N * (Dn + Dr), q_lora),
        (KV_ELEMENTS + Dr, reduction),
    )
    wqa_spec, wqb_spec, wkva_spec = (
        dsl.TensorSpec(
            shape[::-1] if weight_is_nz else shape,
            data_dtype,
            storage_format="nz" if weight_is_nz else "nd",
        )
        for shape in projection_shapes
    )
    wkb_spec = dsl.TensorSpec((N, Dn, KV_ELEMENTS), dtypes.bfloat16)
    if w_qr_quant_mode == 2:
        descale_x_spec = dsl.TensorSpec((1,), dtypes.float32)
    else:
        # MX packs the E8M0 scales for two consecutive K32 groups together.
        descale_x_spec = dsl.TensorSpec((T, reduction // 64, 2), dtypes.float8_e8m0)
    descale_weight_specs = []
    for outputs, k in projection_shapes:
        shape = (1, outputs)
        dtype = dtypes.float32
        if w_qr_quant_mode == 1:
            shape = (
                (outputs // 16, k // 64, 16, 2)
                if weight_is_nz
                else (outputs, k // 64, 2)
            )
            dtype = dtypes.uint8 if weight_is_nz else dtypes.float8_e8m0
        descale_weight_specs.append(dsl.TensorSpec(shape, dtype))
    descale_wqa_spec, descale_wqb_spec, descale_wkva_spec = descale_weight_specs
    norm_weight_qa_spec = dsl.TensorSpec((1, q_lora), dtypes.float32)
    norm_weight_kva_spec = dsl.TensorSpec((1, KV_ELEMENTS), dtypes.float32)
    payload_bytes = cache_row_bytes(Dr, qkv_quant_mode)
    kv_cache_bytes_spec = dsl.TensorSpec(
        (block_number, block_size, 1, payload_bytes),
        dtypes.uint8,
        stride=(
            dsl.Dim("cache_stride0_bytes", min=1),
            payload_bytes,
            payload_bytes,
            1,
        ),
    )
    cache_index_spec = dsl.TensorSpec((T,), dtypes.int64)
    qa_matmul_fp32_spec = dsl.TensorSpec(
        (work_rows, qa_groups * q_lora), dtypes.float32
    )
    resident_qr = hif_profile in (
        QR_UB_RESIDENT,
        QR_PARALLEL_RESIDENT,
        QR_PREFILL_RESIDENT,
    )
    summary_rows = (
        dsl.Dim("summary_records", min=1)
        if _summarize_hif_q(hif_profile, qkv_quant_mode, schedule)
        else T
    )
    qr_summaries_spec = (
        dsl.TensorSpec((summary_rows, MAXIMUM_PARTIAL_ELEMENTS), dtypes.float32)
        if w_qr_quant_mode == 2 and hif_profile != QR_UB_RESIDENT
        else norm_weight_kva_spec
    )
    qa_norm_fp32_spec = (
        dsl.TensorSpec((1 if resident_qr else T, q_lora), dtypes.float32)
        if w_qr_quant_mode == 2
        else qa_matmul_fp32_spec
    )
    packed_rows = _mx_packed_rows(schedule[1], Dr)
    if packed_rows and w_qr_quant_mode == 1:
        # MX has no QR summaries. Reuse that argument for packed weights.
        qr_summaries_spec = dsl.TensorSpec((packed_rows, dim), dtypes.uint8)
    kva_matmul_fp32_spec = dsl.TensorSpec(
        (work_rows, _kva_row_width(schedule[1], Dr)), dtypes.float32
    )
    quant_scale_kv_spec = (
        dsl.TensorSpec((1,), dtypes.float32)
        if qkv_quant_mode in (2, 3)
        else norm_weight_kva_spec
    )
    qr_spec = dsl.TensorSpec((qr_rows, q_lora), data_dtype)
    descale_qr_spec = (
        dsl.TensorSpec((qr_rows, q_lora // MX_GROUP_ELEMENTS), dtypes.float8_e8m0)
        if w_qr_quant_mode == 1
        else dsl.TensorSpec((1,), dtypes.float32)
    )
    # Head waves deliver the projection through UB. Reuse an existing FP32 argument
    # for the unused workspace slot in the shared host signature.
    wqb_matmul_fp32_spec = (
        norm_weight_kva_spec
        if qb_columns == 0
        else dsl.TensorSpec((work_rows, qb_groups * N * (Dn + Dr)), dtypes.float32)
    )
    nope_rows = 1 if _uses_head_waves(schedule) else N * work_rows
    q_nope_bf16_spec = dsl.TensorSpec((nope_rows, Dn), dtypes.bfloat16)
    rope_sin_spec = (
        dsl.TensorSpec((T, Dr), dtypes.bfloat16)
        if Dr and rope_mode
        else q_nope_bf16_spec
    )
    rope_cos_spec = rope_sin_spec
    q_bf16_rows = work_rows if qkv_quant_mode == 2 else T
    q_bf16_spec = (
        q_nope_bf16_spec
        if _local_q(qkv_quant_mode, schedule)
        else dsl.TensorSpec((N * q_bf16_rows, KV_ELEMENTS + Dr), dtypes.bfloat16)
    )
    q_spec = dsl.TensorSpec((N * T, KV_ELEMENTS + Dr), q_dtype)
    descale_q_spec = (
        dsl.TensorSpec((N * T, 1), dtypes.float32)
        if qkv_quant_mode == 2
        else dsl.TensorSpec((1,), dtypes.float32)
        if qkv_quant_mode == 3
        else q_bf16_spec
    )
    # Bind the kernel constructor arguments into the exported host symbol.
    kernel_config = (
        dim,
        q_lora,
        N,
        Dn,
        Dr,
        w_qr_quant_mode,
        qkv_quant_mode,
        weight_is_nz,
        cache_mode,
        rope_mode,
        schedule,
        split_m,
        hif_profile,
    )
    # Existing long-window kernels already fuse cache RoPE. Only specialize
    # the exported host symbol when the full-token guard changes its behavior.
    if tokens is not None:
        kernel_config += (prefill_cache, True)
    elif prefill_cache and not (
        _use_worker_q_peaks(hif_profile, qkv_quant_mode, N, schedule)
        and schedule[-2] >= HIF_PREFILL_WINDOW_ROWS
    ):
        kernel_config += (True,)
    bindings = dict(
        kernel_config=kernel_config,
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
        kv_cache=kv_cache_bytes_spec,
        cache_index=cache_index_spec,
        quant_scale_kv=quant_scale_kv_spec,
        rope_sin=rope_sin_spec,
        rope_cos=rope_cos_spec,
        qa_matmul_fp32=qa_matmul_fp32_spec,
        kva_matmul_fp32=kva_matmul_fp32_spec,
        qa_norm_fp32=qa_norm_fp32_spec,
        qr_summaries=qr_summaries_spec,
        qr=qr_spec,
        descale_qr=descale_qr_spec,
        wqb_matmul_fp32=wqb_matmul_fp32_spec,
        q_nope_bf16=q_nope_bf16_spec,
        q_bf16=q_bf16_spec,
        q=q_spec,
        descale_q=descale_q_spec,
        norm_eps=dtypes.float32,
        qr_scale=dtypes.float32,
        kvr_scale=dtypes.float32,
        core_num=dtypes.int64,
    )
    return dsl.compile(
        _QuantMlaPrologProgram().run,
        *(bindings[name] for name, _ in _HOST_FIELDS),
    )


def native_sha(path):
    return _hashlib.sha256(path.read_bytes()).hexdigest()


def native_resource(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Invalid MLA Native resource: {relative!r}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def native_read_checked(root, relative, files):
    payload = native_resource(root, relative).read_bytes()
    checksum = _hashlib.sha256(payload).hexdigest()
    expected = files.get(relative)
    if checksum != expected:
        raise ValueError(
            f"MLA Native metadata SHA mismatch for {relative!r} must be {expected!r}, got {checksum!r}"
        )
    return _json.loads(payload.decode("utf-8"))


def native_source_sha(source):
    digest = _hashlib.sha256()
    for name in (
        "quant_mla_prolog.py",
        "quant_mla_prolog_validation.py",
    ):
        digest.update(name.encode() + b"\0")
        digest.update(bytes.fromhex(native_sha(source.parent / name)))
    return digest.hexdigest()


@_lru_cache(maxsize=None)
def native_catalog(source_file, operator):
    source = _Path(source_file).resolve()
    root = source.parent / "_native"
    manifest = _json.loads((root / "manifest.json").read_text())
    if manifest["target"] != "dav-9201":
        raise ValueError(
            f"MLA Native target mismatch. Expected dav-9201, got {manifest['target']!r}"
        )
    files = manifest["files"]
    metadata = native_read_checked(root, f"operators/{operator}/operator.json", files)
    source_sha = native_source_sha(source)
    programs = {}
    for entry in metadata.get("mla_dispatch", ()):
        if entry["source_sha256"] != source_sha:
            continue
        if entry["schema_version"] != 1:
            raise ValueError(
                f"Unsupported MLA Native dispatch schema. Expected 1, got {entry['schema_version']!r}"
            )
        token, binary_key = entry["compile_key"], entry["binary_key"]
        registered_key = programs.get(token, binary_key)
        if registered_key != binary_key:
            raise ValueError(
                f"Conflicting MLA Native compile key {token!r} maps to both {registered_key!r} and {binary_key!r}"
            )
        programs[token] = binary_key
    native_index = (
        native_read_checked(root, manifest["index"], files) if programs else None
    )
    return root, manifest, programs, native_index


def load_native_program(source_file, operator, compile_key):
    """Prefer an indexed Native; an absent resource or key uses the original builder."""
    try:
        return indexed_native_program(source_file, operator, compile_key)
    except FileNotFoundError:
        return None


def indexed_native_program(source_file, operator, compile_key):
    root, manifest, programs, native_index = native_catalog(
        str(_Path(source_file).resolve()), operator
    )
    binary_key = programs.get(compile_key)
    indexed = native_index.get(binary_key) if binary_key is not None else None
    if indexed is None:
        return None
    descriptor = indexed["descriptor"]
    if not descriptor.startswith(f"operators/{operator}/variants/"):
        raise ValueError(
            f"MLA Native operator/descriptor mismatch. Descriptor {descriptor!r} "
            f"must be under operators/{operator}/variants/"
        )
    return _load_checked_native_variant(root, descriptor, manifest, binary_key)


def _load_checked_native_variant(root, descriptor, manifest, binary_key):
    variant = native_read_checked(root, descriptor, manifest["files"])
    validate_native_variant_identity(variant, binary_key, manifest["target"])
    binary = native_resource(root, variant["binary"])
    sidecar = native_resource(root, variant["sidecar"])
    validate_native_sidecar(binary, sidecar)
    metadata = native_read_checked(root, variant["sidecar"], manifest["files"])
    contract_digest = variant["key_inputs"]["call_contract_sha256"]
    validate_native_metadata(
        metadata,
        variant,
        manifest["files"],
        manifest["host_abi_version"],
        contract_digest,
    )
    program = dsl.load(str(binary))
    validate_native_program_contract(
        program, manifest["host_abi_version"], contract_digest
    )
    try:
        _native_event("installed_hit", key=binary_key, binary_key_schema=1, reason=None)
    except OSError:
        program.close()
        raise
    return program


_NATIVE_PROGRAMS = {}
_NATIVE_PROGRAM_LOCK = _threading.Lock()


@_lru_cache(maxsize=256)
def native_dispatch_key(parameters):
    return _json.dumps(parameters, separators=(",", ":"))


def _program(parameters):
    signature = native_dispatch_key(parameters)
    if _native_binary_mode() != "off":
        with _NATIVE_PROGRAM_LOCK:
            if signature not in _NATIVE_PROGRAMS:
                _NATIVE_PROGRAMS[signature] = load_native_program(
                    __file__, "quant_mla_prolog", signature
                )
            program = _NATIVE_PROGRAMS[signature]
        if program is not None:
            return program
    return compile_export_variant(signature)


def _close_programs():
    for program in _NATIVE_PROGRAMS.values():
        if program is not None:
            program.close()
    _NATIVE_PROGRAMS.clear()
    compile_export_variant.cache_clear()


def _use_split_m(tokens, dim, heads, weight_mode):
    return (
        weight_mode == WQrQuantMode.A8W8_MXFP8.value
        and tokens >= 8192
        and dim in (7168, 7680)
        and heads == 128
    )


# CalcSplitKnGroups bounds the split-K workspace. Score those legal groups
# using the physical tiles and task order of _Projection.project on 9201.
class _KnCandidate(_NamedTuple):
    n_groups: int
    k_groups: int
    tasks: int
    m_tiles: int
    a_bytes: int
    b_bytes: int
    fix_bytes: int
    mac_cost: int
    resident: bool
    aligned: bool
    tile_rows: int
    b_fits: bool
    columns: int


def _ceil_div(a, b):
    return (a + b - 1) // b


@_lru_cache(maxsize=2048)
def _kn_candidates(n, k, m, dtype_bytes, mx, tile_rows, wide_columns=0):
    m_tiles = _ceil_div(m, tile_rows)
    valid_rows = min(m, tile_rows)
    # HiF8 L1->L0 loads start on K64 boundaries, including resident A slices.
    align_k = 256 if mx else 64
    candidates = []
    for ng in range(1, min(32, n // 64) + 1):
        single_n = n // ng
        if n % ng or single_n % (32 // dtype_bytes):
            continue
        if wide_columns and single_n % wide_columns:
            continue
        cols = wide_columns or _front_columns(single_n)
        for kg in range(1, SPLIT_K_PARTIAL_ROW_BYTES // (n * FLOAT_BYTES) + 1):
            group_k = k // kg
            if k % kg or group_k % align_k:
                continue
            # Each E8M0 scale describes 32 data elements on K.
            k_bytes = dtype_bytes * group_k + (
                group_k // MX_GROUP_ELEMENTS if mx else 0
            )
            candidates.append(
                _KnCandidate(
                    ng,
                    kg,
                    m_tiles * (n // cols) * kg,
                    m_tiles,
                    valid_rows * k_bytes,
                    cols * k_bytes,
                    valid_rows * cols * FLOAT_BYTES,
                    tile_rows * cols * group_k // TILING_MACS_PER_BYTE,
                    tile_rows * group_k * dtype_bytes <= FRONT_RESIDENT_BYTES,
                    group_k % 256 == 0,
                    tile_rows,
                    cols * group_k * dtype_bytes <= (64 if mx else 128) * 1024,
                    cols,
                )
            )
    return candidates


@_lru_cache(maxsize=8192)
def _front_tiling(
    n_size,
    k_size,
    m_size,
    dtype_bytes,
    mx,
    cores,
    vector_cores=None,
    wide_n=False,
    k_groups=None,
):
    """Select the N/K groups, physical M extent and resident B policy together."""
    if vector_cores is None:
        vector_cores = cores
    if min(n_size, k_size, m_size, cores, vector_cores) <= 0 or dtype_bytes != 1:
        return None
    partial_bytes = _ceil_div(m_size, vector_cores) * n_size * FLOAT_BYTES
    best = None
    selected = None
    for c in _front_candidates(n_size, k_size, m_size, dtype_bytes, mx, wide_n):
        groups = c.n_groups * c.k_groups
        if groups > cores or (k_groups is not None and c.k_groups != k_groups):
            continue
        waves = _ceil_div(c.tasks, cores)
        a_loads = waves
        if c.resident and (c.k_groups == 1 or cores % groups == 0):
            # Cyclic assignment preserves K group. Only a change of M tile
            # requires a new resident activation and its scales.
            a_loads = min(waves, c.m_tiles)
        row_tasks = c.tasks // c.m_tiles
        reuse_b = c.b_fits and cores % row_tasks == 0 and waves > 1
        b_loads = 1 if reuse_b else waves
        load = a_loads * c.a_bytes + b_loads * c.b_bytes
        cube = max(load, waves * c.mac_cost) + waves * c.fix_bytes
        merge = (c.k_groups - 1) * partial_bytes
        score = (cube + merge, load, c.k_groups, not c.aligned, -c.tile_rows, -groups)
        if best is None or score < best:
            best = score
            tiling = (n_size // c.n_groups, c.k_groups)
            if c.columns != _front_columns(tiling[0]):
                tiling += (c.columns,)
            selected = tiling, c.tile_rows, reuse_b
    return selected


def _front_candidates(n, k, m, dtype_bytes, mx, wide_n=False):
    rows = _projection_tile_rows(m)
    choices = (rows, 128) if m % 128 == 0 else (rows,)
    for tile_rows in choices:
        yield from _kn_candidates(n, k, m, dtype_bytes, mx, tile_rows)
        if wide_n:
            # A K128 FP8 panel at N256 exactly fills the two L0B slots.
            for columns in (192, 256):
                yield from _kn_candidates(n, k, m, dtype_bytes, mx, tile_rows, columns)


def _qb_candidates(width, reduction, mx):
    # Limit split-K groups so one row of FP32 partials fits the reduction workspace.
    alignment = 256 if mx else PROJECTION_REDUCTION
    max_groups = min(
        SPLIT_K_PARTIAL_ROW_BYTES // (width * FLOAT_BYTES), reduction // alignment
    )
    for columns in (32, 64, 96, 128):
        if width % columns:
            continue
        yield columns, 1
        for groups in range(2, max_groups + 1):
            if reduction % (groups * alignment) == 0:
                yield columns, groups


def _qb_tiling(tokens, width, reduction, mx, cores):
    tiles = (tokens + PROJECTION_ROWS - 1) // PROJECTION_ROWS
    if tiles * (width // PROJECTION_COLUMNS) >= cores:
        return PROJECTION_COLUMNS, 1
    rows = min(tokens, PROJECTION_ROWS)
    rows_per_vector = (tokens + cores - 1) // cores
    best = None
    for columns, groups in _qb_candidates(width, reduction, mx):
        tasks = tiles * (width // columns) * groups
        waves = (tasks + cores - 1) // cores
        k = reduction // groups
        load_bytes = k * (rows + columns)
        fix_bytes = rows * columns * FLOAT_BYTES
        mac_bytes = rows * columns * k // TILING_MACS_PER_BYTE
        merge_bytes = rows_per_vector * (groups - 1) * width * FLOAT_BYTES
        # Populate all available cores when legal. Among such candidates account for
        # tail waves, repeated activation loads, FIX stores and Vector partial reduction.
        cost = waves * (max(load_bytes, mac_bytes) + fix_bytes) + merge_bytes
        score = (-min(tasks, cores), cost, groups, -columns)
        if best is None or score < best:
            best = score
            tiling = columns, groups
    return tiling


def _projection_tile_rows(tokens, parallel_groups=1, cores=1):
    # Fuse adjacent M16 tiles when at least one wave of independent groups remains.
    # Short tails and shapes with few heads retain the finer scheduling granularity.
    padded = (tokens + PROJECTION_ROWS - 1) // PROJECTION_ROWS * PROJECTION_ROWS
    for rows in (64, 32):
        blocks = (tokens + rows - 1) // rows
        if blocks * rows == padded and blocks * parallel_groups >= cores:
            return rows
    return PROJECTION_ROWS


def _coarsen_qa_columns(width, reduction, tokens, cores, choice, wide_prefill=False):
    """Reuse streamed X and its E8M0 scales across wider QA tiles."""
    tiling, rows, keep_b = choice
    fixed_tiling = rows != 128 or tiling[1] != 1 or keep_b
    if fixed_tiling or tokens % rows or reduction % 256:
        return choice
    old = _Projection(width, reduction, 1, False, tiling, front_kn=True, tile_rows=rows)
    if old.resident_a or (
        old.columns != 96 and not (wide_prefill and old.columns == 128)
    ):
        return choice
    m_tiles = tokens // rows
    old_tasks = m_tiles * (width // old.columns)
    old_columns_per_core = old.columns * _ceil_div(old_tasks, cores)
    scale_k = reduction // MX_GROUP_ELEMENTS
    # N192 can fill every wave when N256 leaves an uneven last wave.
    column_choices = (256, 192) if old.columns == 128 else (192,)
    for columns in column_choices:
        if width % columns:
            continue
        tasks = m_tiles * (width // columns)
        uneven_wave = tasks < cores or (old.columns == 128 and tasks % cores)
        if uneven_wave or columns * _ceil_div(tasks, cores) > old_columns_per_core:
            continue
        wide_tiling = (columns, 1, columns)
        new = _Projection(
            width, reduction, 1, False, wide_tiling, front_kn=True, tile_rows=rows
        )
        # Bound the reduction in K DMA grain as the tile gets wider.
        if old.load_k > 2 * new.load_k:
            continue
        # ND E8M0 weights can pad K/32 to 16; this also bounds the NZ carrier.
        l1_bytes = 2 * (rows + columns) * new.load_k
        l1_bytes += rows * scale_k + _ceil_div(scale_k, 16) * 16 * columns
        inputs_fit = (
            l1_bytes <= ARCH92_L1_BYTES
            and 2 * rows * new.panel_k <= ARCH92_L0A_BYTES
            and 2 * columns * new.panel_k <= ARCH92_L0B_BYTES
        )
        if inputs_fit and rows * columns * FLOAT_BYTES <= ARCH92_L0C_BYTES:
            choice = (wide_tiling, rows, False)
            break
    return choice


def _hif_wide_qa(width, reduction, tokens, cores, tiling, rows):
    """Coarsen streamed QA without adding K partials or work on the busiest pair."""
    groups = tiling[1]
    if (
        rows not in (64, 128)
        or reduction % (groups * PROJECTION_REDUCTION)
        or HIF_QR_PREPASS_ROWS * width * groups * FLOAT_BYTES
        > HIF_QR_PREPASS_PARTIAL_BYTES
    ):
        return tiling, rows
    old = _Projection(width, reduction, 2, True, tiling, front_kn=True, tile_rows=rows)
    columns = 2 * old.columns
    if old.resident_a or width % columns:
        return tiling, rows
    # The previous QA schedule combines 512-row owner periods only if every
    # worker gets equal work. Check both a full new prepass and its last chunk.
    owner_tasks = HIF_PREFILL_WINDOW_ROWS // rows * old.front_tasks_per_m
    common_rows = _math.gcd(tokens, HIF_QR_PREPASS_ROWS)
    wide_rows = HIF_QR_WIDE_TILE_ROWS
    wide_tasks = common_rows // wide_rows * (width // columns) * groups
    uneven_owners = HIF_PREFILL_WINDOW_ROWS % cores or owner_tasks % cores
    if uneven_owners or common_rows % wide_rows or wide_tasks % cores:
        return tiling, rows
    candidate = (columns, groups, columns)
    wide = _Projection(
        width, reduction, 2, True, candidate, front_kn=True, tile_rows=wide_rows
    )
    input_overflow = (
        2 * (wide_rows + columns) * wide.load_k > ARCH92_L1_BYTES
        or 2 * wide_rows * wide.panel_k > ARCH92_L0A_BYTES
        or 2 * columns * wide.panel_k > ARCH92_L0B_BYTES
    )
    if (
        input_overflow
        or wide_rows * columns * FLOAT_BYTES > ARCH92_L0C_BYTES
        or old.load_k > 2 * wide.load_k
    ):
        return tiling, rows
    return candidate, wide_rows


def _staged_qb_rows(tokens, width, reduction, weight_mode, cores, qb):
    # Coarsen only complete M128 windows; MM4 retains its independent M16 grid.
    # The selected M is part of the schedule key, including its quota-dependent guard.
    if tokens != 128 or qb[0] == 0:
        return PROJECTION_ROWS
    columns = _front_columns(qb[0])
    group_k = reduction // qb[1]
    panel_k = _math.gcd(PROJECTION_REDUCTION, group_k)
    rows = 2 * PROJECTION_ROWS
    old_tasks = tokens // PROJECTION_ROWS * (width // columns) * qb[1]
    tasks = tokens // rows * (width // columns) * qb[1]
    old_peak = PROJECTION_ROWS * _ceil_div(old_tasks, cores)
    if 4 * tasks < 3 * cores or rows * _ceil_div(tasks, cores) > old_peak:
        return PROJECTION_ROWS
    scale_bytes = (
        (rows + columns) * (group_k // MX_GROUP_ELEMENTS) if weight_mode == 1 else 0
    )
    l0_overflow = (
        2 * rows * panel_k > ARCH92_L0A_BYTES
        or 2 * columns * panel_k > ARCH92_L0B_BYTES
        or rows * columns * FLOAT_BYTES > ARCH92_L0C_BYTES
    )
    if l0_overflow or 2 * (rows + columns) * panel_k + scale_bytes > ARCH92_L1_BYTES:
        return PROJECTION_ROWS
    return rows


@_lru_cache(maxsize=8192)
def _prefill_head_reuse(tokens, heads, dn, dr, reduction, cores):
    """Admit head-major reuse only when the same group reads less GM data.

    This is a request-volume guard, not a latency score. Both layouts have
    identical M128 tasks; count the real contiguous ownership intervals.
    Retain the original streaming-B/prefix budget as a conservative admission
    rule. Full-WQB allocation can improve admitted plans but must not expand
    this domain; these legacy bytes do not report the optimized path's reads.
    """
    rows, inner = 128, 64
    if tokens < 2 * rows or tokens % rows:
        return False
    row_tiles = tokens // rows
    width = dn + dr
    panel = 256 if reduction % 256 == 0 else PROJECTION_REDUCTION
    groups = reduction // MX_GROUP_ELEMENTS
    # ND scale storage can pad K groups to an NZ row. This conservative cache
    # count also covers the packed NZ carrier (identical for L>=1024).
    l1 = 2 * (rows + width) * panel + rows * groups + width * _ceil_div(groups, 16) * 16
    l1 += (inner + KV_ELEMENTS) * dn * BF16_BYTES
    if l1 > ARCH92_L1_BYTES:
        return False
    cached = min(reduction // panel, (ARCH92_L1_BYTES - l1) // (width * panel))
    resident_mm3 = rows * reduction + 2 * width * panel + (rows + width) * groups
    keep_wkb = resident_mm3 + (inner + KV_ELEMENTS) * dn * BF16_BYTES <= ARCH92_L1_BYTES
    reuse_slots = not keep_wkb and width * panel >= 64 * KV_ELEMENTS * BF16_BYTES
    slabs = dn // 64
    if keep_wkb or (reuse_slots and dn == 192):
        loaded_slabs = slabs
    elif reuse_slots:
        loaded_slabs = 2 + (slabs - 2) * (rows // inner)
    else:
        loaded_slabs = slabs * (rows // inner)
    old_task_bytes = (
        width * reduction
        + width * groups
        + loaded_slabs * 64 * KV_ELEMENTS * BF16_BYTES
    )
    qr_row_bytes = reduction + groups + 4 * dr
    new_task_bytes = width * (reduction - cached * panel) + rows * qr_row_bytes
    new_head_bytes = (
        width * cached * panel + width * groups + dn * KV_ELEMENTS * BF16_BYTES
    )
    tasks = heads * row_tiles
    # Head-major reuse is considered only when every core owns work.
    if tasks < cores:
        return False
    old_total = new_total = old_peak = new_peak = 0
    for worker in range(cores):
        begin, end = tasks * worker // cores, tasks * (worker + 1) // cores
        count = end - begin
        old_row_visits = _ceil_div(end, heads) - begin // heads
        new_head_visits = _ceil_div(end, row_tiles) - begin // row_tiles
        old_bytes = count * old_task_bytes + old_row_visits * rows * qr_row_bytes
        new_bytes = count * new_task_bytes + new_head_visits * new_head_bytes
        old_total += old_bytes
        new_total += new_bytes
        old_peak = max(old_peak, old_bytes)
        new_peak = max(new_peak, new_bytes)
    return new_total < old_total and new_peak <= old_peak


@_lru_cache(maxsize=256)
def _schedule(
    tokens,
    dim,
    q_lora,
    heads,
    dn,
    dr,
    weight_mode,
    cores,
    split_m,
    qkv_mode=0,
    weight_is_nz=False,
):
    total_tokens = tokens
    window = _split_n_window(tokens, weight_mode, dn, heads, qkv_mode)
    if split_m:
        # Select the largest band that still fills a complete wave of MIX pairs.
        rows = next((n for n in (128, 64) if tokens >= n * cores), SPLIT_M_TILE_ROWS)
        qa_cols = PROJECTION_COLUMNS if rows == SPLIT_M_TILE_ROWS else 256
        kv_cols = (
            PROJECTION_COLUMNS if rows == SPLIT_M_TILE_ROWS else (192 if dr else 256)
        )
        schedule = (
            (qa_cols, 1),
            (kv_cols, 1),
            (0, 1),
            KV_ELEMENTS,
            (rows,) * 3,
            (False, False),
            0,
            window,
            tokens <= rows * cores,
        )
        return schedule
    mx = weight_mode == WQrQuantMode.A8W8_MXFP8.value
    single_window = tokens <= window
    remainder = tokens % window if not single_window else 0
    tokens = _projection_search_rows(total_tokens, weight_mode, dn, heads, window)
    tiles = (tokens + PROJECTION_ROWS - 1) // PROJECTION_ROWS
    head_tasks = tiles * heads
    # FillMatmul1Tiling and FillMatmul2Tiling search independently with stepBatchSize.
    qa_vectors = 1 if not mx and tokens <= HIF_QR_RESIDENT_ROWS else cores
    full_prefill = dn == 192 and tokens == FEW_HEAD_WINDOW_ROWS and not remainder
    qa_choice = _front_tiling(
        q_lora, dim, tokens, 1, mx, cores, qa_vectors, wide_n=full_prefill
    )
    kva_choice = _front_tiling(KV_ELEMENTS + dr, dim, tokens, 1, mx, cores)
    if qa_choice is None or kva_choice is None:
        raise ValueError("No legal arch92 KN schedule for QA/KVA projections")
    if not mx and window == HIF_PREFILL_WINDOW_ROWS:
        # Search QA on the actual M extent, while preserving the FP32 split-K reduction order.
        qa_choice = _front_tiling(
            q_lora, dim, window, 1, False, cores, qa_vectors, k_groups=qa_choice[0][1]
        )
    if mx and not remainder:
        # Keep the selected M/K schedule and all subsequent stages unchanged.
        qa_choice = _coarsen_qa_columns(q_lora, dim, tokens, cores, qa_choice)
    # Either weight mode can finish MM3 and MM4 in one decode wave. A
    # 3/4-full wave keeps the BF16 NoPE handoff on chip at 64 heads / 80 cores.
    near_full_head_wave = 4 * heads >= 3 * cores
    decode_wave = tiles == 1 and near_full_head_wave
    whole_heads = (
        head_tasks >= cores
        or decode_wave
        or (full_prefill and 4 * head_tasks >= 3 * cores)
    )
    qb = (
        (0, 1)
        if whole_heads
        else _qb_tiling(tokens, heads * (dn + dr), q_lora, mx, cores)
    )
    qa, qa_rows, qa_keep_b = qa_choice
    kva, kva_rows, kva_keep_b = kva_choice
    # At three quarters of a wave, doubling M can replace two head tiles
    # on the busiest core with one and avoid rereading the same WQB and WKB.
    coarsen_head_wave = (mx or dn == 192) and near_full_head_wave
    head_quota = min(heads, cores) if coarsen_head_wave else cores
    head_rows = (
        _projection_tile_rows(tokens, heads, head_quota)
        if whole_heads
        else PROJECTION_ROWS
    )
    mx_prefill = mx and window >= 256 and heads >= 64
    if mx_prefill and tokens % 128 == 0 and whole_heads:
        tasks = tokens // 128 * heads
        # Compare with the old sequence of complete 128-row windows, rather
        # than a newly searched M64 layout that would double weight rereads.
        old_rows = _projection_tile_rows(128, heads, head_quota)
        if heads >= head_quota:
            old_rows = 128
        old_peak = tokens // 128 * old_rows * _ceil_div(128 // old_rows * heads, cores)
        if tasks >= cores and 128 * _ceil_div(tasks, cores) <= old_peak:
            head_rows = 128
    hif_dn192 = not mx and dn == 192
    full_m128 = tokens == 128 or (hif_dn192 and tokens > 128 - PROJECTION_ROWS)
    if full_m128 and whole_heads and heads >= head_quota:
        # One MM3 M128 reuses WQB across the two M64 MM4 consumers.
        head_rows = 128
    # Limit the new Dn128 case to the complete original T1024 input;
    # larger inputs that happen to use 1024-row windows keep their schedule.
    compact_head_prefill = (
        total_tokens == FEW_HEAD_WINDOW_ROWS and dn == 128 and heads <= 32
    )
    if (full_prefill or compact_head_prefill) and whole_heads:
        # A larger tile can read WQB/WKB once for two former tiles. Compare
        # the busiest core, since an extra partial wave can erase that saving.
        busiest_rows = head_rows * _ceil_div(tokens // head_rows * heads, cores)
        for rows in (128, 64, 32):
            if rows <= head_rows:
                break
            tasks = tokens // rows * heads
            if (
                4 * tasks >= 3 * cores
                and rows * _ceil_div(tasks, cores) <= busiest_rows
            ):
                head_rows = rows
                break
    head_tasks = ((tokens + head_rows - 1) // head_rows) * heads
    wkb_columns = KV_ELEMENTS
    if not whole_heads:
        while head_tasks * (KV_ELEMENTS // wkb_columns) < cores and wkb_columns > 16:
            wkb_columns //= 2
    tail_rows = 0
    if remainder:
        compact_rows = _ceil_div(remainder, PROJECTION_ROWS) * PROJECTION_ROWS
        pad_tail = hif_dn192 or (mx and heads < cores)
        if head_rows == 128 and compact_rows == 48 and pad_tail:
            # The old M64 path covered this tail with one tile. M48 has no
            # compact kernel, so retain that M64 instead of padding to M128.
            compact_rows = 64
        if compact_rows in (16, 32, 64) and compact_rows < max(
            qa_rows, kva_rows, head_rows
        ):
            tail_rows = compact_rows
    tile_rows = (qa_rows, kva_rows, head_rows)
    if not whole_heads and not remainder:
        qb_rows = _staged_qb_rows(
            tokens, heads * (dn + dr), q_lora, weight_mode, cores, qb
        )
        if qb_rows != PROJECTION_ROWS:
            tile_rows += (qb_rows,)
    keep = (qa_keep_b, kva_keep_b)
    if mx_prefill and head_rows == 128:
        reuse = _prefill_head_reuse(
            min(total_tokens, window), heads, dn, dr, q_lora, cores
        )
        if remainder:
            reuse = reuse and _prefill_head_reuse(
                remainder, heads, dn, dr, q_lora, cores
            )
        keep += (reuse,)
    next_window = 2 * window
    mx_nz_window = (
        mx and qkv_mode == 2 and weight_is_nz and window == MX_PREFILL_WINDOW_ROWS
    )
    paired_windows = mx_nz_window and total_tokens % next_window == 0
    aligned_heads = (
        paired_windows and heads >= 64 and heads % cores == 0 and whole_heads
    )
    if aligned_heads and head_rows == 128 and cores % (next_window // head_rows) == 0:
        # Both halves contain whole M128 tiles. Head-major owners keep their
        # weights for both halves, while row-major owners share each QR/scale
        # and RoPE tile across twice as many heads.
        window = next_window
        single_window = total_tokens == window
    wide_qa_mode = mx and (
        qkv_mode == 2 or (qkv_mode == 0 and (dim, q_lora, dn, dr) in MX_PREFILL_SHAPES)
    )
    wide_qa_window = wide_qa_mode and weight_is_nz and not remainder
    if wide_qa_window and window >= MX_PREFILL_WINDOW_ROWS and heads >= 64:
        # Use the combined window to check that wider QA tiles still fill every wave.
        qa, _, _ = _coarsen_qa_columns(
            q_lora, dim, min(total_tokens, window), cores, qa_choice, wide_prefill=True
        )
    hif_window = (
        not mx
        and qkv_mode == 3
        and next_window in (HIF_PREFILL_WINDOW_ROWS, HIF_HEAD_WINDOW_ROWS)
    )
    hif_nz_heads = hif_window and weight_is_nz and heads >= 64 and dn in (128, 192)
    full_head_tiles = (
        hif_nz_heads and head_rows == 128 and whole_heads and heads % cores == 0
    )
    merge_windows = (
        full_head_tiles
        and total_tokens >= 2 * next_window
        and total_tokens % next_window == 0
    )
    if (
        merge_windows
        and next_window * qa[1] * q_lora * FLOAT_BYTES <= HIF_QR_PREPASS_PARTIAL_BYTES
        and qa[1] * q_lora * FLOAT_BYTES <= heads * (KV_ELEMENTS + dr)
    ):
        # D192/L2048 uses row-major owners. With at least one worker per M128,
        # a worker can consume twice as many heads per QR and RoPE tile load.
        reuse_head_inputs = (
            dn == 192 and q_lora == 2048 and cores >= next_window // head_rows
        )
        if dn == 128:
            # The head-major route keeps full WQB and WKB resident across M tiles.
            panel_k = 256 if q_lora % 256 == 0 else PROJECTION_REDUCTION
            base, wqb = _full_wqb_l1_bytes(
                head_rows, dn + dr, q_lora, panel_k, 64, dn, True, mx=False
            )
            reuse_head_inputs = base + wqb <= ARCH92_L1_BYTES
        qa_tasks = (window // qa_rows) * (q_lora // _front_columns(qa[0])) * qa[1]
        if reuse_head_inputs and qa_tasks % cores == 0:
            # Merge complete owner periods, retaining a multi-window global QR
            # prepass and keeping each full sequence of K partials in one view.
            window = next_window
    hif_nz_prefill = not mx and weight_is_nz and qkv_mode == 3 and heads >= 64
    multi_window = (
        hif_nz_prefill and not single_window and window >= HIF_PREFILL_WINDOW_ROWS
    )
    full_qa_tiles = multi_window and whole_heads and head_rows == 128 and not qa_keep_b
    if (
        full_qa_tiles
        and total_tokens % window == 0
        and qa[1] * q_lora * FLOAT_BYTES <= heads * (KV_ELEMENTS + dr)
    ):
        qa, qa_rows = _hif_wide_qa(q_lora, dim, total_tokens, cores, qa, qa_rows)
        tile_rows = (qa_rows, *tile_rows[1:])
    schedule = (
        qa,
        kva,
        qb,
        wkb_columns,
        tile_rows,
        keep,
        tail_rows,
        window,
        single_window,
    )
    return schedule


# Additional MIX64 precision profiles. Keep the original CKV grouping.
# T, dim, q_lora, heads, Dn, qkv_mode, NZ weight, cache_mode, rope_mode, return_qr
_MX_KR_K4_PROFILES = {
    (1408, 6144, 640, 102, 192, 0, False, 0, 1, True),
    (1584, 3072, 640, 60, 128, 1, False, 0, 1, True),
    (13176, 2816, 1024, 2, 128, 1, True, 0, 2, False),
    (14655, 4096, 1536, 16, 128, 1, False, 0, 2, False),
    (14784, 1536, 1024, 64, 128, 0, False, 0, 2, False),
    (29952, 7168, 1536, 96, 192, 1, False, 0, 2, False),
    (47364, 7168, 1536, 36, 128, 1, False, 0, 2, False),
    (71680, 4096, 2048, 64, 192, 1, False, 0, 2, False),
    (94248, 7168, 1536, 4, 128, 0, False, 0, 2, True),
    (98292, 3072, 1024, 32, 192, 1, False, 0, 2, False),
    (98304, 4096, 2048, 64, 192, 1, True, 0, 2, False),
    (192000, 4608, 1536, 4, 192, 0, False, 1, 2, False),
    (222528, 3840, 640, 4, 192, 0, False, 0, 1, False),
    (712866, 2304, 1024, 1, 192, 1, False, 0, 2, False),
    (974848, 7168, 1024, 2, 192, 1, True, 0, 2, False),
    (1572864, 2304, 2048, 1, 192, 0, False, 1, 2, False),
}


def _program_parameters(
    T,
    dim,
    q_lora,
    N,
    Dn,
    Dr,
    w_qr_quant_mode,
    qkv_quant_mode,
    weight_is_nz,
    cache_mode,
    rope_mode,
    cores,
    return_qr=False,
    arch="dav-9201",
    padded_cache=False,
):
    if w_qr_quant_mode == HIF4_MODE:
        full_windows = T % HIF4_PREFILL_ROWS == 0
        reuse = (
            "all"
            if cores == HIF4_PREFILL_CORES and full_windows and qkv_quant_mode == 0
            else "off"
        )
        schedule = _hif4_schedule(
            T,
            dim,
            q_lora,
            N,
            Dn,
            Dr,
            HIF4_MODE,
            cores,
            False,
            _Hif4Policy(reuse),
            nz=weight_is_nz,
        )
        window_rows = schedule[-2]
        qr_rows = T if return_qr else min(T, window_rows)
        parameters = (
            dim,
            q_lora,
            N,
            Dn,
            Dr,
            HIF4_MODE,
            qkv_quant_mode,
            weight_is_nz,
            cache_mode,
            rope_mode,
            schedule,
            False,
            QR_SINGLE_WINDOW,
            reuse,
            T,
            qr_rows,
        )
    else:
        split_m = _use_split_m(T, dim, N, w_qr_quant_mode)
        schedule = _schedule(
            T,
            dim,
            q_lora,
            N,
            Dn,
            Dr,
            w_qr_quant_mode,
            cores,
            split_m,
            qkv_quant_mode,
            weight_is_nz,
        )
        if arch == "dav-9201":
            schedule = _mx_kr_schedule(
                schedule,
                dim,
                Dr,
                (w_qr_quant_mode, qkv_quant_mode, rope_mode),
                cores,
                split_m,
            )
            # Experimental MIX64 NZ profile: 4 x 14 K256 partials replace 56 K64
            # partials. Keep the CKV grouping and the existing FP32 row width.
            if (
                (T, dim, q_lora, N, Dn, Dr) == (48384, 3584, 1024, 106, 128, 64)
                and weight_is_nz
                and cache_mode == 0
                and not return_qr
                and schedule[1] == (64, 1, 64, 56, 1)
            ):
                schedule = (schedule[0], (*schedule[1][:4], 4), *schedule[2:])
            elif (
                cores == 64
                and not split_m
                and w_qr_quant_mode == 1
                and Dr == VECTOR_FLOAT_ELEMENTS
                and (
                    T,
                    dim,
                    q_lora,
                    N,
                    Dn,
                    qkv_quant_mode,
                    weight_is_nz,
                    cache_mode,
                    rope_mode,
                    return_qr,
                )
                in _MX_KR_K4_PROFILES
            ):
                # Four independent K256 routes, one FP32 partial per panel.
                kva = (Dr, schedule[1][1], Dr, 4 * (dim // MX_KR_LOAD_K), 4)
                schedule = (schedule[0], kva, *schedule[2:])
            elif (
                cores == 64
                and not split_m
                and not weight_is_nz
                and not return_qr
                and (T, dim, q_lora, N, Dn, Dr) == (55728, 4096, 1536, 29, 192, 64)
                and (w_qr_quant_mode, qkv_quant_mode, cache_mode, rope_mode)
                == (2, 0, 1, 2)
                and schedule[1] == (96, 2)
            ):
                # Isolate the four HiF8 products sharing an alignment exponent.
                # CKV keeps both K groups, KR emits two groups of four routes.
                schedule = (schedule[0], (Dr, 2, Dr, 8, 4), *schedule[2:])
            elif (
                padded_cache
                and cores == 64
                and not split_m
                and weight_is_nz
                and return_qr
                and (T, dim, q_lora, N, Dn, Dr) == (448, 4096, 2048, 93, 128, 64)
                and (w_qr_quant_mode, qkv_quant_mode, cache_mode, rope_mode)
                == (1, 0, 0, 2)
                and schedule[1] == (96, 4)
            ):
                # Key the two CKV magnitude routes separately from contiguous decode.
                schedule = (schedule[0], (96, 4, 96, 2), *schedule[2:])
        hif_profile = _hif_profile(T, w_qr_quant_mode, Dn, cores, schedule)
        prefill_cache = _prefill_cache(
            T, w_qr_quant_mode, qkv_quant_mode, Dr, rope_mode
        )
        parameters = (
            dim,
            q_lora,
            N,
            Dn,
            Dr,
            w_qr_quant_mode,
            qkv_quant_mode,
            weight_is_nz,
            cache_mode,
            rope_mode,
            schedule,
            split_m,
            hif_profile,
            prefill_cache,
        )
        # Key the full MIX64 wave separately from shorter inputs sharing its window.
        if (
            (T, dim, q_lora, Dn, Dr, cores) == (128, 6144, 2048, 192, 64, 64)
            and N in (2, 4)
            and (w_qr_quant_mode, qkv_quant_mode, cache_mode, rope_mode) == (2, 0, 0, 1)
            and weight_is_nz
            and not return_qr
        ):
            parameters += (T,)
    return parameters


def _cores(device, core_num=None):
    return _core_config(device, core_num)[0]


def _core_config(device, core_num):
    stream = _torch.npu.current_stream(device)
    info = dsl.get_platform_info(stream=stream)
    if not info.available or info.npu_arch not in ("dav-9201", "dav-9202"):
        raise ValueError(
            f"quant_mla_prolog arch92 requires an Ascend960 execution stream, got {info.npu_arch!r}"
        )
    cube_limit, vector_limit = validate_stream_core_quota(device)
    available = min(info.cube_core_num, cube_limit, info.vector_core_num, vector_limit)
    if available <= 0:
        raise ValueError("current Stream has no available MIX cores")
    if core_num is not None:
        validate_requested_core_num(core_num, available)
        available = core_num
    return available, info.npu_arch


def execute_async(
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
    w_qr_quant_mode,
    qkv_quant_mode,
    *,
    quant_scale_kv=None,
    rope_sin=None,
    rope_cos=None,
    norm_eps=1e-5,
    cache_mode=0,
    qr_scale=1.0,
    kvr_scale=1.0,
    rope_mode=1,
    return_qr=False,
    core_num=None,
    functional=False,
):
    if w_qr_quant_mode == HIF4_MODE:
        return _hif4_execute_async(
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
            w_qr_quant_mode,
            qkv_quant_mode,
            quant_scale_kv=quant_scale_kv,
            rope_sin=rope_sin,
            rope_cos=rope_cos,
            norm_eps=norm_eps,
            cache_mode=cache_mode,
            qr_scale=qr_scale,
            kvr_scale=kvr_scale,
            rope_mode=rope_mode,
            return_qr=return_qr,
            core_num=core_num,
            functional=functional,
        )
    T, dim, q_lora, N, Dn, Dr, weight_is_nz = validate_inputs(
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
        quant_scale_kv=quant_scale_kv,
        rope_sin=rope_sin,
        rope_cos=rope_cos,
        norm_eps=norm_eps,
        w_qr_quant_mode=w_qr_quant_mode,
        qkv_quant_mode=qkv_quant_mode,
        cache_mode=cache_mode,
        qr_scale=qr_scale,
        kvr_scale=kvr_scale,
        rope_mode=rope_mode,
        return_qr=return_qr,
    )

    def empty(shape, dtype):
        return _torch.empty(shape, dtype=dtype, device=x.device)

    output_specs = make_output_specs(
        T, N, q_lora, Dr, w_qr_quant_mode, qkv_quant_mode, return_qr
    )
    q_dtype, qr_dtype, descale_qr_dtype = (output_specs[slot][1] for slot in (0, 2, 3))
    # A functional cache clone can discard the original page padding.
    padded_cache = (
        kv_cache.shape == (13574, 128, 1, 576) and kv_cache.stride(0) == 147456
    )
    if functional:
        kv_cache = kv_cache.clone()
    if T == 0:
        outputs = tuple(empty(shape, dtype) for shape, dtype in output_specs)
        return (*outputs, kv_cache) if functional else outputs
    selected_core_num, arch = _core_config(x.device, core_num)
    parameters = _program_parameters(
        T,
        dim,
        q_lora,
        N,
        Dn,
        Dr,
        w_qr_quant_mode,
        qkv_quant_mode,
        weight_is_nz,
        cache_mode,
        rope_mode,
        selected_core_num,
        return_qr,
        arch=arch,
        padded_cache=padded_cache,
    )
    schedule, split_m, hif_profile, _ = parameters[10:14]
    window = selected_core_num * schedule[4][2] if split_m else schedule[-2]
    work_rows = min(T, window)
    resident_qr = hif_profile in (
        QR_UB_RESIDENT,
        QR_PARALLEL_RESIDENT,
        QR_PREFILL_RESIDENT,
    )
    qr_rows = T if return_qr else work_rows
    qa_groups = schedule[0][1]
    qb_columns, qb_groups = schedule[2]
    descale_x_view = (
        descale_x.view(T, dim // 64, 2) if w_qr_quant_mode == 1 else descale_x
    )
    x_view = x if w_qr_quant_mode == 1 else x.view(_torch.uint8)
    wqa_view, wqb_view, wkva_view = (
        (wqa, wqb, wkva)
        if w_qr_quant_mode == 1
        else tuple(weight.view(_torch.uint8) for weight in (wqa, wqb, wkva))
    )
    qa_width = qa_groups * q_lora
    kva_width = _kva_row_width(schedule[1], Dr)
    if hif_profile == QR_GLOBAL_PREPASS:
        # All QA partials have been reduced before the first KVA matmul.
        front = empty((work_rows * max(qa_width, kva_width),), _torch.float32)
        qa_matmul_fp32 = front[: work_rows * qa_width].view(work_rows, qa_width)
        kva_matmul_fp32 = front[: work_rows * kva_width].view(work_rows, kva_width)
    else:
        qa_matmul_fp32 = empty((work_rows, qa_width), _torch.float32)
        kva_matmul_fp32 = empty((work_rows, kva_width), _torch.float32)
    qr = empty((qr_rows, q_lora), qr_dtype)
    descale_qr = empty(
        (qr_rows, q_lora // MX_GROUP_ELEMENTS) if w_qr_quant_mode == 1 else (1,),
        descale_qr_dtype,
    )
    wqb_matmul_fp32 = (
        norm_weight_kva.view(1, KV_ELEMENTS)
        if qb_columns == 0
        else empty((work_rows, qb_groups * N * (Dn + Dr)), _torch.float32)
    )
    q_nope_bf16 = (
        wkb.view(-1, Dn)[:1]
        if _uses_head_waves(schedule)
        else empty((N * work_rows, Dn), _torch.bfloat16)
    )
    q = empty((N * T, KV_ELEMENTS + Dr), q_dtype)
    q_bf16 = q
    qa_norm_fp32 = qa_matmul_fp32
    if qkv_quant_mode == 2:
        # Whole-head quantization writes Q directly. Both unused BF16 slots
        # bind the same one-row view of WKB.
        q_bf16 = (
            q_nope_bf16
            if _local_q(qkv_quant_mode, schedule)
            else empty((N * work_rows, KV_ELEMENTS + Dr), _torch.bfloat16)
        )
    qr_summaries = norm_weight_kva.view(1, KV_ELEMENTS)
    packed_rows = _mx_packed_rows(schedule[1], Dr)
    if packed_rows and w_qr_quant_mode == 1:
        qr_summaries = empty((packed_rows, dim), _torch.uint8)
    if w_qr_quant_mode == 2:
        if hif_profile != QR_UB_RESIDENT:
            records = T
            if _use_worker_q_peaks(hif_profile, qkv_quant_mode, N, schedule):
                workers_in_windows = _ceil_div(T, window) * selected_core_num
                # Full HiF prefill windows use the same per-worker layout for QR and Q.
                records = (
                    workers_in_windows
                    if window >= HIF_PREFILL_WINDOW_ROWS
                    else max(T, workers_in_windows)
                )
            elif _summarize_hif_q(hif_profile, qkv_quant_mode, schedule):
                # The QR reduction and the subsequent MM4 summaries share storage.
                records = max(records, _ceil_div(T, 16) * N)
            qr_summaries = empty((records, MAXIMUM_PARTIAL_ELEMENTS), _torch.float32)
        qa_norm_fp32 = norm_weight_qa.view(1, q_lora)
        query_width = N * (KV_ELEMENTS + Dr)
        # Keep normalized QR at the high end and write finished Q windows from the
        # low end. For any completed prefix the remaining QR rows are disjoint
        # from all preceding Q writes, even when their row widths differ.
        shared = q.view(-1)
        if qkv_quant_mode == 3:
            shared_width = (
                max(query_width, 2 * q_lora) if not resident_qr else query_width
            )
            shared = empty((T * shared_width,), _torch.bfloat16)
            q_bf16 = shared[: T * query_width].view(N * T, KV_ELEMENTS + Dr)
        if not resident_qr:
            norm_elements = T * q_lora * 2
            if shared.numel() >= norm_elements:
                qa_norm_fp32 = (
                    shared[-norm_elements:].view(_torch.float32).view(T, q_lora)
                )
            else:
                qa_norm_fp32 = empty((T, q_lora), _torch.float32)
    descale_q = empty(
        (N * T, 1) if qkv_quant_mode == 2 else (1,) if qkv_quant_mode == 3 else (0,),
        _torch.float32,
    )
    norm_weight_qa_view = norm_weight_qa.view(1, q_lora)
    norm_weight_kva_view = norm_weight_kva.view(1, KV_ELEMENTS)
    kv_cache_bytes = kv_cache.view(_torch.uint8)
    if w_qr_quant_mode == WQrQuantMode.A8W8_MXFP8.value and weight_is_nz:
        descale_wqa, descale_wqb, descale_wkva = (
            mx_weight_descale_view(scale)
            for scale in (descale_wqa, descale_wqb, descale_wkva)
        )
    program = _program(parameters)
    bindings = dict(
        x=x_view,
        wqa=wqa_view,
        wqb=wqb_view,
        wkva=wkva_view,
        wkb=wkb,
        descale_x=descale_x_view,
        descale_wqa=descale_wqa,
        descale_wqb=descale_wqb,
        descale_wkva=descale_wkva,
        norm_weight_qa=norm_weight_qa_view,
        norm_weight_kva=norm_weight_kva_view,
        kv_cache=kv_cache_bytes,
        cache_index=cache_index,
        quant_scale_kv=quant_scale_kv
        if qkv_quant_mode in (2, 3)
        else norm_weight_kva_view,
        rope_sin=rope_sin if Dr and rope_mode else q_nope_bf16,
        rope_cos=rope_cos if Dr and rope_mode else q_nope_bf16,
        qa_matmul_fp32=qa_matmul_fp32,
        kva_matmul_fp32=kva_matmul_fp32,
        qa_norm_fp32=qa_norm_fp32,
        qr_summaries=qr_summaries,
        qr=qr,
        descale_qr=descale_qr,
        wqb_matmul_fp32=wqb_matmul_fp32,
        q_nope_bf16=q_nope_bf16,
        q_bf16=q_bf16,
        q=q,
        descale_q=descale_q if qkv_quant_mode in (2, 3) else q_bf16,
        norm_eps=norm_eps,
        qr_scale=qr_scale,
        kvr_scale=kvr_scale,
        core_num=selected_core_num,
    )
    program(*(bindings[name] for name, _ in _HOST_FIELDS[1:]))
    if qkv_quant_mode == 2:
        descale_q = descale_q.view(T, N, 1)
    outputs = (
        q.view(output_specs[0][0]),
        descale_q,
        qr if return_qr else empty(*output_specs[2]),
        descale_qr if return_qr else empty(*output_specs[3]),
    )
    return (*outputs, kv_cache) if functional else outputs


# Retain the registration owner across module reloads.
_LIBRARY = globals().get("_LIBRARY")
# Preserve bool through Torch dispatch for the shared input validators.
_TORCH_SCHEMA = (
    "quant_mla_prolog(Tensor x, Tensor wqa, Tensor wqb, Tensor wkva, Tensor wkb, "
    "Tensor descale_x, Tensor descale_wqa, Tensor descale_wqb, Tensor descale_wkva, "
    "Tensor norm_weight_qa, Tensor norm_weight_kva, Tensor(a!) kv_cache, Tensor cache_index, "
    "Scalar w_qr_quant_mode, Scalar qkv_quant_mode, *, "
    "Tensor? quant_scale_kv=None, Tensor? rope_sin=None, Tensor? rope_cos=None, "
    "Scalar norm_eps=1e-5, Scalar cache_mode=0, "
    "Scalar qr_scale=1., Scalar kvr_scale=1., Scalar rope_mode=1, bool return_qr=False) "
    "-> (Tensor, Tensor, Tensor, Tensor)"
)

_EXECUTION_SIGNATURE = _inspect.signature(execute_async)
_FAKE_SIGNATURE = _EXECUTION_SIGNATURE.replace(
    parameters=[
        parameter
        for parameter in _EXECUTION_SIGNATURE.parameters.values()
        if parameter.name not in ("core_num", "functional")
    ]
    + [
        _inspect.Parameter(
            "_graph_byte_scales", _inspect.Parameter.KEYWORD_ONLY, default=False
        )
    ]
)


def fake_outputs(*args, **attrs):
    bound = _FAKE_SIGNATURE.bind(*args, **attrs)
    bound.apply_defaults()
    values = bound.arguments
    graph_byte_scales = values.pop("_graph_byte_scales")
    dimensions = validate_inputs(
        **values, fake=True, graph_byte_scales=graph_byte_scales
    )
    specs = make_output_specs(
        dimensions.T,
        dimensions.N,
        dimensions.q_lora,
        dimensions.Dr,
        values["w_qr_quant_mode"],
        values["qkv_quant_mode"],
        values["return_qr"],
    )
    return tuple(values["x"].new_empty(shape, dtype=dtype) for shape, dtype in specs)


fake_outputs.__signature__ = _FAKE_SIGNATURE


@_wraps(execute_async, assigned=("__module__", "__annotations__"))
def execute_graph(*args, **attrs):
    """Run the shared execution contract with zero-copy graph scale carriers."""
    bound = _EXECUTION_SIGNATURE.bind(*args, **attrs)
    bound.apply_defaults()
    values = bound.arguments
    weight_mode = values["w_qr_quant_mode"]
    mx_scale_bytes = (
        type(weight_mode) is int and weight_mode == WQrQuantMode.A8W8_MXFP8.value
    )
    if mx_scale_bytes:
        names = ("descale_x", "descale_wqa", "descale_wqb", "descale_wkva")
        validate_mx_scale_dtypes(tuple(values[name] for name in names), _torch.uint8)
        for name in names:
            values[name] = values[name].view(_E8)
    outputs = execute_async(**values)
    if mx_scale_bytes:
        return (*outputs[:3], outputs[3].view(_torch.uint8), *outputs[4:])
    return outputs


def graph_fake(*args, **attrs):
    q, descale_q, qr, descale_qr = fake_outputs(*args, _graph_byte_scales=True, **attrs)
    weight_mode = args[13] if len(args) > 13 else attrs["w_qr_quant_mode"]
    if weight_mode == WQrQuantMode.A8W8_MXFP8.value:
        descale_qr = descale_qr.view(_torch.uint8)
    return q, descale_q, qr, descale_qr


def register_torch():
    global _LIBRARY
    registrations = (
        ("quant_mla_prolog", _TORCH_SCHEMA, execute_async, fake_outputs),
        (
            "_quant_mla_prolog_graph",
            _TORCH_SCHEMA.replace("quant_mla_prolog(", "_quant_mla_prolog_graph(", 1),
            execute_graph,
            graph_fake,
        ),
    )
    existing = getattr(
        _torch.ops.cannbotdsl_quant_mla_prolog_arch92, "quant_mla_prolog", None
    )
    if existing is not None:
        _validate_registered_torch_schemas(registrations)
        return
    _LIBRARY = _torch.library.Library("cannbotdsl_quant_mla_prolog_arch92", "FRAGMENT")
    for name, schema, implementation, fake in registrations:
        _LIBRARY.define(schema)
        _LIBRARY.impl(name, _with_torch_dfx(implementation), "PrivateUse1")
        _torch.library.register_fake("cannbotdsl_quant_mla_prolog_arch92::" + name)(
            _with_torch_dfx(fake)
        )


def _validate_registered_torch_schemas(registrations):
    for name, schema, _, _ in registrations:
        registered = getattr(_torch.ops.cannbotdsl_quant_mla_prolog_arch92, name, None)
        expected = _torch._C.parse_schema(
            "cannbotdsl_quant_mla_prolog_arch92::" + schema
        )
        if registered is None or str(registered.default._schema) != str(expected):
            raise RuntimeError(
                "quant_mla_prolog is already registered with another schema"
            )


if hasattr(_torch, "library"):
    register_torch()


def _is_graph_capturing(device):
    npu = _torch.npu
    if device.index is None or device.index == npu.current_device():
        return npu.is_current_stream_capturing()
    with npu.device(device):
        return npu.is_current_stream_capturing()


def quant_mla_prolog(
    x: _torch.Tensor,
    wqa: _torch.Tensor,
    wqb: _torch.Tensor,
    wkva: _torch.Tensor,
    wkb: _torch.Tensor,
    descale_x: _torch.Tensor,
    descale_wqa: _torch.Tensor,
    descale_wqb: _torch.Tensor,
    descale_wkva: _torch.Tensor,
    norm_weight_qa: _torch.Tensor,
    norm_weight_kva: _torch.Tensor,
    kv_cache: _torch.Tensor,
    cache_index: _torch.Tensor,
    w_qr_quant_mode: _Union[int, WQrQuantMode],
    qkv_quant_mode: _Union[int, QkvQuantMode],
    *,
    quant_scale_kv: _Optional[_torch.Tensor] = None,
    rope_sin: _Optional[_torch.Tensor] = None,
    rope_cos: _Optional[_torch.Tensor] = None,
    norm_eps: float = 1e-5,
    cache_mode: _Union[int, CacheMode] = CacheMode.PA_BSND,
    qr_scale: float = 1.0,
    kvr_scale: float = 1.0,
    rope_mode: _Union[int, RopeMode] = RopeMode.ROPE_INTERLEAVE_HALF,
    return_qr: bool = False,
) -> tuple[_torch.Tensor, _torch.Tensor, _torch.Tensor, _torch.Tensor]:
    validate_return_qr(return_qr, "INVALID_TYPE")
    validate_scalars(norm_eps, qr_scale, kvr_scale)
    w_qr_quant_mode = mode_value("w_qr_quant_mode", w_qr_quant_mode, WQrQuantMode)
    qkv_quant_mode = mode_value("qkv_quant_mode", qkv_quant_mode, QkvQuantMode)
    cache_mode = mode_value("cache_mode", cache_mode, CacheMode)
    rope_mode = mode_value("rope_mode", rope_mode, RopeMode)
    validate_modes(w_qr_quant_mode, qkv_quant_mode, cache_mode, rope_mode)
    graph_execution = _torch.compiler.is_compiling() or (
        isinstance(x, _torch.Tensor)
        and x.device.type in ("npu", "privateuseone")
        and (x.ndim != 2 or x.shape[0] != 0)
        and _is_graph_capturing(x.device)
    )
    graph_mx_scale = (
        graph_execution and w_qr_quant_mode == WQrQuantMode.A8W8_MXFP8.value
    )
    if graph_mx_scale:
        descales = (descale_x, descale_wqa, descale_wqb, descale_wkva)
        validate_mx_scale_dtypes(descales, _E8)
        descale_x, descale_wqa, descale_wqb, descale_wkva = (
            scale.view(_torch.uint8) for scale in descales
        )
    args = (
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
    )
    attrs = dict(
        quant_scale_kv=quant_scale_kv,
        rope_sin=rope_sin,
        rope_cos=rope_cos,
        norm_eps=norm_eps,
        w_qr_quant_mode=w_qr_quant_mode,
        qkv_quant_mode=qkv_quant_mode,
        cache_mode=cache_mode,
        qr_scale=qr_scale,
        kvr_scale=kvr_scale,
        rope_mode=rope_mode,
        return_qr=return_qr,
    )
    dispatch = (
        _torch.ops.cannbotdsl_quant_mla_prolog_arch92._quant_mla_prolog_graph.default
        if graph_execution
        else _torch.ops.cannbotdsl_quant_mla_prolog_arch92.quant_mla_prolog.default
    )
    result = dispatch(*args, **attrs)
    if graph_mx_scale:
        return result[0], result[1], result[2], result[3].view(_E8)
    return result


_NATIVE_SIGNATURE = _inspect.signature(quant_mla_prolog)
_NATIVE_MODE_TYPES = (
    ("w_qr_quant_mode", WQrQuantMode),
    ("qkv_quant_mode", QkvQuantMode),
    ("cache_mode", CacheMode),
    ("rope_mode", RopeMode),
)


@_wraps(quant_mla_prolog, assigned=("__module__", "__annotations__"))
def quant_mla_prolog_native(*args, **attrs):
    """Async entry with the shared public argument/default contract.

    Callers guarantee valid indices and a finite quant_scale_kv when used.
    The bound Tensor objects are forwarded unchanged to the shared program.
    """
    bound = _NATIVE_SIGNATURE.bind(*args, **attrs)
    bound.apply_defaults()
    for name, enum_type in _NATIVE_MODE_TYPES:
        bound.arguments[name] = mode_value(name, bound.arguments[name], enum_type)
    return execute_async(**bound.arguments)


for _entry in (quant_mla_prolog, quant_mla_prolog_native):
    _entry.WQrQuantMode = WQrQuantMode
    _entry.QkvQuantMode = QkvQuantMode
    _entry.CacheMode = CacheMode
    _entry.RopeMode = RopeMode


def make_output_specs(T, N, q_lora, Dr, w_qr_quant_mode, qkv_quant_mode, return_qr):
    q_dtype = (
        _torch.bfloat16
        if qkv_quant_mode in (0, 1)
        else _E4
        if qkv_quant_mode == 2
        else _torch.uint8
    )
    qr_dtype, descale_qr_dtype = (
        (_E4, _E8) if w_qr_quant_mode == 1 else (_torch.uint8, _torch.float32)
    )
    descale_q_shape = (
        (T, N, 1)
        if qkv_quant_mode == 2
        else (int(T != 0),)
        if qkv_quant_mode == 3
        else (0,)
    )
    qr_shape = descale_qr_shape = (0,)
    if return_qr:
        if w_qr_quant_mode == HIF4_MODE:
            qr_shape = (T, q_lora // HIF4_E1M2_VALUES_PER_BYTE)
            descale_qr_shape = (T, q_lora // HIF4_GROUP)
        else:
            qr_shape = (T, q_lora)
            descale_qr_shape = (
                (T, q_lora // MX_GROUP_ELEMENTS)
                if w_qr_quant_mode == 1
                else (int(T != 0),)
            )
    return (
        ((T, N, KV_ELEMENTS + Dr), q_dtype),
        (descale_q_shape, _torch.float32),
        (qr_shape, qr_dtype),
        (descale_qr_shape, descale_qr_dtype),
    )


def mx_weight_descale_view(scale):
    groups, outputs, pair = scale.shape
    # MX scale NZ has no padding here. DLPack retains the source storage while
    # exposing its physical bytes through an independent ND descriptor.
    raw = _from_dlpack(_to_dlpack(scale.view(_torch.uint8)))
    if (
        raw.data_ptr() != scale.data_ptr()
        or _torch_npu.get_npu_format(raw) not in LINEAR_NPU_FORMATS
    ):
        raise ValueError(
            "MX scale DLPack import must provide a zero-copy linear byte view"
        )
    scale.record_stream(_torch.npu.current_stream(scale.device))
    return raw.view(outputs // 16, groups, 16, pair)


# Performance regression and public smoke-test shapes at a 64-MIX quota.
# Keep source export independent of test assets and deduplicate by actual tiling.
# Fields in order: T, dim, q_lora, N, Dn, Dr, weight_mode, qkv_mode, NZ, cache_mode, rope_mode.
_NATIVE_PROFILES = (
    (512, 7168, 1536, 128, 128, 64, 1, 0, True, 0, 1),  # decode_mxfp8_quant_011
    (512, 6144, 2048, 128, 192, 64, 1, 0, True, 0, 1),  # decode_mxfp8_quant_030
    (1, 7168, 1536, 128, 128, 64, 1, 2, True, 0, 1),  # decode_mxfp8_quant_039
    (512, 7168, 1536, 128, 128, 64, 1, 2, True, 0, 1),  # decode_mxfp8_quant_049
    (512, 6144, 2048, 128, 192, 64, 1, 2, True, 0, 1),  # decode_mxfp8_quant_068
    (512, 7168, 1536, 128, 128, 64, 2, 0, True, 0, 1),  # decode_hif8_quant_011
    (512, 6144, 2048, 128, 192, 64, 2, 0, True, 0, 1),  # decode_hif8_quant_030
    (512, 7168, 1536, 128, 128, 64, 2, 3, True, 0, 1),  # decode_hif8_quant_049
    (512, 6144, 2048, 128, 192, 64, 2, 3, True, 0, 1),  # decode_hif8_quant_068
    (1024, 7168, 1536, 128, 128, 64, 1, 0, True, 0, 1),  # prefill_mxfp8_quant_001
    (1024, 6144, 2048, 128, 192, 64, 1, 0, True, 0, 1),  # prefill_mxfp8_quant_020
    (1024, 7168, 1536, 1, 128, 64, 1, 2, True, 0, 1),  # prefill_mxfp8_quant_050
    (1024, 7168, 1536, 128, 128, 64, 1, 2, True, 0, 1),  # prefill_mxfp8_quant_039
    (2048, 7168, 1536, 128, 128, 64, 1, 2, True, 0, 1),  # prefill_mxfp8_quant_040
    (1024, 6144, 2048, 128, 192, 64, 1, 2, True, 0, 1),  # prefill_mxfp8_quant_058
    (4096, 6144, 2048, 128, 192, 64, 1, 2, True, 0, 1),  # prefill_mxfp8_quant_060
    (16384, 7168, 1536, 128, 128, 64, 1, 2, True, 0, 1),  # prefill_mxfp8_quant_043
    (1024, 7168, 1536, 128, 128, 64, 2, 0, True, 0, 1),  # prefill_hif8_quant_001
    (1024, 6144, 2048, 128, 192, 64, 2, 0, True, 0, 1),  # prefill_hif8_quant_020
    (1024, 7168, 1536, 1, 128, 64, 2, 3, True, 0, 1),  # prefill_hif8_quant_050
    (1024, 7168, 1536, 128, 128, 64, 2, 3, True, 0, 1),  # prefill_hif8_quant_039
    (1024, 6144, 2048, 128, 192, 64, 2, 3, True, 0, 1),  # prefill_hif8_quant_058
    (16384, 7168, 1536, 128, 128, 64, 2, 3, True, 0, 1),  # prefill_hif8_quant_043
    (
        8,
        7168,
        1536,
        96,
        128,
        64,
        1,
        2,
        True,
        0,
        1,
    ),  # qmla_f04_qkv_fp8 and its strided-cache case
)
_NATIVE_CORE_NUM = 64

_HIF4_NATIVE_PROFILES = (
    (1, 1024, 640, 1, 128, 64, 3, 0, False, 0, 1),  # h4f01
    (192, 6144, 2048, 101, 192, 64, 3, 0, True, 1, 1),  # h4f08
    (192, 2560, 640, 64, 256, 0, 3, 2, True, 0, 0),  # 000264
    (544, 2816, 1024, 62, 256, 0, 3, 0, False, 0, 0),  # 000263
    (4096, 2816, 1536, 98, 192, 64, 3, 2, False, 0, 1),  # 000123
    (2048, 7168, 1536, 128, 128, 64, 3, 0, True, 1, 1),
    (7, 2816, 2048, 16, 256, 0, 3, 2, True, 0, 0),
    (64, 4096, 1024, 64, 256, 0, 3, 0, True, 1, 0),
    (1024, 8192, 2048, 128, 192, 64, 3, 2, True, 1, 1),
)


def native_program_configs():
    configs = {}
    for profile in _NATIVE_PROFILES + _HIF4_NATIVE_PROFILES:
        hif4 = profile[6] == HIF4_MODE
        formats = (False, True) if hif4 else (profile[8],)
        qr_options = (False, True) if hif4 else (False,)
        for nz in formats:
            for return_qr in qr_options:
                params = _program_parameters(
                    *profile[:8], nz, *profile[9:], _NATIVE_CORE_NUM, return_qr
                )
                configs[params] = None
    return tuple(configs)


def _tuple_signature(value):
    if isinstance(value, list):
        return tuple(_tuple_signature(item) for item in value)
    return value


@_aot.compile_cache
def compile_export_variant(signature):
    parameters = _tuple_signature(_json.loads(signature))
    session = _current_collection()
    if session is None:
        return _build_fused_program(*parameters)
    compilations = []
    with _observe_compilations(lambda artifact, source: compilations.append(artifact)):
        program = _build_fused_program(*parameters)
    try:
        if len(compilations) != 1:
            raise RuntimeError("Quant MLA export must compile exactly one Program")
        session.add_task_metadata(
            "mla_dispatch",
            dict(
                schema_version=1,
                compile_key=signature,
                binary_key=compilations[0].binary_key,
                source_sha256=native_source_sha(_Path(__file__)),
            ),
        )
    except BaseException:
        program.close()
        raise
    return program


@_aot.export("quant_mla_prolog")
def export_quant_mla_prolog():
    for parameters in native_program_configs():
        compile_export_variant(native_dispatch_key(parameters))


_atexit.register(_close_programs)
