# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


import atexit as _atexit
import hashlib as _hashlib
import inspect as _inspect
import json as _json
import threading as _threading
from dataclasses import dataclass as _dataclass
from functools import lru_cache as _lru_cache
from functools import wraps as _wraps
from itertools import product
from pathlib import Path as _Path
from typing import Optional as _Optional
from typing import Union as _Union
import cannbotdsl as dsl
import cannbotdsl.aot as _aot
import torch as _torch
from cannbotdsl import host
from cannbotdsl import dtypes as _dtypes
from cannbotdsl.aot.cache import observe_compilations as _observe_compilations
from cannbotdsl.aot.collection import current_collection as _current_collection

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


from .quant_mla_prolog_kernel import (
    BF16_BYTES,
    FLOAT_BYTES,
    FRACTAL_BYTES,
    HIF_WQB_L1_REDUCTION,
    KV_ELEMENTS,
    MX_GROUP_ELEMENTS,
    QA_BALANCED_COLUMNS,
    QA_BALANCED_L1_REDUCTION,
    QA_L1_REDUCTION,
    QA_PIPELINE_REDUCTION,
    QA_SHORT_SPLITS,
    WQB_LARGE_HEAD_ROWS,
    _ARGUMENT_ANNOTATIONS,
    _CORE_NUM_ARGUMENT_INDEX,
    _DENSE_PROJECTION_RATIO,
    _HIF8_Q_TAIL_TARGET_BYTES,
    _HOST_ARGUMENTS,
    _HOST_ARGUMENT_FIELDS,
    _MX_ONCHIP_MIN_TOKENS,
    _MX_PREFILL_KV_ALIGNMENT,
    _MX_PREFILL_MAX_MERGED_ROWS,
    _MX_SCRATCH_TOKEN_CAPACITY,
    _QaTile,
    _ReductionConfig,
    _RuntimeGeometryKernel,
    _SCRATCH_BURST_ALIGNMENT,
    _SCRATCH_MIN_CHUNK_ROWS,
    _SCRATCH_TARGET_BYTES,
    _TokenProfile,
    _dfx_text,
    compile_runtime_program,
    describe_received_value,
    mx_prefill_min_tokens,
    prefill_front_rows,
    surface_signature,
)

from .quant_mla_prolog_validation import (
    CacheMode,
    QkvQuantMode,
    RopeMode,
    WQrQuantMode,
    _VALID_PAIRS,
    _with_torch_dfx,
    call_torch_with_dfx,
    mode_value,
    validate_deployment_profile,
    validate_fake_inputs,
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

if hasattr(_torch, "library"):
    from torch.utils.dlpack import from_dlpack as _from_dlpack
    from torch.utils.dlpack import to_dlpack as _to_dlpack
    from .quant_mla_prolog_validation import _E4, _E8, _torch_npu


@_dataclass(frozen=True)
class _InputMetadata:
    tokens: int
    dim: int
    q_lora: int
    heads: int
    nope_width: int
    rope_width: int
    weight_is_nz: bool


@_dataclass(eq=False, repr=False)
class _InputTensors:
    x: _torch.Tensor
    wqa: _torch.Tensor
    wqb: _torch.Tensor
    wkva: _torch.Tensor
    wkb: _torch.Tensor
    descale_x: _torch.Tensor
    descale_wqa: _torch.Tensor
    descale_wqb: _torch.Tensor
    descale_wkva: _torch.Tensor
    norm_weight_qa: _torch.Tensor
    norm_weight_kva: _torch.Tensor
    kv_cache: _torch.Tensor
    cache_index: _torch.Tensor
    quant_scale_kv: _torch.Tensor
    rope_sin: _torch.Tensor
    rope_cos: _torch.Tensor


@_dataclass(frozen=True)
class _HostAttributes:
    w_qr_quant_mode: int
    qkv_quant_mode: int
    norm_eps: float
    cache_mode: int
    qr_scale: float
    kvr_scale: float
    rope_mode: int
    return_qr: bool


@_dataclass(eq=False, repr=False)
class _ExecutionBuffers:
    qa_matmul_fp32: _torch.Tensor
    kva_matmul_fp32: _torch.Tensor
    qa_norm_fp32: _torch.Tensor
    kv_norm_fp32: _torch.Tensor
    qr: _torch.Tensor
    descale_qr: _torch.Tensor
    wqb_matmul_fp32: _torch.Tensor
    q_nope_bf16: _torch.Tensor
    q_rope_bf16: _torch.Tensor
    q_nope_absorbed_bf16: _torch.Tensor
    q_fp32: _torch.Tensor
    q: _torch.Tensor
    descale_q: _torch.Tensor
    qa_partial: _torch.Tensor


@_dataclass(frozen=True)
class _LaunchControls:
    core_num: int
    qkv_quant_mode: int


def launch_arguments(inputs, attributes, buffers, controls):
    sources = {
        "inputs": inputs,
        "attributes": attributes,
        "buffers": buffers,
        "host": controls,
        "controls": controls,
    }
    return tuple(
        getattr(sources[field.role], field.runtime_name or field.name)
        for field in _HOST_ARGUMENT_FIELDS
    )


@_dataclass(frozen=True)
class _ProgramConfig:
    """Host schedule, flattened only at the DSL construction boundary."""

    reduction: _ReductionConfig
    q_lora: int
    heads: int
    nope_width: int
    rope_width: int
    w_qr_mode: int
    qkv_mode: int
    weight_is_nz: bool
    input_tile_rows: int
    wqb_tile_rows: int
    absorb_tile_rows: int
    token_profile: _TokenProfile
    qa_tile: _QaTile
    compact_head_handoff: tuple

    @property
    def native_key(self):
        reduction = (self.reduction.small_token_l1_tile,)
        if self.reduction.token_capacity is not None:
            reduction += (self.reduction.token_capacity,)
        return (
            reduction,
            self.q_lora,
            self.w_qr_mode,
            self.qkv_mode,
            self.weight_is_nz,
        )


def canonical_program_parameters(
    reduction_config, q_lora, w_qr_quant_mode, qkv_quant_mode, weight_is_nz
):
    return _ProgramConfig(
        reduction=_ReductionConfig(*reduction_config),
        q_lora=q_lora,
        heads=1,
        nope_width=128,
        rope_width=64,
        w_qr_mode=w_qr_quant_mode,
        qkv_mode=qkv_quant_mode,
        weight_is_nz=weight_is_nz,
        input_tile_rows=128,
        wqb_tile_rows=128,
        absorb_tile_rows=128,
        token_profile=_TokenProfile(0, False, False, False),
        qa_tile=_QaTile(128, 1, 128),
        compact_head_handoff=(0, 0),
    )


def split_hif_qkv3_native(q_lora, w_qr_quant_mode, qkv_quant_mode):
    return (w_qr_quant_mode, qkv_quant_mode) == (
        2,
        3,
    ) and q_lora % HIF_WQB_L1_REDUCTION == 0


def select_small_token_l1_tile(
    dim, q_lora, w_qr_quant_mode, qkv_quant_mode, weight_is_nz
):
    if w_qr_quant_mode == 1 and qkv_quant_mode in (0, 2) and weight_is_nz:
        if (
            q_lora % QA_BALANCED_COLUMNS == 0
            and dim % (QA_SHORT_SPLITS * QA_BALANCED_L1_REDUCTION) == 0
        ):
            return QA_BALANCED_L1_REDUCTION
        if dim % (QA_SHORT_SPLITS * QA_L1_REDUCTION) == 0:
            return QA_L1_REDUCTION
    return QA_PIPELINE_REDUCTION


@_lru_cache(maxsize=4096)
def program_parameters(
    T,
    dim,
    q_lora,
    N,
    Dn,
    Dr,
    w_qr_quant_mode,
    qkv_quant_mode,
    weight_is_nz,
    selected_core_num,
):
    if qkv_quant_mode == 1:
        qkv_quant_mode = 0
    rows, qa_rows, splits, capacity = _token_tile_parameters(
        T, N, Dn, Dr, dim, w_qr_quant_mode, qkv_quant_mode, selected_core_num
    )
    profile = _TokenProfile(capacity, False, False, False)
    if w_qr_quant_mode == 1 and not weight_is_nz and q_lora >= 1024:
        q_lora = 2048
    return _ProgramConfig(
        reduction=_ReductionConfig(
            select_small_token_l1_tile(
                dim, q_lora, w_qr_quant_mode, qkv_quant_mode, weight_is_nz
            ),
            capacity
            if split_hif_qkv3_native(q_lora, w_qr_quant_mode, qkv_quant_mode)
            else None,
        ),
        q_lora=q_lora,
        heads=1,
        nope_width=Dn,
        rope_width=Dr,
        w_qr_mode=w_qr_quant_mode,
        qkv_mode=qkv_quant_mode,
        weight_is_nz=weight_is_nz,
        input_tile_rows=min(rows, 128),
        wqb_tile_rows=rows,
        absorb_tile_rows=rows,
        token_profile=profile,
        qa_tile=_QaTile(qa_rows, splits, 128),
        compact_head_handoff=(0, 0),
    )


def _token_tile_parameters(
    T, N, Dn, Dr, dim, w_qr_quant_mode, qkv_quant_mode, selected_core_num
):
    if T <= 16:
        rows, qa_rows, splits, capacity = 16, 16, 2, 16
    elif T <= 32:
        rows, qa_rows, splits, capacity = 32, 32, 2, 32
    elif T <= 128:
        rows, qa_rows, splits, capacity = 64, 128, 2, 128
    else:
        rows, qa_rows, splits, capacity = 128, 128, 1, 0
    if T == 128 and (w_qr_quant_mode, qkv_quant_mode) == (1, 0):
        has_head_parallelism = N >= selected_core_num
        dense_projection = N * (Dn + Dr) >= _DENSE_PROJECTION_RATIO * dim
        if has_head_parallelism and dense_projection:
            rows, qa_rows, splits, capacity = 128, 128, 1, 0
    return rows, qa_rows, splits, capacity


def get_core_num(device, core_num=None):
    properties = _torch.npu.get_device_properties(device)
    cube = int(properties.cube_core_num)
    vector = int(properties.vector_core_num)
    cube_limit, vector_limit = validate_stream_core_quota(device)
    available_core_num = min(min(cube, cube_limit), min(vector, vector_limit) // 2)
    if available_core_num < 1:
        raise ValueError("current stream needs at least one AIC and two AIV")
    if core_num is not None:
        validate_requested_core_num(core_num, available_core_num)
        return core_num
    return available_core_num


def scratch_token_rows(tokens, q_lora, heads, nope_dim, rope_dim, qkv_mode):
    if tokens <= _MX_SCRATCH_TOKEN_CAPACITY:
        return tokens
    row_bytes = (
        4 * max(q_lora, heads * (nope_dim + rope_dim))
        + 4 * (KV_ELEMENTS + rope_dim)
        + 4 * KV_ELEMENTS
        + BF16_BYTES * heads * nope_dim
        + q_lora
        + q_lora // MX_GROUP_ELEMENTS
    )
    target_bytes = _SCRATCH_TARGET_BYTES
    if qkv_mode == 2:
        row_bytes += BF16_BYTES * heads * (KV_ELEMENTS + rope_dim)
    elif qkv_mode == 3:
        # BF16 Q and the front projections already use full-token storage.
        # Only the WQB output, NoPE and RoPE depend on the tail chunk size.
        row_bytes = heads * (nope_dim + rope_dim) * (FLOAT_BYTES + BF16_BYTES)
        target_bytes = _HIF8_Q_TAIL_TARGET_BYTES
    capacity = _MX_SCRATCH_TOKEN_CAPACITY
    while capacity > _SCRATCH_MIN_CHUNK_ROWS and capacity * row_bytes > target_bytes:
        capacity //= 2
    return min(tokens, capacity)


@_dataclass(frozen=True)
class _PrefillPlan:
    group_rows: int
    tail_rows: int
    private_width: int
    fast_tail: bool


def balanced_fp8_q_prefill_plan(
    tokens,
    q_lora,
    heads,
    nope_dim,
    rope_dim,
    cores,
    return_qr,
    private_width,
    initial_tail,
):
    front_rows = prefill_front_rows(q_lora)
    best = _select_balanced_prefill_group(
        tokens,
        front_rows,
        q_lora,
        rope_dim,
        cores,
        return_qr,
        private_width,
        initial_tail,
        heads,
        nope_dim,
    )
    return best or ()


def _select_balanced_prefill_group(
    tokens,
    front_rows,
    q_lora,
    rope_dim,
    cores,
    return_qr,
    private_width,
    initial_tail,
    heads,
    nope_dim,
):
    total_tiles = (tokens + front_rows - 1) // front_rows
    columns = 256 if q_lora % 256 == 0 else 128
    qa_columns = q_lora // columns
    kva_columns = (KV_ELEMENTS + rope_dim + columns - 1) // columns
    smallest_columns = min(qa_columns, kva_columns)
    minimum_front_tasks = cores
    if front_rows == 256:
        largest_group = 2048
        fewest_groups = (tokens + largest_group - 1) // largest_group
        rows_per_group = tokens // fewest_groups
        minimum_front_tasks = min(
            cores, (rows_per_group // front_rows) * smallest_columns
        )
    budget = 2 * _SCRATCH_TARGET_BYTES + _SCRATCH_TARGET_BYTES // 4
    best = None
    best_count = None
    for group in range(front_rows, 2048 + front_rows, front_rows):
        count = (tokens + group - 1) // group
        if best_count is not None and count >= best_count:
            continue
        if total_tiles // count * smallest_columns < minimum_front_tasks:
            continue
        qr_bytes = (
            0
            if return_qr
            else group * q_lora * (MX_GROUP_ELEMENTS + 1) // MX_GROUP_ELEMENTS
        )
        ring_bytes = group * private_width * FLOAT_BYTES
        tail = min(group, initial_tail)
        while tail >= 128:
            wqb_bytes = (
                tail
                * heads
                * max((nope_dim + rope_dim) * FLOAT_BYTES, KV_ELEMENTS * BF16_BYTES)
            )
            end_bytes = tail * heads * (nope_dim + rope_dim) * BF16_BYTES
            if ring_bytes + qr_bytes + wqb_bytes + end_bytes + 16384 <= budget:
                best = _PrefillPlan(group, tail, private_width, False)
                best_count = count
                break
            tail //= 2
    return best


def prefill_group_candidates(
    tokens, heads, cores, private_width, fast_tail, split_tail, qkv_mode
):
    # Try the existing single-group schedule and budget first. For a split
    # tail allow separate front and tail storage, bounded by two budgets.
    budget, groups, leading_group = _prefill_candidate_order(
        split_tail, fast_tail, heads, cores, tokens, private_width
    )
    single_group = 0
    if fast_tail and not leading_group:
        aligned_rows = (
            (tokens + WQB_LARGE_HEAD_ROWS - 1)
            // WQB_LARGE_HEAD_ROWS
            * WQB_LARGE_HEAD_ROWS
        )
        if aligned_rows * private_width * FLOAT_BYTES + 16384 <= budget:
            # The nonresident on-chip tail supports arbitrary head counts.
            # Try a complete group after the existing split schedules.
            single_group = aligned_rows
            groups = groups + (single_group,)
    merged_rows = 0
    if split_tail and qkv_mode == 2:
        budget += _SCRATCH_TARGET_BYTES // 4
        groups = (2048, 1024, 512, 256)
        if tokens <= groups[0]:
            merged_rows = (tokens + 255) // 256 * 256
            groups = (merged_rows,) + groups
    return groups, budget, leading_group, single_group, merged_rows


def _prefill_candidate_order(
    split_tail, fast_tail, heads, cores, tokens, private_width
):
    groups = (256, 512, 1024, 2048) if split_tail else (2048, 1024, 512, 256)
    budget = 2 * _SCRATCH_TARGET_BYTES if split_tail else _SCRATCH_TARGET_BYTES
    leading_group = 0
    if fast_tail and heads > cores and heads % cores == 0:
        # Keep complete 128-row tiles and the partial last tile together.
        aligned_tokens = (tokens + 127) // 128 * 128
        leading_group = min(aligned_tokens, groups[0])
        if aligned_tokens * private_width * FLOAT_BYTES + 16384 <= budget:
            leading_group = aligned_tokens
        groups = (leading_group,) + tuple(
            group for group in groups if group != leading_group
        )
    return budget, groups, leading_group


def fit_prefill_group_tail(group, geometry, storage, mode, initial_tail):
    q_lora, heads, nope_dim, rope_dim = geometry
    private_width, budget = storage
    qkv_mode, return_qr, fast_tail, split_tail = mode
    tail = min(group, initial_tail)
    while tail >= 128:
        if not fast_tail and not split_tail and tail != group:
            tail //= 2
            continue
        live_bytes, qr_bytes = _prefill_live_scratch_bytes(
            group,
            private_width,
            tail,
            heads,
            nope_dim,
            rope_dim,
            qkv_mode,
            return_qr,
            fast_tail,
            q_lora,
        )
        if live_bytes + qr_bytes + 16384 <= budget:
            return _PrefillPlan(group, tail, private_width, fast_tail)
        tail //= 2
    return ()


def _prefill_live_scratch_bytes(
    group,
    private_width,
    tail,
    heads,
    nope_dim,
    rope_dim,
    qkv_mode,
    return_qr,
    fast_tail,
    q_lora,
):
    ring_bytes = group * private_width * FLOAT_BYTES
    wqb_bytes = tail * heads * (nope_dim + rope_dim) * FLOAT_BYTES
    if qkv_mode == 2:
        # The unused ABI view of absorbed NoPE shares WQB's arena allocation.
        wqb_bytes = max(wqb_bytes, tail * heads * KV_ELEMENTS * BF16_BYTES)
    nope_bytes = tail * heads * nope_dim * BF16_BYTES
    qr_bytes = (
        0
        if return_qr or fast_tail
        else group * q_lora * (MX_GROUP_ELEMENTS + 1) // MX_GROUP_ELEMENTS
    )
    live_bytes = (
        max(ring_bytes, wqb_bytes, nope_bytes)
        if fast_tail
        else ring_bytes + wqb_bytes + nope_bytes
    )
    if qkv_mode == 2:
        live_bytes += tail * heads * rope_dim * BF16_BYTES
    return live_bytes, qr_bytes


def fast_prefill_fallback(tokens, geometry, storage, return_qr):
    q_lora, heads, nope_dim, rope_dim = geometry
    private_width, front_rows, initial_tail = storage
    # Keep the on-chip tail available when the preferred front partition
    # cannot fill enough cores. Reserve QR storage in the same budget.
    qr_row_bytes = 0 if return_qr else q_lora + q_lora // MX_GROUP_ELEMENTS
    available = _SCRATCH_TARGET_BYTES - 16384
    max_rows = available // (private_width * FLOAT_BYTES + qr_row_bytes)
    max_group = min(2048, max_rows // front_rows * front_rows)
    if max_group < front_rows:
        return ()
    group_count = (tokens + max_group - 1) // max_group
    group = (
        (tokens + group_count * front_rows - 1)
        // (group_count * front_rows)
        * front_rows
    )
    qr_bytes = group * qr_row_bytes
    tail = min(group, initial_tail)
    tail_row_bytes = heads * (nope_dim + rope_dim) * FLOAT_BYTES
    while tail >= WQB_LARGE_HEAD_ROWS:
        if tail * tail_row_bytes + qr_bytes <= available:
            return _PrefillPlan(group, tail, private_width, True)
        tail //= 2
    return ()


def grouped_prefill_plan(
    tokens, q_lora, heads, nope_dim, rope_dim, mode, qkv_mode, cores, return_qr
):
    if mode != 1 or qkv_mode == 3 or tokens < mx_prefill_min_tokens(qkv_mode):
        return ()
    if qkv_mode == 2 and tokens < _MX_ONCHIP_MIN_TOKENS:
        row_tiles = (tokens + WQB_LARGE_HEAD_ROWS - 1) // WQB_LARGE_HEAD_ROWS
        if row_tiles * heads < cores:
            return ()
    columns = (q_lora + 255) // 256
    padded_kv_columns = prefill_padded_kv_width(rope_dim)
    private_width = 2 * q_lora + padded_kv_columns
    fast_tail = qkv_mode in (0, 1)
    front_rows = prefill_front_rows(q_lora)
    initial_tail = scratch_token_rows(
        tokens, q_lora, heads, nope_dim, rope_dim, qkv_mode
    )
    if qkv_mode == 2:
        # Two complete WQB row tiles give the WKB weights more reuse per launch epoch.
        initial_tail = max(initial_tail, min(tokens, 2 * WQB_LARGE_HEAD_ROWS))
    geometry = (q_lora, heads, nope_dim, rope_dim)
    plan = _fit_grouped_prefill_candidates(
        tokens,
        geometry,
        qkv_mode,
        cores,
        return_qr,
        private_width,
        fast_tail,
        initial_tail,
        columns,
    )
    if plan:
        return plan
    if qkv_mode == 2:
        return balanced_fp8_q_prefill_plan(
            tokens,
            q_lora,
            heads,
            nope_dim,
            rope_dim,
            cores,
            return_qr,
            private_width,
            initial_tail,
        )
    if fast_tail:
        return fast_prefill_fallback(
            tokens, geometry, (private_width, front_rows, initial_tail), return_qr
        )
    return ()


def _fit_grouped_prefill_candidates(
    tokens,
    geometry,
    qkv_mode,
    cores,
    return_qr,
    private_width,
    fast_tail,
    initial_tail,
    columns,
):
    _, heads, _, _ = geometry
    for split_tail in (False, True):
        if fast_tail and split_tail:
            break
        groups, budget, leading_group, single_group, merged_rows = (
            prefill_group_candidates(
                tokens, heads, cores, private_width, fast_tail, split_tail, qkv_mode
            )
        )
        for trial, group in enumerate(groups):
            minimum_rows = _minimum_prefill_group_rows(
                merged_rows, trial, tokens, group, single_group, groups, leading_group
            )
            if tokens < minimum_rows or group // 256 * columns * 4 < 3 * cores:
                continue
            plan = fit_prefill_group_tail(
                group,
                geometry,
                (private_width, budget),
                (qkv_mode, return_qr, fast_tail, split_tail),
                initial_tail,
            )
            if plan:
                return plan
    return ()


def _minimum_prefill_group_rows(
    merged_rows, trial, tokens, group, single_group, groups, leading_group
):
    merged = merged_rows != 0 and trial == 0
    minimum_rows = group + 1 if tokens < 2048 else 2 * group
    if merged or (single_group and trial == len(groups) - 1):
        minimum_rows = tokens
    if group == leading_group:
        minimum_rows = group - 127
    return minimum_rows


def prefill_padded_kv_width(rope_dim):
    kv_width = KV_ELEMENTS + rope_dim
    return (
        (kv_width + _MX_PREFILL_KV_ALIGNMENT - 1)
        // _MX_PREFILL_KV_ALIGNMENT
        * _MX_PREFILL_KV_ALIGNMENT
    )


def prefill_plan(
    tokens, q_lora, heads, nope_dim, rope_dim, mode, qkv_mode, cores, return_qr
):
    plan = grouped_prefill_plan(
        tokens, q_lora, heads, nope_dim, rope_dim, mode, qkv_mode, cores, return_qr
    )
    if not plan:
        return plan
    private_width = q_lora + prefill_padded_kv_width(rope_dim)
    if tokens <= plan.group_rows:
        return _PrefillPlan(
            plan.group_rows, plan.tail_rows, private_width, plan.fast_tail
        )
    if not plan.fast_tail or tokens > _MX_PREFILL_MAX_MERGED_ROWS:
        return plan

    group = (
        (tokens + WQB_LARGE_HEAD_ROWS - 1) // WQB_LARGE_HEAD_ROWS * WQB_LARGE_HEAD_ROWS
    )
    qr_row_bytes = 0 if return_qr else q_lora + q_lora // MX_GROUP_ELEMENTS
    available = _SCRATCH_TARGET_BYTES - 16384 - group * qr_row_bytes
    if group * private_width * FLOAT_BYTES > available:
        return plan
    tail = plan.tail_rows
    tail_row_bytes = heads * (nope_dim + rope_dim) * FLOAT_BYTES
    while tail >= WQB_LARGE_HEAD_ROWS:
        if tail * tail_row_bytes <= available:
            return _PrefillPlan(group, tail, private_width, True)
        tail //= 2
    return plan


@_dataclass(frozen=True)
class _ScratchSpec:
    name: str
    shape: tuple
    dtype: object


@_lru_cache(maxsize=256)
def scratch_layout(specs, reuse_groups=()):
    groups = {buffer_name: group for group in reuse_groups for buffer_name in group}
    buffer_bytes = {}
    for spec in specs:
        shape, dtype = spec.shape, spec.dtype
        size_bytes = dtype.itemsize
        for extent in shape:
            size_bytes *= extent
        buffer_bytes[spec.name] = size_bytes
    cursor_bytes = 0
    layout = []
    group_offsets_bytes = {}
    for spec in specs:
        buffer_name, shape, dtype = spec.name, spec.shape, spec.dtype
        group = groups.get(buffer_name, (buffer_name,))
        if group not in group_offsets_bytes:
            cursor_bytes = (
                (cursor_bytes + _SCRATCH_BURST_ALIGNMENT - 1)
                // _SCRATCH_BURST_ALIGNMENT
                * _SCRATCH_BURST_ALIGNMENT
            )
            group_offsets_bytes[group] = cursor_bytes
            cursor_bytes += max(buffer_bytes[buffer_name] for buffer_name in group)
        stride = []
        stride_elements = 1
        for extent in reversed(shape):
            stride.append(stride_elements)
            stride_elements *= extent
        layout.append(
            (
                shape,
                dtype,
                tuple(reversed(stride)),
                group_offsets_bytes[group] // dtype.itemsize,
            )
        )
    # Align GM tiles independently of the allocator base address.
    payload_bytes = (
        (cursor_bytes + _SCRATCH_BURST_ALIGNMENT - 1)
        // _SCRATCH_BURST_ALIGNMENT
        * _SCRATCH_BURST_ALIGNMENT
    )
    return payload_bytes + _SCRATCH_BURST_ALIGNMENT - FRACTAL_BYTES, tuple(layout)


def allocate_scratch(specs, device, reuse_groups=()):
    allocation_bytes, layout = scratch_layout(specs, reuse_groups)
    storage = _torch.empty((allocation_bytes,), dtype=_torch.uint8, device=device)
    prefix_bytes = (-storage.data_ptr()) % _SCRATCH_BURST_ALIGNMENT
    typed = {
        dtype: storage.view(dtype)
        for dtype in dict.fromkeys(dtype for dtype in (spec.dtype for spec in specs))
    }
    return {
        spec.name: typed[dtype].as_strided(
            shape,
            stride,
            typed[dtype].storage_offset()
            + prefix_bytes // dtype.itemsize
            + offset_elements,
        )
        for spec, (shape, dtype, stride, offset_elements) in zip(specs, layout)
    }


def execution_scratch_specs(
    tokens,
    dim,
    q_lora,
    N,
    Dn,
    Dr,
    w_qr_quant_mode,
    qkv_quant_mode,
    weight_is_nz,
    core_num,
    return_qr,
):
    parameters = program_parameters(
        tokens,
        dim,
        q_lora,
        N,
        Dn,
        Dr,
        w_qr_quant_mode,
        qkv_quant_mode,
        weight_is_nz,
        core_num,
    )
    plan = prefill_plan(
        tokens, q_lora, N, Dn, Dr, w_qr_quant_mode, qkv_quant_mode, core_num, return_qr
    )
    full_tokens = tokens
    scratch_rows = scratch_token_rows(tokens, q_lora, N, Dn, Dr, qkv_quant_mode)
    if plan:
        scratch_rows = plan.tail_rows
    front_tokens = full_tokens if w_qr_quant_mode == 2 else scratch_rows
    qa_tile_rows = parameters.qa_tile.rows
    qa_splits = parameters.qa_tile.splits
    qa_tile_columns = parameters.qa_tile.columns
    qa_tiles = ((front_tokens + qa_tile_rows - 1) // qa_tile_rows) * (
        q_lora // qa_tile_columns
    )
    specs = _initial_execution_scratch_specs(
        front_tokens,
        q_lora,
        Dr,
        w_qr_quant_mode,
        scratch_rows,
        N,
        Dn,
        qkv_quant_mode,
        full_tokens,
    )
    specs = _append_qa_partial_scratch(
        plan,
        specs,
        qa_splits,
        qa_tiles,
        qa_tile_rows,
        qa_tile_columns,
        w_qr_quant_mode,
        q_lora,
    )
    qr_dtype, descale_qr_dtype = (
        (_E4, _E8) if w_qr_quant_mode == 1 else (_torch.uint8, _torch.float32)
    )
    qr_rows = plan.group_rows if plan else front_tokens
    qr_shape = (qr_rows, q_lora)
    qr_scale_shape = (qr_rows, q_lora // 32) if w_qr_quant_mode == 1 else (1,)
    if not return_qr:
        specs += (
            _ScratchSpec("qr", qr_shape, qr_dtype),
            _ScratchSpec("descale_qr", qr_scale_shape, descale_qr_dtype),
        )
    return parameters, specs


def _initial_execution_scratch_specs(
    front_tokens,
    q_lora,
    Dr,
    w_qr_quant_mode,
    scratch_rows,
    N,
    Dn,
    qkv_quant_mode,
    full_tokens,
):
    kva_shape = (front_tokens, KV_ELEMENTS + Dr)
    specs = (
        _ScratchSpec("qa_matmul_fp32", (front_tokens, q_lora), _torch.float32),
        _ScratchSpec("kva_matmul_fp32", kva_shape, _torch.float32),
        _ScratchSpec(
            "qa_norm_fp32",
            (front_tokens, q_lora) if w_qr_quant_mode == 2 else (1, 1),
            _torch.float32,
        ),
        _ScratchSpec("kv_norm_fp32", kva_shape, _torch.float32),
        _ScratchSpec("wqb_matmul_fp32", (scratch_rows, N * (Dn + Dr)), _torch.float32),
        _ScratchSpec("q_nope_bf16", (N * scratch_rows, Dn), _torch.bfloat16),
        _ScratchSpec(
            "q_nope_absorbed_bf16",
            (N * scratch_rows, 512) if qkv_quant_mode == 2 else (1, 1),
            _torch.bfloat16,
        ),
        # Per-tensor HiF8 Q needs the BF16 output until the global scale is ready.
        _ScratchSpec(
            "q_fp32",
            (N * full_tokens, 512 + Dr) if qkv_quant_mode == 3 else (1, 1),
            _torch.bfloat16 if qkv_quant_mode == 3 else _torch.float32,
        ),
    )
    if Dr:
        specs += (
            _ScratchSpec(
                "q_rope_bf16",
                (N * scratch_rows, Dr) if qkv_quant_mode in (2, 3) else (1, 1),
                _torch.bfloat16,
            ),
        )
    return specs


def _append_qa_partial_scratch(
    plan,
    specs,
    qa_splits,
    qa_tiles,
    qa_tile_rows,
    qa_tile_columns,
    w_qr_quant_mode,
    q_lora,
):
    if plan:
        shape = (plan.group_rows, plan.private_width)
    elif qa_splits == 2:
        shape = (qa_tiles * qa_splits, qa_tile_rows * qa_tile_columns)
    elif w_qr_quant_mode == 2:
        shape = (1, q_lora)
    else:
        return specs
    return specs + (_ScratchSpec("qa_partial", shape, _torch.float32),)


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
        "quant_mla_prolog_kernel.py",
    ):
        digest.update(name.encode() + b"\0")
        digest.update(bytes.fromhex(native_sha(source.parent / name)))
    return digest.hexdigest()


@_lru_cache(maxsize=None)
def native_catalog(source_file, operator):
    source = _Path(source_file).resolve()
    root = source.parent / "_native"
    manifest = _json.loads((root / "manifest.json").read_text())
    if manifest["target"] != "dav-3510":
        raise ValueError(
            f"MLA Native target mismatch. Expected dav-3510, got {manifest['target']!r}"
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
            f"MLA Native operator/descriptor mismatch. Descriptor {descriptor!r} must be under operators/{operator}/variants/"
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
    return program


__all__ = [
    "quant_mla_prolog",
    "quant_mla_prolog_native",
    "WQrQuantMode",
    "QkvQuantMode",
    "CacheMode",
    "RopeMode",
]


class _QuantMlaPrologProgram:
    def __init__(self, config, dynamic_lora=False):
        self.op = _RuntimeGeometryKernel(
            2048 if dynamic_lora else config.q_lora,
            config.w_qr_mode,
            config.qkv_mode,
            config.weight_is_nz,
            config.input_tile_rows,
            config.wqb_tile_rows,
            config.absorb_tile_rows,
            config.token_profile,
            QA_PIPELINE_REDUCTION,
            config.qa_tile,
            config.compact_head_handoff,
            dynamic_lora,
            config.reduction.small_token_l1_tile,
            config.reduction.token_capacity,
        )

    @host
    @surface_signature(_HOST_ARGUMENTS, _ARGUMENT_ANNOTATIONS)
    def run(self, *args):
        self.op[args[_CORE_NUM_ARGUMENT_INDEX]](
            *args[:_CORE_NUM_ARGUMENT_INDEX], *args[_CORE_NUM_ARGUMENT_INDEX + 1 :]
        )


def build_fused_program(config):
    return compile_runtime_program(config, _QuantMlaPrologProgram)


_PROGRAM_CACHE = {}
_PROGRAM_LOCK = _threading.Lock()


def native_dispatch_key(key):
    return _json.dumps(key, separators=(",", ":"))


def runtime_program(
    reduction_config, q_lora, w_qr_quant_mode, qkv_quant_mode, weight_is_nz
):
    key = (reduction_config, q_lora, w_qr_quant_mode, qkv_quant_mode, weight_is_nz)
    program = _PROGRAM_CACHE.get(key)
    if program is not None:
        return program
    with _PROGRAM_LOCK:
        program = _PROGRAM_CACHE.get(key)
        if program is None:
            program = load_native_program(
                __file__, "quant_mla_prolog", native_dispatch_key(key)
            )
            if program is None:
                program = build_fused_program(canonical_program_parameters(*key))
            _PROGRAM_CACHE[key] = program
        return program


def close_programs():
    for program in tuple(_PROGRAM_CACHE.values()):
        program.close()
    _PROGRAM_CACHE.clear()


_atexit.register(close_programs)


# Keep the interception point used by profiling; key selection has one implementation.
_program = runtime_program


def scratch_reuse_groups(plan, w_qr_quant_mode, qkv_quant_mode, tokens, qa_splits):
    if w_qr_quant_mode == 1:
        # WQB waits for every QR producer before overwriting the QA storage.
        qa_group = ("qa_matmul_fp32", "wqb_matmul_fp32")
        if qa_splits == 2:
            qa_group += ("qa_partial",)
        reuse_groups = (qa_group, ("kva_matmul_fp32", "kv_norm_fp32"))
    else:
        # Norm loads each complete row before overwriting it.
        qa_group = ("qa_matmul_fp32", "qa_norm_fp32")
        if qkv_quant_mode == 3 and tokens > _MX_SCRATCH_TOKEN_CAPACITY:
            # The chunked HiF8 path joins after publishing QR, before writing Q.
            # NoPE is still live during WKB and needs its own region.
            qa_group += ("q_fp32",)
        else:
            qa_group += ("q_nope_bf16",)
        reuse_groups = (qa_group, ("kva_matmul_fp32", "kv_norm_fp32"))
    if plan:
        ring_group = ("qa_matmul_fp32", "kva_matmul_fp32", "kv_norm_fp32", "qa_partial")
        if plan.fast_tail:
            ring_group += ("wqb_matmul_fp32", "q_nope_bf16")
        reuse_groups = (ring_group,)
        if qkv_quant_mode == 2:
            reuse_groups += (("wqb_matmul_fp32", "q_nope_absorbed_bf16"),)
    return reuse_groups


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
    metadata = _InputMetadata(
        *validate_inputs(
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
    )
    if functional:
        kv_cache = kv_cache.clone()
    T = metadata.tokens
    dim = metadata.dim
    q_lora = metadata.q_lora
    N = metadata.heads
    Dn = metadata.nope_width
    Dr = metadata.rope_width
    weight_is_nz = metadata.weight_is_nz
    attributes = _HostAttributes(
        w_qr_quant_mode=w_qr_quant_mode,
        qkv_quant_mode=qkv_quant_mode,
        norm_eps=norm_eps,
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
    q_spec, (descale_q_shape, descale_q_dtype), qr_spec, descale_qr_spec = output_specs
    if T == 0:
        outputs = tuple(empty(shape, dtype) for shape, dtype in output_specs)
        return (*outputs, kv_cache) if functional else outputs
    selected_core_num = get_core_num(x.device, core_num)
    descale_x_view = (
        descale_x.view(T, dim // 64, 2) if w_qr_quant_mode == 1 else descale_x
    )
    wkva_view, wqa_view, wqb_view, x_view = _projection_storage_views(
        w_qr_quant_mode, x, wqa, wqb, wkva
    )
    parameters, specs = execution_scratch_specs(
        T,
        dim,
        q_lora,
        N,
        Dn,
        Dr,
        w_qr_quant_mode,
        qkv_quant_mode,
        weight_is_nz,
        selected_core_num,
        return_qr,
    )
    qa_splits = parameters.qa_tile.splits
    plan = prefill_plan(
        T,
        q_lora,
        N,
        Dn,
        Dr,
        w_qr_quant_mode,
        qkv_quant_mode,
        selected_core_num,
        return_qr,
    )
    reuse_groups = scratch_reuse_groups(
        plan, w_qr_quant_mode, qkv_quant_mode, T, qa_splits
    )
    scratch = allocate_scratch(specs, x.device, reuse_groups)
    qa_matmul_fp32 = scratch["qa_matmul_fp32"]
    kva_matmul_fp32 = scratch["kva_matmul_fp32"]
    qa_norm_fp32 = scratch["qa_norm_fp32"]
    kv_norm_fp32 = scratch["kv_norm_fp32"]
    kv_norm_fp32 = kv_norm_fp32.as_strided(
        (kv_norm_fp32.shape[0], KV_ELEMENTS), (KV_ELEMENTS + Dr, 1)
    )
    wqb_matmul_fp32 = scratch["wqb_matmul_fp32"]
    q_nope_bf16 = scratch["q_nope_bf16"]
    q_nope_absorbed_bf16 = scratch["q_nope_absorbed_bf16"]
    q_fp32 = scratch["q_fp32"]
    kv_norm_fp32, kva_matmul_fp32, q_rope_bf16, qa_partial = (
        _select_execution_scratch_views(
            Dr,
            scratch,
            qkv_quant_mode,
            q_nope_bf16,
            plan,
            qa_splits,
            w_qr_quant_mode,
            qa_matmul_fp32,
            kva_matmul_fp32,
            kv_norm_fp32,
        )
    )
    if return_qr:
        qr = empty(*qr_spec)
        descale_qr = empty(*descale_qr_spec)
    else:
        qr, descale_qr = scratch["qr"], scratch["descale_qr"]
    q = empty((N * T, 512 + Dr), q_spec[1])
    descale_q = empty(
        (N * T, 1) if qkv_quant_mode == 2 else descale_q_shape, descale_q_dtype
    )
    norm_weight_qa_view = norm_weight_qa.view(1, q_lora)
    norm_weight_kva_view = norm_weight_kva.view(1, 512)
    kv_cache_bytes = kv_cache.view(_torch.uint8)
    if w_qr_quant_mode == WQrQuantMode.A8W8_MXFP8.value and weight_is_nz:
        descale_wqa, descale_wqb, descale_wkva = (
            mx_weight_descale_view(scale)
            for scale in (descale_wqa, descale_wqb, descale_wkva)
        )
    program = _program(*parameters.native_key)
    inputs = _InputTensors(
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
        quant_scale_kv=quant_scale_kv if qkv_quant_mode in (2, 3) else kv_norm_fp32,
        rope_sin=_rope_input_view(
            rope_sin, Dr, rope_mode, q_nope_bf16, wqb_matmul_fp32
        ),
        rope_cos=_rope_input_view(
            rope_cos, Dr, rope_mode, q_nope_bf16, wqb_matmul_fp32
        ),
    )
    buffers = _ExecutionBuffers(
        qa_matmul_fp32=qa_matmul_fp32,
        kva_matmul_fp32=kva_matmul_fp32,
        qa_norm_fp32=qa_norm_fp32,
        kv_norm_fp32=kv_norm_fp32,
        qr=qr,
        descale_qr=descale_qr,
        wqb_matmul_fp32=wqb_matmul_fp32,
        q_nope_bf16=q_nope_bf16,
        q_rope_bf16=q_rope_bf16,
        q_nope_absorbed_bf16=q_nope_absorbed_bf16,
        q_fp32=q_fp32,
        q=q,
        descale_q=descale_q if qkv_quant_mode in (2, 3) else q_fp32,
        qa_partial=qa_partial,
    )
    controls = _LaunchControls(
        core_num=selected_core_num, qkv_quant_mode=qkv_quant_mode
    )
    program(*launch_arguments(inputs, attributes, buffers, controls))
    if qkv_quant_mode == 2:
        descale_q = descale_q.view(T, N, 1)
    outputs = (
        q.view(q_spec[0]),
        descale_q,
        qr if return_qr else empty(*qr_spec),
        descale_qr if return_qr else empty(*descale_qr_spec),
    )
    return (*outputs, kv_cache) if functional else outputs


def _select_execution_scratch_views(
    Dr,
    scratch,
    qkv_quant_mode,
    q_nope_bf16,
    plan,
    qa_splits,
    w_qr_quant_mode,
    qa_matmul_fp32,
    kva_matmul_fp32,
    kv_norm_fp32,
):
    q_rope_bf16 = (
        scratch["q_rope_bf16"]
        if Dr
        else (
            q_nope_bf16.as_strided((q_nope_bf16.shape[0], 0), (0, 1))
            if qkv_quant_mode in (2, 3)
            else q_nope_bf16.view(-1)[:1].view(1, 1)
        )
    )
    qa_partial = (
        scratch["qa_partial"]
        if plan or qa_splits == 2 or w_qr_quant_mode == 2
        else qa_matmul_fp32
    )
    if plan:
        front_raw = qa_partial.view(-1)
        qa_columns = plan.private_width - prefill_padded_kv_width(Dr)
        kva_element_offset = plan.group_rows * qa_columns
        tail_rows = kva_matmul_fp32.shape[0]
        kva_matmul_fp32 = front_raw[
            kva_element_offset : kva_element_offset + tail_rows * (KV_ELEMENTS + Dr)
        ].view(tail_rows, KV_ELEMENTS + Dr)
        kv_norm_fp32 = kva_matmul_fp32.as_strided(
            (tail_rows, KV_ELEMENTS), (KV_ELEMENTS + Dr, 1)
        )
    return kv_norm_fp32, kva_matmul_fp32, q_rope_bf16, qa_partial


def _rope_input_view(rope, width, rope_mode, scratch, projection):
    if width and rope_mode:
        return rope
    if width:
        rows = projection.shape[0]
        return scratch.view(-1)[: rows * width].view(rows, width)
    return scratch.as_strided((0, 0), (0, 1))


def _projection_storage_views(w_qr_quant_mode, x, wqa, wqb, wkva):
    if w_qr_quant_mode == 1:
        return wkva, wqa, wqb, x
    x_view = x.view(_torch.uint8)
    wqa_view, wqb_view, wkva_view = (
        weight.view(_torch.uint8) for weight in (wqa, wqb, wkva)
    )
    return wkva_view, wqa_view, wqb_view, x_view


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
_FAKE_METADATA_ARGUMENTS = (
    "x",
    "wkb",
    "descale_x",
    "descale_wqa",
    "descale_wqb",
    "descale_wkva",
    "norm_weight_qa",
    "w_qr_quant_mode",
    "qkv_quant_mode",
    "rope_sin",
    "rope_cos",
    "norm_eps",
    "cache_mode",
    "qr_scale",
    "kvr_scale",
    "rope_mode",
    "return_qr",
    "_graph_byte_scales",
)


def _fake_output_metadata(
    x,
    wkb,
    descale_x,
    descale_wqa,
    descale_wqb,
    descale_wkva,
    norm_weight_qa,
    w_qr_quant_mode,
    qkv_quant_mode,
    rope_sin,
    rope_cos,
    norm_eps,
    cache_mode,
    qr_scale,
    kvr_scale,
    rope_mode,
    return_qr,
    _graph_byte_scales,
):
    T, N, q_lora, Dr = validate_fake_inputs(
        x,
        wkb,
        norm_weight_qa,
        (descale_x, descale_wqa, descale_wqb, descale_wkva),
        w_qr_quant_mode,
        qkv_quant_mode,
        cache_mode,
        rope_mode,
        return_qr,
        (norm_eps, qr_scale, kvr_scale),
        (rope_sin, rope_cos),
        _graph_byte_scales,
    )
    specs = make_output_specs(
        T, N, q_lora, Dr, w_qr_quant_mode, qkv_quant_mode, return_qr
    )
    return tuple(x.new_empty(shape, dtype=dtype) for shape, dtype in specs)


def fake_outputs(*args, **attrs):
    bound = _FAKE_SIGNATURE.bind(*args, **attrs)
    bound.apply_defaults()
    return _fake_output_metadata(
        **{name: bound.arguments[name] for name in _FAKE_METADATA_ARGUMENTS}
    )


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
        for name in ("descale_x", "descale_wqa", "descale_wqb", "descale_wkva"):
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
    existing = getattr(_torch.ops.cannbotdsl_quant_mla_prolog, "quant_mla_prolog", None)
    if existing is not None:
        _validate_registered_torch_schemas(registrations)
        return
    _LIBRARY = _torch.library.Library("cannbotdsl_quant_mla_prolog", "FRAGMENT")
    for name, schema, implementation, fake in registrations:
        _LIBRARY.define(schema)
        _LIBRARY.impl(name, _with_torch_dfx(implementation), "PrivateUse1")
        _torch.library.register_fake("cannbotdsl_quant_mla_prolog::" + name)(
            _with_torch_dfx(fake)
        )


def _validate_registered_torch_schemas(registrations):
    for name, schema, _, _ in registrations:
        registered = getattr(_torch.ops.cannbotdsl_quant_mla_prolog, name, None)
        expected = _torch._C.parse_schema("cannbotdsl_quant_mla_prolog::" + schema)
        if registered is None or str(registered.default._schema) != str(expected):
            raise RuntimeError(
                "quant_mla_prolog is already registered with another schema"
            )


if hasattr(_torch, "library"):
    register_torch()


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
        and _torch.npu.is_current_stream_capturing()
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
        _torch.ops.cannbotdsl_quant_mla_prolog._quant_mla_prolog_graph.default
        if graph_execution
        else _torch.ops.cannbotdsl_quant_mla_prolog.quant_mla_prolog.default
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


def default_profiles():
    profiles = []
    dimensions = range(1024, 8193, 256)
    widths = (640, 1024, 1536, 2048)
    modes = sorted(_VALID_PAIRS)
    layouts = ("ND", "NZ")
    rope_modes = (0, 1, 2)
    for dim, q_lora, (
        qkv_quant_mode,
        w_qr_quant_mode,
    ), weight_format, rope_mode in product(
        dimensions, widths, modes, layouts, rope_modes
    ):
        _append_dispatch_profiles(
            q_lora,
            w_qr_quant_mode,
            qkv_quant_mode,
            profiles,
            dim,
            rope_mode,
            weight_format,
        )
    return profiles


def _append_dispatch_profiles(
    q_lora, w_qr_quant_mode, qkv_quant_mode, profiles, dim, rope_mode, weight_format
):
    token_samples = (
        (1, 17, 33, 129)
        if split_hif_qkv3_native(q_lora, w_qr_quant_mode, qkv_quant_mode)
        else (1,)
    )
    for tokens in token_samples:
        profiles.append(
            dict(
                T=tokens,
                dim=dim,
                q_lora=q_lora,
                N=1,
                Dn=128,
                Dr=64,
                w_qr_quant_mode=w_qr_quant_mode,
                qkv_quant_mode=qkv_quant_mode,
                cache_mode=0,
                rope_mode=rope_mode,
                weight_format=weight_format,
            )
        )


def program_configs(profile):
    (T, dim, q_lora, N, Dn, Dr, w_qr_quant_mode, qkv_quant_mode, weight_format) = (
        validate_deployment_profile(profile)
    )
    if T == 0:
        return []
    parameters = program_parameters(
        T,
        dim,
        q_lora,
        N,
        Dn,
        Dr,
        w_qr_quant_mode,
        qkv_quant_mode,
        weight_format == "NZ",
        1,
    )
    reduction, *fields = parameters.native_key
    return [(reduction[0], *fields, *reduction[1:])]


def native_program_configs():
    configs = {
        config for profile in default_profiles() for config in program_configs(profile)
    }
    return sorted(configs)


@_aot.compile_cache
def compile_export_variant(
    small_token_l1_tile,
    q_lora,
    w_qr_quant_mode,
    qkv_quant_mode,
    weight_is_nz,
    token_capacity=-1,
):
    reduction = (small_token_l1_tile,)
    if token_capacity >= 0:
        reduction += (token_capacity,)
    key = (reduction, q_lora, w_qr_quant_mode, qkv_quant_mode, weight_is_nz)
    parameters = canonical_program_parameters(*key)
    session = _current_collection()
    if session is None:
        return build_fused_program(parameters)
    compilations = []
    with _observe_compilations(lambda artifact, source: compilations.append(artifact)):
        program = build_fused_program(parameters)
    try:
        if len(compilations) != 1:
            raise RuntimeError("MLA export must compile exactly one Program")
        session.add_task_metadata(
            "mla_dispatch",
            dict(
                schema_version=1,
                compile_key=native_dispatch_key(key),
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
        compile_export_variant(*parameters)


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
    qr_shape = (T, q_lora) if return_qr else (0,)
    descale_qr_shape = (
        ((T, q_lora // 32) if w_qr_quant_mode == 1 else (int(T != 0),))
        if return_qr
        else (0,)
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
    if raw.data_ptr() != scale.data_ptr() or _torch_npu.get_npu_format(raw) not in (
        0,
        2,
    ):
        raise ValueError(
            "MX scale DLPack import must provide a zero-copy linear byte view"
        )
    scale.record_stream(_torch.npu.current_stream(scale.device))
    return raw.view(outputs // 16, groups, 16, pair)
