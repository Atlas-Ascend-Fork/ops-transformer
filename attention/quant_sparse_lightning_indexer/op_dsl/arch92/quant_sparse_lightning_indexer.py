# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""Fused QSLI MXFP4 with metadata-selected LD/no-LD scheduling.

Packed K and E8M0 scales pass through a private GM ring before Cube computes
QK. FIXP sends a full tile to the paired AIV. Its score keys stay in UB.
LD partials are merged in the same kernel after the cross-core barrier.
No-LD records write directly to public outputs.
"""

from __future__ import annotations

__all__ = ["quant_sparse_lightning_indexer"]

import os
from typing import NamedTuple, Optional
import torch
import cannbotdsl as cbd

from .impl.quant_sparse_lightning_indexer_common import (
    CANDIDATE_CAPACITY,
    GATHER_ALIGNMENT,
    MAX_PARTIALS_PER_WORKER,
    MAX_TOPK,
    METADATA_FIELDS,
    N2,
    PACKED_D,
    INDEX_BYTES,
    PARTIAL_INDEX_OFFSET,
    TOPK_CAPACITIES,
    VALUE_BYTES,
    _get_worker_count,
)

from .impl.quant_sparse_lightning_indexer_checks import (
    _normalize_descale_k,
    _validate_compute_inputs,
    _validate_key,
    _validate_normalized_inputs,
    _validate_required_tensors,
    _validate_schedule_metadata,
)

from .impl.quant_sparse_lightning_indexer_kernel import _compile_kernel


class _ComputeInputs(NamedTuple):
    """计算张量。融合存储时 K 已包含 scale，descale_k 归一化为 None。"""

    q: torch.Tensor
    k: torch.Tensor
    w: torch.Tensor
    descale_q: torch.Tensor
    descale_k: Optional[torch.Tensor]
    candidate_block_indices: torch.Tensor
    candidate_block_length: torch.Tensor


class _ComputeSequences(NamedTuple):
    """Q/K 序列边界、有效长度和地址映射。"""

    cu_seqlens_q: Optional[torch.Tensor]
    cu_seqlens_k: Optional[torch.Tensor]
    seqused_q: Optional[torch.Tensor]
    seqused_k: Optional[torch.Tensor]
    cmp_residual_k: Optional[torch.Tensor]
    block_table: Optional[torch.Tensor]
    output_idx_offset: Optional[torch.Tensor]


class _ComputeOptions(NamedTuple):
    topk: int
    candidate_block_size: int
    quant_mode: int
    max_seqlen_q: int
    mask_mode: int
    cmp_ratio: int
    layout_q: str
    layout_k: str
    return_value: bool


_DECODE_LIMIT = 16
_L2_NORMAL = 0
_L2_NOTALLOC_KEEP = 4


def _gather_l2_ctl(max_seqlen_q):
    """按单序列 Q 长度选策略。未知长度沿用默认策略，不读取设备序列或按 B 放大长度。"""
    return _L2_NOTALLOC_KEEP if 0 < int(max_seqlen_q) <= _DECODE_LIMIT else _L2_NORMAL


def _aligned(tensor):
    return tensor.data_ptr() % GATHER_ALIGNMENT == 0 and tensor.stride(0) % GATHER_ALIGNMENT == 0


def _prepare_schedule(metadata, device):
    _validate_schedule_metadata(metadata, device)
    stream = torch.npu.current_stream(device.index)
    workers = _get_worker_count(cbd.get_platform_info(stream=stream))
    return metadata.view(-1, METADATA_FIELDS), workers


def _allocate_workspace(worker_count, topk, device):
    """一次分配中转区和跨核归并区。各区域的类型视图由 Kernel 绑定。"""
    partial_elements = worker_count * MAX_PARTIALS_PER_WORKER * topk
    size = PARTIAL_INDEX_OFFSET + partial_elements * (INDEX_BYTES + VALUE_BYTES)
    return torch.empty((size,), dtype=torch.uint8, device=device)


def quant_sparse_lightning_indexer(q: torch.Tensor, k: torch.Tensor, w: torch.Tensor, descale_q: torch.Tensor,
                                   candidate_block_indices: torch.Tensor, candidate_block_length: torch.Tensor,
                                   cu_seqlens_q: Optional[torch.Tensor] = None,
                                   cu_seqlens_k: Optional[torch.Tensor] = None,
                                   seqused_q: Optional[torch.Tensor] = None,
                                   seqused_k: Optional[torch.Tensor] = None,
                                   cmp_residual_k: Optional[torch.Tensor] = None,
                                   block_table: Optional[torch.Tensor] = None,
                                   output_idx_offset: Optional[torch.Tensor] = None,
                                   metadata: Optional[torch.Tensor] = None, *,
                                   descale_k: Optional[torch.Tensor] = None, topk: int, candidate_block_size: int,
                                   quant_mode: int, max_seqlen_q: int = -1, mask_mode: int = 0, cmp_ratio: int = 1,
                                   layout_q: str = "TND", layout_k: str = "TND",
                                   return_value: bool = False) -> tuple[torch.Tensor, ...]:
    """按布局和 descale_k 是否为空选择 A6 的编译模板。

    Combine 每 8 个 token 存储 512 B K 和 32 B scale，连续输入逐序列补齐。
    Dispatch 保持独立的 K、scale 张量。两种模式的序列长度和输出索引均按 token 计。

    每行只读取候选表开头 candidate_block_length 个逻辑块号，有效长度取值为 0 到 2048。
    调用方需保证有效前缀中的块号属于当前序列，并传入同一批输入生成的分核信息。
    返回逻辑 token 索引和 BF16 分数。return_value 为假时分数张量为空。
    """
    _validate_required_tensors(q, k, w, descale_q)
    inputs = _ComputeInputs(
        q=q, k=k, w=w, descale_q=descale_q, descale_k=_normalize_descale_k(descale_k),
        candidate_block_indices=candidate_block_indices, candidate_block_length=candidate_block_length)
    seq = _ComputeSequences(
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k, seqused_q=seqused_q, seqused_k=seqused_k,
        cmp_residual_k=cmp_residual_k, block_table=block_table, output_idx_offset=output_idx_offset)
    options = _ComputeOptions(
        topk=topk, candidate_block_size=candidate_block_size, quant_mode=quant_mode, max_seqlen_q=max_seqlen_q,
        mask_mode=mask_mode, cmp_ratio=cmp_ratio, layout_q=layout_q, layout_k=layout_k, return_value=return_value)
    _validate_compute_inputs(inputs, seq, options, metadata)
    if options.layout_q == "TND":
        return _run(inputs, seq, options, metadata)
    batch, length = q.shape[:2]
    inputs, seq, options = _normalize_bsnd(inputs, seq, options)
    result = _run(inputs, seq, options, metadata, fixed_batch=int(batch))
    return tuple(value.view(batch, length, N2, int(topk)) if value.numel() else value for value in result)


def _normalize_bsnd(inputs, seq, options):
    """展平 B 和 S1 复用 TND 模板，保留物理 K 长度和各序列独立的块边界。"""
    _, length, heads, _ = inputs.q.shape
    inputs = inputs._replace(
        q=inputs.q.view(-1, heads, PACKED_D),
        w=inputs.w.view(-1, heads),
        descale_q=inputs.descale_q.view(-1, heads, 2, 2),
        candidate_block_indices=inputs.candidate_block_indices.view(-1, N2, CANDIDATE_CAPACITY),
        candidate_block_length=inputs.candidate_block_length.view(-1, N2))
    if seq.output_idx_offset is not None:
        seq = seq._replace(output_idx_offset=seq.output_idx_offset.view(-1, N2))
    if options.layout_k == "BSND":
        scale = inputs.descale_k
        inputs = inputs._replace(k=inputs.k.view(-1, N2, inputs.k.shape[-1]),
                                 descale_k=None if scale is None else scale.view(-1, N2, 2, 2))
    options = options._replace(
        max_seqlen_q=int(length) if int(options.max_seqlen_q) == -1 else options.max_seqlen_q,
        layout_q="TND", layout_k="TND" if options.layout_k == "BSND" else options.layout_k)
    return inputs, seq, options


class _KeyBinding(NamedTuple):
    batch: int
    capacity: int
    key_scale: torch.Tensor
    key_index: Optional[torch.Tensor]
    page_reciprocal: int
    aligned: bool


def _key_binding(inputs, seq, options, fixed_batch):
    """PA 传页表和页大小倒数，连续 K 传序列前缀。融合模板不读取独立 scale。"""
    batch, capacity = _validate_key(inputs, seq, options, fixed_batch)
    k, scale = inputs.k, inputs.descale_k
    key_scale = k[:0].view(0, N2, 2, 2) if scale is None else scale.view(torch.uint8)
    if options.layout_k == "PA_BBND":
        blocks = int(k.shape[1])
        reciprocal = ((1 << 32) + blocks - 1) // blocks
        aligned = _aligned(k) and (scale is None or _aligned(key_scale))
        return _KeyBinding(batch, capacity, key_scale, seq.block_table, reciprocal, aligned)
    aligned = k.data_ptr() % GATHER_ALIGNMENT == 0 and (scale is None or key_scale.data_ptr() % GATHER_ALIGNMENT == 0)
    return _KeyBinding(batch, capacity, key_scale, seq.cu_seqlens_k, 0, aligned)


def _run(inputs, seq, options, metadata, fixed_batch=None):
    """按布局和存储模式选择编译模板，所有模板共用启动参数顺序。"""
    q, w = inputs.q, inputs.w
    indices, lengths = inputs.candidate_block_indices, inputs.candidate_block_length
    rows = int(q.shape[0])
    _validate_normalized_inputs(inputs, seq, options)
    topk = int(options.topk)
    offset = seq.output_idx_offset
    key = _key_binding(inputs, seq, options, fixed_batch)
    metadata, workers = _prepare_schedule(metadata, q.device)
    workspace = _allocate_workspace(workers, topk, q.device)
    empty = lengths.reshape(-1)[:0]
    cu_q = seq.cu_seqlens_q if seq.cu_seqlens_q is not None else empty
    out = torch.empty((rows, N2, topk), dtype=torch.int32, device=q.device)
    values = torch.empty_like(out, dtype=torch.bfloat16)
    program = compile_cached(options.layout_k, _topk_capacity(topk), CANDIDATE_CAPACITY, inputs.descale_k is None)
    program(q, inputs.k, key.key_scale, w, inputs.descale_q.view(torch.float8_e8m0fnu), indices, lengths, cu_q,
            seq.seqused_q if seq.seqused_q is not None else empty,
            key.key_index if key.key_index is not None else empty,
            seq.seqused_k if seq.seqused_k is not None else empty,
            seq.cmp_residual_k if seq.cmp_residual_k is not None else empty,
            int(options.cmp_ratio), int(options.mask_mode), key.page_reciprocal,
            offset if offset is not None else lengths[:0],
            workspace, workers, key.batch, key.capacity, metadata, out, values, int(bool(options.return_value)),
            int(key.aligned), _gather_l2_ctl(options.max_seqlen_q))
    return out, values if options.return_value else values[:0].reshape(-1)


def _topk_capacity(topk):
    for capacity in TOPK_CAPACITIES:
        if topk <= capacity:
            return capacity
    return MAX_TOPK


def _iter_native_aot_configs():
    """Enumerate export profiles with dynamic tensor axes."""
    import json

    defaults = {
        "tokens": 16384,
        "topk": TOPK_CAPACITIES[0],
        "candidate_capacity": CANDIDATE_CAPACITY,
        "mask_mode": 3,
        "cmp_ratio": 1,
        "has_cu": True,
        "has_seqused_q": True,
        "has_seqused_k": True,
        "has_block_table": True,
        "has_output_offset": True,
        "pa_block_size": 128,
        "splits": 8,
        "layout_k": "PA_BBND",
        "combine": None,
    }
    profiles = [
        dict(topk=capacity, layout_k=layout)
        for capacity in TOPK_CAPACITIES
        for layout in ("PA_BBND", "TND")]
    profile_path = os.environ.get("CANNBOTDSL_DS41_PROFILES")
    if profile_path:
        with open(profile_path, encoding="utf-8") as stream:
            profiles = json.load(stream).get("qsli", profiles)
    exported = set()
    for profile in profiles:
        unknown = set(profile) - set(defaults)
        if unknown:
            raise ValueError(f"Unknown export profile fields: {sorted(unknown)}")
        config = dict(defaults, **profile)
        layout_k = config["layout_k"]
        if layout_k not in ("PA_BBND", "TND"):
            raise ValueError("Layout_k export profile must be PA_BBND or TND")
        storage = config["combine"]
        if storage is not None and not isinstance(storage, bool):
            raise ValueError("combine must be a boolean")
        modes = (True, False) if storage is None else (storage,)
        for combine in modes:
            identity = (layout_k, _topk_capacity(config["topk"]), config["candidate_capacity"], combine)
            if identity not in exported:
                exported.add(identity)
                yield identity


@cbd.aot.compile_cache
def compile_cached(layout_k, topk_capacity, candidate_capacity, combine):
    """按 K 布局、存储模式和容量缓存编译结果。运行时与 AOT 导出共用同一组模板。"""
    return _compile_kernel(topk_capacity, candidate_capacity, paged=layout_k == "PA_BBND", combine=combine)


@cbd.aot.export("qsli")
def export_qsli():
    """导出每种 K 布局、存储模式和容量对应的模板，导出前后清空缓存。"""
    compile_cached.cache_clear()
    try:
        for variant in _iter_native_aot_configs():
            compile_cached(*variant).close()
    finally:
        compile_cached.cache_clear()
