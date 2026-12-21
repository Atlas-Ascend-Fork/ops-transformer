# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off
"""QLIv2 公开运行入口与 Native AOT 导出。"""

from __future__ import annotations

import os
from typing import Optional

import cannbotdsl as cbd
import torch

from .impl import quant_lightning_indexer_v2_common as qlicommon
from .impl import quant_lightning_indexer_v2_kernel as qlikernel
from .impl import quant_lightning_indexer_v2_validate as qlivalidate


__all__ = ["quant_lightning_indexer"]
clear_caches = qlikernel.clear_caches
MAX_MERGE_PARTS = 8


def _construct_workspace(device, rows, tokens, topk, candidate_enabled, candidates, total_q, split_count, worker_count):
    columns = tokens // qlicommon.CANDIDATE_BLOCK_SIZE if candidate_enabled else 1
    candidate_length_elements = 0 if candidate_enabled else total_q * split_count
    size = qlicommon.workspace_size(rows, tokens, columns, total_q, candidates, topk, candidate_length_elements)
    elements_per_core = (size // 2 + worker_count - 1) // worker_count
    return torch.empty((worker_count, elements_per_core), dtype=torch.uint16, device=device)


def quant_lightning_indexer(q: torch.Tensor, k: torch.Tensor, w: torch.Tensor, descale_q: torch.Tensor,
                            descale_k: torch.Tensor, cu_seqlens_q: Optional[torch.Tensor] = None,
                            cu_seqlens_k: Optional[torch.Tensor] = None, seqused_q: Optional[torch.Tensor] = None,
                            seqused_k: Optional[torch.Tensor] = None, cmp_residual_k: Optional[torch.Tensor] = None,
                            block_table: Optional[torch.Tensor] = None,
                            output_idx_offset: Optional[torch.Tensor] = None, metadata: Optional[torch.Tensor] = None,
                            *, topk: int, quant_mode: int, max_seqlen_q: int = -1, mask_mode: int = 0,
                            cmp_ratio: int = 1, layout_q: str = "TND", layout_k: str = "TND",
                            return_value: bool = False, candidate_topk_blocks: int = -1,
                            candidate_block_size: int = -1) -> tuple[torch.Tensor, ...]:
    """在 NPU 上执行公开的 N1=1..32、MXFP4 QLI 接口。

    cu_seqlens_q 描述 TND 查询边界；seqused_k 给出每个 batch 的有效 K 长度。
    PA_BBND 通过 block_table 映射物理页，TND K 使用序列边界。
    metadata 分配 Q 行和 LD 分片，Cube 统一按 M64×N512 计算。
    """
    qlivalidate.validate_required_tensors(q, k, w, descale_q, descale_k)
    qlivalidate.validate_layout_inputs(layout_q, layout_k, cu_seqlens_q, cu_seqlens_k, block_table, seqused_k)
    query_heads = qlivalidate.validate_query_heads(q, w, descale_q)
    output_prefix = tuple(q.shape[:-2])
    batch_size = 1
    if layout_q == "BSND":
        batch_size, query_length = qlivalidate.validate_bsnd_query(
            q, layout_k, cu_seqlens_q, cu_seqlens_k, output_idx_offset)
        q = q.view(-1, query_heads, qlicommon.PACKED_D)
        w = w.view(-1, query_heads)
        descale_q = descale_q.view(-1, query_heads, 2, 2)
        if output_idx_offset is not None:
            output_idx_offset = output_idx_offset.view(-1, 1)
        if int(max_seqlen_q) == -1:
            max_seqlen_q = query_length
        if layout_k == "BSND":
            qlivalidate.validate_bsnd_key(k, descale_k, batch_size)
            k = k.view(-1, qlicommon.N2, qlicommon.PACKED_D)
            descale_k = descale_k.view(-1, qlicommon.N2, 2, 2)
            layout_k = "TND"
        layout_q = "TND"
    if descale_q.dtype == torch.float8_e8m0fnu:
        descale_q = descale_q.view(torch.uint8)
    if descale_k.dtype == torch.float8_e8m0fnu:
        descale_k = descale_k.view(torch.uint8)
    work_rows = qlicommon.MAX_QUERY_ROWS_PER_TASK
    query, key, weights = q, k, w
    query_dequant_scale, key_dequant_scale = descale_q, descale_k
    tnd_layout = qlivalidate.validate_public_tensor_contract(
        query, key, key_dequant_scale, quant_mode, layout_q, layout_k, max_seqlen_q, metadata)
    qlivalidate.validate_key_storage(key, key_dequant_scale, block_table, tnd_layout)
    qlivalidate.validate_qli_candidate(candidate_topk_blocks, candidate_block_size)
    # Keep this as a Python/JIT specialization constant. Disabled launches
    # compile out Candidate block-max, key generation, TopK and UB resources.
    candidate_enabled = int(candidate_topk_blocks) > 0
    use_native_capacity = int(candidate_topk_blocks) == qlicommon.NATIVE_CANDIDATE_TOPK
    pa_block_size = qlicommon.TILE_N if tnd_layout else int(key.shape[1])
    qlivalidate.validate_qli_compute_attributes(topk, mask_mode, cmp_ratio, key_dequant_scale.dtype)
    t, batch, has_cu_seqlens_q = qlivalidate.validate_sequences(
        query, cu_seqlens_q, seqused_q, seqused_k, cmp_residual_k, block_table, output_idx_offset, mask_mode,
        cmp_ratio, batch_size)
    has_seqused_q = seqused_q is not None
    has_seqused_k = seqused_k is not None
    if tnd_layout:
        qlivalidate.validate_sequence_tensor("cu_seqlens_k", cu_seqlens_k, (batch + 1,), query.device)
    has_block_table = (
        cu_seqlens_k is not None if tnd_layout else block_table is not None)
    # 双 BSND 的 K 按批次等长存放，TND 仍以总行数作为容量上界。
    logical_k_capacity = (
        int(key.shape[0]) // batch_size if tnd_layout else int(block_table.shape[1]) * pa_block_size)
    tokens_pad = qlicommon.ceil_div(logical_k_capacity, qlicommon.TILE_N) * qlicommon.TILE_N
    qlivalidate.validate_metadata(metadata, query.device)

    # Reuse the metadata allocation for absent dynamic inputs. Zero-length
    # axes guard their loads, and metadata stays alive across the launch.
    empty_sequence = (
        metadata[:0]
        if not (
            has_cu_seqlens_q
            and has_seqused_q
            and has_seqused_k
            and has_block_table
            and cmp_residual_k is not None)
        else None)
    cu_kernel = cu_seqlens_q if has_cu_seqlens_q else empty_sequence
    seqused_q_kernel = seqused_q if has_seqused_q else empty_sequence
    seqused_k_kernel = seqused_k if has_seqused_k else empty_sequence
    cmp_residual_kernel = (
        cmp_residual_k if cmp_residual_k is not None else empty_sequence)
    block_table_kernel = (
        (cu_seqlens_k if tnd_layout else block_table)
        if has_block_table
        else (empty_sequence if tnd_layout else empty_sequence.view(0, 1)))

    # Workspace capacity; AICPU metadata owns the actual shard boundaries.
    split_count = _merge_part_capacity(topk)
    device_index = q.device.index
    stream = torch.npu.current_stream(device_index)
    worker_count = int(cbd.get_platform_info(stream=stream).cube_core_num)
    if not 1 <= worker_count <= qlicommon.LD_RECORD_START:
        raise RuntimeError(
            f"Unsupported Cube core count {worker_count}; LI metadata supports 1..{qlicommon.LD_RECORD_START}")
    workspace_row_count = worker_count * work_rows
    shard_pad = tokens_pad
    # Public outputs and GM scratch are allocation-only Torch calls.  The
    # fused kernel writes every public row, including invalid/padded rows.
    candidate_count = max(0, int(candidate_topk_blocks))
    kernel_candidate_count = max(1, candidate_count)
    workspace = _construct_workspace(query.device, workspace_row_count, shard_pad, int(topk), candidate_enabled,
                                     kernel_candidate_count, t, split_count, worker_count)
    # 输出不与大型临时工作区共享存储，避免调用方持有结果时延长工作区寿命。
    if candidate_enabled:
        candidate_length = torch.empty((t * split_count, qlicommon.N2), dtype=torch.int32, device=query.device)
        candidate_length_output = candidate_length[:t]
        final_candidate_indices = torch.empty(
            (t, qlicommon.N2, kernel_candidate_count), dtype=torch.int32, device=query.device)
    else:
        candidate_length_output = torch.empty(0, dtype=torch.int32, device=query.device)
        final_candidate_indices = torch.empty(0, dtype=torch.int32, device=query.device)
    final_sparse_indices = torch.empty((t, qlicommon.N2, int(topk)), dtype=torch.int32, device=query.device)
    value_buffer = torch.empty((t, qlicommon.N2, int(topk)), dtype=torch.bfloat16, device=query.device)
    sparse_values_output = (
        value_buffer
        if return_value
        else torch.empty(0, dtype=torch.bfloat16, device=query.device))
    topk_capacity = _topk_capacity(topk) if use_native_capacity else int(topk)
    config = qlicommon.RunnerConfig(topk=topk_capacity, candidate_enabled=candidate_enabled,
                                    candidate_topk=kernel_candidate_count,
                                    key_copy_rows=_key_copy_rows(pa_block_size, tnd_layout),
                                    split_count=_merge_part_capacity(topk_capacity),
                                    n1=qlicommon.MAX_QUERY_HEADS if use_native_capacity else query_heads,
                                    tnd_layout=tnd_layout)
    qlikernel.get_compiled_kernel(config)(
        query,
        weights,
        query_dequant_scale,
        cu_kernel,
        seqused_q_kernel,
        seqused_k_kernel,
        cmp_residual_kernel,
        int(cmp_ratio),
        int(mask_mode),
        block_table_kernel,
        batch,
        logical_k_capacity,
        workspace,
        workspace.data_ptr(),
        *((candidate_length,) if candidate_enabled else ()),
        metadata,
        final_sparse_indices,
        value_buffer,
        *((final_candidate_indices,) if candidate_enabled else ()),
        int(bool(return_value)),
        0 if output_idx_offset is None else output_idx_offset.data_ptr(),
        key,
        key_dequant_scale,
        *((key.squeeze(1), key_dequant_scale.squeeze(1)) if tnd_layout else ()))

    if output_idx_offset is not None:
        output_idx_offset.record_stream(stream)

    return (
        final_sparse_indices.view(*output_prefix, qlicommon.N2, int(topk)),
        sparse_values_output.view(*output_prefix, qlicommon.N2, int(topk))
        if return_value
        else sparse_values_output.reshape(-1),
        final_candidate_indices.view(*output_prefix, qlicommon.N2, candidate_count)
        if candidate_enabled
        else final_candidate_indices.reshape(-1),
        candidate_length_output.view(*output_prefix, qlicommon.N2)
        if candidate_enabled
        else candidate_length_output.reshape(-1))


_TOPK_CAPACITIES = (512, 2048, 8192)


def _topk_capacity(topk):
    return next(capacity for capacity in _TOPK_CAPACITIES if topk <= capacity)


def _merge_part_capacity(topk):
    return max(1, min(MAX_MERGE_PARTS, qlicommon.RADIX_TRUNK_LEN // int(topk)))


def _key_copy_rows(page_size, tnd_layout):
    # Keep the existing wide DMA for common page sizes. Every other legal page
    # is aligned to at least 16 rows, so the same 16-row copy never crosses it.
    if tnd_layout:
        return qlicommon.TILE_N
    if page_size % 128 == 0:
        return 128
    if page_size % 64 == 0:
        return 64
    return qlicommon.PA_BLOCK_ALIGNMENT


# 枚举并去重 Native AOT 要预编译的配置。
def _iter_native_aot_configs():
    """Enumerate export profiles with dynamic tensor axes."""
    import json

    defaults = {
        "topk": 512,
        "candidate_enabled": True,
        "candidate_topk": qlicommon.NATIVE_CANDIDATE_TOPK,
        "mask_mode": qlicommon.CAUSAL_MASK,
        "cmp_ratio": 1,
        "has_cu_seqlens_q": True,
        "has_seqused_q": True,
        "has_seqused_k": True,
        "has_block_table": True,
        "pa_block_size": 128,
        "split_count": 8,
        "n1": 32,
        "query_tile_rows": qlicommon.QUERY_TILE_ROWS,
        "tnd_layout": False,
    }
    profiles = []
    for enabled in (False, True):
        capacities = (
            _TOPK_CAPACITIES
            if enabled
            else (qlicommon.TOPK_SELECT_K, qlicommon.TOPK_SELECT_LARGE_K))
        candidate_topk = qlicommon.NATIVE_CANDIDATE_TOPK if enabled else 1
        for capacity in capacities:
            for tnd, page in ((False, 16), (False, 64), (False, 128), (True, qlicommon.TILE_N)):
                profiles.append(
                    dict(topk=capacity, candidate_enabled=enabled, candidate_topk=candidate_topk, pa_block_size=page,
                         tnd_layout=tnd))
    profile_path = os.environ.get("CANNBOTDSL_DS41_PROFILES")
    if profile_path:
        with open(profile_path, encoding="utf-8") as stream:
            profiles = json.load(stream).get("qli", profiles)
    exported = set()
    for profile in profiles:
        unknown = set(profile) - set(defaults)
        if unknown:
            raise ValueError(f"Unknown export profile fields: {sorted(unknown)}")
        config = dict(defaults, **profile)
        # Accept the former profile field when it matches the fixed kernel tile.
        if config.pop("query_tile_rows") != qlicommon.QUERY_TILE_ROWS:
            raise ValueError(f"QLI query_tile_rows is fixed at {qlicommon.QUERY_TILE_ROWS}")
        if config["candidate_enabled"] and config["candidate_topk"] == qlicommon.NATIVE_CANDIDATE_TOPK:
            config["n1"] = qlicommon.MAX_QUERY_HEADS
            config["topk"] = _topk_capacity(config["topk"])
            config["split_count"] = _merge_part_capacity(config["topk"])
        config["key_copy_rows"] = _key_copy_rows(config["pa_block_size"], config["tnd_layout"])
        runner_config = qlicommon.RunnerConfig(**{name: config[name] for name in qlicommon.RunnerConfig._fields})
        if runner_config not in exported:
            exported.add(runner_config)
            yield runner_config


# 将单个 Native AOT 配置交给公共编译函数。
@cbd.aot.compile_cache
def _compile_native_aot_variant(topk, candidate_enabled, candidate_topk, key_copy_rows, split_count, n1, tnd_layout):
    config = qlicommon.RunnerConfig(topk, candidate_enabled, candidate_topk, key_copy_rows, split_count, n1, tnd_layout)
    return qlikernel.compile_qli(config)


@cbd.aot.export("qli")
def export_qli():
    """Collect the configured variants for Native AOT."""
    for variant in _iter_native_aot_configs():
        _compile_native_aot_variant(*variant)
