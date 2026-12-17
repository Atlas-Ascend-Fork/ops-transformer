# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off
"""Public QLI MXFP4 implementation.

The public ABI is the one in the public interface specification: q is ``uint8[T1,32,64]`` and
k is ``uint8[block_num,block_size,1,64]`` (two packed E2M1 values per byte).
The Torch-facing host layer only validates the public ABI, builds launch
metadata/workspaces, and allocates public outputs.  It never creates
test inputs or computes a CPU reference.  DSL kernels load native FP4 E2M1
into L1/L0 and perform the Cube MX QK product into an FP32 accumulator.
Cube reads paged K and scales directly from GM. FIXPIPE applies ReLU and
delivers BF16 QK tiles to the AIV for weighted reduction and uint16 TopK,
with optional candidate TopK.
"""

from __future__ import annotations

__all__ = ["quant_lightning_indexer"]

import os
from importlib import import_module
from typing import Optional

import torch
import cannbotdsl as cbd
from cannbotdsl.aot import compile_cache, export

# Torch loads the package, while standalone DSL discovery can load the entry directly.
_IMPL_PACKAGE = f"{__package__}.impl" if __package__ else "impl"
common = import_module(f"{_IMPL_PACKAGE}.quant_lightning_indexer_v2_common")
validate = import_module(f"{_IMPL_PACKAGE}.quant_lightning_indexer_v2_validate")
_launch = import_module(f"{_IMPL_PACKAGE}.quant_lightning_indexer_v2_launch")
_metadata_common = import_module(f"{_IMPL_PACKAGE}.quant_lightning_indexer_v2_metadata_common")

_RunnerConfig = common._RunnerConfig
_compile_qli = _launch._compile_qli
_get_compiled_kernel = _launch._get_compiled_kernel
clear_caches = _launch.clear_caches
worker_geometry = _metadata_common.worker_geometry


def _construct_workspace(device, rows, tokens, topk, candidate_enabled, candidates, total_q, split_count, worker_count):
    columns = tokens // common.CANDIDATE_BLOCK_SIZE if candidate_enabled else 1
    candidate_length_elements = 0 if candidate_enabled else total_q * split_count
    size = common._workspace_offsets(rows, tokens, columns, total_q, candidates, topk, candidate_length_elements)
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
    metadata 决定完整任务及 LD 分片，具体 CV 切块由编译配置选择。
    """
    query_heads = validate.validate_inputs(q, k, w, descale_q, descale_k, cu_seqlens_q, cu_seqlens_k, seqused_k,
                                           block_table, layout_q, layout_k)
    output_prefix = tuple(q.shape[:-2])
    batch_size = 1
    if layout_q == "BSND":
        if layout_k not in ("PA_BBND", "BSND"):
            raise ValueError("BSND Q requires PA_BBND or BSND K")
        if cu_seqlens_q is not None or cu_seqlens_k is not None:
            raise ValueError("BSND inputs must not supply cu_seqlens_q/k")
        batch_size, query_length = map(int, q.shape[:2])
        if batch_size <= 0 or query_length <= 0 or batch_size * query_length >= 2**31:
            raise ValueError("BSND query capacity must be positive and fit int32")
        q = q.view(-1, query_heads, common.PACKED_D)
        w = w.view(-1, query_heads)
        descale_q = descale_q.view(-1, query_heads, 2, 2)
        if output_idx_offset is not None:
            if tuple(output_idx_offset.shape) != (batch_size, query_length, 1):
                raise ValueError("BSND output_idx_offset must have shape (B,S1,1)")
            output_idx_offset = output_idx_offset.view(-1, 1)
        if int(max_seqlen_q) == -1:
            max_seqlen_q = query_length
        if layout_k == "BSND":
            if (
                k.ndim != 4
                or int(k.shape[0]) != batch_size
                or tuple(k.shape[2:]) != (common.N2, common.PACKED_D)
            ):
                raise ValueError("BSND K must have shape (B,S2,1,64)")
            if tuple(descale_k.shape) != (*k.shape[:-1], 2, 2):
                raise ValueError("BSND descale_k must have shape (B,S2,1,2,2)")
            if not k.is_contiguous() or not descale_k.is_contiguous():
                raise ValueError("BSND K and descale_k must be contiguous")
            key_length = int(k.shape[1])
            if key_length <= 0 or batch_size * key_length >= 2**31:
                raise ValueError("BSND key capacity must be positive and fit int32")
            k = k.view(-1, common.N2, common.PACKED_D)
            descale_k = descale_k.view(-1, common.N2, 2, 2)
            layout_k = "TND"
    if descale_q is not None and descale_q.dtype == torch.float8_e8m0fnu:
        descale_q = descale_q.view(torch.uint8)
    if descale_k is not None and descale_k.dtype == torch.float8_e8m0fnu:
        descale_k = descale_k.view(torch.uint8)
    tnd_layout = layout_k == "TND"
    if not -1 <= int(max_seqlen_q) < 2**31:
        raise ValueError("Max_seqlen_q must be in [-1, 2147483647]")
    if metadata is None:
        raise ValueError("Metadata is required; call quant_lightning_indexer_metadata before this operator")
    work_rows = common.OWNER_PACK_ROWS
    query, key, weights = q, k, w
    query_dequant_scale, key_dequant_scale = descale_q, descale_k
    validate.validate_key_contract(query, key, key_dequant_scale, quant_mode, layout_k, tnd_layout)
    validate.validate_key_storage(key, key_dequant_scale, block_table, tnd_layout)
    validate.validate_candidate(candidate_topk_blocks, candidate_block_size)
    # Keep this as a Python/JIT specialization constant. Disabled launches
    # compile out Candidate block-max, key generation, TopK and UB resources.
    candidate_enabled = int(candidate_topk_blocks) > 0
    use_native_capacity = int(candidate_topk_blocks) == 2048
    pa_block_size = common.TILE_N if tnd_layout else int(key.shape[1])
    validate.validate_compute_attributes(topk, mask_mode, cmp_ratio)
    t, batch, has_cu_seqlens_q = validate.validate_sequences(query, cu_seqlens_q, seqused_q, seqused_k, cmp_residual_k,
                                                             block_table, output_idx_offset, mask_mode, cmp_ratio,
                                                             batch_size)
    has_seqused_q = seqused_q is not None
    has_seqused_k = seqused_k is not None
    if tnd_layout:
        validate.validate_sequence_tensor("cu_seqlens_k", cu_seqlens_k, (batch + 1,), query.device)
    has_block_table = (
        cu_seqlens_k is not None if tnd_layout else block_table is not None
    )
    if tnd_layout:
        logical_k_capacity = key_length if layout_q == "BSND" else int(key.shape[0])
    else:
        logical_k_capacity = int(block_table.shape[1]) * pa_block_size
    tokens_pad = common.ceil_div(logical_k_capacity, common.TILE_N) * common.TILE_N
    if tokens_pad <= 0:
        raise ValueError("K storage must expose at least one PA page")
    validate.validate_metadata(metadata, q.device)

    # Reuse the metadata allocation for absent dynamic inputs. Zero-length
    # axes guard their loads, and metadata stays alive across the launch.
    empty_sequence = (
        metadata[:0]
        if not (
            has_cu_seqlens_q
            and has_seqused_q
            and has_seqused_k
            and has_block_table
            and cmp_residual_k is not None
        )
        else None
    )
    cu_kernel = cu_seqlens_q if has_cu_seqlens_q else empty_sequence
    seqused_q_kernel = seqused_q if has_seqused_q else empty_sequence
    seqused_k_kernel = seqused_k if has_seqused_k else empty_sequence
    cmp_residual_kernel = (
        cmp_residual_k if cmp_residual_k is not None else empty_sequence
    )
    block_table_kernel = (
        (cu_seqlens_k if tnd_layout else block_table)
        if has_block_table
        else (empty_sequence if tnd_layout else empty_sequence.view(0, 1))
    )

    # Workspace capacity; AICPU metadata owns the actual shard boundaries.
    split_count = common._merge_part_capacity(topk)
    device_index = q.device.index
    stream = torch.npu.current_stream(device_index)
    worker_count = worker_geometry(cbd.get_platform_info(stream=stream))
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
        candidate_length = torch.empty((t * split_count, common.N2), dtype=torch.int32, device=query.device)
        candidate_length_output = candidate_length[:t]
        final_candidate_indices = torch.empty((t, common.N2, kernel_candidate_count), dtype=torch.int32,
                                              device=query.device)
    else:
        candidate_length_output = torch.empty(0, dtype=torch.int32, device=query.device)
        final_candidate_indices = torch.empty(0, dtype=torch.int32, device=query.device)
    final_sparse_indices = torch.empty((t, common.N2, int(topk)), dtype=torch.int32, device=query.device)
    value_buffer = torch.empty((t, common.N2, int(topk)), dtype=torch.bfloat16, device=query.device)
    sparse_values_output = (
        value_buffer
        if return_value
        else torch.empty(0, dtype=torch.bfloat16, device=query.device)
    )
    topk_capacity = common._topk_capacity(topk) if use_native_capacity else int(topk)
    _get_compiled_kernel(
        _RunnerConfig(topk=topk_capacity, candidate_enabled=candidate_enabled, candidate_topk=kernel_candidate_count,
                      key_copy_rows=common._key_copy_rows(pa_block_size, tnd_layout),
                      split_count=common._merge_part_capacity(topk_capacity), n1=common.N1,
                      query_tile_rows=common.QUERY_TILE_ROWS, tnd_layout=tnd_layout)
    )(
        query,
        weights,
        query_dequant_scale,
        cu_kernel,
        seqused_q_kernel,
        seqused_k_kernel,
        cmp_residual_kernel,
        int(cmp_ratio),
        int(mask_mode),
        batch,
        logical_k_capacity,
        block_table_kernel,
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
        *((key.squeeze(1), key_dequant_scale.squeeze(1)) if tnd_layout else ()),
    )

    if output_idx_offset is not None:
        output_idx_offset.record_stream(stream)

    return (
        final_sparse_indices.view(*output_prefix, common.N2, int(topk)),
        sparse_values_output.view(*output_prefix, common.N2, int(topk))
        if return_value
        else sparse_values_output.reshape(-1),
        final_candidate_indices.view(*output_prefix, common.N2, candidate_count)
        if candidate_enabled
        else final_candidate_indices.reshape(-1),
        candidate_length_output.view(*output_prefix, common.N2)
        if candidate_enabled
        else candidate_length_output.reshape(-1),
    )


def _iter_native_aot_configs():
    """Enumerate export profiles with dynamic tensor axes."""
    import json

    defaults = {
        "topk": 512,
        "candidate_enabled": True,
        "candidate_topk": 2048,
        "mask_mode": 3,
        "cmp_ratio": 1,
        "has_cu_seqlens_q": True,
        "has_seqused_q": True,
        "has_seqused_k": True,
        "has_block_table": True,
        "pa_block_size": 128,
        "split_count": 8,
        "n1": common.N1,
        "query_tile_rows": common.QUERY_TILE_ROWS,
        "tnd_layout": False,
    }
    profiles = []
    for enabled in (False, True):
        capacities = common._TOPK_CAPACITIES if enabled else (common.CACHED_TOPK_COUNT,)
        candidate_topk = 2048 if enabled else 1
        for capacity in capacities:
            for tnd, page in ((False, 16), (False, 64), (False, 128), (True, common.TILE_N)):
                profiles.append(
                    dict(topk=capacity, candidate_enabled=enabled, candidate_topk=candidate_topk, pa_block_size=page,
                         tnd_layout=tnd)
                )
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
        if config["candidate_enabled"] and config["candidate_topk"] == 2048:
            config["n1"] = common.N1
            config["topk"] = common._topk_capacity(config["topk"])
            config["split_count"] = common._merge_part_capacity(config["topk"])
        config["key_copy_rows"] = common._key_copy_rows(config["pa_block_size"], config["tnd_layout"])
        runner_config = _RunnerConfig(**{name: config[name] for name in _RunnerConfig._fields})
        if runner_config in exported:
            continue
        exported.add(runner_config)
        yield runner_config


@compile_cache
def _compile_native_aot_variant(topk, candidate_enabled, candidate_topk, key_copy_rows, split_count, n1,
                                query_tile_rows, tnd_layout):
    return _compile_qli(
        _RunnerConfig(topk, candidate_enabled, candidate_topk, key_copy_rows, split_count, n1, query_tile_rows,
                      tnd_layout)
    )


@export("qli")
def export_qli():
    """Collect the configured variants for Native AOT."""
    for variant in _iter_native_aot_configs():
        _compile_native_aot_variant(*variant)
