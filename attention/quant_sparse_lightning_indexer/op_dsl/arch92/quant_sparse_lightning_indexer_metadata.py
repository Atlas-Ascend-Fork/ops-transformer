# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""QSLI AICPU scheduling for the A6 LI/LD metadata layout.

A6 stores the actual AIC/AIV counts in an eight-word header. LI records
follow the header and LD records follow the last AIC slot. Each record
contains eight int32 values. The remaining output capacity is cleared.
"""

__all__ = ["quant_sparse_lightning_indexer_metadata"]

from functools import lru_cache
import tempfile
from typing import NamedTuple, Optional
import torch
import cannbotdsl as cbd
import cannbotdsl.aicpu as aicpu


from .impl.quant_sparse_lightning_indexer_checks import (
    _validate_metadata_inputs,
    _validate_pa_metadata,
    _validate_tnd_metadata,
)

from .impl.quant_sparse_lightning_indexer_common import (
    A6_LI_RECORD_START,
    A6_METADATA_AIC_INDEX,
    A6_METADATA_AIV_INDEX,
    A6_METADATA_ELEMENTS,
    METADATA_FIELDS,
    N2,
    CANDIDATE_CAPACITY,
    N1,
    CANDIDATE_BLOCK_SIZE,
    TILE_N as S2_TILE_TOKENS,
    _get_worker_count,)

LI_WORKSPACE_OFFSET_FIELD = 7  # LI 记录第 7 字段：本行首个 LD 工作区位置。
# 按列存储每行的 Tile 数、整块开销、尾块开销、有效行数、Batch 和序列内行号。
SCHEDULER_FIELDS = 6
ACTIVE_COLUMN = 3
BATCH_COLUMN = 4
QUERY_COLUMN = 5


class Args:
    cu: aicpu.gm_in(aicpu.I32)
    cu_k: aicpu.gm_in(aicpu.I32)
    used_q: aicpu.gm_in(aicpu.I32)
    used_k: aicpu.gm_in(aicpu.I32)
    residual: aicpu.gm_in(aicpu.I32)
    candidate_length: aicpu.gm_in(aicpu.I32)
    output: aicpu.gm_out(aicpu.I32)
    scratch: aicpu.gm_out(aicpu.I64)
    has_cu: aicpu.U32
    has_cu_k: aicpu.U32
    has_q: aicpu.U32
    has_k: aicpu.U32
    has_residual: aicpu.U32
    mask: aicpu.U32
    ratio: aicpu.U32
    total_q: aicpu.I64
    batch: aicpu.I64
    capacity: aicpu.I64
    workers: aicpu.I64
    heads: aicpu.I64


def _check_sequence(cu, used, has_cu, has_used, batch, fixed_length):
    if has_cu != 0 and cu[0] != 0:
        return 0
    for i in range(batch):
        if has_cu != 0 and cu[i] > cu[i + 1]:
            return 0
        if has_used != 0:
            if used[i] < 0:
                return 0
            if has_cu == 0 and fixed_length > 0 and used[i] > fixed_length:
                return 0
            if has_cu != 0 and used[i] > cu[i + 1] - cu[i]:
                return 0
    return 1


@aicpu.aicpu_kernel
def metadata_kernel(args: Args):
    """按候选 tile 数分配 LI 区间。多个核分担同一行时，另外生成 LD 归并记录。"""
    elements = A6_METADATA_ELEMENTS
    li_start = A6_LI_RECORD_START
    ld_start = li_start + args.workers
    vectors = args.workers
    for i in range(elements):
        args.output[i] = 0
    fixed_q = args.total_q // args.batch
    if _check_sequence(args.cu, args.used_q, args.has_cu, args.has_q, args.batch, fixed_q) == 0:
        return 1
    if _check_sequence(args.cu_k, args.used_k, args.has_cu_k, args.has_k, args.batch, args.capacity) == 0:
        return 1
    if args.has_residual != 0:
        for i in range(args.batch):
            if args.residual[i] < 0 or args.residual[i] >= args.ratio:
                return 1
    groups = args.total_q
    if args.has_cu != 0 and args.cu[args.batch] != groups:
        return 1
    for i in range(groups):
        if args.candidate_length[i] < 0 or args.candidate_length[i] > CANDIDATE_CAPACITY:
            return 1
    workers = args.workers
    args.output[A6_METADATA_AIC_INDEX] = workers
    args.output[A6_METADATA_AIV_INDEX] = vectors
    # 每个 Query 对应一行。根据可见候选数和有效头数估算整块与尾块开销。
    total_cost = 0
    batch_idx = 0
    for g in range(0, groups):
        begin = 0
        end = groups
        if args.has_cu != 0:
            while batch_idx + 1 < args.batch and g >= args.cu[batch_idx + 1]:
                batch_idx += 1
            begin = args.cu[batch_idx]
            end = args.cu[batch_idx + 1]
        else:
            batch_idx = g // fixed_q
            begin = batch_idx * fixed_q
            end = begin + fixed_q
        qoff = g - begin
        used = end - begin
        if args.has_q != 0:
            used = args.used_q[batch_idx]
        active = min(1, max(0, used - qoff))
        actual = args.capacity
        if args.has_k != 0:
            actual = args.used_k[batch_idx]
        elif args.has_cu_k != 0:
            actual = args.cu_k[batch_idx + 1] - args.cu_k[batch_idx]
        rem = 0
        if args.mask == 3 and args.ratio != 1 and args.has_residual != 0:
            rem = args.residual[batch_idx]
        visible = actual
        if args.mask == 3:
            visible = min(
                actual, max(0, (actual * args.ratio + rem - used + qoff + active) // args.ratio))
        length = args.candidate_length[g] * CANDIDATE_BLOCK_SIZE
        if active == 0 or visible == 0:
            length = 0
        n = (length + S2_TILE_TOKENS - 1) // S2_TILE_TOKENS
        args.scratch[0 + (g)] = n
        args.scratch[groups + (g)] = 4 * (6 * ((active * args.heads + 15) // 16) + 20)
        tail = length % S2_TILE_TOKENS
        args.scratch[2 * groups + (g)] = args.scratch[groups + (g)]
        if tail != 0:
            args.scratch[2 * groups + (g)] = ((tail + 127) // 128) * 6 * (
                (active * args.heads + 15) // 16) + 10 * ((tail + 63) // 64)
        if n > 0:
            row_cost = (n - 1) * args.scratch[groups + (g)] + args.scratch[2 * groups + (g)]
            total_cost += row_cost
        args.scratch[ACTIVE_COLUMN * groups + g] = active
        args.scratch[BATCH_COLUMN * groups + g] = batch_idx
        args.scratch[QUERY_COLUMN * groups + g] = qoff
    # ASC AssignByBatch -> AssignByRow -> AssignByBlock -> ForceAssign.
    # The cursor is a lexicographic (B, M, S2) boundary. No per-query split cap.
    first_group = zeros(aicpu.I64, workers)
    last_group = zeros(aicpu.I64, workers)
    first_tile = zeros(aicpu.I64, workers)
    last_tile = zeros(aicpu.I64, workers)
    g = 0
    at = 0
    remaining = total_cost
    used_cores = 0
    for c in range(workers):
        if g >= groups or remaining <= 0:
            break
        first_group[c] = g
        first_tile[c] = at
        limit = remaining // (workers - c)
        used = 0
        blocks = 0
        # Assign remaining complete batches with ASC half-last-block tolerance.
        while g < groups:
            batch_idx = args.scratch[BATCH_COLUMN * groups + g]
            end = g
            batch_cost = 0
            batch_blocks = 0
            batch_last = 0
            while end < groups and args.scratch[BATCH_COLUMN * groups + end] == batch_idx:
                n = args.scratch[end]
                start = 0
                if end == g:
                    start = at
                if n > start:
                    batch_cost += (n - start - 1) * args.scratch[groups + end] + args.scratch[
                        2 * groups + end]
                    batch_blocks += n - start
                    batch_last = args.scratch[2 * groups + end]
                end += 1
            if batch_cost != 0 and used + batch_cost > limit + batch_last // 2:
                break
            used += batch_cost
            blocks += batch_blocks
            g = end
            at = 0
        # Assign complete M rows.
        while g < groups:
            n = args.scratch[g]
            row_cost = 0
            if n > at:
                row_cost = (n - at - 1) * args.scratch[groups + g] + args.scratch[2 * groups + g]
            if used + row_cost > limit + args.scratch[2 * groups + g] // 2:
                break
            used += row_cost
            blocks += n - at
            g += 1
            at = 0
        # 整行分配后，按 S2 计算块拆分当前行，跨核行交给 LD 归并。
        if g < groups:
            n = args.scratch[g]
            while at < n:
                cost = args.scratch[groups + g]
                if at == n - 1:
                    cost = args.scratch[2 * groups + g]
                if used + cost > limit + cost // 2:
                    break
                used += cost
                blocks += 1
                at += 1
            if blocks == 0 and at < n:
                cost = args.scratch[groups + g]
                if at == n - 1:
                    cost = args.scratch[2 * groups + g]
                used += cost
                at += 1
            if at >= n:
                g += 1
                at = 0
        remaining -= used
        if remaining <= 0:
            g = groups
            at = 0
        last_group[c] = g
        last_tile[c] = at
        used_cores = c + 1
    if used_cores == 0:
        used_cores = 1
        first_group[0] = 0
        last_group[0] = groups
    for c in range(used_cores):
        li_dst = (li_start + c) * METADATA_FIELDS
        args.output[li_dst] = 1
        start = first_group[c]
        end = last_group[c]
        if start < groups:
            args.output[li_dst + 1] = args.scratch[BATCH_COLUMN * groups + start]
            m = args.scratch[QUERY_COLUMN * groups + start]
            args.output[li_dst + 2] = m
            args.output[li_dst + 3] = first_tile[c]
        if end < groups:
            args.output[li_dst + 4] = args.scratch[BATCH_COLUMN * groups + end]
            m = args.scratch[QUERY_COLUMN * groups + end]
            args.output[li_dst + 5] = m
            args.output[li_dst + 6] = last_tile[c]
        else:
            args.output[li_dst + 4] = args.batch
    # Record only cross-core rows. Compact workspace slots follow ASC FD order.
    fd_group = zeros(aicpu.I64, workers)
    fd_parts = zeros(aicpu.I64, workers)
    fd_base = zeros(aicpu.I64, workers)
    fd_rows = zeros(aicpu.I64, workers)
    fd_num = 0
    workspace = 0
    total_fd_load = 0
    c = 0
    while c < used_cores - 1:
        if last_tile[c] > 0:
            group = last_group[c]
            first = c
            end = c + 1
            while end < used_cores - 1 and last_group[end] == group and last_tile[end] > 0:
                end += 1
            parts = end - first + 1
            fd_group[fd_num] = group
            fd_parts[fd_num] = parts
            fd_base[fd_num] = workspace
            fd_rows[fd_num] = args.scratch[ACTIVE_COLUMN * groups + group]
            total_fd_load += parts * fd_rows[fd_num]
            workspace += parts
            fd_num += 1
            c = end
        else:
            c += 1
    # ASC firstFdDataWorkspaceIdx is the running partial-slot cursor, including
    # cores whose work is entirely unsplit.
    for owner in range(used_cores):
        cursor = workspace
        for f in range(fd_num):
            if first_group[owner] <= fd_group[f]:
                cursor = fd_base[f]
                if first_group[owner] == fd_group[f]:
                    for previous in range(owner):
                        if last_group[previous] == fd_group[f] and last_tile[previous] > 0:
                            cursor += 1
                break
        args.output[(li_start + owner) * METADATA_FIELDS + LI_WORKSPACE_OFFSET_FIELD] = cursor
    # ASC SplitFD balances parts * M rows over the available AIVs.
    average = (total_fd_load + vectors - 1) // vectors
    spare = vectors - fd_num
    vector = 0
    for f in range(fd_num):
        count = 1
        row_chunk = fd_rows[f]
        if spare > 0:
            count = max(1, fd_parts[f] * fd_rows[f] // average)
            row_chunk = (fd_rows[f] + count - 1) // count
            count = (fd_rows[f] + row_chunk - 1) // row_chunk
            count = min(count, spare + 1)
        group = fd_group[f]
        m = args.scratch[QUERY_COLUMN * groups + group]
        for v in range(count):
            dst = (ld_start + vector) * METADATA_FIELDS
            args.output[dst] = 1
            args.output[dst + 1] = args.scratch[BATCH_COLUMN * groups + group]
            args.output[dst + 2] = m
            args.output[dst + 3] = fd_base[f]
            args.output[dst + 4] = fd_parts[f]
            args.output[dst + 5] = v * row_chunk
            rows = row_chunk
            if v == count - 1:
                rows = fd_rows[f] - v * row_chunk
            args.output[dst + 6] = rows
            vector += 1
        spare -= count - 1

    return 0


@lru_cache(None)
def _compiled_metadata():
    from pathlib import Path
    from cannbotdsl.aicpu import toolchain

    binary = Path(__file__).parent / "_aicpu" / "qsli_metadata_kernel_a6_cv11_v2.so"
    if binary.is_file():
        return None, toolchain.CompiledAicpuKernel(
            str(binary), metadata_kernel.spec, name="metadata_kernel", launch_mode="interface")
    directory = tempfile.TemporaryDirectory(prefix="qsli_metadata_aicpu_")
    return directory, toolchain.compile_aicpu_kernel(
        metadata_kernel, workdir=directory.name, launch_mode="interface")


class _MetadataSequences(NamedTuple):
    candidate_block_length: torch.Tensor
    cu_seqlens_q: Optional[torch.Tensor]
    cu_seqlens_k: Optional[torch.Tensor]
    seqused_q: Optional[torch.Tensor]
    seqused_k: Optional[torch.Tensor]
    cmp_residual_k: Optional[torch.Tensor]


class _MetadataOptions(NamedTuple):
    batch_size: Optional[int]
    max_seqlen_q: int
    max_seqlen_k: int
    num_heads_q: int
    num_heads_k: int
    head_dim: int
    topk: int
    quant_mode: int
    candidate_block_size: int
    mask_mode: int
    cmp_ratio: int
    layout_q: str
    layout_k: str


def quant_sparse_lightning_indexer_metadata(candidate_block_length, cu_seqlens_q=None, cu_seqlens_k=None,
                                            seqused_q=None, seqused_k=None, cmp_residual_k=None, *, batch_size=None,
                                            max_seqlen_q=-1, max_seqlen_k=-1, num_heads_q, num_heads_k, head_dim,
                                            topk, quant_mode, candidate_block_size, mask_mode=0, cmp_ratio=1,
                                            layout_q="TND", layout_k="TND"):
    """在 AICPU 上按有效候选块数量划分 LI 任务，返回含跨核归并记录的 2048 个 int32。"""
    seq = _MetadataSequences(candidate_block_length, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, cmp_residual_k)
    options = _MetadataOptions(
        batch_size=batch_size, max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
        num_heads_q=num_heads_q, num_heads_k=num_heads_k, head_dim=head_dim, topk=topk,
        quant_mode=quant_mode, candidate_block_size=candidate_block_size, mask_mode=mask_mode,
        cmp_ratio=cmp_ratio, layout_q=layout_q, layout_k=layout_k)
    _validate_metadata_inputs(seq, options)
    fixed_batch = None
    if layout_q == "BSND":
        fixed_batch, query_length = map(int, candidate_block_length.shape[:2])
        seq = seq._replace(candidate_block_length=candidate_block_length.view(-1, 1))
        options = options._replace(
            batch_size=None,
            max_seqlen_q=query_length if int(max_seqlen_q) == -1 else max_seqlen_q,
            layout_q="TND", layout_k="TND" if layout_k == "BSND" else layout_k)
    if options.layout_k == "TND":
        batch = _validate_tnd_metadata(seq, options, fixed_batch)
        capacity = int(max_seqlen_k) if fixed_batch is not None else 0
        # 连续 K 沿用完整 Cube 行宽估算，PA 按实际头数估算。
        heads = N1
    else:
        batch = _validate_pa_metadata(seq, options, fixed_batch)
        capacity = -1  # PA 的有效长度由 seqused_k 给出。
        heads = num_heads_q
    return _build_metadata(seq, batch, capacity, heads, int(mask_mode), int(cmp_ratio))


def _build_metadata(seq, batch, capacity, heads, mask, ratio):
    """从候选长度推导行数和设备，在当前流上生成 LI/LD 分核表。"""
    lengths = seq.candidate_block_length
    device = lengths.device
    rows = lengths.numel()
    stream = torch.npu.current_stream(device.index)
    workers = _get_worker_count(cbd.get_platform_info(stream=stream))
    output = torch.empty((A6_METADATA_ELEMENTS,), dtype=torch.int32, device=device)
    scratch = torch.empty((rows * SCHEDULER_FIELDS,), dtype=torch.int64, device=device)
    _, compiled = _compiled_metadata()
    tensors = dict(cu=seq.cu_seqlens_q, cu_k=seq.cu_seqlens_k, used_q=seq.seqused_q, used_k=seq.seqused_k,
                   residual=seq.cmp_residual_k, candidate_length=lengths)
    compiled.launch(
        aicpu.current_raw_stream(device.index),
        **{name: 0 if tensor is None else tensor.data_ptr() for name, tensor in tensors.items()},
        output=output.data_ptr(), scratch=scratch.data_ptr(), has_cu=int(seq.cu_seqlens_q is not None),
        has_cu_k=int(seq.cu_seqlens_k is not None), has_q=int(seq.seqused_q is not None),
        has_k=int(seq.seqused_k is not None), has_residual=int(seq.cmp_residual_k is not None),
        mask=mask, ratio=ratio, total_q=rows, batch=batch, capacity=capacity, workers=workers, heads=heads)
    scratch.record_stream(stream)
    for tensor in tensors.values():
        if tensor is not None:
            tensor.record_stream(stream)
    return output
