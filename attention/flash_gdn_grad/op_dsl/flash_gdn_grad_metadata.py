# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FlashGDN 反向的定长 AICPU metadata 与分核调度策略（ABI v2）。

参考 FlashKDA 反向的定长 ABI 设计：
- 固定长度 ``METADATA_WORDS = 1760``（32-word 表头 + 3 套计划 × 36 核 × 16 words），
  与 batch / heads / 序列长度无关；
- AICPU 一次性完成 persistent / chunk / state 三套分核计划，Host 仅回读 32-word 表头
  选择已有执行路径，不再在 Host 构造变长任务表或上传 CSR 表；
- 计算 kernel 通过定长 metadata 与独立的序列长度输入（cu_seqlens / seqused）解码任务。
"""

import os
import atexit
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import weakref
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch

from cannbotdsl import Constexpr, dtypes, get_platform_info
from cannbotdsl.lang.jit import jit
from cannbotdsl.ops.arch import get_block_idx, get_block_num

from cannbotdsl.aicpu import gm_in, gm_out, I32, U32, aicpu_kernel, current_raw_stream
from cannbotdsl.aicpu.toolchain import CompiledAicpuKernel, compile_aicpu_kernel


if __package__:
    from . import flash_gdn_grad_check as _check
    from .flash_gdn_grad_check import (
        CHUNK_SIZE,
        SUPPORTED_HEAD_DIM,
        MAX_AIC_CORES,
        MAX_ACTIVE_AIC_CORES,
        STAGED_FULL_VALUE_ROWS,
        STAGED_SPLIT_VALUE_ROWS,
        MAGIC,
        ABI_VERSION,
        HEADER_MAGIC,
        HEADER_ABI_VERSION,
        HEADER_STATUS,
        HEADER_BATCH,
        HEADER_VALUE_HEADS,
        HEADER_STORAGE_LENGTH,
        HEADER_CHUNK_COUNT,
        HEADER_FLAGS,
        HEADER_QUERY_HEADS,
        HEADER_CORE_NUM,
        HEADER_CHUNK_WORK,
        HEADER_HAS_MASKED,
        HEADER_STATE_PARTS,
        HEADER_PERSIST_BALANCED,
        HEADER_LENGTHS_HASH,
        HEADER_LENGTHS_HASH2,
        HEADER_PLAN_SUMMARIES,
        HEADER_GRADIENT_SLOTS,
        HEADER_CAPACITY,
        HEADER_CORE_CAPACITY,
        HEADER_WORDS,
        PLAN_PERSISTENT,
        PLAN_CHUNK,
        PLAN_STATE,
        PLAN_COUNT,
        PLAN_SUMMARY_WORDS,
        PLAN_ACTIVE_CORES,
        PLAN_UNITS,
        PLAN_TOTAL_WEIGHT,
        PLAN_MAX_LOAD,
        CORE_WORDS,
        CORE_BEGIN_B,
        CORE_BEGIN_N,
        CORE_BEGIN_S,
        CORE_BEGIN_P,
        CORE_END_B,
        CORE_END_N,
        CORE_END_S,
        CORE_END_P,
        CORE_TOKEN_START,
        CORE_CHUNK_PREFIX,
        CORE_VALID_CHUNK_PREFIX,
        CORE_WORK_BEGIN,
        CORE_WORK_END,
        CORE_EST_WEIGHT,
        CORE_ACTIVE,
        CORE_RESERVED,
        METADATA_WORDS,
        TASK_SEQUENCE,
        TASK_COMPACT_TOKEN_START,
        TASK_FIRST_CHUNK,
        TASK_CHUNKS,
        TASK_LENGTH,
        TASK_VALUE_HEAD,
        TASK_FLAT_CHUNK_START,
        TASK_WORDS,
        STATUS_OK,
        STATUS_BAD_CU_START,
        STATUS_BAD_LENGTH,
        STATUS_BAD_PADDED_LENGTH,
        STATUS_BAD_PACKED_END,
        STATUS_BAD_METADATA_CAPACITY,
        INT32_MAX,
        metadata_capacity,
    )
else:
    import flash_gdn_grad_check as _check
    from flash_gdn_grad_check import (
        CHUNK_SIZE,
        SUPPORTED_HEAD_DIM,
        MAX_AIC_CORES,
        MAX_ACTIVE_AIC_CORES,
        STAGED_FULL_VALUE_ROWS,
        STAGED_SPLIT_VALUE_ROWS,
        MAGIC,
        ABI_VERSION,
        HEADER_MAGIC,
        HEADER_ABI_VERSION,
        HEADER_STATUS,
        HEADER_BATCH,
        HEADER_VALUE_HEADS,
        HEADER_STORAGE_LENGTH,
        HEADER_CHUNK_COUNT,
        HEADER_FLAGS,
        HEADER_QUERY_HEADS,
        HEADER_CORE_NUM,
        HEADER_CHUNK_WORK,
        HEADER_HAS_MASKED,
        HEADER_STATE_PARTS,
        HEADER_PERSIST_BALANCED,
        HEADER_LENGTHS_HASH,
        HEADER_LENGTHS_HASH2,
        HEADER_PLAN_SUMMARIES,
        HEADER_GRADIENT_SLOTS,
        HEADER_CAPACITY,
        HEADER_CORE_CAPACITY,
        HEADER_WORDS,
        PLAN_PERSISTENT,
        PLAN_CHUNK,
        PLAN_STATE,
        PLAN_COUNT,
        PLAN_SUMMARY_WORDS,
        PLAN_ACTIVE_CORES,
        PLAN_UNITS,
        PLAN_TOTAL_WEIGHT,
        PLAN_MAX_LOAD,
        CORE_WORDS,
        CORE_BEGIN_B,
        CORE_BEGIN_N,
        CORE_BEGIN_S,
        CORE_BEGIN_P,
        CORE_END_B,
        CORE_END_N,
        CORE_END_S,
        CORE_END_P,
        CORE_TOKEN_START,
        CORE_CHUNK_PREFIX,
        CORE_VALID_CHUNK_PREFIX,
        CORE_WORK_BEGIN,
        CORE_WORK_END,
        CORE_EST_WEIGHT,
        CORE_ACTIVE,
        CORE_RESERVED,
        METADATA_WORDS,
        TASK_SEQUENCE,
        TASK_COMPACT_TOKEN_START,
        TASK_FIRST_CHUNK,
        TASK_CHUNKS,
        TASK_LENGTH,
        TASK_VALUE_HEAD,
        TASK_FLAT_CHUNK_START,
        TASK_WORDS,
        STATUS_OK,
        STATUS_BAD_CU_START,
        STATUS_BAD_LENGTH,
        STATUS_BAD_PADDED_LENGTH,
        STATUS_BAD_PACKED_END,
        STATUS_BAD_METADATA_CAPACITY,
        INT32_MAX,
        metadata_capacity,
    )


def tensor_version(tensor):
    """推理张量没有修改计数器，因此不缓存其读取结果。"""
    try:
        return tensor._version
    except RuntimeError:
        return None


class MetadataTensorCache:
    """按输入、输出的修改版本复用只读调度快照。

    序列边界不能通过绕过版本计数的裸指针写入修改；更换张量或正常原地修改会生成新键。
    输入使用弱引用，防止释放后的地址复用错误命中缓存。
    """

    def __init__(self, limit=8, byte_limit=8 * 1024 * 1024):
        self.entries = OrderedDict()
        self.lock = threading.RLock()
        self.limit = limit
        self.byte_limit = byte_limit

    def get_or_create(self, key, offsets, factory):
        version = tensor_version(offsets) if offsets is not None else 0
        if version is None:
            # 不使用缓存的推理调用也必须与 clear() 串行。
            with self.lock:
                return factory()
        key = (*key, id(offsets) if offsets is not None else None, version)
        with self.lock:
            entry = self.entries.get(key)
            if entry is not None:
                tensor, output_version, reference = entry
                if (reference is None or reference() is offsets) and tensor_version(
                    tensor
                ) == output_version:
                    self.entries.move_to_end(key)
                    return tensor
                del self.entries[key]
            tensor = factory()
            output_version = tensor_version(tensor)
            size = tensor.numel() * tensor.element_size()
            if output_version is not None and size <= self.byte_limit:
                self.entries[key] = (
                    tensor,
                    output_version,
                    weakref.ref(offsets) if offsets is not None else None,
                )
                while (
                    len(self.entries) > self.limit
                    or sum(
                        item[0].numel() * item[0].element_size()
                        for item in self.entries.values()
                    )
                    > self.byte_limit
                ):
                    self.entries.popitem(last=False)
            return tensor

    def clear(self):
        with self.lock:
            self.entries.clear()


class FlashGDNGradMetadataArgs:
    cu_seqlens: gm_in(I32)
    seqused: gm_in(I32)
    metadata: gm_out(I32)
    capacity: U32
    batch: U32
    query_heads: U32
    value_heads: U32
    storage_length: U32
    core_num: U32
    has_cu: U32
    has_seqused: U32
    is_packed: U32


def _aicpu_length(a, sequence):
    length = a.storage_length
    if a.has_cu == 1:
        length = a.cu_seqlens[sequence + 1] - a.cu_seqlens[sequence]
    if a.has_seqused == 1:
        length = a.seqused[sequence]
    return length


def _aicpu_boundary(a, plan, record, endpoint, target):
    token_prefix = 0
    chunk_prefix = 0
    valid_prefix = 0
    work_prefix = 0
    cost_prefix = 0
    parts = a.metadata[HEADER_STATE_PARTS]
    for sequence in range(0, a.batch):
        length = _aicpu_length(a, sequence)
        chunks = (length + CHUNK_SIZE - 1) // CHUNK_SIZE
        valid_chunks = max(chunks, 1)
        units = a.query_heads
        weight = valid_chunks * (a.value_heads // a.query_heads)
        if plan == PLAN_PERSISTENT:
            if a.metadata[HEADER_CHUNK_WORK] * a.value_heads <= INT32_MAX // 25:
                tail_extra = 0
                if length % CHUNK_SIZE != 0:
                    tail_extra = 8
                weight = (16 * valid_chunks + 1 + tail_extra) * (
                    a.value_heads // a.query_heads
                )
        if plan == PLAN_CHUNK:
            units = a.query_heads * valid_chunks
            weight = a.value_heads // a.query_heads
        if plan == PLAN_STATE:
            units = a.value_heads * parts
            weight = valid_chunks
        sequence_cost = units * weight
        target_prefix = cost_prefix
        target_weight = weight
        if plan == PLAN_STATE and parts > 1:
            target_prefix = work_prefix
            target_weight = 1
        if target < target_prefix + units * target_weight:
            local = (
                max(target - target_prefix, 0) + target_weight // 2
            ) // target_weight
            if local < units:
                n = local
                chunk = 0
                part = 0
                if plan == PLAN_CHUNK:
                    n = local // valid_chunks
                    chunk = local % valid_chunks
                if plan == PLAN_STATE:
                    n = local // parts
                    part = local % parts
                a.metadata[record + endpoint + CORE_BEGIN_B] = sequence
                a.metadata[record + endpoint + CORE_BEGIN_N] = n
                a.metadata[record + endpoint + CORE_BEGIN_S] = chunk
                a.metadata[record + endpoint + CORE_BEGIN_P] = part
                if endpoint == 0:
                    a.metadata[record + CORE_TOKEN_START] = token_prefix
                    a.metadata[record + CORE_CHUNK_PREFIX] = chunk_prefix
                    a.metadata[record + CORE_VALID_CHUNK_PREFIX] = valid_prefix
                    a.metadata[record + CORE_WORK_BEGIN] = work_prefix + local
                else:
                    a.metadata[record + CORE_WORK_END] = work_prefix + local
                return cost_prefix + local * weight
        token_prefix += length
        chunk_prefix += chunks
        valid_prefix += valid_chunks
        work_prefix += units
        cost_prefix += sequence_cost
    a.metadata[record + endpoint + CORE_BEGIN_B] = a.batch
    a.metadata[record + endpoint + CORE_BEGIN_N] = 0
    a.metadata[record + endpoint + CORE_BEGIN_S] = 0
    a.metadata[record + endpoint + CORE_BEGIN_P] = 0
    if endpoint == 0:
        a.metadata[record + CORE_TOKEN_START] = token_prefix
        a.metadata[record + CORE_CHUNK_PREFIX] = chunk_prefix
        a.metadata[record + CORE_VALID_CHUNK_PREFIX] = valid_prefix
        a.metadata[record + CORE_WORK_BEGIN] = work_prefix
    else:
        a.metadata[record + CORE_WORK_END] = work_prefix
    return cost_prefix


def _aicpu_persistent_weight(a, sequence):
    length = _aicpu_length(a, sequence)
    chunks = max((length + CHUNK_SIZE - 1) // CHUNK_SIZE, 1)
    weight = chunks * (a.value_heads // a.query_heads)
    if a.metadata[HEADER_CHUNK_WORK] * a.value_heads <= INT32_MAX // 25:
        tail = 0
        if length % CHUNK_SIZE != 0:
            tail = 8
        weight = (16 * chunks + 1 + tail) * (a.value_heads // a.query_heads)
    return weight


def _aicpu_persistent_cores(a, capacity):
    cores = 1
    used = 0
    for sequence in range(0, a.batch):
        weight = _aicpu_persistent_weight(a, sequence)
        if weight > capacity:
            return a.core_num + 1
        units = a.query_heads
        take = min(units, (capacity - used) // weight)
        used += take * weight
        units -= take
        if units > 0:
            cores += 1
            per_core = capacity // weight
            whole = (units - 1) // per_core
            cores += whole
            units -= whole * per_core
            used = units * weight
        if cores > a.core_num:
            return cores
    return cores


def _aicpu_persistent_end(a, start, capacity):
    prefix = 0
    used = 0
    end = start
    for sequence in range(0, a.batch):
        weight = _aicpu_persistent_weight(a, sequence)
        cost = weight * a.query_heads
        if start < prefix + cost:
            first = max(start - prefix, 0) // weight
            remaining = a.query_heads - first
            take = min(remaining, (capacity - used) // weight)
            used += take * weight
            end = prefix + (first + take) * weight
            if take < remaining:
                return end
        prefix += cost
    return end


@aicpu_kernel
def flash_gdn_grad_metadata_kernel(a: FlashGDNGradMetadataArgs):
    # 校验失败时，不得把尚未初始化的计划记录暴露给诊断逻辑。
    for word in range(0, a.capacity):
        a.metadata[word] = 0
    if a.capacity != METADATA_WORDS:
        if a.capacity > HEADER_STATUS:
            a.metadata[HEADER_STATUS] = STATUS_BAD_METADATA_CAPACITY
        return STATUS_BAD_METADATA_CAPACITY
    a.metadata[HEADER_MAGIC] = MAGIC
    a.metadata[HEADER_ABI_VERSION] = ABI_VERSION
    a.metadata[HEADER_STATUS] = STATUS_OK
    a.metadata[HEADER_BATCH] = a.batch
    a.metadata[HEADER_VALUE_HEADS] = a.value_heads
    a.metadata[HEADER_STORAGE_LENGTH] = a.storage_length
    a.metadata[HEADER_FLAGS] = a.has_cu + a.has_seqused + 2 * a.is_packed
    a.metadata[HEADER_QUERY_HEADS] = a.query_heads
    a.metadata[HEADER_CORE_NUM] = a.core_num
    a.metadata[HEADER_CAPACITY] = METADATA_WORDS
    a.metadata[HEADER_CORE_CAPACITY] = MAX_AIC_CORES
    if (
        a.batch < 1
        or a.query_heads < 1
        or a.value_heads < 1
        or a.value_heads % max(a.query_heads, 1) != 0
        or a.core_num < 1
        or a.core_num > MAX_AIC_CORES
    ):
        a.metadata[HEADER_STATUS] = STATUS_BAD_METADATA_CAPACITY
        return STATUS_OK
    if a.has_cu == 1 and a.cu_seqlens[0] != 0:
        a.metadata[HEADER_STATUS] = STATUS_BAD_CU_START
        return STATUS_OK
    parts = 1
    if a.batch * a.value_heads < a.core_num:
        parts = SUPPORTED_HEAD_DIM // STAGED_SPLIT_VALUE_ROWS
    chunk_count = 0
    chunk_work = 0
    persistent_work = 0
    token_count = 0
    hash1 = 1
    hash2 = 7
    for sequence in range(0, a.batch):
        length = _aicpu_length(a, sequence)
        if length < 0:
            a.metadata[HEADER_STATUS] = STATUS_BAD_LENGTH
            return STATUS_OK
        if a.is_packed == 0 and length > a.storage_length:
            a.metadata[HEADER_STATUS] = STATUS_BAD_PADDED_LENGTH
            return STATUS_OK
        if token_count + length > INT32_MAX:
            a.metadata[HEADER_STATUS] = STATUS_BAD_METADATA_CAPACITY
            return STATUS_OK
        token_count += length
        chunks = (length + CHUNK_SIZE - 1) // CHUNK_SIZE
        chunk_count += chunks
        chunk_work += max(chunks, 1)
        tail_extra = 0
        if length % CHUNK_SIZE != 0:
            tail_extra = 8
        persistent_work += 16 * max(chunks, 1) + 1 + tail_extra
        if length == 0 or length % CHUNK_SIZE != 0:
            a.metadata[HEADER_HAS_MASKED] = 1
        hash1 = (hash1 * 131 + length + sequence) % 2147483647
        hash2 = (hash2 * 65599 + length + token_count) % 2147483629
    if a.is_packed == 1 and a.cu_seqlens[a.batch] != a.storage_length:
        a.metadata[HEADER_STATUS] = STATUS_BAD_PACKED_END
        return STATUS_OK
    a.metadata[HEADER_STATE_PARTS] = parts
    if (
        (chunk_count + a.batch) * a.value_heads > INT32_MAX
        or a.batch * a.value_heads * parts > INT32_MAX
        or chunk_work * a.value_heads * parts > INT32_MAX
    ):
        a.metadata[HEADER_STATUS] = STATUS_BAD_METADATA_CAPACITY
        return STATUS_OK
    a.metadata[HEADER_CHUNK_COUNT] = chunk_count
    a.metadata[HEADER_CHUNK_WORK] = chunk_work
    a.metadata[HEADER_LENGTHS_HASH] = hash1
    a.metadata[HEADER_LENGTHS_HASH2] = hash2
    a.metadata[HEADER_GRADIENT_SLOTS] = (chunk_count + a.batch) * a.value_heads
    for plan in range(0, PLAN_COUNT):
        total_weight = chunk_work * a.value_heads
        if plan == PLAN_PERSISTENT:
            if chunk_work * a.value_heads <= INT32_MAX // 25:
                total_weight = persistent_work * a.value_heads
        total_units = a.batch * a.query_heads
        if plan == PLAN_CHUNK:
            total_units = chunk_work * a.query_heads
        if plan == PLAN_STATE:
            total_weight = total_weight * parts
            total_units = a.batch * a.value_heads * parts
        target_total = total_weight
        if plan == PLAN_STATE and parts > 1:
            target_total = total_units
        active_cores = 0
        max_load = 0
        persistent_capacity = total_weight
        persistent_cursor = 0
        if plan == PLAN_PERSISTENT:
            low = (total_weight + a.core_num - 1) // a.core_num
            high = total_weight
            while low < high:
                middle = (low + high) // 2
                if _aicpu_persistent_cores(a, middle) <= a.core_num:
                    high = middle
                else:
                    low = middle + 1
            persistent_capacity = low
        for core in range(0, a.core_num):
            record = HEADER_WORDS + (plan * MAX_AIC_CORES + core) * CORE_WORDS
            start_target = (target_total * core + a.core_num // 2) // a.core_num
            end_target = (target_total * (core + 1) + a.core_num // 2) // a.core_num
            if plan == PLAN_PERSISTENT:
                start_target = persistent_cursor
                end_target = _aicpu_persistent_end(
                    a, persistent_cursor, persistent_capacity
                )
                persistent_cursor = end_target
            start_cost = _aicpu_boundary(a, plan, record, 0, start_target)
            end_cost = _aicpu_boundary(a, plan, record, 4, end_target)
            load = end_cost - start_cost
            a.metadata[record + CORE_EST_WEIGHT] = load
            if load > 0:
                a.metadata[record + CORE_ACTIVE] = 1
                active_cores += 1
            max_load = max(max_load, load)
        summary = HEADER_PLAN_SUMMARIES + plan * PLAN_SUMMARY_WORDS
        a.metadata[summary + PLAN_ACTIVE_CORES] = active_cores
        a.metadata[summary + PLAN_UNITS] = total_units
        a.metadata[summary + PLAN_TOTAL_WEIGHT] = total_weight
        a.metadata[summary + PLAN_MAX_LOAD] = max_load
        if plan == PLAN_PERSISTENT:
            if total_weight * 10 >= max_load * a.core_num * 8:
                a.metadata[HEADER_PERSIST_BALANCED] = 1
    return STATUS_OK


class _CpuMetadataArgs:
    """供 CPU 侧单元测试与 TTK fixture 复用与 AICPU 逐字一致的分核逻辑。"""

    def __init__(
        self,
        cu_seqlens,
        seqused,
        metadata,
        *,
        batch,
        query_heads,
        value_heads,
        storage_length,
        core_num,
        is_packed,
    ):
        self.cu_seqlens = cu_seqlens
        self.seqused = seqused
        self.metadata = metadata
        self.capacity = len(metadata)
        self.batch = int(batch)
        self.query_heads = int(query_heads)
        self.value_heads = int(value_heads)
        self.storage_length = int(storage_length)
        self.core_num = int(core_num)
        self.has_cu = int(cu_seqlens is not None)
        self.has_seqused = int(seqused is not None)
        self.is_packed = int(is_packed)


def build_cpu_metadata_words(
    batch: int,
    query_heads: int,
    value_heads: int,
    storage_length: int,
    *,
    cu_seqlens=None,
    seqused=None,
    layout: str = "TND",
    core_num: int = MAX_ACTIVE_AIC_CORES,
) -> torch.Tensor:
    """在 CPU 上按与 AICPU 完全一致的规则生成定长 int32 metadata，仅用于单测与 TTK fixture。"""
    cu_list = (
        None
        if cu_seqlens is None
        else [
            int(v)
            for v in (
                cu_seqlens.detach().cpu().tolist()
                if isinstance(cu_seqlens, torch.Tensor)
                else cu_seqlens
            )
        ]
    )
    used_list = (
        None
        if seqused is None
        else [
            int(v)
            for v in (
                seqused.detach().cpu().tolist()
                if isinstance(seqused, torch.Tensor)
                else seqused
            )
        ]
    )
    words = [0] * METADATA_WORDS
    args = _CpuMetadataArgs(
        cu_list,
        used_list,
        words,
        batch=batch,
        query_heads=query_heads,
        value_heads=value_heads,
        storage_length=storage_length,
        core_num=core_num,
        is_packed=(layout == "TND"),
    )
    flash_gdn_grad_metadata_kernel.fn(args)
    return torch.tensor(words, dtype=torch.int32)


_COMPILED = None
_COMPILE_LOCK = threading.RLock()
_PENDING_EVENTS = []
_TENSOR_CACHE = MetadataTensorCache()
_HOST_INFO_LOCK = threading.RLock()
_READ_STREAMS = {}


@dataclass(frozen=True)
class MetadataHostInfo:
    header: tuple


def device_guard(device):
    """目标设备已是当前设备时，无需重复设置和恢复。"""
    if torch.device(device).index == torch.npu.current_device():
        return nullcontext()
    return torch.npu.device(device)


def is_graph_capturing(device):
    """只查询当前流；CPU/Meta 路径不触发 NPU 初始化。"""
    target = torch.device(device)
    if target.type not in {"npu", "privateuseone"}:
        return False
    query = getattr(torch.npu, "is_current_stream_capturing", None)
    if query is None:
        return False
    # 常规路径已在目标设备上，直接查询当前流。跨设备调用仍显式切换。
    if target.index is None or target.index == torch.npu.current_device():
        return query()
    with torch.npu.device(device):
        return query()


def _graph_metadata(metadata, **kwargs):
    record = getattr(metadata, "_gdn_graph_metadata", None)
    lengths = (None, None) if record is None else record["lengths"]
    versions = (
        tensor_version(metadata),
        *(tensor_version(t) if t is not None else None for t in lengths),
    )
    return _check.validate_graph_metadata(metadata, record, versions, **kwargs)


def capture_metadata(q, v, layout, metadata, cu_seqlens, seqused):
    """复用图外准备的调度，不生成 metadata、不执行设备到 Host 拷贝。"""
    record = _graph_metadata(metadata)
    head_axis = 2 if layout == "BSND" else 1
    length_axis = 0 if layout == "TND" else 1 if layout == "BSND" else 2
    spec = (
        str(q.device),
        layout,
        record["spec"][2] if layout == "TND" else q.shape[0],
        q.shape[head_axis],
        v.shape[head_axis],
        q.shape[length_axis],
    )
    _graph_metadata(metadata, spec=spec, cu_seqlens=cu_seqlens, seqused=seqused)
    return metadata


def metadata_host_info(metadata):
    """仅首次回读固定 32-word 表头并缓存，不读取变长序列内容。

    专用读取流仅等待已知生成器的完成事件，避免同步计算流中随后提交的无关任务。
    外部构造的张量仍由调用方保证流间依赖。
    """
    if is_graph_capturing(metadata.device):
        return _graph_metadata(metadata)["info"]
    with _HOST_INFO_LOCK:
        version = tensor_version(metadata)
        cached = getattr(metadata, "_gdn_metadata_host_info", None)
        if version is not None and cached is not None and cached[0] == version:
            record = getattr(metadata, "_gdn_graph_metadata", None)
            if record is not None:
                record["info"] = cached[1]
            return cached[1]
        if (
            not isinstance(metadata, torch.Tensor)
            or metadata.ndim != 1
            or metadata.numel() != METADATA_WORDS
            or metadata.dtype != torch.int32
            or not metadata.is_contiguous()
        ):
            raise ValueError(
                f"Backward metadata must be a contiguous int32[{METADATA_WORDS}] tensor"
            )
        ready = getattr(metadata, "_gdn_metadata_ready_event", None)
        if (
            ready is None
            or version is None
            or version != getattr(metadata, "_gdn_metadata_producer_version", None)
        ):
            header = tuple(metadata[:HEADER_WORDS].cpu().tolist())
        else:
            with torch.npu.device(metadata.device):
                key = str(metadata.device)
                stream = _READ_STREAMS.get(key)
                if stream is None:
                    stream = torch.npu.Stream(device=metadata.device)
                    _READ_STREAMS[key] = stream
                with torch.npu.stream(stream):
                    stream.wait_event(ready)
                    metadata.record_stream(stream)
                    header = tuple(metadata[:HEADER_WORDS].cpu().tolist())
        _check._validate_metadata_header(header)
        info = MetadataHostInfo(header)
        if version is not None:
            metadata._gdn_metadata_host_info = (version, info)
        record = getattr(metadata, "_gdn_graph_metadata", None)
        if record is not None:
            record["info"] = info
        return info


@jit
def _sequence_length(metadata, gm_sequence_lengths, sequence):
    length = dtypes.int64(metadata[HEADER_STORAGE_LENGTH])
    flags = dtypes.int64(metadata[HEADER_FLAGS])
    if flags == 3:
        length = dtypes.int64(gm_sequence_lengths[sequence + 1]) - dtypes.int64(
            gm_sequence_lengths[sequence]
        )
    elif flags == 1:
        length = dtypes.int64(gm_sequence_lengths[sequence])
    return length


@jit
def _task_info(metadata, gm_sequence_lengths, task):
    """从独立长度张量与当前核锚点解码任务标量，无需变长任务表。"""
    heads = dtypes.int64(metadata[HEADER_VALUE_HEADS])
    sequence = dtypes.int64(task) // heads
    head = dtypes.int64(task) % heads
    token_start = dtypes.int64(0)
    first_chunk = dtypes.int64(0)
    if sequence > 0:
        anchor = dtypes.int64(0)
        for plan in range(PLAN_COUNT):
            record = (
                HEADER_WORDS + (plan * MAX_AIC_CORES + get_block_idx()) * CORE_WORDS
            )
            candidate = dtypes.int64(metadata[record + CORE_BEGIN_B])
            if (
                metadata[record + CORE_ACTIVE] != 0
                and candidate <= sequence
                and candidate >= anchor
            ):
                anchor = candidate
                token_start = dtypes.int64(metadata[record + CORE_TOKEN_START])
                first_chunk = dtypes.int64(metadata[record + CORE_CHUNK_PREFIX])
        for preceding in range(anchor, sequence):
            preceding_length = _sequence_length(
                metadata, gm_sequence_lengths, preceding
            )
            token_start = token_start + preceding_length
            first_chunk = (
                first_chunk + (preceding_length + CHUNK_SIZE - 1) // CHUNK_SIZE
            )
        if metadata[HEADER_FLAGS] == 3:
            token_start = dtypes.int64(gm_sequence_lengths[sequence])
    length = _sequence_length(metadata, gm_sequence_lengths, sequence)
    chunks = (length + CHUNK_SIZE - 1) // CHUNK_SIZE
    flat_chunk_start = first_chunk * heads + head * chunks
    return (sequence, token_start, first_chunk, chunks, length, head, flat_chunk_start)


@jit
def _owner_loop_bounds(gm_owner_schedule, groups):
    """直接读取定长 metadata 中 PLAN_PERSISTENT 的每核工作区间。"""
    block = dtypes.int64(get_block_idx())
    record = HEADER_WORDS + (PLAN_PERSISTENT * MAX_AIC_CORES + block) * CORE_WORDS
    begin = dtypes.int64(gm_owner_schedule[record + CORE_WORK_BEGIN])
    end = dtypes.int64(gm_owner_schedule[record + CORE_WORK_END])
    step = dtypes.int64(1)
    cores = max(dtypes.int64(gm_owner_schedule[HEADER_CORE_NUM]), 1)
    heads = dtypes.int64(gm_owner_schedule[HEADER_QUERY_HEADS])
    if groups > 0 and gm_owner_schedule[HEADER_BATCH] > 1 and (heads % cores == 0):
        begin = block
        end = groups
        step = cores
    elif groups == 0:
        end = begin
    return begin, end, step


@jit
def _scheduled_owner(gm_owner_schedule, slot):
    return dtypes.int64(slot)


@jit
def _staged_chunk_bounds(metadata, gm_sequence_lengths, task, heads_per_key_head):
    (
        sequence,
        token_start,
        first_chunk,
        chunks,
        length,
        head,
        flat,
    ) = _task_info(metadata, gm_sequence_lengths, task)
    record = HEADER_WORDS + (PLAN_CHUNK * MAX_AIC_CORES + get_block_idx()) * CORE_WORDS
    valid_prefix = dtypes.int64(metadata[record + CORE_VALID_CHUNK_PREFIX])
    anchor = dtypes.int64(metadata[record + CORE_BEGIN_B])
    begin = dtypes.int64(0)
    end = dtypes.int64(0)
    if sequence >= anchor and metadata[record + CORE_ACTIVE] != 0:
        for preceding in range(anchor, sequence):
            preceding_length = _sequence_length(
                metadata, gm_sequence_lengths, preceding
            )
            valid_prefix = valid_prefix + max(
                (preceding_length + CHUNK_SIZE - 1) // CHUNK_SIZE, 1
            )
        query_heads = dtypes.int64(metadata[HEADER_QUERY_HEADS])
        valid_chunks = max(chunks, 1)
        group_base = (
            valid_prefix * query_heads + head // heads_per_key_head * valid_chunks
        )
        begin = max(dtypes.int64(metadata[record + CORE_WORK_BEGIN]) - group_base, 0)
        end = min(
            dtypes.int64(metadata[record + CORE_WORK_END]) - group_base, valid_chunks
        )
        begin = min(begin, valid_chunks)
        end = max(end, begin)
    return begin, end


@jit
def _chunk_task_loop_bounds(metadata, heads_per_key_head):
    record = HEADER_WORDS + (PLAN_CHUNK * MAX_AIC_CORES + get_block_idx()) * CORE_WORDS
    heads = dtypes.int64(metadata[HEADER_QUERY_HEADS])
    first_group = dtypes.int64(metadata[record + CORE_BEGIN_B]) * heads + dtypes.int64(
        metadata[record + CORE_BEGIN_N]
    )
    end_group = dtypes.int64(metadata[record + CORE_END_B]) * heads + dtypes.int64(
        metadata[record + CORE_END_N]
    )
    if metadata[record + CORE_END_S] > 0:
        end_group = end_group + 1
    if metadata[record + CORE_ACTIVE] == 0:
        end_group = first_group
    return first_group * heads_per_key_head, end_group * heads_per_key_head


@jit
def _state_loop_bounds(metadata):
    record = HEADER_WORDS + (PLAN_STATE * MAX_AIC_CORES + get_block_idx()) * CORE_WORDS
    return (
        dtypes.int64(metadata[record + CORE_WORK_BEGIN]),
        dtypes.int64(metadata[record + CORE_WORK_END]),
        dtypes.int64(1),
    )


@jit
def _staged_chunk_start(
    metadata, gm_sequence_lengths, task, heads_per_key_head, block_idx, block_num
):
    """阶段 1/3/4 使用相同的 chunk 归属，同一 GQA 组的 head 固定在同一核。"""
    sequence, token_start, first_chunk, chunks, length, head, flat = _task_info(
        metadata, gm_sequence_lengths, task
    )
    phase = first_chunk
    if heads_per_key_head == 1:
        phase = phase + head
    return (block_idx + block_num - phase % block_num) % block_num


@jit
def _staged_reverse_is_unsplit(task_count, block_num):
    return task_count >= block_num


@jit
def _staged_reverse_loop_bounds(task_count, value_parts: Constexpr[int]):
    return get_block_idx(), task_count * value_parts, get_block_num()


@jit
def _staged_reverse_owner(owner, value_parts: Constexpr[int]):
    return owner // value_parts, owner % value_parts


@dataclass(frozen=True)
class _PersistentOwnerPlan:
    """AICPU 发布的不可变负载均衡统计；Host 不再构造 CSR 表。"""

    balanced: bool
    total_weight: int
    max_load: int
    core_num: int
    loads: tuple = ()
    words: tuple = ()
    modulo_loads: tuple = ()

    @property
    def strategy(self):
        return "persistent" if self.balanced else "staged"


def backward_schedule(metadata, heads, value_heads, core_num):
    """直接读取 AICPU 表头的均衡统计，不再在 Host 做贪心分核。"""
    _check.validate_schedule_inputs(heads, value_heads, core_num)
    info = metadata_host_info(metadata)
    _check.validate_schedule_metadata(info, heads, value_heads, core_num)
    cached = getattr(metadata, "_gdn_backward_owner_plan", None)
    if cached is not None and cached[0] is info:
        return cached[1]
    header = info.header
    summary = HEADER_PLAN_SUMMARIES + PLAN_PERSISTENT * PLAN_SUMMARY_WORDS
    plan = _PersistentOwnerPlan(
        bool(header[HEADER_PERSIST_BALANCED]),
        header[summary + PLAN_TOTAL_WEIGHT],
        header[summary + PLAN_MAX_LOAD],
        core_num,
    )
    metadata._gdn_backward_owner_plan = (info, plan)
    return plan


def owner_schedule_for_launch(
    metadata, heads, value_heads, core_num, staged, plan=None
):
    """定长 metadata 本身即每核调度表，无需额外上传 CSR。"""
    if plan is None:
        backward_schedule(metadata, heads, value_heads, core_num)
    return metadata


def clear_schedule_caches():
    """ABI v2 不在 Host 维护调度计划或设备端 CSR 表缓存。"""
    pass


atexit.register(clear_schedule_caches)


def backward_chunk_paths(metadata, query_heads, value_heads, block_size, staged=False):
    """返回完整 chunk 快速路径是否可用，以及是否需要带掩码的 workspace。"""
    if staged:
        return False, True
    use_full_chunks = query_heads == value_heads and block_size > 1
    needs_masked_chunks = not use_full_chunks or block_size != CHUNK_SIZE
    if use_full_chunks and block_size == CHUNK_SIZE:
        needs_masked_chunks = bool(
            metadata_host_info(metadata).header[HEADER_HAS_MASKED]
        )
    return use_full_chunks, needs_masked_chunks


def backward_gradient_slots(metadata, value_heads, core_num, staged):
    """persistent 复用每核槽位；staged 为各 chunk 和空任务保留独立槽位。"""
    if not staged:
        return core_num
    return metadata_host_info(metadata).header[HEADER_GRADIENT_SLOTS]


@lru_cache(maxsize=16)
def _metadata_core_num(device):
    with device_guard(device):
        info = get_platform_info(stream=torch.npu.current_stream(device))
        cores = int(info.cube_core_num)
        if cores < 1:
            raise RuntimeError("Device reports no Cube cores")
        return min(cores, MAX_ACTIVE_AIC_CORES)


def _metadata_source_sha256():
    """将 AICPU 生成器使用的共享 ABI 常量加入编译输入。"""
    sources = (Path(__file__), Path(_check.__file__))
    return hashlib.sha256(b"".join(path.read_bytes() for path in sources)).hexdigest()


def build_packaged_aicpu(output, target):
    """为算子安装包构建与具体 shape 无关的 metadata 二进制。"""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    compiled = compile_aicpu_kernel(
        flash_gdn_grad_metadata_kernel,
        workdir=str(output),
        launch_mode="interface",
        npu_arch=target,
    )
    binary = Path(compiled.so_path)
    manifest = dict(
        schema=1,
        target=target,
        name=flash_gdn_grad_metadata_kernel.fn.__name__,
        launch_mode="interface",
        metadata_abi=ABI_VERSION,
        binary=binary.name,
        source_sha256=_metadata_source_sha256(),
        binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    # 安装包只携带链接后的二进制及清单，不携带编译中间文件。
    for path in output.iterdir():
        if path.name not in (binary.name, "manifest.json") and path.is_file():
            path.unlink()


def _load_packaged_kernel():
    mode = os.environ.get("CANNBOTDSL_NATIVE_BINARY_MODE", "prefer")
    _check.validate_native_binary_mode(mode)
    root = Path(__file__).parent / "_aicpu" / "flash_gdn_grad_metadata"
    # require 只约束主算子二进制。缺少 AICPU 包时，首次调用编译 metadata 并缓存。
    if mode == "off" or not root.exists():
        return None
    manifest = json.loads((root / "manifest.json").read_text())
    expected_name = flash_gdn_grad_metadata_kernel.fn.__name__
    filename = _check.validate_metadata_manifest(
        manifest,
        expected_name,
        _metadata_source_sha256(),
        os.environ.get("CANNBOTDSL_NPU_ARCH"),
    )
    binary = root / filename
    _check.validate_metadata_checksum(
        hashlib.sha256(binary.read_bytes()).hexdigest(), manifest
    )
    return CompiledAicpuKernel(
        str(binary),
        flash_gdn_grad_metadata_kernel.spec,
        name=expected_name,
        launch_mode="interface",
    )


def _get_compiled_kernel():
    global _COMPILED
    with _COMPILE_LOCK:
        if _COMPILED is None:
            _COMPILED = _load_packaged_kernel()
        if _COMPILED is None:
            workdir = tempfile.mkdtemp(prefix="flash_gdn_grad_metadata_aicpu_")
            _COMPILED = compile_aicpu_kernel(
                flash_gdn_grad_metadata_kernel, workdir=workdir, launch_mode="interface"
            )
        return _COMPILED


def flash_gdn_grad_metadata(
    batch_size: int,
    n_heads_qk: int,
    n_heads_v: int,
    seqlens: int,
    *,
    cu_seqlens: Optional[torch.Tensor] = None,
    seqused: Optional[torch.Tensor] = None,
    headdim_qk: int = 128,
    headdim_v: int = 128,
    layout: str = "TND",
) -> torch.Tensor:
    """根据显式维度和序列长度生成定长 INT32 分核调度表（1760 words）。

    四个必选维度与 Torch 公开接口一致，其余参数只能按关键字传入。
    seqlens 在 BNSD/BSND 中表示存储长度 S，在 TND 中表示总 token 数 T。
    TND 要求 cu_seqlens 为 [B+1]；padded 布局接受 seqused [B]，省略表示全部使用 S。
    两种长度参数互斥；输出位于长度张量所在 NPU，均省略时使用当前 NPU。
    维度或序列边界变化后必须重新生成快照。
    """
    capacity, device = _check.validate_metadata_inputs(
        cu_seqlens,
        seqused,
        batch_size,
        n_heads_qk,
        n_heads_v,
        seqlens,
        headdim_qk,
        headdim_v,
        layout,
    )
    if device is None:
        device = f"npu:{torch.npu.current_device()}"
    if is_graph_capturing(device):
        raise RuntimeError("Generate flash_gdn_grad_metadata outside NPU Graph capture")
    original_lengths = (cu_seqlens, seqused)
    if layout == "TND" and cu_seqlens is None:
        cu_seqlens = torch.tensor([0, seqlens], device=device, dtype=torch.int32)
    core_num = _metadata_core_num(str(device))
    result = _TENSOR_CACHE.get_or_create(
        (
            str(device),
            core_num,
            layout,
            batch_size,
            n_heads_qk,
            n_heads_v,
            seqlens,
            headdim_qk,
            headdim_v,
            seqused is not None,
        ),
        seqused if seqused is not None else cu_seqlens,
        lambda: _launch_metadata(
            device,
            cu_seqlens,
            capacity,
            batch_size,
            n_heads_v,
            seqlens,
            layout == "TND",
            seqused=seqused,
            n_heads_qk=n_heads_qk,
            core_num=core_num,
        ),
    )
    previous = getattr(result, "_gdn_graph_metadata", None)
    result._gdn_graph_metadata = dict(
        owner=id(result),
        spec=(str(result.device), layout, batch_size, n_heads_qk, n_heads_v, seqlens),
        lengths=original_lengths,
        versions=(
            tensor_version(result),
            *(tensor_version(t) if t is not None else None for t in original_lengths),
        ),
        info=None if previous is None else previous["info"],
    )
    wait_metadata_ready(result)
    return result


def _launch_metadata(
    device,
    cu_seqlens,
    capacity,
    batch,
    value_heads,
    storage_length,
    is_packed,
    *,
    seqused=None,
    n_heads_qk=None,
    core_num=None,
):
    """提交 AICPU 任务，并持有分配器和可执行代码直到任务结束。"""
    with torch.npu.device(device), _COMPILE_LOCK:
        device_index = torch.npu.current_device()
        stream = torch.npu.current_stream(device_index)
        if n_heads_qk is None:
            n_heads_qk = value_heads
        if core_num is None:
            core_num = _metadata_core_num(str(device))
        metadata = torch.empty(capacity, dtype=torch.int32, device=device)
        # 裸指针启动不会自动延长张量在分配器中的生命周期。
        if cu_seqlens is not None:
            cu_seqlens.record_stream(stream)
        if seqused is not None:
            seqused.record_stream(stream)
        metadata.record_stream(stream)
        ready = torch.npu.Event()
        _PENDING_EVENTS[:] = [event for event in _PENDING_EVENTS if not event.query()]
        try:
            _get_compiled_kernel().launch(
                current_raw_stream(device_index),
                cu_seqlens=0 if cu_seqlens is None else cu_seqlens.data_ptr(),
                seqused=0 if seqused is None else seqused.data_ptr(),
                metadata=metadata.data_ptr(),
                capacity=capacity,
                batch=batch,
                query_heads=n_heads_qk,
                value_heads=value_heads,
                storage_length=storage_length,
                core_num=core_num,
                has_cu=int(cu_seqlens is not None),
                has_seqused=int(seqused is not None),
                is_packed=int(is_packed),
            )
            ready.record(stream)
        except Exception:
            # 没有可用完成事件时，必须同步已提交任务，之后才允许清理可执行代码缓存。
            stream.synchronize()
            raise
        _PENDING_EVENTS.append(ready)
        metadata._gdn_metadata_ready_event = ready
        metadata._gdn_metadata_producer_version = tensor_version(metadata)
        return metadata


_stream_cache = threading.local()


def eager_snapshot(metadata):
    """只复用版本未变且已读回 Host 的快照。捕获、外部更新和无版本计数的输入走完整路径。"""
    if type(metadata) is not torch.Tensor or metadata.device.type != "npu":
        return None
    cached = getattr(metadata, "_gdn_metadata_host_info", None)
    if cached is None or cached[0] is None or tensor_version(metadata) != cached[0]:
        return None
    device = metadata.device
    if is_graph_capturing(device):
        return None
    # 快照建立时已等待生产事件。每次仍核实当前设备、流句柄，并登记消费流。
    with device_guard(device):
        last = getattr(_stream_cache, "last", None)
        if (
            last is not None
            and last[0] == device
            and last[1] == current_raw_stream(device.index)
        ):
            stream = last[2]
        else:
            stream = torch.npu.current_stream(device.index)
            _stream_cache.last = (device, int(stream.npu_stream), stream)
        metadata.record_stream(stream)
        return cached[1], stream


def wait_metadata_ready(metadata):
    """存在本模块生成的完成事件时，让消费流等待 AICPU 生成任务。

    外部构造的 metadata 由调用方保证依赖；复制张量不会转移原张量的 Python 事件。
    """
    if is_graph_capturing(metadata.device):
        _graph_metadata(metadata)
        return
    with device_guard(metadata.device):
        stream = torch.npu.current_stream(torch.npu.current_device())
        ready = getattr(metadata, "_gdn_metadata_ready_event", None)
        if ready is not None:
            stream.wait_event(ready)
        metadata.record_stream(stream)
        # 本次下发复用同一条消费流，不跨调用缓存。
        return stream


def clear_metadata_caches():
    """等待已提交的 AICPU 任务结束后，再释放对应可执行代码。"""
    global _COMPILED
    clear_schedule_caches()
    with _TENSOR_CACHE.lock, _COMPILE_LOCK:
        _TENSOR_CACHE.clear()
        for event in _PENDING_EVENTS:
            event.synchronize()
        _PENDING_EVENTS.clear()
        if _COMPILED is not None:
            close = getattr(_COMPILED, "close", None)
            if callable(close):
                close()
            _COMPILED = None


__all__ = [
    "flash_gdn_grad_metadata",
    "build_cpu_metadata_words",
    "metadata_capacity",
    "backward_schedule",
    "owner_schedule_for_launch",
    "backward_chunk_paths",
    "backward_gradient_slots",
    "clear_schedule_caches",
    "clear_metadata_caches",
    "HEADER_WORDS",
    "METADATA_WORDS",
    "TASK_WORDS",
    "STATUS_OK",
]
