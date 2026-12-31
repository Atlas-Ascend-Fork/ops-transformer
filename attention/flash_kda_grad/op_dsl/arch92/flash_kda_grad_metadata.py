# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Fixed-capacity AICPU schedules for fused FlashKDA backward.

ABI v3 contains a 32-word header and three 64-by-16-word core plans. AICPU
computes every assignment; host code only selects an existing execution path.
Sequence lengths remain independent inputs, never a variable-size task table.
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
from dataclasses import dataclass
from typing import Optional

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch

from cannbotdsl import Constexpr, ProfileSpec, const_expr, dtypes, get_platform_info
from cannbotdsl.lang.jit import jit
from cannbotdsl.ops.arch import get_block_idx, get_block_num

from cannbotdsl.aicpu import gm_in, gm_out, I32, U32, aicpu_kernel, current_raw_stream
from cannbotdsl.aicpu.toolchain import CompiledAicpuKernel, compile_aicpu_kernel


def tensor_version(tensor):
    """Inference tensors have no mutation counter and use the uncached path."""
    try:
        return tensor._version
    except RuntimeError:
        return None


class MetadataTensorCache:
    """Reuse read-only scheduling snapshots, guarded by input/output versions.

    Sequence-boundary tensors must not be changed through untracked raw-pointer
    writes. A different tensor object or a tracked mutation creates a new key.
    Weak input references prevent address reuse from hitting an unrelated entry.
    """

    def __init__(self, limit=8, byte_limit=8 * 1024 * 1024):
        self.entries = OrderedDict()
        self.lock = threading.RLock()
        self.limit = limit
        self.byte_limit = byte_limit

    @staticmethod
    def _snapshot_bytes(tensor):
        lengths = getattr(tensor, "_kda_sequence_lengths", None)
        size = tensor.numel() * tensor.element_size()
        if lengths is not None:
            size += lengths.numel() * lengths.element_size()
        return size

    def get_or_create(self, key, offsets, factory):
        version = tensor_version(offsets) if offsets is not None else 0
        if version is None:
            # Uncached inference launches must also serialize with clear().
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
            size = self._snapshot_bytes(tensor)
            if output_version is not None and size <= self.byte_limit:
                self.entries[key] = (
                    tensor,
                    output_version,
                    weakref.ref(offsets) if offsets is not None else None,
                )
                while (
                    len(self.entries) > self.limit
                    or sum(
                        self._snapshot_bytes(item[0]) for item in self.entries.values()
                    )
                    > self.byte_limit
                ):
                    self.entries.popitem(last=False)
            return tensor

    def clear(self):
        with self.lock:
            self.entries.clear()


CHUNK_SIZE = 64
SUPPORTED_HEAD_DIM = 128
MAX_AIC_CORES = 64
STAGED_FULL_VALUE_ROWS = SUPPORTED_HEAD_DIM
STAGED_SPLIT_VALUE_ROWS = 64
STAGED_NARROW_VALUE_ROWS = 32
STAGED_TILE_VALUE_ROWS = 16
STAGED_TILE_MIN_CHUNKS = 64
# Persistent waves keep the same owner for a whole head. Bound the GM
# footprint independently of sequence length, with one FP32 carry per window.
PERSISTENT_WINDOW = 16
# A reverse producer feeds the rest of its group through two GM windows.
DENSE_GROUP_SIZE = 8
DENSE_WORKER_CHUNKS = 2
MAGIC = 0x4B444142
ABI_VERSION = 3
HEADER_MAGIC = 0
HEADER_ABI_VERSION = 1
HEADER_STATUS = 2
HEADER_BATCH = 3
HEADER_VALUE_HEADS = 4
HEADER_STORAGE_LENGTH = 5
HEADER_CHUNK_COUNT = 6
HEADER_FLAGS = 7
HEADER_QUERY_HEADS = 8
HEADER_CORE_NUM = 9
HEADER_CHUNK_WORK = 10
HEADER_HAS_MASKED = 11
HEADER_STATE_PARTS = 12
HEADER_PERSIST_BALANCED = 13
HEADER_LENGTHS_HASH = 14
HEADER_LENGTHS_HASH2 = 15
HEADER_PLAN_SUMMARIES = 16
HEADER_GRADIENT_SLOTS = 28
HEADER_CAPACITY = 29
HEADER_CORE_CAPACITY = 30
# The former reserved word is zero for a legacy or single-schedule plan.
HEADER_STAGED_TAIL = 31
HEADER_WORDS = 32
PLAN_PERSISTENT = 0
PLAN_CHUNK = 1
PLAN_STATE = 2
PLAN_COUNT = 3
PLAN_SUMMARY_WORDS = 4
PLAN_ACTIVE_CORES = 0
PLAN_UNITS = 1
PLAN_TOTAL_WEIGHT = 2
PLAN_MAX_LOAD = 3
CORE_WORDS = 16
CORE_BEGIN_B = 0
CORE_BEGIN_N = 1
CORE_BEGIN_S = 2
CORE_BEGIN_P = 3
CORE_END_B = 4
CORE_END_N = 5
CORE_END_S = 6
CORE_END_P = 7
CORE_TOKEN_START = 8
CORE_CHUNK_PREFIX = 9
CORE_VALID_CHUNK_PREFIX = 10
CORE_WORK_BEGIN = 11
CORE_WORK_END = 12
CORE_EST_WEIGHT = 13
CORE_ACTIVE = 14
CORE_RESERVED = 15
METADATA_WORDS = HEADER_WORDS + PLAN_COUNT * MAX_AIC_CORES * CORE_WORDS
# ABI v1 task-table offsets. ABI v3 never writes this table: consumers must
# decode per-task scalars through _task_info()/_sequence_length() instead of
# indexing these offsets into the fixed plan buffer. The constants stay
# exported because the retained v1 schedule tests still import them.
TASK_SEQUENCE = 0
TASK_COMPACT_TOKEN_START = 1
TASK_FIRST_CHUNK = 2
TASK_CHUNKS = 3
TASK_LENGTH = 4
TASK_VALUE_HEAD = 5
TASK_FLAT_CHUNK_START = 6
TASK_WORDS = 7
STATUS_OK = 0
STATUS_BAD_CU_START = 1
STATUS_BAD_LENGTH = 2
STATUS_BAD_PADDED_LENGTH = 3
STATUS_BAD_PACKED_END = 4
STATUS_BAD_METADATA_CAPACITY = 5
INT32_MAX = (1 << 31) - 1


def metadata_capacity(batch: int, value_heads: int) -> int:
    """Fixed int32 capacity, independent of dimensions and execution path."""
    if (
        isinstance(batch, bool)
        or isinstance(value_heads, bool)
        or not isinstance(batch, int)
        or not isinstance(value_heads, int)
        or not 1 <= batch <= INT32_MAX
        or not 1 <= value_heads <= INT32_MAX
    ):
        raise ValueError("batch and value_heads must be positive int32 integers")
    return METADATA_WORDS


class FlashKDAGradMetadataArgs:
    cu_seqlens: gm_in(I32)
    seqused: gm_in(I32)
    # Match the public torch.int32 buffer; Tensor launches validate this dtype.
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
        if plan == PLAN_STATE and parts >= 4:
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
def flash_kda_grad_meta(a: FlashKDAGradMetadataArgs):
    # Failed validation must not expose uninitialized plan records to diagnostics.
    for word in range(0, a.capacity):
        a.metadata[word] = 0
    if a.capacity != METADATA_WORDS:
        if a.capacity > HEADER_STATUS:
            a.metadata[HEADER_STATUS] = STATUS_BAD_METADATA_CAPACITY
        return STATUS_BAD_METADATA_CAPACITY
    a.metadata[HEADER_MAGIC] = MAGIC
    a.metadata[HEADER_ABI_VERSION] = ABI_VERSION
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
    if a.batch * a.value_heads <= a.core_num // 2:
        parts = SUPPORTED_HEAD_DIM // STAGED_SPLIT_VALUE_ROWS
    chunk_count = 0
    chunk_work = 0
    persistent_work = 0
    min_chunks = INT32_MAX
    max_chunks = 0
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
        min_chunks = min(min_chunks, chunks)
        max_chunks = max(max_chunks, chunks)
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
    if a.batch <= a.core_num // 4 // a.value_heads and chunk_count >= a.batch * 8:
        parts = SUPPORTED_HEAD_DIM // STAGED_NARROW_VALUE_ROWS
    # A single 16-row Cube tile keeps every sequence/head on a private
    # reverse chain while filling up to eight cores per head. Only split
    # long, dense, equal-length scans, where all owners run in lockstep
    # and the shared Qg/Kg/W/Aqk reads can hit the same L2 working set.
    if (
        a.batch <= a.core_num // 8 // a.value_heads
        and min_chunks >= STAGED_TILE_MIN_CHUNKS
        and min_chunks == max_chunks
        and a.metadata[HEADER_HAS_MASKED] == 0
    ):
        parts = SUPPORTED_HEAD_DIM // STAGED_TILE_VALUE_ROWS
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
        if plan == PLAN_STATE and parts >= 4:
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
    # Flatten the sequence/head tasks only when they share a window
    # pitch. Lengths may differ within their last chunk. A partial wave
    # can split values without splitting a Q/K reduction group.
    tasks = a.batch * a.value_heads
    tail = tasks % a.core_num
    if (
        a.metadata[HEADER_PERSIST_BALANCED] == 0
        and min_chunks == max_chunks
        and a.query_heads == a.value_heads
        and tasks > a.core_num
        and tail > 0
        and 2 * tail <= a.core_num
        and min_chunks >= PERSISTENT_WINDOW
    ):
        a.metadata[HEADER_STAGED_TAIL] = tail
    return STATUS_OK


_COMPILED = None
_COMPILE_LOCK = threading.RLock()
_PENDING_EVENTS = []
_TENSOR_CACHE = MetadataTensorCache()
_HOST_INFO_LOCK = threading.RLock()
_READ_STREAMS = {}


@dataclass(frozen=True)
class MetadataHostInfo:
    header: tuple


def is_capturing():
    query = getattr(torch.npu, "is_current_stream_capturing", None)
    return query is not None and query()


def metadata_host_info(metadata):
    """Read and cache only the fixed 32-word header, never sequence contents.

    A private read stream waits only for a known producer's event. It must not
    synchronize unrelated work subsequently queued on the compute stream.
    Externally supplied tensors retain their original caller stream contract.
    """
    with _HOST_INFO_LOCK:
        version = tensor_version(metadata)
        cached = getattr(metadata, "_kda_metadata_host_info", None)
        if version is not None and cached is not None and cached[0] == version:
            return cached[1]
        if (
            not isinstance(metadata, torch.Tensor)
            or metadata.ndim != 1
            or metadata.numel() != METADATA_WORDS
            or metadata.dtype != torch.int32
            or not metadata.is_contiguous()
        ):
            raise ValueError(
                f"backward metadata must use the fixed int32 ABI v{ABI_VERSION} "
                f"with {METADATA_WORDS} words; regenerate metadata on this device"
            )
        if metadata.device.type in ("npu", "privateuseone") and (is_capturing()):
            if cached is not None and cached[0] == version:
                return cached[1]
            raise ValueError(
                "capture requires backward metadata with a prepared host header"
            )
        ready = getattr(metadata, "_kda_metadata_ready_event", None)
        if (
            ready is None
            or version is None
            or version != getattr(metadata, "_kda_metadata_producer_version", None)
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
        if header[HEADER_MAGIC] != MAGIC or header[HEADER_ABI_VERSION] != ABI_VERSION:
            raise ValueError("backward metadata ABI does not match")
        if header[HEADER_STATUS] != STATUS_OK:
            raise ValueError(f"backward metadata status {header[HEADER_STATUS]}")
        if (
            header[HEADER_BATCH] < 1
            or header[HEADER_VALUE_HEADS] < 1
            or header[HEADER_QUERY_HEADS] < 1
            or header[HEADER_VALUE_HEADS] % header[HEADER_QUERY_HEADS]
            or not 1 <= header[HEADER_CORE_NUM] <= MAX_AIC_CORES
            or header[HEADER_CAPACITY] != METADATA_WORDS
            or header[HEADER_CORE_CAPACITY] != MAX_AIC_CORES
            or header[HEADER_FLAGS] not in (0, 1, 3)
            or header[HEADER_STATE_PARTS]
            not in (
                1,
                SUPPORTED_HEAD_DIM // STAGED_SPLIT_VALUE_ROWS,
                SUPPORTED_HEAD_DIM // STAGED_NARROW_VALUE_ROWS,
                SUPPORTED_HEAD_DIM // STAGED_TILE_VALUE_ROWS,
            )
        ):
            raise ValueError("backward metadata input shape or layout does not match")
        info = MetadataHostInfo(header)
        if version is not None:
            metadata._kda_metadata_host_info = (version, info)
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
    """Decode scalar sequence information from original input and core anchors."""
    heads = dtypes.int64(metadata[HEADER_VALUE_HEADS])
    sequence = dtypes.int64(task) // heads
    head = dtypes.int64(task) % heads
    anchor = dtypes.int64(0)
    token_start = dtypes.int64(0)
    first_chunk = dtypes.int64(0)
    for plan in range(PLAN_COUNT):
        record = HEADER_WORDS + (plan * MAX_AIC_CORES + get_block_idx()) * CORE_WORDS
        candidate = dtypes.int64(metadata[record + CORE_BEGIN_B])
        if (
            metadata[record + CORE_ACTIVE] != 0
            and candidate <= sequence
            and (candidate >= anchor)
        ):
            anchor = candidate
            token_start = dtypes.int64(metadata[record + CORE_TOKEN_START])
            first_chunk = dtypes.int64(metadata[record + CORE_CHUNK_PREFIX])
    for preceding in range(anchor, sequence):
        preceding_length = _sequence_length(metadata, gm_sequence_lengths, preceding)
        token_start = token_start + preceding_length
        first_chunk = first_chunk + (preceding_length + CHUNK_SIZE - 1) // CHUNK_SIZE
    if metadata[HEADER_FLAGS] == 3:
        token_start = dtypes.int64(gm_sequence_lengths[sequence])
    length = _sequence_length(metadata, gm_sequence_lengths, sequence)
    chunks = (length + CHUNK_SIZE - 1) // CHUNK_SIZE
    flat_chunk_start = first_chunk * heads + head * chunks
    return (sequence, token_start, first_chunk, chunks, length, head, flat_chunk_start)


@jit
def _owner_loop_bounds(gm_owner_schedule, groups):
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
def _staged_chunk_bounds(
    metadata, gm_sequence_lengths, task, heads_per_key_head, task_context=None
):
    if const_expr(task_context is None):
        context = _task_info(metadata, gm_sequence_lengths, task)
    else:
        context = task_context
    sequence, token_start, first_chunk, chunks, length, head, flat = context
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
def _uniform_gate_writers(metadata, staged: Constexpr[bool]):
    """Positive uniform width, negative hybrid tail width, or zero for all bins."""
    cores = dtypes.int64(get_block_num())
    heads = dtypes.int64(metadata[HEADER_VALUE_HEADS])
    chunks = dtypes.int64(metadata[HEADER_CHUNK_COUNT])
    tail = dtypes.int64(metadata[HEADER_STAGED_TAIL])
    width = dtypes.int64(0)
    if (
        metadata[HEADER_STATUS] == STATUS_OK
        and metadata[HEADER_MAGIC] == MAGIC
        and metadata[HEADER_ABI_VERSION] == ABI_VERSION
        and metadata[HEADER_CORE_NUM] == cores
        and metadata[HEADER_BATCH] == 1
        and metadata[HEADER_QUERY_HEADS] == heads
        and heads > 0
        and chunks > 0
    ):
        if const_expr(staged):
            # PLAN_CHUNK assigns equal contiguous ranges in (head, chunk)
            # order when every head divides evenly over its share of cores.
            share = max(cores // max(heads, 1), 1)
            if tail == 0 and heads * share == cores and chunks % share == 0:
                width = share
            elif (
                tail > 0
                and tail * 2 <= cores
                and heads == cores + tail
                and chunks >= PERSISTENT_WINDOW
            ):
                # One private head per block and an evenly split tail.
                # Every private window keeps the same gate writer.
                tail_share = max(cores // max(tail, 1), 1)
                if tail * tail_share == cores and chunks % tail_share == 0:
                    width = dtypes.int64(0) - tail_share
        else:
            # One equal-cost persistent task per core, in head order.
            if tail == 0 and heads == cores:
                width = 1
    return width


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
    """Identical chunk ownership in stages 1/3/4; GQA heads stay on one core."""
    sequence, token_start, first_chunk, chunks, length, head, flat = _task_info(
        metadata, gm_sequence_lengths, task
    )
    phase = first_chunk
    if heads_per_key_head == 1:
        phase = phase + head
    return (block_idx + block_num - phase % block_num) % block_num


@jit
def _staged_wave(metadata, task_count, tail, windows, wave):
    """Return head range, reverse window and GM slot mapping for this wave."""
    offset = dtypes.int64(0)
    count = task_count
    first = dtypes.int64(0)
    end = dtypes.int64(0)
    pitch = dtypes.int64(0)
    base = dtypes.int64(0)
    parts = dtypes.int64(metadata[HEADER_STATE_PARTS])
    if tail > 0:
        cores = dtypes.int64(metadata[HEADER_CORE_NUM])
        chunks = dtypes.int64(metadata[HEADER_CHUNK_COUNT]) // max(
            dtypes.int64(metadata[HEADER_BATCH]), 1
        )
        tail_slots = tail * chunks
        if wave == 0:
            # Tail consumers get contiguous slot ranges split at floor(T*b/P).
            # Reserve separate windows only if the smallest range is too short.
            offset = task_count - tail
            count = tail
            end = chunks
            if tail_slots < cores * PERSISTENT_WINDOW:
                base = cores * PERSISTENT_WINDOW
            pitch = chunks
            parts = SUPPORTED_HEAD_DIM // STAGED_SPLIT_VALUE_ROWS
            if 4 * tail <= cores:
                parts = SUPPORTED_HEAD_DIM // STAGED_NARROW_VALUE_ROWS
        else:
            # Every full wave uses each core once. Visit windows in reverse
            # order so that the FP32 state carry is ready at the next boundary.
            offset = (wave - 1) // windows * cores
            count = cores
            pitch = max(tail_slots // cores, PERSISTENT_WINDOW)
            end = chunks - (wave - 1) % windows * pitch
            first = max(end - pitch, 0)
            if tail_slots >= cores * PERSISTENT_WINDOW:
                # Reuse only this core's consumed tail slots. Account for any
                # remainder, even if the next core is still reading its tail.
                block = dtypes.int64(get_block_idx())
                base = tail_slots * block // cores - pitch * block
            parts = 1
    return offset, count, first, end, pitch, base, parts


@jit
def _staged_slot_base(task, flat, window):
    """Return the slot corresponding to chunk zero, before adding the chunk."""
    start = flat + task
    if window[4] > 0:
        start = window[5] + (task - window[0]) * window[4] - window[2]
    return start


@jit
def _staged_wave_tasks(window, wave, begin, end):
    """Split only tail chunks. Persistent owners keep their entire window."""
    left = dtypes.int64(0)
    right = dtypes.int64(0)
    if window[4] > 0:
        block = dtypes.int64(get_block_idx())
        if wave == 0:
            work = window[1] * window[3]
            left = work * block // get_block_num()
            right = work * (block + 1) // get_block_num()
            begin = window[0] + left // window[3]
            end = window[0] + (right + window[3] - 1) // window[3]
        else:
            begin = window[0] + block
            end = begin + 1
    return begin, end, left, right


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
    """Immutable plan statistics published by AICPU; no host-built assignment."""

    balanced: bool
    total_weight: int
    max_load: int
    core_num: int
    loads: tuple = ()
    words: tuple = ()
    modulo_loads: tuple = ()
    staged_tail_heads: int = 0

    @property
    def strategy(self):
        return "persistent" if self.balanced else "staged"


def backward_schedule(metadata, heads, value_heads, core_num):
    """Select from AICPU's fixed plan statistics; never construct a host plan."""
    if (
        isinstance(core_num, bool)
        or not isinstance(core_num, int)
        or not 1 <= core_num <= MAX_AIC_CORES
    ):
        raise ValueError(f"core_num must be in [1, {MAX_AIC_CORES}]")
    if (
        isinstance(heads, bool)
        or isinstance(value_heads, bool)
        or not isinstance(heads, int)
        or not isinstance(value_heads, int)
        or heads < 1
        or value_heads < 1
        or value_heads % heads
    ):
        raise ValueError("Input value_heads must be a positive multiple of query heads")
    info = metadata_host_info(metadata)
    header = info.header
    planned = (
        header[HEADER_QUERY_HEADS],
        header[HEADER_VALUE_HEADS],
        header[HEADER_CORE_NUM],
    )
    requested = (heads, value_heads, core_num)
    if planned != requested:
        raise ValueError(
            "schedule dimensions or core count do not match metadata "
            f"(Q/K heads, V heads, Cube cores): metadata={planned}, launch={requested}"
        )
    cached = getattr(metadata, "_kda_backward_owner_plan", None)
    if cached is not None and cached[0] is info:
        return cached[1]
    summary = HEADER_PLAN_SUMMARIES + PLAN_PERSISTENT * PLAN_SUMMARY_WORDS
    plan = _PersistentOwnerPlan(
        bool(header[HEADER_PERSIST_BALANCED]),
        header[summary + PLAN_TOTAL_WEIGHT],
        header[summary + PLAN_MAX_LOAD],
        core_num,
        staged_tail_heads=header[HEADER_STAGED_TAIL],
    )
    metadata._kda_backward_owner_plan = (info, plan)
    return plan


def owner_schedule_for_launch(metadata, heads, value_heads, core_num, staged):
    """The fixed metadata tensor itself is the per-core schedule."""
    backward_schedule(metadata, heads, value_heads, core_num)
    return metadata


def clear_schedule_caches():
    """ABI v3 keeps no host-side plan or device table to release."""
    pass


atexit.register(clear_schedule_caches)


def backward_chunk_paths(metadata, query_heads, value_heads, block_size, staged=False):
    """Return fast-chunk eligibility and whether masked workspace is needed."""
    if staged:
        return False, True
    use_full_chunks = query_heads == value_heads and block_size > 1
    # Masked storage handles tails and unsupported full-chunk epilogues.
    needs_masked_chunks = not use_full_chunks or block_size != CHUNK_SIZE
    if use_full_chunks and block_size == CHUNK_SIZE:
        needs_masked_chunks = bool(
            metadata_host_info(metadata).header[HEADER_HAS_MASKED]
        )
    return use_full_chunks, needs_masked_chunks


def backward_gradient_slots(metadata, value_heads, core_num, staged):
    """Reuse the tail when each core consumes at least one private window."""
    if not staged:
        return core_num
    header = metadata_host_info(metadata).header
    tail = header[HEADER_STAGED_TAIL]
    if tail:
        chunks = header[HEADER_CHUNK_COUNT] // header[HEADER_BATCH]
        tail_slots = tail * chunks
        if tail_slots >= core_num * PERSISTENT_WINDOW:
            return tail_slots
        return core_num * PERSISTENT_WINDOW + tail_slots
    return header[HEADER_GRADIENT_SLOTS]


def _metadata_core_num(device):
    """Fit the entire A6 MIX 1:1 grid in one wave on the current stream."""
    with torch.npu.device(device):
        info = get_platform_info(stream=torch.npu.current_stream(device))
    cube_cores = int(info.cube_core_num)
    vector_cores = int(info.vector_core_num)
    if cube_cores < 1 or vector_cores < 1:
        raise RuntimeError(
            f"NPU {device} reports invalid A6 MIX quotas "
            f"(AIC={cube_cores}, AIV={vector_cores})"
        )
    return min(cube_cores, vector_cores, MAX_AIC_CORES)


def build_packaged_aicpu(output, target):
    """Build the shape-independent metadata binary for the operator wheel."""
    if target != "dav-9201":
        raise ValueError("arch92 requires dav-9201")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    compiled = compile_aicpu_kernel(
        flash_kda_grad_meta,
        workdir=str(output),
        launch_mode="interface",
        npu_arch=target,
    )
    binary = Path(compiled.so_path)
    manifest = dict(
        schema=1,
        target=target,
        name=flash_kda_grad_meta.fn.__name__,
        launch_mode="interface",
        metadata_abi=ABI_VERSION,
        binary=binary.name,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    # Ship the linked binary and its manifest, not compiler intermediates.
    for path in output.iterdir():
        if path.name not in (binary.name, "manifest.json") and path.is_file():
            path.unlink()


def _metadata_target():
    """Use the current device for runtime metadata and allow offline compilation."""
    npu = getattr(torch, "npu", None)
    if npu is not None and npu.is_available():
        target = get_platform_info(force_refresh=True).npu_arch
        if not target:
            raise RuntimeError(
                "Cannot determine the NPU architecture for FlashKDA Grad metadata"
            )
        return target

    from cannbotdsl.core.toolchain.ascendc import resolve_npu_arch

    return resolve_npu_arch()


def _load_packaged_kernel():
    mode = os.environ.get("CANNBOTDSL_NATIVE_BINARY_MODE", "prefer")
    if mode not in ("prefer", "require", "off"):
        raise ValueError(f"invalid CANNBOTDSL_NATIVE_BINARY_MODE: {mode}")
    root = Path(__file__).parent / "_aicpu" / "flash_kda_grad_metadata"
    if mode == "off":
        return None
    if not root.exists():
        # metadata 是 host 侧辅助产物，不属于算子二进制；缺失时交给
        # _get_compiled_kernel() 现编，require 只约束算子二进制本身。
        return None
    manifest = json.loads((root / "manifest.json").read_text())
    expected_name = flash_kda_grad_meta.fn.__name__
    if (
        manifest.get("schema") != 1
        or manifest.get("name") != expected_name
        or manifest.get("metadata_abi") != ABI_VERSION
        or manifest.get("launch_mode") != "interface"
        or manifest.get("target") != "dav-9201"
        or manifest.get("source_sha256")
        != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    ):
        raise RuntimeError("Incompatible precompiled FlashKDA backward AICPU metadata")
    if _metadata_target() != manifest["target"]:
        raise RuntimeError(
            "Precompiled FlashKDA backward AICPU metadata target mismatch"
        )
    filename = manifest.get("binary")
    if not isinstance(filename, str) or filename != expected_name + ".so":
        raise RuntimeError(
            "Invalid precompiled FlashKDA backward AICPU metadata binary name"
        )
    binary = root / filename
    if hashlib.sha256(binary.read_bytes()).hexdigest() != manifest.get("binary_sha256"):
        raise RuntimeError(
            "Precompiled FlashKDA backward AICPU metadata checksum mismatch"
        )
    return CompiledAicpuKernel(
        str(binary),
        flash_kda_grad_meta.spec,
        name=expected_name,
        launch_mode="interface",
    )


def _get_compiled_kernel():
    global _COMPILED
    with _COMPILE_LOCK:
        if _COMPILED is None:
            if not callable(getattr(CompiledAicpuKernel, "_launch_arguments", None)):
                raise RuntimeError(
                    "FlashKDA backward metadata requires a cannbotdsl runtime "
                    "with AICPU Tensor launch support"
                )
            compiled = _load_packaged_kernel()
            if compiled is None:
                workdir = tempfile.mkdtemp(prefix="flash_kda_grad_metadata_aicpu_")
                compiled = compile_aicpu_kernel(
                    flash_kda_grad_meta,
                    workdir=workdir,
                    launch_mode="interface",
                    npu_arch=_metadata_target(),
                )
            _COMPILED = compiled
        return _COMPILED


def _validated_metadata_launch_shape(
    cu_seqlens,
    seqused,
    batch_size,
    n_heads_qk,
    n_heads_v,
    seqlens,
    headdim_qk,
    headdim_v,
    layout,
):
    """Validate explicit attributes and lengths before allocating metadata."""
    if layout not in ("TND", "BNSD", "BSND"):
        raise ValueError("Layout must be TND, BNSD, or BSND")
    for name, value, minimum in (
        ("batch_size", batch_size, 1),
        ("n_heads_qk", n_heads_qk, 1),
        ("n_heads_v", n_heads_v, 1),
        ("seqlens", seqlens, 0),
        ("headdim_qk", headdim_qk, 1),
        ("headdim_v", headdim_v, 1),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not minimum <= value <= INT32_MAX
        ):
            raise ValueError(
                f"{name} must be an int32 integer in [{minimum}, {INT32_MAX}]"
            )
    if n_heads_v % n_heads_qk:
        raise ValueError("Input n_heads_v must be divisible by n_heads_qk")
    if headdim_qk != SUPPORTED_HEAD_DIM or headdim_v != SUPPORTED_HEAD_DIM:
        raise ValueError(f"headdim_qk and headdim_v must be {SUPPORTED_HEAD_DIM}")
    if cu_seqlens is not None and seqused is not None:
        raise ValueError("Input cu_seqlens and seqused are mutually exclusive")
    if seqused is not None and layout == "TND":
        raise ValueError(
            "Input seqused is only supported for BNSD/BSND; TND uses cu_seqlens"
        )
    if cu_seqlens is not None and layout != "TND":
        raise ValueError(
            "Input cu_seqlens is only supported for TND; BNSD/BSND use seqused"
        )
    if layout == "TND" and cu_seqlens is None:
        raise ValueError("TND requires cu_seqlens")
    lengths = cu_seqlens if cu_seqlens is not None else seqused
    if lengths is not None:
        name = "cu_seqlens" if cu_seqlens is not None else "seqused"
        count = batch_size + 1 if cu_seqlens is not None else batch_size
        if (
            not isinstance(lengths, torch.Tensor)
            or lengths.shape != (count,)
            or lengths.dtype != torch.int32
            or lengths.device.type != "npu"
            or not lengths.is_contiguous()
        ):
            raise ValueError(
                f"{name} must be a contiguous int32 [{count}] Tensor on NPU"
            )
    capacity = metadata_capacity(batch_size, n_heads_v)
    if lengths is None and batch_size * seqlens > INT32_MAX:
        raise ValueError("Sequence storage exceeds the int32 metadata ABI")
    device = (
        lengths.device if lengths is not None else f"npu:{torch.npu.current_device()}"
    )
    return capacity, device


def flash_kda_grad_metadata(
    cu_seqlens: Optional[torch.Tensor] = None,
    seqused: Optional[torch.Tensor] = None,
    *,
    batch_size: int,
    n_heads_qk: int,
    n_heads_v: int,
    seqlens: int,
    headdim_qk: int = 128,
    headdim_v: int = 128,
    layout: str = "TND",
) -> torch.Tensor:
    """Build fixed-capacity int32 core plans from dimensions and sequence lengths.

    seqlens is storage length S for BNSD/BSND and total tokens T for TND.
    TND requires cu_seqlens [B+1]; BNSD/BSND accept seqused [B], with None
    meaning every sequence uses S tokens. The two length inputs are exclusive.
    Output uses the length tensor's NPU, or the current NPU if both are None.
    The returned tensor retains a private copy of any explicit lengths for
    backward calls that omit them. Pass the lengths explicitly after copying
    a variable-length metadata tensor. Regenerate the snapshot after changing
    dimensions or sequence boundaries.
    """
    capacity, device = _validated_metadata_launch_shape(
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
    core_num = _metadata_core_num(str(device))
    lengths = cu_seqlens if cu_seqlens is not None else seqused

    def build_snapshot():
        # ABI v3 stores core anchors, not the complete length vector.
        # Clone once on a cache miss, before the event covering the AICPU
        # plan. The backward kernel can then use the same immutable input.
        with torch.npu.device(device):
            if is_capturing():
                raise ValueError(
                    "generate backward metadata with the same length tensors before capture"
                )
            saved = None
            if lengths is not None:
                lengths.record_stream(
                    torch.npu.current_stream(torch.npu.current_device())
                )
                saved = lengths.clone()
            snapshot = _launch_metadata(
                device,
                saved if cu_seqlens is not None else None,
                capacity,
                batch_size,
                n_heads_v,
                seqlens,
                layout == "TND",
                seqused=saved if seqused is not None else None,
                n_heads_qk=n_heads_qk,
                core_num=core_num,
            )
        snapshot._kda_sequence_lengths = saved
        snapshot._kda_metadata_producer_version = tensor_version(snapshot)
        return snapshot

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
        lengths,
        build_snapshot,
    )
    wait_metadata_ready(result)
    return result


def _launch_metadata_kernel(
    compiled, stream_handle, *, cu_seqlens, seqused, metadata, **attributes
):
    """Pass Tensor descriptors to the framework until it resolves GM addresses."""
    # The caller holds _COMPILE_LOCK. Absent optional arguments are null GM
    # pointers and must be excluded from the explicit profiling roles.
    compiled.profile = ProfileSpec(
        name="kdag_meta",
        op_type="kdag_meta",
        inputs=tuple(
            name
            for name, tensor in (("cu_seqlens", cu_seqlens), ("seqused", seqused))
            if tensor is not None
        ),
        outputs=("metadata",),
    )
    return compiled.launch(
        stream_handle,
        cu_seqlens=0 if cu_seqlens is None else cu_seqlens,
        seqused=0 if seqused is None else seqused,
        metadata=metadata,
        **attributes,
    )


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
    """Submit the AICPU task on the device selected by build_snapshot."""
    with _COMPILE_LOCK:
        device_index = torch.npu.current_device()
        stream = torch.npu.current_stream(device_index)
        if n_heads_qk is None:
            n_heads_qk = value_heads
        if core_num is None:
            core_num = _metadata_core_num(str(device))
        metadata = torch.empty(capacity, dtype=torch.int32, device=device)
        # Keep the asynchronous metadata buffers alive on the launch stream.
        if cu_seqlens is not None:
            cu_seqlens.record_stream(stream)
        if seqused is not None:
            seqused.record_stream(stream)
        metadata.record_stream(stream)
        ready = torch.npu.Event()
        _PENDING_EVENTS[:] = [event for event in _PENDING_EVENTS if not event.query()]
        try:
            _launch_metadata_kernel(
                _get_compiled_kernel(),
                current_raw_stream(device_index),
                cu_seqlens=cu_seqlens,
                seqused=seqused,
                metadata=metadata,
                capacity=capacity,
                batch=batch,
                query_heads=n_heads_qk,
                value_heads=value_heads,
                core_num=core_num,
                storage_length=storage_length,
                has_cu=int(cu_seqlens is not None),
                has_seqused=int(seqused is not None),
                is_packed=int(is_packed),
            )
            ready.record(stream)
        except Exception:
            # No completion event is available: retire any submitted work
            # synchronously before a caller can clear the executable cache.
            stream.synchronize()
            raise
        _PENDING_EVENTS.append(ready)
        metadata._kda_metadata_ready_event = ready
        return metadata


def wait_metadata_ready(metadata):
    """Order the consumer stream after this module's AICPU producer, if present.

    Externally constructed metadata retains the caller's stream-dependency
    contract; copying a tensor does not transfer the producer's Python event.
    """
    with torch.npu.device(metadata.device):
        stream = torch.npu.current_stream(torch.npu.current_device())
        ready = getattr(metadata, "_kda_metadata_ready_event", None)
        if ready is not None:
            if is_capturing():
                # An eager producer's event cannot be inserted into a graph
                # wait node. A completed producer needs no stream wait.
                if not ready.query():
                    raise ValueError(
                        "backward metadata generation must complete before capture"
                    )
            else:
                stream.wait_event(ready)
        metadata.record_stream(stream)


def clear_metadata_caches():
    """Wait for submitted AICPU tasks before releasing their executable."""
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
    "flash_kda_grad_metadata",
    "metadata_capacity",
    "backward_schedule",
    "owner_schedule_for_launch",
    "backward_chunk_paths",
    "backward_gradient_slots",
    "clear_schedule_caches",
    "clear_metadata_caches",
    "HEADER_WORDS",
    "TASK_WORDS",
    "STATUS_OK",
]
