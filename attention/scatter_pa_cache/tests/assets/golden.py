#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""ScatterPaCache 的 Kernel / ACLNN 共用参考实现。

覆盖场景一/二/三；FP16/BF16/FP32 使用 cross_check（远端 xpu-server 三方），其余 dtype 按 binary_equal/requant 等默认判据。
"""

import numpy as np
import torch

_SPECIAL_DTYPE_NAMES = {"bfloat16", "float8_e4m3fn", "float8_e5m2"}
_SPECIAL_TORCH_DTYPE_NAMES = {f"torch.{name}" for name in _SPECIAL_DTYPE_NAMES}
_SPECIAL_NUMPY_DTYPE_NAMES = _SPECIAL_DTYPE_NAMES
SCENE_TEMPLATE_NORMAL = 1
SCENE_ROPE = 2
SCENE_ALIBI = 3

# 浮点 FP16/BF16/FP32 使用 cross_check（需远端 xpu-server 三方）；
# 其他浮点 cross_check 不支持，声明 binary_equal 作为判据。
_FLOAT_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "float8_e5m2": {"standard": "binary_equal"},
    "float8_e4m3fn": {"standard": "binary_equal"},
    "hifloat8": {"standard": "binary_equal"},
    "float4_e2m1": {"standard": "binary_equal"},
    "float4_e1m2": {"standard": "binary_equal"},
}
# 场景二 ReduceMean 的累加 dtype，与 kernel 的类型提升保持一致。
_REDUCEMEAN_DTYPE = {
    "float16": np.float32,
    "bfloat16": np.float32,
    "float32": np.float32,
    "int8": np.int32,
    "int16": np.int32,
    "int32": np.int32,
    "uint8": np.uint32,
    "uint16": np.uint32,
    "uint32": np.uint32,
}


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


# Torch 与 NumPy 之间通过等宽整数视图转换特殊浮点类型。
_BIT_VIEW_MAP = None


def _bit_views():
    global _BIT_VIEW_MAP
    if _BIT_VIEW_MAP is None:
        import ml_dtypes

        _BIT_VIEW_MAP = {
            torch.bfloat16: (
                getattr(torch, "uint16", torch.int16),
                np.uint16,
                ml_dtypes.bfloat16,
            ),
            torch.float8_e4m3fn: (
                torch.uint8,
                np.uint8,
                ml_dtypes.float8_e4m3fn,
            ),
            torch.float8_e5m2: (
                torch.uint8,
                np.uint8,
                ml_dtypes.float8_e5m2,
            ),
        }
    return _BIT_VIEW_MAP


def _to_numpy(t):
    if not isinstance(t, torch.Tensor):
        return t
    t = t.detach().cpu().contiguous()
    entry = (
        _bit_views().get(t.dtype)
        if str(t.dtype) in _SPECIAL_TORCH_DTYPE_NAMES
        else None
    )
    if entry is not None:
        store_t, _, np_dtype = entry
        return t.view(store_t).numpy().view(np_dtype)
    return t.numpy()


def _to_torch(arr):
    if str(arr.dtype) in _SPECIAL_NUMPY_DTYPE_NAMES:
        for torch_dtype, (_, store_np, np_dtype) in _bit_views().items():
            if arr.dtype == np_dtype:
                return torch.from_numpy(arr.view(store_np)).view(torch_dtype)
    return torch.from_numpy(arr)


def _as_torch(value):
    if value is None or isinstance(value, torch.Tensor):
        return value
    value = np.ascontiguousarray(value)
    if str(value.dtype) in _SPECIAL_NUMPY_DTYPE_NAMES:
        return _to_torch(value)
    return torch.from_numpy(value)


def _scene_of(key, compress_seq_offset=None):
    if key.ndim == 3:
        return SCENE_TEMPLATE_NORMAL
    if key.ndim == 4:
        return SCENE_ROPE if compress_seq_offset is not None else SCENE_ALIBI
    raise ValueError(f"key dim must be 3 or 4, got {key.ndim}")


def _flat(value):
    return value.reshape(-1) if value is not None else None


def _check_cache_mode(cache_mode):
    if cache_mode != "Norm":
        raise ValueError(
            f"scatter_pa_cache golden only support cache_mode = 'Norm', got '{cache_mode}'"
        )


# ---------------------------------------------------------------------------
# NumPy golden 参考实现
# ---------------------------------------------------------------------------


def _numpy_mean(window):
    """按 token 顺序累加，保留原有的整型溢出和除法截断行为。"""
    dtype = _REDUCEMEAN_DTYPE.get(str(window.dtype), window.dtype)
    total = np.zeros(window.shape[-1], dtype=dtype)
    for row in window:
        total += row.astype(dtype)
    return (total / np.array(len(window), dtype=dtype)).astype(window.dtype)


def _torch_mean(window):
    """cross_check 使用 PyTorch 独立归约。"""
    tensor = _to_torch(window)
    if tensor.is_floating_point():
        acc_dtype = torch.float64 if tensor.dtype == torch.float64 else torch.float32
        return _to_numpy(tensor.to(acc_dtype).mean(dim=0).to(tensor.dtype))
    return _to_numpy(tensor.to(torch.float64).mean(dim=0).to(tensor.dtype))


def _write_row(cache, slot, row):
    block, offset = divmod(slot, cache.shape[1])
    if 0 <= block < cache.shape[0]:
        cache[block, offset, 0] = row


def _scatter_compressed(cache, slot, rows, seq_len, offset, length, mean):
    """场景二，按顺序写入前缀、窗口均值和后缀。"""
    if not 0 <= offset < len(rows) or not 0 <= length <= len(rows):
        return

    for i in range(offset):
        _write_row(cache, slot + i, rows[i])

    end = offset + length
    if length:
        _write_row(cache, slot + offset, mean(rows[offset:end]))

    # 即使窗口长度为零，也要为均值保留一个槽位。
    for i in range(end, min(seq_len, len(rows))):
        _write_row(cache, slot + offset + 1 + (i - end), rows[i])


def _scatter_tail(cache, slot, rows, seq_len, length):
    """场景三，源索引越界时跳过对应的目标槽位。"""
    start = seq_len - length
    for i in range(min(length, len(rows))):
        if 0 <= start + i < len(rows):
            _write_row(cache, slot + i, rows[start + i])


def _scatter_heads(key, cache, slots, lengths, offsets, seq_lens, mean):
    batch, seq_size, heads, _ = key.shape
    lengths = _flat(lengths)
    offsets = _flat(offsets)
    seq_lens = _flat(seq_lens)
    for b in range(batch):
        seq_len = int(seq_lens[b]) if seq_lens is not None else seq_size
        for h in range(heads):
            index = b * heads + h
            rows = key[b, :, h]
            slot = int(slots[index])
            if offsets is None:
                _scatter_tail(cache, slot, rows, seq_len, int(lengths[index]))
            else:
                length = int(lengths[index]) if lengths is not None else 0
                _scatter_compressed(
                    cache, slot, rows, seq_len, int(offsets[index]), length, mean
                )


def _numpy_reference(
    key,
    key_cache,
    slot_mapping,
    compress_lens=None,
    compress_seq_offset=None,
    seq_lens=None,
    mean=_numpy_mean,
):
    cache = key_cache.copy(order="K")
    if key.size == 0 or cache.size == 0:
        return [cache]

    slots = _flat(slot_mapping)
    scene = _scene_of(key, compress_seq_offset)
    if scene == SCENE_TEMPLATE_NORMAL:
        # 场景一，每个 token 的所有 head 一起写入。
        for i, token in enumerate(key):
            block, offset = divmod(int(slots[i]), cache.shape[1])
            if 0 <= block < cache.shape[0]:
                cache[block, offset] = token
    else:
        _scatter_heads(
            key, cache, slots, compress_lens, compress_seq_offset, seq_lens, mean
        )
    return [cache]


# ---------------------------------------------------------------------------
# Torch/XPU third-party 参考实现
# ---------------------------------------------------------------------------


def _torch_write_rows(cache_rows, slots, values):
    """Batch-write rows on the input device without scalar synchronization."""
    valid = (slots >= 0) & (slots < cache_rows.shape[0])
    cache_rows.index_copy_(0, slots[valid], values[valid])


def _torch_window_mean(key_rows, offsets, lengths):
    """Compute all compression-window means with vectorized masked reduction."""
    batch, heads, seq_size, _ = key_rows.shape
    dtype_name = str(key_rows.dtype)
    is_float = torch.is_floating_point(key_rows) or dtype_name in (
        "torch.float8_e4m3fn",
        "torch.float8_e5m2",
    )
    if is_float:
        accum_dtype = torch.float64 if dtype_name == "torch.float64" else torch.float32
    elif dtype_name in ("torch.int8", "torch.int16"):
        accum_dtype = torch.int32
    elif dtype_name in ("torch.uint8", "torch.uint16", "torch.uint32"):
        accum_dtype = torch.int64
    else:
        accum_dtype = key_rows.dtype
    start = offsets.clamp(0, seq_size)
    end = (offsets + lengths).clamp(0, seq_size)
    positions = torch.arange(seq_size, device=key_rows.device).view(1, 1, seq_size)
    mask = (positions >= start.unsqueeze(-1)) & (positions < end.unsqueeze(-1))
    masked = key_rows.masked_fill(~mask.unsqueeze(-1), 0)
    total = masked.sum(dim=2, dtype=accum_dtype)
    divisor = (end - start).clamp_min(1).unsqueeze(-1)
    if is_float:
        mean = total / divisor
    else:
        mean = torch.div(total, divisor, rounding_mode="trunc")
    return mean.to(dtype=key_rows.dtype)


def _torch_reference(
    key,
    key_cache,
    slot_mapping,
    compress_lens=None,
    compress_seq_offset=None,
    seq_lens=None,
    cache_mode="Norm",
    **kwargs,
):
    """Independent third-party reference executed with PyTorch/XPU tensors."""
    del kwargs
    _check_cache_mode(cache_mode)
    key = _as_torch(key).detach().contiguous()
    cache = _as_torch(key_cache).detach().clone(memory_format=torch.contiguous_format)
    if key.numel() == 0 or cache.numel() == 0:
        return [cache]

    slots = _flat(_as_torch(slot_mapping).detach()).to(
        device=key.device, dtype=torch.long
    )
    cache_rows = cache.reshape(-1, *cache.shape[2:])
    scene = _scene_of(key, compress_seq_offset)

    if scene == SCENE_TEMPLATE_NORMAL:
        count = min(key.shape[0], slots.numel())
        _torch_write_rows(cache_rows, slots[:count], key[:count])
        return [cache]

    batch, seq_size, heads, _ = key.shape
    key_rows = key.permute(0, 2, 1, 3).contiguous()
    slots = slots.reshape(batch, heads)
    lengths = (
        _flat(_as_torch(compress_lens).detach()) if compress_lens is not None else None
    )
    lengths = (
        lengths.to(device=key.device, dtype=torch.long).reshape(batch, heads)
        if lengths is not None
        else torch.zeros((batch, heads), device=key.device, dtype=torch.long)
    )
    seq_lengths = _flat(_as_torch(seq_lens).detach()) if seq_lens is not None else None
    seq_lengths = (
        seq_lengths.to(device=key.device, dtype=torch.long).reshape(batch, 1)
        if seq_lengths is not None
        else torch.full((batch, 1), seq_size, device=key.device, dtype=torch.long)
    )
    seq_lengths = seq_lengths.clamp(0, seq_size)
    positions = torch.arange(seq_size, device=key.device, dtype=torch.long).view(
        1, 1, -1
    )

    if compress_seq_offset is None:
        starts = seq_lengths.expand(-1, heads) - lengths
        source = starts.unsqueeze(-1) + positions
        source_valid = (source >= 0) & (source < seq_size)
        mask = (positions < lengths.unsqueeze(-1)) & source_valid
        source = source.clamp(0, seq_size - 1)
        values = key_rows.gather(
            2, source.unsqueeze(-1).expand(-1, -1, -1, key_rows.shape[-1])
        )
        target = slots.unsqueeze(-1) + positions
        _torch_write_rows(cache_rows, target[mask], values[mask].unsqueeze(1))
        return [cache]

    offsets = (
        _flat(_as_torch(compress_seq_offset).detach())
        .to(device=key.device, dtype=torch.long)
        .reshape(batch, heads)
    )
    valid_pair = (
        (offsets >= 0) & (offsets < seq_size) & (lengths >= 0) & (lengths <= seq_size)
    )
    write_count = seq_lengths - lengths + 1
    source = torch.where(
        positions < offsets.unsqueeze(-1),
        positions,
        positions + lengths.unsqueeze(-1) - 1,
    )
    direct_mask = (
        (positions != offsets.unsqueeze(-1))
        & (positions < write_count.unsqueeze(-1))
        & valid_pair.unsqueeze(-1)
    )
    source = source.clamp(0, seq_size - 1)
    values = key_rows.gather(
        2, source.unsqueeze(-1).expand(-1, -1, -1, key_rows.shape[-1])
    )
    target = slots.unsqueeze(-1) + positions
    _torch_write_rows(cache_rows, target[direct_mask], values[direct_mask].unsqueeze(1))

    means = _torch_window_mean(key_rows, offsets, lengths)
    mean_mask = valid_pair & (lengths > 0)
    _torch_write_rows(
        cache_rows, (slots + offsets)[mean_mask], means[mean_mask].unsqueeze(1)
    )
    return [cache]


# ---------------------------------------------------------------------------
# Kernel / ACLNN 公开入口
# ---------------------------------------------------------------------------


def scatter_pa_cache_golden(
    key,
    key_cache,
    slot_mapping,
    compress_lens=None,
    compress_seq_offset=None,
    seq_lens=None,
    cache_mode="Norm",
    **kwargs,
):
    """Kernel 参考实现，使用 NumPy 顺序归约。"""
    _check_cache_mode(cache_mode)
    mean = _torch_mean if kwargs.pop("_torch_mean", False) else _numpy_mean
    return _numpy_reference(
        key, key_cache, slot_mapping, compress_lens, compress_seq_offset, seq_lens, mean
    )


def scatter_pa_cache_third_party(
    key,
    key_cache,
    slot_mapping,
    compress_lens=None,
    compress_seq_offset=None,
    seq_lens=None,
    cache_mode="Norm",
    **kwargs,
):
    """Kernel third-party reference for the TTK torch/XPU worker."""
    return _torch_reference(
        key,
        key_cache,
        slot_mapping,
        compress_lens,
        compress_seq_offset,
        seq_lens,
        cache_mode,
        **kwargs,
    )


def _aclnn_reference(
    key,
    keyCacheRef,
    slotMapping,
    compressLensOptional=None,
    compressSeqOffsetOptional=None,
    seqLensOptional=None,
    cacheModeOptional="Norm",
    mean=_numpy_mean,
    **kwargs,
):
    _check_cache_mode(cacheModeOptional)
    if kwargs.pop("_torch_mean", False):
        mean = _torch_mean
    result = _numpy_reference(
        _to_numpy(key),
        _to_numpy(keyCacheRef),
        _to_numpy(slotMapping),
        _to_numpy(compressLensOptional),
        _to_numpy(compressSeqOffsetOptional),
        _to_numpy(seqLensOptional),
        mean=mean,
    )
    if not isinstance(key, torch.Tensor):
        return result
    return [_to_torch(r) for r in result]


def aclnnScatterPaCacheGolden(
    key,
    keyCacheRef,
    slotMapping,
    compressLensOptional=None,
    compressSeqOffsetOptional=None,
    seqLensOptional=None,
    cacheModeOptional="Norm",
    **kwargs,
):
    """ACLNN 参考实现，使用 NumPy 顺序归约。"""
    return _aclnn_reference(
        key,
        keyCacheRef,
        slotMapping,
        compressLensOptional,
        compressSeqOffsetOptional,
        seqLensOptional,
        cacheModeOptional,
        **kwargs,
    )


def aclnnScatterPaCacheThirdParty(
    key,
    keyCacheRef,
    slotMapping,
    compressLensOptional=None,
    compressSeqOffsetOptional=None,
    seqLensOptional=None,
    cacheModeOptional="Norm",
    **kwargs,
):
    """ACLNN third-party reference with device and dtype preserved."""
    return _torch_reference(
        key,
        keyCacheRef,
        slotMapping,
        compressLensOptional,
        compressSeqOffsetOptional,
        seqLensOptional,
        cacheModeOptional,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# 测试输入生成
# ---------------------------------------------------------------------------


def _dtype_of(t):
    """获取索引张量对应的 NumPy 类型。"""
    if isinstance(t, torch.Tensor):
        return torch.empty(0, dtype=t.dtype).numpy().dtype
    return t.dtype


def _write(dst, np_values):
    """把 numpy 数组 np_values 原地写回 dst（兼容 numpy 与 torch 张量）。"""
    if isinstance(dst, torch.Tensor):
        dst[...] = torch.from_numpy(np.ascontiguousarray(np_values)).to(dst.dtype)
    else:
        dst[...] = np_values


def _generate_slots(slot_mapping, num_tokens, max_slot):
    """场景一，随机选取不重复的槽位。"""
    if num_tokens == 0 or max_slot == 0:
        return
    if num_tokens > max_slot:
        raise ValueError(
            f"num_tokens({num_tokens}) must not exceed "
            f"num_blocks * block_size ({max_slot})"
        )
    slots = np.random.choice(max_slot, num_tokens, replace=False)
    _write(
        slot_mapping, slots.astype(_dtype_of(slot_mapping)).reshape(slot_mapping.shape)
    )


def _generate_seq_lens(batch, seq_size, dtype):
    return np.random.randint(1, seq_size + 1, batch).astype(dtype)


def _assign_slots(write_sizes, slot_mapping, max_slot):
    """按 (batch, head) 顺序分配不重叠的连续槽位。"""
    required = int(write_sizes.sum())
    if required > max_slot:
        raise ValueError(
            f"required slots({required}) > num_blocks * block_size ({max_slot})"
        )
    slots = np.cumsum(write_sizes).reshape(write_sizes.shape) - write_sizes
    _write(slot_mapping, slots.astype(_dtype_of(slot_mapping)))


def _generate_windows(seq_lens, heads, offset_dtype, length_dtype):
    """场景二，保证每个压缩窗口都在有效序列内。"""
    offsets = np.empty((len(seq_lens), heads), dtype=offset_dtype)
    lengths = np.empty_like(offsets, dtype=length_dtype)
    for b, seq_len in enumerate(seq_lens):
        offsets[b] = np.random.uniform(0, int(seq_len), heads)
        available = int(seq_len) - offsets[b].astype(np.int64)
        lengths[b] = np.random.randint(1, available + 1, heads)
    return offsets, lengths


def _generate_tail_lengths(seq_lens, heads, max_slot):
    """场景三，分配尾部长度时为每个后续 head 至少预留一个槽位。"""
    count = len(seq_lens) * heads
    if count > max_slot:
        raise ValueError(
            f"batch * num_head({count}) must not exceed "
            f"num_blocks * block_size ({max_slot})"
        )

    lengths = np.empty((len(seq_lens), heads), dtype=np.int64)
    extra = max_slot - count
    for b, seq_len in enumerate(seq_lens):
        for h in range(heads):
            upper = min(int(seq_len), extra + 1)
            lengths[b, h] = np.random.randint(1, upper + 1)
            extra -= int(lengths[b, h]) - 1
    return lengths


def scatter_pa_cache_input(
    key,
    key_cache,
    slot_mapping,
    compress_lens=None,
    compress_seq_offset=None,
    seq_lens=None,
    cache_mode="Norm",
    **kwargs,
):
    del cache_mode, kwargs
    # 空 tensor 场景不生成索引（key/keyCache 任一为空即直接返回）
    if 0 in key.shape or 0 in key_cache.shape:
        return [
            key,
            key_cache,
            slot_mapping,
            compress_lens,
            compress_seq_offset,
            seq_lens,
        ]
    max_slot = key_cache.shape[0] * key_cache.shape[1]
    scene = _scene_of(key, compress_seq_offset)
    if scene == SCENE_TEMPLATE_NORMAL:
        _generate_slots(slot_mapping, key.shape[0], max_slot)
    else:
        batch, seq_size, heads, _ = key.shape
        seq = _generate_seq_lens(batch, seq_size, _dtype_of(seq_lens))
        if scene == SCENE_ALIBI:
            lengths = _generate_tail_lengths(seq, heads, max_slot)
            write_sizes = lengths
        else:
            offsets, lengths = _generate_windows(
                seq, heads, _dtype_of(compress_seq_offset), _dtype_of(compress_lens)
            )
            write_sizes = seq[:, None].astype(np.int64) - lengths.astype(np.int64) + 1

        _write(seq_lens, seq)
        _assign_slots(write_sizes, slot_mapping, max_slot)
        if compress_seq_offset is not None:
            _write(compress_seq_offset, offsets.reshape(-1))
        _write(
            compress_lens,
            lengths.astype(_dtype_of(compress_lens)).reshape(compress_lens.shape),
        )
    return [key, key_cache, slot_mapping, compress_lens, compress_seq_offset, seq_lens]


def aclnnScatterPaCacheInput(
    key,
    keyCacheRef,
    slotMapping,
    compressLensOptional=None,
    compressSeqOffsetOptional=None,
    seqLensOptional=None,
    cacheModeOptional="Norm",
    **kwargs,
):
    return scatter_pa_cache_input(
        key,
        keyCacheRef,
        slotMapping,
        compressLensOptional,
        compressSeqOffsetOptional,
        seqLensOptional,
        cacheModeOptional,
    )


# ---------------------------------------------------------------------------
# TTK TestSpec
# ---------------------------------------------------------------------------


class ScatterPaCacheTestSpec:
    golden = staticmethod(scatter_pa_cache_golden)
    customize_inputs = staticmethod(scatter_pa_cache_input)
    third_party = {"torch": scatter_pa_cache_third_party}
    tolerance = _FLOAT_TOLERANCE


class AclnnScatterPaCacheTestSpec:
    golden = staticmethod(aclnnScatterPaCacheGolden)
    customize_inputs = staticmethod(aclnnScatterPaCacheInput)
    third_party = {"torch": aclnnScatterPaCacheThirdParty}
    tolerance = _FLOAT_TOLERANCE


__spec__ = {
    "scatter_pa_cache": "ScatterPaCacheTestSpec",
    "aclnnScatterPaCache": "AclnnScatterPaCacheTestSpec",
}

# 兼容通过 __golden__ / __input__ 加载的 TTK 版本。
__golden__ = {
    "kernel": {"scatter_pa_cache": "scatter_pa_cache_golden"},
    "aclnn": {"aclnnScatterPaCache": "aclnnScatterPaCacheGolden"},
}
__input__ = {
    "kernel": {"scatter_pa_cache": "scatter_pa_cache_input"},
    "aclnn": {"aclnnScatterPaCache": "aclnnScatterPaCacheInput"},
}
