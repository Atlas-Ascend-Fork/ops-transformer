# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# 边界声明(K17/K18):
# - 本参考的前置校验(geometry/dtype/枚举)仅保护参考计算路径的合法输入;这些校验
#   不构成对算子层拒绝行为的测试——算子负向用例(非法 dtype/shape/枚举/对齐)必须由
#   ST 执行器直接构造输入送入算子,不得经过本参考的 customize_inputs 生成路径
#   (否则在输入生成阶段被拦截形成覆盖缺口,即 K17 所述现象)。
# - 负例的非法值须施加在参与校验的活动张量上(K18):施加于空的可选输入或算子忽略
#   的参数时不会真正触发校验路径,测试设计以目标校验分支可达为准。

"""CPU reference and legal scatter inputs for the Ascend 950 V1 scenario.

Both ACLNN interfaces support this scenario; V2 must receive vOptional=None.
The reference follows the documented RMSNorm/interleaved RoPE equations.
It does not import TTK or call the operator under test.
Promote requires TTK's original_*_dtypes metadata to preserve storage semantics.
"""

import numpy as np
import torch

__spec__ = {
    "kv_rms_norm_rope_cache": "KvRmsNormRopeCacheTestSpec",
    "aclnnKvRmsNormRopeCache": "AclnnKvRmsNormRopeCacheTestSpec",
    "aclnnKvRmsNormRopeCacheV2": "AclnnKvRmsNormRopeCacheV2TestSpec",
    "torch_npu.npu_kv_rmsnorm_rope_cache_v2": "KvRmsNormRopeCacheTorchV2Spec",
    "torch_npu.npu_kv_rmsnorm_rope_cache_v2_functional": "KvRmsNormRopeCacheTorchV2Spec",
}

_MODES = ("Norm", "PA", "PA_BNSD", "PA_NZ", "PA_BLK_BNSD", "PA_BLK_NZ")
_FLOAT8_MAX = {"float8_e4m3fn": 448.0, "float8_e5m2": 57344.0, "hifloat8": 32768.0}


def _numpy_dtype(name):
    name = str(name).replace("torch.", "", 1)
    if name in ("bfloat16", "float8_e4m3fn", "float8_e5m2"):
        import ml_dtypes

        return np.dtype(getattr(ml_dtypes, name))
    if name == "hifloat8":
        from en_dtypes import hifloat8

        return np.dtype(hifloat8)
    return np.dtype(name)


def _tensor(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    name = value.dtype.name
    if name == "hifloat8":
        raise NotImplementedError(
            "Torch has no CPU HiFloat8 storage type; request NumPy outputs"
        )
    if name in ("bfloat16", "float8_e4m3fn", "float8_e5m2"):
        carrier = np.ascontiguousarray(value).view(
            np.uint16 if name == "bfloat16" else np.uint8
        )
        return torch.from_numpy(carrier.copy()).view(getattr(torch, name))
    return torch.from_numpy(np.ascontiguousarray(value))


def _numpy(value):
    if value is None or isinstance(value, np.ndarray):
        return value
    value = value.detach().cpu().contiguous()
    name = str(value.dtype).replace("torch.", "")
    if name in ("bfloat16", "float8_e4m3fn", "float8_e5m2"):
        return (
            value.view(torch.uint16 if name == "bfloat16" else torch.uint8)
            .numpy()
            .view(_numpy_dtype(name))
        )
    return value.numpy()


def _torch_outputs(outputs, use_numpy):
    if use_numpy:
        return [_numpy(value) for value in outputs]
    return [_tensor(value) for value in outputs]


def _as_uint8_carrier(value):
    """e2e 通路 hifloat8 cache 以 uint8 载体返回（torch 无 CPU hifloat8），
    golden 输出 dtype 需与 NPU 输出一致；仅改 dtype 视图，字节不变。"""
    if (
        value is not None
        and isinstance(value, np.ndarray)
        and value.dtype.name == "hifloat8"
    ):
        return value.view(np.uint8)
    return value


def _cache_storage(value, name):
    if name == "hifloat8":
        # Torch has no CPU HiFloat8 type. Scatter its encoded bytes unchanged.
        encoded = _numpy(value).astype(_numpy_dtype(name), copy=False)
        return torch.from_numpy(encoded.view(np.uint8).copy())
    return _tensor(value).to(getattr(torch, name))


def _index_geometry(kv, index, k_cache, ckv_cache, cache_mode):
    if cache_mode not in _MODES:
        raise ValueError(f"Unsupported cache_mode: {cache_mode}")
    if len(kv.shape) != 4 or kv.shape[1] != 1:
        raise ValueError("The Ascend 950 V1 reference requires kv in [B, 1, S, D]")
    if len(k_cache.shape) != 4 or k_cache.shape[:3] != ckv_cache.shape[:3]:
        raise ValueError(
            "K and V caches must have matching four-dimensional slot geometry"
        )
    batch, _, sequence, _ = kv.shape
    if cache_mode == "Norm":
        if k_cache.shape[0] * k_cache.shape[1] < batch * kv.shape[1]:
            raise ValueError("Norm cache has insufficient batch/head capacity")
        expected = (batch, sequence)
        if tuple(index.shape) != expected and not (
            sequence == 1 and tuple(index.shape) == (batch,)
        ):
            raise ValueError(f"Norm index must have shape {expected}, or [B] when S=1")
        return batch, sequence, k_cache.shape[2], 1
    blocks, block_size, heads, _ = k_cache.shape
    if block_size <= 0 or heads != kv.shape[1]:
        raise ValueError("Invalid PA cache block size or head dimension")
    blocked = cache_mode.startswith("PA_BLK")
    count = batch * ((sequence + block_size - 1) // block_size if blocked else sequence)
    if tuple(index.shape) != (count,):
        raise ValueError(f"{cache_mode} index must have shape ({count},)")
    return (
        1,
        count,
        blocks if blocked else blocks * block_size,
        block_size if blocked else 1,
    )


def _check_indices(index, groups, count, capacity, stride):
    if index.dtype != torch.int64:
        raise ValueError("index must have dtype int64")
    rows = index.reshape(groups, count)
    if torch.any(rows < -1) or torch.any(rows >= capacity * stride):
        raise ValueError(
            "index is outside the cache range; only -1 denotes a skipped write"
        )
    for row in rows:
        slots = row[row >= 0] // stride
        if torch.unique(slots).numel() != slots.numel():
            raise ValueError(
                "Duplicate cache destinations have no deterministic scatter reference"
            )


def _generate_index(kv, index, k_cache, ckv_cache, cache_mode):
    """Keep valid explicit indices; replace random invalid indices safely.

    Sampling uses O(number of tokens) memory, even for very large backing
    caches. Excess tokens and existing -1 entries remain skipped.
    A private Torch generator follows the NumPy stream seeded by TTK, so
    unrelated global Torch RNG activity cannot change generated indices.
    """
    geometry = _index_geometry(kv, index, k_cache, ckv_cache, cache_mode)
    original = _tensor(index)
    try:
        _check_indices(original, *geometry)
        return _numpy(original.clone())
    except ValueError:
        if original.dtype != torch.int64:
            raise
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(np.random.randint(0, 2**32, dtype=np.uint32)))
    groups, count, capacity, stride = geometry
    result = torch.full((groups, count), -1, dtype=original.dtype)
    for source, row in zip(original.reshape(groups, count), result):
        positions = torch.nonzero(source != -1).flatten()
        positions = positions[torch.randperm(positions.numel(), generator=generator)]
        positions = positions[:capacity]
        # Floyd's sampling avoids a full capacity permutation, which can
        # allocate gigabytes for a small view into a large shared KV cache.
        chosen = set()
        slots = []
        for upper in range(capacity - len(positions), capacity):
            candidate = int(torch.randint(upper + 1, (), generator=generator).item())
            slot = upper if candidate in chosen else candidate
            chosen.add(slot)
            slots.append(slot * stride)
        slots = torch.tensor(slots, dtype=torch.int64)
        slots = slots[torch.randperm(slots.numel(), generator=generator)]
        row[positions] = slots
    return _numpy(result.reshape(original.shape))


def _scatter(cache, values, index, cache_mode):
    result = cache.clone()
    storage_dtype = result.dtype
    if storage_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        result = result.view(torch.uint8)
        values = values.view(torch.uint8)
    batch, heads, sequence, width = values.shape
    if cache_mode == "Norm":
        # The 950 kernel addresses physical B/N planes using the input head count.
        result = result.contiguous()
        planes = result.flatten(0, 1)[: batch * heads].unflatten(0, (batch, heads))
        for b, row in enumerate(index.reshape(batch, sequence)):
            valid = row >= 0
            planes[b].permute(1, 0, 2)[row[valid]] = values[b].permute(1, 0, 2)[valid]
        return result.view(storage_dtype)
    blocks, block_size = cache.shape[:2]
    if cache_mode.startswith("PA_BLK"):
        chunks = (sequence + block_size - 1) // block_size
        base = torch.repeat_interleave(index.reshape(batch, chunks), block_size, dim=1)[
            :, :sequence
        ]
        destinations = torch.where(
            base < 0,
            -1,
            base // block_size * block_size + torch.arange(sequence) % block_size,
        )
    else:
        destinations = index
    destinations = destinations.reshape(-1)
    valid = destinations >= 0
    destinations = destinations[valid]
    tokens = values.permute(0, 2, 1, 3).reshape(batch * sequence, heads, width)[valid]
    if cache_mode.endswith("NZ"):
        # ND tensor metadata carries an NZ-packed byte buffer. C0 depends
        # independently on each cache's dtype, including mixed K/V quantization.
        c0 = 32 // cache.element_size()
        if width % c0:
            raise ValueError("NZ cache head dimension must be 32-byte aligned")
        physical = result.reshape(blocks, heads, width // c0, block_size, c0)
        physical[destinations // block_size, :, :, destinations % block_size, :] = (
            tokens.reshape(-1, heads, width // c0, c0)
        )
    else:
        result.reshape(blocks * block_size, heads, width)[destinations] = tokens
    return result.view(storage_dtype)


def _quantize(values, scale, offset, name):
    quantized = name == "int8" or name in _FLOAT8_MAX
    if not quantized:
        if scale is not None or offset is not None:
            raise ValueError("Non-quantized caches require scale=None and offset=None")
        return values.to(getattr(torch, name))
    if scale is None:
        raise ValueError("Quantized caches require a scale")
    values = values * scale
    if offset is not None:
        values = values + offset
    if name == "int8":
        # RINT (ties to even), then saturate; quantization multiplies by scale.
        return torch.clamp(torch.round(values), -128, 127).to(getattr(torch, name))
    limit = _FLOAT8_MAX[name]
    bounded = torch.clamp(values, -limit, limit)
    if name == "hifloat8":
        encoded = bounded.numpy().astype(_numpy_dtype(name))
        return torch.from_numpy(encoded.view(np.uint8))
    # The kernel uses the default saturating Reg::Cast for E4M3FN/E5M2.
    # CTRL[50] defaults to zero, so a NaN encodes as positive zero.
    return torch.nan_to_num(bounded, nan=0.0).to(getattr(torch, name))


def kv_rms_norm_rope_cache_golden(
    kv,
    gamma,
    cos,
    sin,
    index,
    k_cache,
    ckv_cache,
    k_rope_scale=None,
    c_kv_scale=None,
    k_rope_offset=None,
    c_kv_offset=None,
    v=None,
    epsilon=1e-5,
    cache_mode="Norm",
    is_output_kv=False,
    **kwargs,
):
    """RMSNorm + interleaved RoPE + scatter; independently checked by analytic tests."""
    if v is not None:
        raise ValueError("Ascend 950 supports the V1 scenario only: v must be None")
    if (
        kwargs.get("golden_mode") == "Promote"
        and "original_output_dtypes" not in kwargs
    ):
        raise ValueError("Promote requires TTK original_output_dtypes metadata")
    use_numpy = isinstance(kv, np.ndarray)
    cache_names = [
        str(value.dtype).replace("torch.", "") for value in (k_cache, ckv_cache)
    ]
    (
        kv,
        gamma,
        cos,
        sin,
        index,
        k_rope_scale,
        c_kv_scale,
        k_rope_offset,
        c_kv_offset,
    ) = map(
        _tensor,
        (
            kv,
            gamma,
            cos,
            sin,
            index,
            k_rope_scale,
            c_kv_scale,
            k_rope_offset,
            c_kv_offset,
        ),
    )
    geometry = _index_geometry(kv, index, k_cache, ckv_cache, cache_mode)
    _check_indices(index, *geometry)
    output_dtypes = kwargs.get("original_output_dtypes", kwargs.get("output_dtypes"))
    if output_dtypes:
        # Promote may change input carriers; physical cache layout still follows
        # the declared output dtype, not the temporary computation dtype.
        cache_names = [str(dtype).replace("torch.", "") for dtype in output_dtypes[:2]]
    k_cache = _cache_storage(k_cache, cache_names[0])
    ckv_cache = _cache_storage(ckv_cache, cache_names[1])
    compute_dtype = torch.float64 if kv.dtype == torch.float64 else torch.float32
    x = kv.to(compute_dtype)
    dv, dk = gamma.numel(), cos.shape[-1]
    if dv + dk != kv.shape[-1] or dk % 2:
        raise ValueError("kv last dimension must equal Dv + Dk, with even Dk")
    rms_input, rope_input = x[..., :dv], x[..., dv:]
    # K20: scale factorization keeps RMS statistics finite for extreme inputs
    # where float32 x*x would overflow; mathematically equivalent to
    # x / sqrt(mean(x*x) + epsilon) because the scale cancels exactly.
    rms_scale = torch.clamp(rms_input.abs().amax(dim=-1, keepdim=True), min=1.0)
    rms_scaled = rms_input / rms_scale
    eps_scaled = (epsilon / rms_scale) / rms_scale
    rms = rms_scaled / torch.sqrt(
        torch.mean(rms_scaled * rms_scaled, dim=-1, keepdim=True) + eps_scaled
    )
    rms = rms * gamma.to(compute_dtype).reshape(-1)
    even, odd = rope_input[..., ::2], rope_input[..., 1::2]
    rope = torch.cat((even, odd), dim=-1) * cos.to(compute_dtype)
    rope += torch.cat((-odd, even), dim=-1) * sin.to(compute_dtype)
    k_values = _quantize(rope, k_rope_scale, k_rope_offset, cache_names[0])
    v_values = _quantize(rms, c_kv_scale, c_kv_offset, cache_names[1])
    kv_output_dtype = kv.dtype
    if is_output_kv and output_dtypes and len(output_dtypes) > 2:
        kv_output_dtype = getattr(torch, _numpy_dtype(output_dtypes[2]).name)
    outputs = [
        _scatter(k_cache, k_values, index, cache_mode),
        _scatter(ckv_cache, v_values, index, cache_mode),
        rope.to(kv_output_dtype) if is_output_kv else None,
        rms.to(kv_output_dtype) if is_output_kv else None,
    ]
    for i, name in enumerate(cache_names):
        if name == "hifloat8":
            outputs[i] = outputs[i].numpy().view(_numpy_dtype(name))
    return _torch_outputs(outputs, use_numpy)


def kv_rms_norm_rope_cache_inputs(
    kv,
    gamma,
    cos,
    sin,
    index,
    k_cache,
    ckv_cache,
    k_rope_scale=None,
    c_kv_scale=None,
    k_rope_offset=None,
    c_kv_offset=None,
    v=None,
    epsilon=1e-5,
    cache_mode="Norm",
    is_output_kv=False,
    **kwargs,
):
    index = _generate_index(kv, index, k_cache, ckv_cache, cache_mode)
    return (
        kv,
        gamma,
        cos,
        sin,
        index,
        k_cache,
        ckv_cache,
        k_rope_scale,
        c_kv_scale,
        k_rope_offset,
        c_kv_offset,
        v,
    )


def _aclnn_golden(inputs, epsilon, cache_mode, is_output_kv, kwargs):
    if (
        kwargs.get("golden_mode") == "Promote"
        and "original_tensor_dtypes" not in kwargs
    ):
        raise ValueError("Promote requires TTK original_tensor_dtypes metadata")
    arrays = [_numpy(value) for value in inputs]
    metadata = kwargs.get("original_tensor_dtypes", kwargs.get("tensor_dtypes"))
    core_kwargs = (
        {"output_dtypes": (metadata[5], metadata[6], metadata[0], metadata[0])}
        if metadata
        else {}
    )
    outputs = kv_rms_norm_rope_cache_golden(
        *arrays,
        epsilon=epsilon,
        cache_mode=cache_mode,
        is_output_kv=is_output_kv,
        **core_kwargs,
    )
    return _torch_outputs(
        outputs, kwargs.get("use_numpy", isinstance(inputs[0], np.ndarray))
    )


def _aclnn_inputs(inputs, cache_mode):
    result = list(inputs)
    index = _generate_index(inputs[0], inputs[4], inputs[5], inputs[6], cache_mode)
    if isinstance(inputs[4], np.ndarray):
        result[4] = index
    else:
        import torch

        result[4] = torch.from_numpy(index).to(dtype=inputs[4].dtype)
    return tuple(result)


class KvRmsNormRopeCacheTestSpec:
    """Kernel/GEIR: numpy inputs in op_def order, including optional v."""

    golden = staticmethod(kv_rms_norm_rope_cache_golden)
    customize_inputs = staticmethod(kv_rms_norm_rope_cache_inputs)
    tolerance = {"int8": {"standard": "quant"}}


class AclnnKvRmsNormRopeCacheTestSpec:
    """ACLNN V1: parameters follow the complete GetWorkspaceSize prototype."""

    # fp8/hifloat8 量化 cache + is_output_kv=True 时，bfloat16/fp16 的 rope/rms
    # 输出默认走 mix_tolerance 会触发 Promote（golden 升精度）。Promote 会把量化
    # cache 抬成 fp32，使 golden 丢失原始量化 dtype 而误判为"非量化 cache"。
    # 这里对浮点输出改用非 Promote 的 stat_rel_err（统计相对误差），让 golden
    # 按原始 dtype 直接计算并比对；hifloat8 保持框架默认的 requant 判据。
    tolerance = {
        "int8": {"standard": "quant"},
        "float8_e5m2": {"standard": "stat_rel_err"},
        "float8_e4m3fn": {"standard": "stat_rel_err"},
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
    }

    @staticmethod
    def golden(
        kv,
        gamma,
        cos,
        sin,
        index,
        k_cache_ref,
        ckv_cache_ref,
        k_rope_scale_optional=None,
        c_kv_scale_optional=None,
        k_rope_offset_optional=None,
        c_kv_offset_optional=None,
        epsilon=1e-5,
        cache_mode_optional="Norm",
        is_output_kv=False,
        k_rope_out=None,
        c_kv_out=None,
        **kwargs,
    ):
        inputs = (
            kv,
            gamma,
            cos,
            sin,
            index,
            k_cache_ref,
            ckv_cache_ref,
            k_rope_scale_optional,
            c_kv_scale_optional,
            k_rope_offset_optional,
            c_kv_offset_optional,
        )
        return _aclnn_golden(inputs, epsilon, cache_mode_optional, is_output_kv, kwargs)

    @staticmethod
    def customize_inputs(
        kv,
        gamma,
        cos,
        sin,
        index,
        k_cache_ref,
        ckv_cache_ref,
        k_rope_scale_optional=None,
        c_kv_scale_optional=None,
        k_rope_offset_optional=None,
        c_kv_offset_optional=None,
        epsilon=1e-5,
        cache_mode_optional="Norm",
        is_output_kv=False,
        k_rope_out=None,
        c_kv_out=None,
        **kwargs,
    ):
        inputs = (
            kv,
            gamma,
            cos,
            sin,
            index,
            k_cache_ref,
            ckv_cache_ref,
            k_rope_scale_optional,
            c_kv_scale_optional,
            k_rope_offset_optional,
            c_kv_offset_optional,
        )
        return _aclnn_inputs(inputs, cache_mode_optional)


class AclnnKvRmsNormRopeCacheV2TestSpec:
    """ACLNN V2 entry, restricted to the V1 scenario supported on Ascend 950."""

    tolerance = {
        "int8": {"standard": "quant"},
        "float8_e5m2": {"standard": "stat_rel_err"},
        "float8_e4m3fn": {"standard": "stat_rel_err"},
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
    }

    @staticmethod
    def golden(
        kv,
        gamma,
        cos,
        sin,
        index,
        k_cache_ref,
        ckv_cache_ref,
        k_rope_scale_optional=None,
        c_kv_scale_optional=None,
        k_rope_offset_optional=None,
        c_kv_offset_optional=None,
        v_optional=None,
        epsilon=1e-5,
        cache_mode_optional="Norm",
        is_output_kv=False,
        k_rope_out=None,
        c_kv_out=None,
        **kwargs,
    ):
        inputs = (
            kv,
            gamma,
            cos,
            sin,
            index,
            k_cache_ref,
            ckv_cache_ref,
            k_rope_scale_optional,
            c_kv_scale_optional,
            k_rope_offset_optional,
            c_kv_offset_optional,
            v_optional,
        )
        return _aclnn_golden(inputs, epsilon, cache_mode_optional, is_output_kv, kwargs)

    @staticmethod
    def customize_inputs(
        kv,
        gamma,
        cos,
        sin,
        index,
        k_cache_ref,
        ckv_cache_ref,
        k_rope_scale_optional=None,
        c_kv_scale_optional=None,
        k_rope_offset_optional=None,
        c_kv_offset_optional=None,
        v_optional=None,
        epsilon=1e-5,
        cache_mode_optional="Norm",
        is_output_kv=False,
        k_rope_out=None,
        c_kv_out=None,
        **kwargs,
    ):
        inputs = (
            kv,
            gamma,
            cos,
            sin,
            index,
            k_cache_ref,
            ckv_cache_ref,
            k_rope_scale_optional,
            c_kv_scale_optional,
            k_rope_offset_optional,
            c_kv_offset_optional,
            v_optional,
        )
        return _aclnn_inputs(inputs, cache_mode_optional)


class KvRmsNormRopeCacheTorchV2Spec:
    """e2e (torch_npu.npu_kv_rmsnorm_rope_cache_v2 / _v2_functional): the in-place
    torch wrapper with explicit cache dtype override (k_cache_dtype/ckv_cache_dtype).

    The torch schema returns only the two optional outputs ``(k_rope, c_kv)``;
    the two caches are mutated in-place and TTK appends them after the returned
    outputs, so the golden returns ``(k_rope, c_kv, k_cache, v_cache)``.
    """

    tolerance = {
        "int8": {"standard": "quant"},
        "float8_e5m2": {"standard": "stat_rel_err"},
        "float8_e4m3fn": {"standard": "stat_rel_err"},
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
    }

    @staticmethod
    def golden(
        kv,
        gamma,
        cos,
        sin,
        index,
        k_cache,
        ckv_cache,
        k_rope_scale=None,
        c_kv_scale=None,
        k_rope_offset=None,
        c_kv_offset=None,
        v=None,
        epsilon=1e-5,
        cache_mode="Norm",
        is_output_kv=False,
        **kwargs,
    ):
        if v is not None:
            raise ValueError("Ascend 950 supports the V1 scenario only: v must be None")
        inputs = (
            kv,
            gamma,
            cos,
            sin,
            index,
            k_cache,
            ckv_cache,
            k_rope_scale,
            c_kv_scale,
            k_rope_offset,
            c_kv_offset,
        )
        k_cache_out, v_cache_out, k_rope_out, c_kv_out = _aclnn_golden(
            inputs, epsilon, cache_mode, is_output_kv, kwargs
        )
        # v2 原地语义：返回 (k_rope, c_kv)，cache 由框架按 inplace_input_indexes 追加；
        # hifloat8 cache 对齐 NPU 的 uint8 载体 dtype
        return [
            _as_uint8_carrier(k_rope_out),
            _as_uint8_carrier(c_kv_out),
            _as_uint8_carrier(k_cache_out),
            _as_uint8_carrier(v_cache_out),
        ]

    @staticmethod
    def customize_inputs(
        kv,
        gamma,
        cos,
        sin,
        index,
        k_cache,
        ckv_cache,
        k_rope_scale=None,
        c_kv_scale=None,
        k_rope_offset=None,
        c_kv_offset=None,
        v=None,
        epsilon=1e-5,
        cache_mode="Norm",
        is_output_kv=False,
        **kwargs,
    ):
        inputs = (
            kv,
            gamma,
            cos,
            sin,
            index,
            k_cache,
            ckv_cache,
            k_rope_scale,
            c_kv_scale,
            k_rope_offset,
            c_kv_offset,
        )
        return _aclnn_inputs(inputs, cache_mode)
