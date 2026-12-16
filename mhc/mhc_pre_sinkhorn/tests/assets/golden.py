#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""NumPy/Torch golden implementation for MhcPreSinkhorn ST cases."""

import numpy as np

try:
    from ttk.utilities.dtypes import (
        numpy_to_torch_tensor,
        resolve_numpy_dtype,
        torch_to_numpy_tensor,
    )

    def numpy_bfloat16():
        return resolve_numpy_dtype("bfloat16")

except ImportError:
    numpy_bfloat16 = None
    numpy_to_torch_tensor = None
    torch_to_numpy_tensor = None


__spec__ = {
    "mhc_pre_sinkhorn": "MhcPreSinkhornTestSpec",
    "aclnnMhcPreSinkhorn": "AclnnMhcPreSinkhornTestSpec",
    "aclnnMhcPreSinkhornV2": "AclnnMhcPreSinkhornV2TestSpec",
    "torch.ops.cann_ops_transformer.mhc_pre_sinkhorn": "MhcPreSinkhornE2ETestSpec",
}


__input__ = {
    "aclnn": {
        "aclnnMhcPreSinkhorn": "aclnn_mhc_pre_sinkhorn_input",
        "aclnnMhcPreSinkhornV2": "aclnn_mhc_pre_sinkhorn_v2_input",
    },
    "kernel": {"mhc_pre_sinkhorn": "mhc_pre_sinkhorn_input"},
}


def _to_numpy(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if torch_to_numpy_tensor is not None:
            try:
                return torch_to_numpy_tensor(value)
            except (TypeError, RuntimeError):
                pass
        try:
            return value.numpy()
        except TypeError:
            return value.float().numpy()
    if hasattr(value, "cpu"):
        value = value.cpu()
        try:
            return value.numpy()
        except TypeError:
            return value.float().numpy()
    return np.asarray(value)


def _to_output(value, template, use_torch=False):
    if value is None:
        return None
    if use_torch and hasattr(template, "device"):
        import torch

        try:
            result = torch.as_tensor(value, device=template.device)
        except TypeError:
            # PyTorch cannot construct a tensor directly from NumPy's custom BF16 dtype.
            result = torch.as_tensor(
                np.asarray(value, dtype=np.float32), device=template.device
            )
        return result.to(dtype=template.dtype)
    if isinstance(template, np.ndarray):
        return np.asarray(value).astype(template.dtype, copy=False)
    return np.asarray(value)


def _sigmoid(value):
    import torch

    return 1.0 / (1.0 + torch.exp(-torch.clamp(value, -80.0, 80.0)))


def _fill_tensor(tensor, value):
    if tensor is None:
        return
    if isinstance(tensor, np.ndarray):
        tensor[...] = np.asarray(value, dtype=np.float32).astype(
            tensor.dtype, copy=False
        )
        return
    tensor.fill_(value)


def _set_stable_inputs(x, phi, alpha, bias, hc_mult=4):
    d = _to_numpy(x).shape[-1]
    _fill_tensor(x, 0.125)
    _fill_tensor(phi, 1.0 / np.sqrt(float(hc_mult * d)))
    _fill_tensor(alpha, 0.25)
    _fill_tensor(bias, 0.0)


def _compute_dtype(*arrays):
    """参考实现的累加 dtype：取输入中较宽者，且不低于 float32。

    cross_check 会把输入抬档（bf16/fp16→fp32、fp32→fp64），此处跟随抬档后的
    dtype 计算，避免任何降精度。
    """
    dtype = np.dtype(np.float32)
    for array in arrays:
        if array is None:
            continue
        candidate = array.dtype
        if candidate.kind != "f" or candidate.itemsize <= dtype.itemsize:
            continue
        dtype = candidate
    return dtype


def _empty_outputs(dtype=np.float32):
    return [np.empty((0,), dtype=dtype) for _ in range(5)]


def _restore_tnd_outputs(outputs, is_tnd):
    if not is_tnd:
        return outputs
    # Tensor outputs have a leading batch axis; iteration histories have it at axis 1.
    return [value[0] for value in outputs[:6]] + [value[:, 0] for value in outputs[6:]]


def _torch_dtype_of(np_dtype):
    import torch

    return torch.float64 if np_dtype == np.float64 else torch.float32


def _as_torch_tensor(array, np_dtype):
    """numpy（含 ml_dtypes bfloat16 / 原始 V2 载体）→ torch，按参考 dtype 升档。"""
    import torch

    target = _torch_dtype_of(np_dtype)
    array = np.ascontiguousarray(np.asarray(array))
    if array.dtype.kind == "V" and array.dtype.itemsize == 2:
        return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16).to(target)
    return torch.from_numpy(array).to(target)


def _compute(
    x,
    phi,
    alpha,
    bias,
    hc_mult=4,
    num_iters=20,
    hc_eps=1e-6,
    norm_eps=1e-6,
    need_backward=True,
    pre_mix=None,
):
    import torch

    x_np = _to_numpy(x)
    x_dtype = x_np.dtype
    phi_np = _to_numpy(phi)
    alpha_np = _to_numpy(alpha)
    bias_np = _to_numpy(bias)
    mix_np = _to_numpy(pre_mix)

    dtype = _compute_dtype(x_np, phi_np, alpha_np, bias_np, mix_np)
    if x_np.ndim not in (3, 4):
        raise ValueError(f"x must be rank 3 or 4, got {x_np.ndim}")
    is_tnd = x_np.ndim == 3

    x_c = _as_torch_tensor(x_np, dtype)
    if is_tnd:
        x_c = x_c[None, ...]
    phi_c = _as_torch_tensor(phi_np, dtype)
    alpha_c = _as_torch_tensor(alpha_np, dtype)
    bias_c = _as_torch_tensor(bias_np, dtype)

    batch_shape = tuple(x_c.shape[:2])
    d = int(x_c.shape[-1])
    flat_x = x_c.reshape(*batch_shape, hc_mult * d)
    norm_eps_t = torch.as_tensor(float(norm_eps), dtype=x_c.dtype)
    hc_eps_t = torch.as_tensor(float(hc_eps), dtype=x_c.dtype)

    inv_rms = 1.0 / torch.sqrt(
        torch.mean(flat_x * flat_x, dim=-1, keepdim=True) + norm_eps_t
    )
    hc_before_norm = flat_x @ phi_c.transpose(0, 1)
    normalized = hc_before_norm * inv_rms

    h_pre = (
        _sigmoid(normalized[..., :hc_mult] * alpha_c[0] + bias_c[:hc_mult]) + hc_eps_t
    )
    h_post = 2.0 * _sigmoid(
        normalized[..., hc_mult : 2 * hc_mult] * alpha_c[1]
        + bias_c[hc_mult : 2 * hc_mult]
    )
    residual_logits = (
        normalized[..., 2 * hc_mult :] * alpha_c[2] + bias_c[2 * hc_mult :]
    ).reshape(*batch_shape, hc_mult, hc_mult)

    sum_out = torch.empty((2 * num_iters, *batch_shape, hc_mult), dtype=x_c.dtype)
    norm_out = torch.empty(
        (2 * num_iters, *batch_shape, hc_mult, hc_mult), dtype=x_c.dtype
    )
    row_max = torch.max(residual_logits, dim=-1, keepdim=True).values
    row_exp = torch.exp(residual_logits - row_max)
    row_sum = torch.sum(row_exp, dim=-1)
    sum_out[0] = row_sum + hc_eps_t
    current = row_exp / row_sum[..., None] + hc_eps_t
    norm_out[0] = current

    if num_iters > 0:
        column_sum = torch.sum(current, dim=-2)
        sum_out[1] = column_sum + hc_eps_t
        current = current / (column_sum[..., None, :] + hc_eps_t)
        norm_out[1] = current

    for iteration in range(1, num_iters):
        row_sum = torch.sum(current, dim=-1)
        sum_out[2 * iteration] = row_sum + hc_eps_t
        current = current / (row_sum[..., :, None] + hc_eps_t)
        norm_out[2 * iteration] = current
        column_sum = torch.sum(current, dim=-2)
        sum_out[2 * iteration + 1] = column_sum + hc_eps_t
        current = current / (column_sum[..., None, :] + hc_eps_t)
        norm_out[2 * iteration + 1] = current

    h_res = current.reshape(*batch_shape, hc_mult * hc_mult)
    if mix_np is None:
        hin_t = torch.sum(x_c * h_pre[..., :, None], dim=-2)
    else:
        mix_c = _as_torch_tensor(mix_np, dtype)
        if is_tnd:
            mix_c = mix_c[None, ...]
        hin_t = torch.sum(x_c * mix_c[..., :, None], dim=-2)

    # 输入为低精度（未抬档）时按语义 dtype 返回；抬档（cross_check）场景保持高精度。
    if x_dtype.itemsize <= 2:
        target_dtype = (
            numpy_bfloat16()
            if (x_dtype.name == "bfloat16" and numpy_bfloat16 is not None)
            else x_dtype
        )
        hin = hin_t.to(torch.float32).numpy().astype(target_dtype)
    elif x_dtype.itemsize == dtype.itemsize:
        hin = hin_t.to(_torch_dtype_of(dtype)).numpy()
    else:
        # x 为 fp32、cross_check 抬档到 fp64：与旧实现一致，保持高精度结果。
        hin = hin_t.to(torch.float64).numpy()

    def _np(tensor):
        return tensor.detach().cpu().numpy()

    outputs = _restore_tnd_outputs(
        [
            hin,
            _np(h_post),
            _np(h_res),
            _np(h_pre),
            _np(hc_before_norm),
            _np(inv_rms),
            _np(sum_out),
            _np(norm_out),
        ],
        is_tnd,
    )
    if not need_backward:
        outputs[3:] = _empty_outputs(dtype)
    return tuple(outputs)


def mhc_pre_sinkhorn_golden(
    x,
    phi,
    alpha,
    bias,
    pre_mix=None,
    hc_mult=4,
    num_iters=20,
    hc_eps=1e-6,
    norm_eps=1e-6,
    need_backward=True,
    **kwargs,
):
    del kwargs
    return _compute(
        x,
        phi,
        alpha,
        bias,
        hc_mult,
        num_iters,
        hc_eps,
        norm_eps,
        need_backward,
        pre_mix,
    )


def mhc_pre_sinkhorn_input(x, phi, alpha, bias, *pre_mix, hc_mult=4, **kwargs):
    del kwargs
    _set_stable_inputs(x, phi, alpha, bias, int(hc_mult))
    if pre_mix and pre_mix[0] is not None:
        _fill_tensor(pre_mix[0], 1.0 / float(hc_mult))
    return (x, phi, alpha, bias) + tuple(pre_mix)


def e2e_mhc_pre_sinkhorn_golden(
    x,
    phi,
    alpha,
    bias,
    hcMult,
    numIters,
    hcEps,
    normEps,
    outFlag,
    pre_mix=None,
    **kwargs,
):
    """E2E golden for ``torch.ops.cann_ops_transformer.mhc_pre_sinkhorn``.

    Parameter names/order follow the torch extension schema (camelCase attrs are
    bound by the framework). ``outFlag`` gates the backward intermediates; when
    it is false only ``hin/h_post/h_res`` survive, plus ``h_pre`` if ``pre_mix``
    is supplied (same shape rules as the extension's meta/dispatch).
    """
    del kwargs
    has_pre_mix = pre_mix is not None
    result = list(
        _compute(
            x,
            phi,
            alpha,
            bias,
            int(hcMult),
            int(numIters),
            float(hcEps),
            float(normEps),
            True,
            pre_mix,
        )
    )
    if not bool(outFlag):
        empty = _empty_outputs(_compute_dtype(_to_numpy(x)))
        result[4], result[5], result[6], result[7] = (
            empty[1],
            empty[2],
            empty[3],
            empty[4],
        )
        if not has_pre_mix:
            result[3] = empty[0]
    return tuple(result)


def e2e_mhc_pre_sinkhorn_customize_inputs(
    x,
    phi,
    alpha,
    bias,
    hcMult,
    numIters,
    hcEps,
    normEps,
    outFlag,
    pre_mix=None,
    **kwargs,
):
    """E2E input override: keep phi within the documented bound (avoid overflow)
    and fill ``pre_mix`` with ``1/hcMult`` like the ACLNN V2 generator."""
    del numIters, hcEps, normEps, outFlag, kwargs
    _set_stable_inputs(x, phi, alpha, bias, int(hcMult))
    if pre_mix is not None:
        _fill_tensor(pre_mix, 1.0 / float(hcMult))
    return None


def aclnn_mhc_pre_sinkhorn_golden(
    x,
    phi,
    alpha,
    bias,
    hcMult,
    numIters,
    hcEps,
    normEps,
    needBackward,
    hin,
    hPost,
    hRes,
    hPre,
    hcBeforeNorm,
    invRms,
    sumOut,
    normOut,
    **kwargs,
):
    use_torch = kwargs.get("use_torch", False)
    result = _compute(
        x,
        phi,
        alpha,
        bias,
        int(hcMult),
        int(numIters),
        float(hcEps),
        float(normEps),
        bool(needBackward),
    )
    templates = (hin, hPost, hRes, hPre, hcBeforeNorm, invRms, sumOut, normOut)
    return tuple(
        _to_output(value, template, use_torch)
        for value, template in zip(result, templates)
    )


def aclnn_mhc_pre_sinkhorn_input(
    x,
    phi,
    alpha,
    bias,
    hcMult,
    numIters,
    hcEps,
    normEps,
    needBackward,
    hin,
    hPost,
    hRes,
    hPre,
    hcBeforeNorm,
    invRms,
    sumOut,
    normOut,
    **kwargs,
):
    del numIters, hcEps, normEps, needBackward, hin, hPost, hRes
    del hPre, hcBeforeNorm, invRms, sumOut, normOut, kwargs
    _set_stable_inputs(x, phi, alpha, bias, int(hcMult))


def aclnn_mhc_pre_sinkhorn_v2_golden(
    x,
    phi,
    alpha,
    bias,
    premix,
    hcMult,
    numIters,
    hcEps,
    normEps,
    needBackward,
    enableHf32,
    hin,
    hPost,
    hRes,
    hPre,
    hcBeforeNorm,
    invRms,
    sumOut,
    normOut,
    **kwargs,
):
    # NumPy remains the high-precision golden in both Cube precision modes.
    del enableHf32
    use_torch = kwargs.get("use_torch", False)
    has_pre_mix = premix is not None
    need_backward = bool(needBackward)
    result = list(
        _compute(
            x,
            phi,
            alpha,
            bias,
            int(hcMult),
            int(numIters),
            float(hcEps),
            float(normEps),
            True,
            premix,
        )
    )
    if not need_backward:
        empty = _empty_outputs(_compute_dtype(_to_numpy(x)))
        result[4], result[5], result[6], result[7] = (
            empty[1],
            empty[2],
            empty[3],
            empty[4],
        )
        if not has_pre_mix:
            result[3] = empty[0]
    templates = (hin, hPost, hRes, hPre, hcBeforeNorm, invRms, sumOut, normOut)
    return tuple(
        _to_output(value, template, use_torch)
        for value, template in zip(result, templates)
    )


def aclnn_mhc_pre_sinkhorn_v2_input(
    x,
    phi,
    alpha,
    bias,
    premix,
    hcMult,
    numIters,
    hcEps,
    normEps,
    needBackward,
    enableHf32,
    hin,
    hPost,
    hRes,
    hPre,
    hcBeforeNorm,
    invRms,
    sumOut,
    normOut,
    **kwargs,
):
    del numIters, hcEps, normEps, needBackward, enableHf32, hin, hPost, hRes
    del hPre, hcBeforeNorm, invRms, sumOut, normOut, kwargs
    _set_stable_inputs(x, phi, alpha, bias, int(hcMult))
    if premix is not None:
        _fill_tensor(premix, 1.0 / float(hcMult))


# ============================================================================
# cross_check 三方参考：计算流程与 golden 一致，仅实现语言不同（torch）
# ============================================================================


def _torch_compute_dtype(*tensors):
    """与 _compute_dtype 同规则：跟随输入抬档后的 dtype，且不低于 float32。"""
    import torch

    dtype = torch.float32
    width = torch.empty((), dtype=dtype).element_size()
    for tensor in tensors:
        if tensor is None or not tensor.dtype.is_floating_point:
            continue
        size = torch.empty((), dtype=tensor.dtype).element_size()
        if size > width:
            dtype, width = tensor.dtype, size
    return dtype


def _hf32_round(tensor):
    """把 float32 尾数按 RNE 舍入到 10 bit（HF32/TF32 的输入档），保持 fp32 指数。

    Ascend cube 在 HF32 模式下会对乘法的两个操作数做该舍入（1+8+10）。cuBLAS 的
    TF32 只在 GEMM 生效（GEMV/m=1 不生效），因此参考实现在软件层显式对齐，
    使任意 shape（含 T=1）都与 NPU 同档。
    """
    import torch

    if tensor.dtype != torch.float32:
        return tensor
    bits = tensor.contiguous().view(torch.int32)
    lsb = (bits >> 13) & 1
    rounded = (bits + 0x0FFF + lsb) & ~0x1FFF
    return rounded.view(torch.float32)


def _ref_torch_forward(
    x,
    phi,
    alpha,
    bias,
    hc_mult=4,
    num_iters=20,
    hc_eps=1e-6,
    norm_eps=1e-6,
    pre_mix=None,
    enable_hf32=True,
):
    """Torch 参考实现，逐步对应 _compute 的计算流程。

    HF32模式对齐到同尾数宽度的TF32；FP32模式关闭TF32并保留输入精度。
    不支持精度切换的平台应在测试属性中保持enable_hf32=True。
    """
    import torch

    prev_tf32 = None
    try:
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = bool(enable_hf32)
    except AttributeError:
        prev_tf32 = None
    try:
        return _ref_torch_forward_math(
            x,
            phi,
            alpha,
            bias,
            hc_mult,
            num_iters,
            hc_eps,
            norm_eps,
            pre_mix,
            enable_hf32=bool(enable_hf32),
        )
    finally:
        if prev_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _ref_torch_forward_math(
    x,
    phi,
    alpha,
    bias,
    hc_mult=4,
    num_iters=20,
    hc_eps=1e-6,
    norm_eps=1e-6,
    pre_mix=None,
    enable_hf32=True,
):
    import torch

    dtype = _torch_compute_dtype(x, phi, alpha, bias, pre_mix)
    x_out_dtype = x.dtype
    x_low_precision = x.dtype in (torch.float16, torch.bfloat16)
    x_4d = x.to(dtype).contiguous()
    is_tnd = x_4d.dim() == 3
    if is_tnd:
        x_4d = x_4d.unsqueeze(0)
    phi_c = phi.to(dtype).contiguous()
    alpha_c = alpha.to(dtype).contiguous()
    bias_c = bias.to(dtype).contiguous()

    batch_shape = x_4d.shape[:2]
    d = x_4d.shape[-1]
    flat_x = x_4d.reshape(*batch_shape, hc_mult * d)

    inv_rms = torch.rsqrt(flat_x.square().mean(dim=-1, keepdim=True) + norm_eps)
    # Software HF32 rounding also covers GEMV, where CUDA's TF32 flag may not apply.
    if enable_hf32:
        lhs = flat_x if x_low_precision else _hf32_round(flat_x)
        rhs = _hf32_round(phi_c)
    else:
        lhs, rhs = flat_x, phi_c
    hc_before_norm = lhs @ rhs.t()
    normalized = hc_before_norm * inv_rms

    h_pre = (
        torch.sigmoid(normalized[..., :hc_mult] * alpha_c[0] + bias_c[:hc_mult])
        + hc_eps
    )
    h_post = 2 * torch.sigmoid(
        normalized[..., hc_mult : 2 * hc_mult] * alpha_c[1]
        + bias_c[hc_mult : 2 * hc_mult]
    )
    residual_logits = (
        normalized[..., 2 * hc_mult :] * alpha_c[2] + bias_c[2 * hc_mult :]
    ).reshape(*batch_shape, hc_mult, hc_mult)

    sum_out = torch.empty(
        (2 * num_iters, *batch_shape, hc_mult), dtype=dtype, device=x_4d.device
    )
    norm_out = torch.empty(
        (2 * num_iters, *batch_shape, hc_mult, hc_mult),
        dtype=dtype,
        device=x_4d.device,
    )
    row_max = residual_logits.amax(dim=-1, keepdim=True)
    row_exp = torch.exp(residual_logits - row_max)
    row_sum = row_exp.sum(dim=-1)
    sum_out[0] = row_sum + hc_eps
    current = row_exp / row_sum.unsqueeze(-1) + hc_eps
    norm_out[0] = current

    if num_iters > 0:
        column_sum = current.sum(dim=-2)
        sum_out[1] = column_sum + hc_eps
        current = current / (column_sum.unsqueeze(-2) + hc_eps)
        norm_out[1] = current

    for iteration in range(1, num_iters):
        row_sum = current.sum(dim=-1)
        sum_out[2 * iteration] = row_sum + hc_eps
        current = current / (row_sum.unsqueeze(-1) + hc_eps)
        norm_out[2 * iteration] = current
        column_sum = current.sum(dim=-2)
        sum_out[2 * iteration + 1] = column_sum + hc_eps
        current = current / (column_sum.unsqueeze(-2) + hc_eps)
        norm_out[2 * iteration + 1] = current

    h_res = current.reshape(*batch_shape, hc_mult * hc_mult)
    if pre_mix is None:
        hin = (x_4d * h_pre.unsqueeze(-1)).sum(dim=-2)
    else:
        mix = pre_mix.to(dtype).contiguous()
        if is_tnd:
            mix = mix.unsqueeze(0)
        hin = (x_4d * mix.unsqueeze(-1)).sum(dim=-2)
    # hin 的声明 dtype 必须与 x 一致（fp16/bf16），否则溢出边界上会与 NPU 不一致
    if x_out_dtype in (torch.float16, torch.bfloat16):
        hin = hin.to(x_out_dtype)
    return _restore_tnd_outputs(
        [hin, h_post, h_res, h_pre, hc_before_norm, inv_rms, sum_out, norm_out],
        is_tnd,
    )


class MhcPreSinkhornTorchImpl:
    """Kernel cross_check reference; parameter names match the operator definition."""

    def __call__(
        self,
        x,
        phi,
        alpha,
        bias,
        hc_mult=4,
        num_iters=20,
        hc_eps=1e-6,
        norm_eps=1e-6,
        need_backward=True,
        enable_hf32=True,
        **kwargs,
    ):
        del need_backward, kwargs
        return _ref_torch_forward(
            x,
            phi,
            alpha,
            bias,
            int(hc_mult),
            int(num_iters),
            float(hc_eps),
            float(norm_eps),
            enable_hf32=bool(enable_hf32),
        )


class MhcPreSinkhornAclnnTorchImpl:
    """ACLNN cross_check reference; camelCase names are required for input binding."""

    def __call__(
        self,
        x,
        phi,
        alpha,
        bias,
        hcMult,
        numIters,
        hcEps,
        normEps,
        needBackward,
        **kwargs,
    ):
        del needBackward, kwargs
        return _ref_torch_forward(
            x,
            phi,
            alpha,
            bias,
            int(hcMult),
            int(numIters),
            float(hcEps),
            float(normEps),
        )


class MhcPreSinkhornV2AclnnTorchImpl:
    """aclnnMhcPreSinkhornV2 cross_check reference（含可选 premix）。"""

    def __call__(
        self,
        x,
        phi,
        alpha,
        bias,
        premix,
        hcMult,
        numIters,
        hcEps,
        normEps,
        needBackward,
        enableHf32,
        **kwargs,
    ):
        del needBackward, kwargs
        return _ref_torch_forward(
            x,
            phi,
            alpha,
            bias,
            int(hcMult),
            int(numIters),
            float(hcEps),
            float(normEps),
            premix,
            enable_hf32=bool(enableHf32),
        )


class MhcPreSinkhornE2ETorchImpl:
    """E2E cross_check reference following the torch extension schema.

    ``outFlag``/``pre_mix`` mirror the operator's output-shape rules: when
    ``outFlag`` is false the iteration intermediates are empty tensors, and
    ``h_pre`` stays populated only when ``pre_mix`` is supplied.
    """

    def __call__(
        self,
        x,
        phi,
        alpha,
        bias,
        hcMult=4,
        numIters=20,
        hcEps=1e-6,
        normEps=1e-6,
        outFlag=True,
        pre_mix=None,
        **kwargs,
    ):
        del kwargs
        import torch

        outputs = list(
            _ref_torch_forward(
                x,
                phi,
                alpha,
                bias,
                int(hcMult),
                int(numIters),
                float(hcEps),
                float(normEps),
                pre_mix,
            )
        )
        if not bool(outFlag):
            device = x.device if isinstance(x, torch.Tensor) else "cpu"
            for idx in (4, 5, 6, 7):
                outputs[idx] = torch.empty(0, dtype=torch.float32, device=device)
            if pre_mix is None:
                outputs[3] = torch.empty(0, dtype=torch.float32, device=device)
        return outputs


# ============================================================================
# TestSpec
# ============================================================================


class MhcPreSinkhornTestSpec:
    """Kernel-path test spec for MhcPreSinkhorn."""

    golden = mhc_pre_sinkhorn_golden
    third_party = {"torch": MhcPreSinkhornTorchImpl}


class AclnnMhcPreSinkhornTestSpec:
    """ACLNN test spec for aclnnMhcPreSinkhorn."""

    golden = aclnn_mhc_pre_sinkhorn_golden
    third_party = {"torch": MhcPreSinkhornAclnnTorchImpl}


class AclnnMhcPreSinkhornV2TestSpec:
    """ACLNN test spec for aclnnMhcPreSinkhornV2."""

    golden = aclnn_mhc_pre_sinkhorn_v2_golden
    third_party = {"torch": MhcPreSinkhornV2AclnnTorchImpl}


class MhcPreSinkhornE2ETestSpec:
    """E2E test spec for torch.ops.cann_ops_transformer.mhc_pre_sinkhorn."""

    golden = e2e_mhc_pre_sinkhorn_golden
    customize_inputs = e2e_mhc_pre_sinkhorn_customize_inputs
    third_party = {"torch": MhcPreSinkhornE2ETorchImpl}
