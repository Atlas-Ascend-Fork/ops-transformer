#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Adapted from opencann/operator-artifacts, commit 917e5d77e4aade3fb7d512ade8c30e62a2d49566.
"""MoeTokenUnpermuteWithEpGrad TestSpec for the ACLNN path.

The operator is exposed through aclnnMoeTokenUnpermuteWithEpGrad. There is no
single third-party API with identical semantics, so the golden and third-party
reference are implemented with torch primitive ops.

Golden policy:
  * FP16/BF16 floating inputs are promoted to FP32 before any calculation.
  * Promotion is completed up front, not interleaved with the formula.
  * Outputs are cast back to the API output dtypes.

Third-party policy:
  * ThirdPartyImpl keeps the incoming tensor dtype and does not promote.
  * TTK XPU calls receive no output buffers; allocate the missing probs_grad
    placeholder for the probs=None path to preserve the two-output contract.
"""

import torch

API_NAME = "aclnnMoeTokenUnpermuteWithEpGrad"
__spec__ = {
    "aclnnMoeTokenUnpermuteWithEpGrad": "AclnnMoeTokenUnpermuteWithEpGradTestSpec"
}
__golden__ = {
    "aclnn": {
        "aclnnMoeTokenUnpermuteWithEpGrad": "aclnn_moe_token_unpermute_with_ep_grad_golden"
    }
}
__input__ = {
    "aclnn": {
        "aclnnMoeTokenUnpermuteWithEpGrad": "aclnn_moe_token_unpermute_with_ep_grad_customize_inputs"
    }
}

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_PROMOTE_DTYPES = (torch.float16, torch.bfloat16)


def _is_float_tensor(tensor):
    return (
        tensor is not None
        and hasattr(tensor, "dtype")
        and tensor.dtype in _FLOAT_DTYPES
    )


def _clone_for_compute(tensor, *, promote):
    if tensor is None:
        return None
    if not promote or not _is_float_tensor(tensor):
        return tensor.clone()
    return tensor.to(torch.float32)


def _copy_tensor(dst, src):
    if dst is not None:
        dst.copy_(src.to(dst.dtype))
        return dst
    return src


def _normalize_range(rangeOptional, total_num):
    if rangeOptional is None:
        return 0, total_num
    range_list = [int(v) for v in rangeOptional]
    if len(range_list) != 2:
        raise ValueError(f"rangeOptional only supports length 2, got {len(range_list)}")
    if range_list[0] == -1 and range_list[1] == -1:
        return 0, total_num
    start, end = range_list
    if end < 0:
        end += total_num
    if start < 0:
        start += total_num
    start = min(max(start, 0), total_num)
    end = min(max(end, 0), total_num)
    if end < start:
        raise ValueError(
            f"rangeOptional[1] should not be less than rangeOptional[0], got {range_list}"
        )
    return start, end


def _tensor_arange_like(tensor, values):
    if values is None:
        data = torch.arange(tensor.numel(), dtype=torch.int64, device=tensor.device)
    else:
        data = torch.as_tensor(values, dtype=torch.int64, device=tensor.device).reshape(
            -1
        )
        if data.numel() == 0:
            data = torch.arange(tensor.numel(), dtype=torch.int64, device=tensor.device)
    if data.numel() != tensor.numel():
        repeats = (tensor.numel() + max(int(data.numel()), 1) - 1) // max(
            int(data.numel()), 1
        )
        data = data.repeat(repeats)[: tensor.numel()]
    return data.reshape(tensor.shape).to(tensor.dtype)


def _maybe_fill_special(tensor, special):
    if tensor is None or not _is_float_tensor(tensor) or special is None:
        return
    name = str(special).lower()
    if name in ("posinf", "+inf", "inf"):
        tensor.fill_(float("inf"))
    elif name in ("neginf", "-inf"):
        tensor.fill_(float("-inf"))
    elif name == "nan":
        tensor.fill_(float("nan"))


def _maybe_fill_value(tensor, value):
    if tensor is None or not _is_float_tensor(tensor) or value is None:
        return
    tensor.fill_(float(value))


def _fallback_outputs(
    unpermutedTokensGrad,
    sortedIndices,
    probsOptional,
    topkNum,
    permutedTokensGradOut,
    probsGradOut,
):
    outputs = []
    if permutedTokensGradOut is not None:
        outputs.append(permutedTokensGradOut.zero_())
    else:
        total_num = int(sortedIndices.numel()) if sortedIndices is not None else 0
        hidden_size = (
            int(unpermutedTokensGrad.shape[-1])
            if unpermutedTokensGrad is not None and unpermutedTokensGrad.dim() > 0
            else 0
        )
        dtype = (
            unpermutedTokensGrad.dtype
            if unpermutedTokensGrad is not None
            else torch.float32
        )
        device = (
            unpermutedTokensGrad.device if unpermutedTokensGrad is not None else None
        )
        outputs.append(
            torch.zeros((total_num, hidden_size), dtype=dtype, device=device)
        )
    if probsGradOut is not None:
        outputs.append(probsGradOut.zero_())
    elif probsOptional is not None:
        outputs.append(torch.zeros_like(probsOptional))
    else:
        token_num = (
            int(unpermutedTokensGrad.shape[0])
            if unpermutedTokensGrad is not None and unpermutedTokensGrad.dim() > 0
            else 0
        )
        topk = max(int(topkNum), 0)
        dtype = (
            unpermutedTokensGrad.dtype
            if unpermutedTokensGrad is not None
            else torch.float32
        )
        device = (
            unpermutedTokensGrad.device if unpermutedTokensGrad is not None else None
        )
        outputs.append(torch.zeros((token_num, topk), dtype=dtype, device=device))
    return outputs


def aclnn_moe_token_unpermute_with_ep_grad_customize_inputs(
    unpermutedTokensGrad,
    sortedIndices,
    permutedTokensOptional=None,
    probsOptional=None,
    paddedMode=False,
    restoreShapeOptional=None,
    rangeOptional=None,
    topkNum=1,
    permutedTokensGradOut=None,
    probsGradOut=None,
    sortedIndicesData=None,
    specialInput=None,
    unpermutedGradFill=None,
    permutedTokensFill=None,
    probsFill=None,
    **kwargs,
):
    """Customize ACLNN inputs in-place for stable TTK execution.

    sortedIndicesData is a TestSpec-only attribute used by CSV cases. It is not an
    ACLNN parameter, but TTK forwards it to the plugin as an extra attribute.
    """
    del paddedMode, restoreShapeOptional, rangeOptional, topkNum, kwargs

    if sortedIndices is not None:
        if sortedIndicesData is None:
            sortedIndices.copy_(
                torch.arange(
                    sortedIndices.numel(),
                    device=sortedIndices.device,
                    dtype=sortedIndices.dtype,
                )
            )
        else:
            sortedIndices.copy_(_tensor_arange_like(sortedIndices, sortedIndicesData))

    _maybe_fill_special(unpermutedTokensGrad, specialInput)
    _maybe_fill_special(permutedTokensOptional, specialInput)
    _maybe_fill_special(probsOptional, specialInput)
    _maybe_fill_value(unpermutedTokensGrad, unpermutedGradFill)
    _maybe_fill_value(permutedTokensOptional, permutedTokensFill)
    _maybe_fill_value(probsOptional, probsFill)

    if permutedTokensGradOut is not None:
        permutedTokensGradOut.zero_()
    if probsGradOut is not None:
        probsGradOut.zero_()

    # TTK ACLNN 约定：customize_inputs 只返回输入槽位（纯输出除外），输出由框架管理。
    # 可选输入槽位为 None 时按 None 返回，表示该输入不传（aclnn 侧 nullptr）。
    return (
        unpermutedTokensGrad,
        sortedIndices,
        permutedTokensOptional,
        probsOptional,
    )


def _compute(
    unpermutedTokensGrad,
    sortedIndices,
    permutedTokensOptional=None,
    probsOptional=None,
    paddedMode=False,
    restoreShapeOptional=None,
    rangeOptional=None,
    topkNum=1,
    permutedTokensGradOut=None,
    probsGradOut=None,
    promote=True,
):
    if paddedMode:
        return _fallback_outputs(
            unpermutedTokensGrad,
            sortedIndices,
            probsOptional,
            topkNum,
            permutedTokensGradOut,
            probsGradOut,
        )
    if restoreShapeOptional is not None and list(restoreShapeOptional) not in (
        [],
        [1, 1],
    ):
        return _fallback_outputs(
            unpermutedTokensGrad,
            sortedIndices,
            probsOptional,
            topkNum,
            permutedTokensGradOut,
            probsGradOut,
        )
    if unpermutedTokensGrad.dim() != 2:
        return _fallback_outputs(
            unpermutedTokensGrad,
            sortedIndices,
            probsOptional,
            topkNum,
            permutedTokensGradOut,
            probsGradOut,
        )
    if sortedIndices.dim() != 1:
        return _fallback_outputs(
            unpermutedTokensGrad,
            sortedIndices,
            probsOptional,
            topkNum,
            permutedTokensGradOut,
            probsGradOut,
        )

    token_out_dtype = (
        permutedTokensGradOut.dtype
        if permutedTokensGradOut is not None
        else unpermutedTokensGrad.dtype
    )
    probs_out_dtype = (
        probsGradOut.dtype
        if probsGradOut is not None
        else (
            probsOptional.dtype
            if probsOptional is not None
            else unpermutedTokensGrad.dtype
        )
    )

    # All floating inputs for golden are prepared before the formula starts.
    grad = _clone_for_compute(unpermutedTokensGrad, promote=promote)
    sorted_indices = sortedIndices.to(torch.int64).clone()
    permuted_tokens = _clone_for_compute(permutedTokensOptional, promote=promote)
    probs = _clone_for_compute(probsOptional, promote=promote)

    tokens_num = int(grad.shape[0])
    hidden_size = int(grad.shape[1])
    total_num = int(sorted_indices.numel())
    if probs is not None:
        if probs.dim() != 2:
            return _fallback_outputs(
                unpermutedTokensGrad,
                sortedIndices,
                probsOptional,
                topkNum,
                permutedTokensGradOut,
                probsGradOut,
            )
        if int(probs.shape[0]) != tokens_num:
            return _fallback_outputs(
                unpermutedTokensGrad,
                sortedIndices,
                probsOptional,
                topkNum,
                permutedTokensGradOut,
                probsGradOut,
            )
        topk = int(probs.shape[1])
    else:
        topk = int(topkNum)

    if topk <= 0:
        return _fallback_outputs(
            unpermutedTokensGrad,
            sortedIndices,
            probsOptional,
            topkNum,
            permutedTokensGradOut,
            probsGradOut,
        )
    if total_num != tokens_num * topk:
        return _fallback_outputs(
            unpermutedTokensGrad,
            sortedIndices,
            probsOptional,
            topkNum,
            permutedTokensGradOut,
            probsGradOut,
        )
    if permuted_tokens is not None:
        if permuted_tokens.dim() != 2:
            return _fallback_outputs(
                unpermutedTokensGrad,
                sortedIndices,
                probsOptional,
                topkNum,
                permutedTokensGradOut,
                probsGradOut,
            )
        if tuple(permuted_tokens.shape) != (total_num, hidden_size):
            return _fallback_outputs(
                unpermutedTokensGrad,
                sortedIndices,
                probsOptional,
                topkNum,
                permutedTokensGradOut,
                probsGradOut,
            )

    try:
        start, end = _normalize_range(rangeOptional, total_num)
    except ValueError:
        return _fallback_outputs(
            unpermutedTokensGrad,
            sortedIndices,
            probsOptional,
            topkNum,
            permutedTokensGradOut,
            probsGradOut,
        )
    valid = (sorted_indices >= start) & (sorted_indices < end)
    local_indices = sorted_indices[valid] - start

    slot_tokens = torch.arange(total_num, dtype=torch.int64, device=grad.device) // topk
    grad_repeated = torch.index_select(grad, 0, slot_tokens)

    if probs is None:
        weighted = grad_repeated
    else:
        weighted = grad_repeated * probs.reshape(-1, 1)

    permuted_tokens_grad = torch.zeros(
        (total_num, hidden_size), dtype=grad.dtype, device=grad.device
    )
    if valid.any():
        permuted_tokens_grad.index_copy_(0, local_indices, weighted[valid])
    permuted_tokens_grad = permuted_tokens_grad.to(token_out_dtype)
    permuted_tokens_grad = _copy_tensor(permutedTokensGradOut, permuted_tokens_grad)

    if probs is None:
        if probsGradOut is None:
            return [permuted_tokens_grad]
        probs_placeholder = torch.zeros_like(probsGradOut)
        return [permuted_tokens_grad, _copy_tensor(probsGradOut, probs_placeholder)]

    if permuted_tokens is None:
        probs_grad_flat = torch.zeros(
            (total_num,), dtype=grad.dtype, device=grad.device
        )
    else:
        gathered = torch.zeros(
            (total_num, hidden_size), dtype=grad.dtype, device=grad.device
        )
        if valid.any():
            gathered[valid] = permuted_tokens[local_indices]
        probs_grad_flat = (gathered * grad_repeated).sum(dim=-1)
    probs_grad = probs_grad_flat.reshape(tokens_num, topk).to(probs_out_dtype)
    probs_grad = _copy_tensor(probsGradOut, probs_grad)
    return [permuted_tokens_grad, probs_grad]


def aclnn_moe_token_unpermute_with_ep_grad_golden(
    unpermutedTokensGrad,
    sortedIndices,
    permutedTokensOptional=None,
    probsOptional=None,
    paddedMode=False,
    restoreShapeOptional=None,
    rangeOptional=None,
    topkNum=1,
    permutedTokensGradOut=None,
    probsGradOut=None,
    **kwargs,
):
    del kwargs
    return _compute(
        unpermutedTokensGrad,
        sortedIndices,
        permutedTokensOptional,
        probsOptional,
        paddedMode,
        restoreShapeOptional,
        rangeOptional,
        topkNum,
        permutedTokensGradOut,
        probsGradOut,
        promote=True,
    )


class ThirdPartyImpl:
    """Torch primitive reference without explicit precision promotion."""

    def __call__(
        self,
        unpermutedTokensGrad,
        sortedIndices,
        permutedTokensOptional=None,
        probsOptional=None,
        paddedMode=False,
        restoreShapeOptional=None,
        rangeOptional=None,
        topkNum=1,
        permutedTokensGradOut=None,
        probsGradOut=None,
        **kwargs,
    ):
        del kwargs
        # TTK XPU collection sends inputs only, without pure output buffers.
        # Keep the same two output slots as the CPU golden and ACLNN CSV.
        if probsOptional is None and probsGradOut is None:
            probsGradOut = torch.zeros(
                (int(unpermutedTokensGrad.shape[0]), int(topkNum)),
                dtype=unpermutedTokensGrad.dtype,
                device=unpermutedTokensGrad.device,
            )
        return _compute(
            unpermutedTokensGrad,
            sortedIndices,
            permutedTokensOptional,
            probsOptional,
            paddedMode,
            restoreShapeOptional,
            rangeOptional,
            topkNum,
            permutedTokensGradOut,
            probsGradOut,
            promote=False,
        )


class AclnnMoeTokenUnpermuteWithEpGradTestSpec:
    """TestSpec consumed by TTK ACLNN mode."""

    golden = aclnn_moe_token_unpermute_with_ep_grad_golden
    customize_inputs = aclnn_moe_token_unpermute_with_ep_grad_customize_inputs
    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "stat_rel_err", "threshold": 1.0e-3},
        "bfloat16": {"standard": "stat_rel_err", "threshold": 4.0e-3},
        "float32": {"standard": "stat_rel_err", "threshold": 1.0e-4},
    }
