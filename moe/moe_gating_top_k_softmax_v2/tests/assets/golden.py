#!/usr/bin/python
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


import hashlib
import logging

import numpy
import torch

__spec__ = {
    "moe_gating_top_k_softmax_v2": "MoeGatingTopKSoftmaxV2TestSpec",
    "aclnnMoeGatingTopKSoftmaxV2": "AclnnMoeGatingTopKSoftmaxV2TestSpec",
    "torch_npu.npu_moe_gating_top_k_softmax_v2": "TorchNpuMoeGatingTopKSoftmaxV2TestSpec",
}


# Default to local comparison; --compare cross_check selects the L2 preset.
_TOLERANCE = {
    "float16": {"standard": "stat_rel_err", "level": "L2"},
    "bfloat16": {"standard": "stat_rel_err", "level": "L2"},
    "float32": {"standard": "stat_rel_err", "level": "L2"},
}


_TIE_SCORE_MAX_ULP = {
    "float32": 3,
    "float16": 0,
    "bfloat16": 0,
}
_TIE_Y_MAX_ULP = {
    "float32": 1024,
    "float16": 3,
    "bfloat16": 2,
}
_TIE_MIN_NORMAL = {
    "float32": 2.0**-126,
    "float16": 2.0**-14,
    "bfloat16": 2.0**-126,
}
_TIE_ATOL = 1e-30
_LAST_REF = None
_LAST_NUM_EXPERT = None
_LAST_RENORM = 0
_LAST_SIG = None


def _as_numpy(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        tensor = value.detach().to("cpu")
        if "bfloat16" in str(tensor.dtype):
            tensor = tensor.float()
        return tensor.numpy()
    return numpy.asarray(value)


def _to_float32(value):
    array = _as_numpy(value)
    if array is None:
        return None
    if array.dtype.kind == "V" and array.dtype.itemsize == 2:
        try:
            import ml_dtypes

            array = array.view(numpy.uint16).view(ml_dtypes.bfloat16)
        except (ImportError, TypeError):
            array = (array.view(numpy.uint16).astype(numpy.uint32) << 16).view(
                numpy.float32
            )
    return array.astype(numpy.float32)


def _is_bfloat16(dtype):
    name = str(dtype).replace("torch.", "")
    if "bfloat16" in name:
        return True
    try:
        np_dtype = numpy.dtype(dtype)
    except (TypeError, ValueError):
        return False
    return np_dtype.kind == "V" and np_dtype.itemsize == 2


def _dtype_key(dtype):
    if _is_bfloat16(dtype):
        return "bfloat16"
    name = str(dtype).replace("torch.", "")
    if "float16" in name:
        return "float16"
    if "float32" in name:
        return "float32"
    return name


def _ulp_monotone_key(values, dtype_key):
    array = numpy.ascontiguousarray(values, dtype=numpy.float32)
    if dtype_key == "float32":
        bits = array.view(numpy.uint32)
        sign_mask = numpy.uint32(0x80000000)
        ones_mask = numpy.uint32(0xFFFFFFFF)
    elif dtype_key == "float16":
        bits = array.astype(numpy.float16).view(numpy.uint16)
        sign_mask = numpy.uint16(0x8000)
        ones_mask = numpy.uint16(0xFFFF)
    else:
        bits = (array.view(numpy.uint32) >> 16).astype(numpy.uint16)
        sign_mask = numpy.uint16(0x8000)
        ones_mask = numpy.uint16(0xFFFF)
    return numpy.where(bits >= sign_mask, ones_mask - bits, bits + sign_mask)


def _ulp_close(left, right, dtype_key, max_ulp, allow_tiny=False):
    left = numpy.asarray(left, dtype=numpy.float32)
    right = numpy.asarray(right, dtype=numpy.float32)
    left_key = _ulp_monotone_key(left, dtype_key).astype(numpy.int64)
    right_key = _ulp_monotone_key(right, dtype_key).astype(numpy.int64)
    dist = numpy.abs(left_key - right_key)
    both_zero = (left == 0) & (right == 0)
    any_nan = numpy.isnan(left) | numpy.isnan(right)
    any_inf = numpy.isinf(left) | numpy.isinf(right)
    base = dist <= max_ulp
    if allow_tiny:
        min_normal = _TIE_MIN_NORMAL[dtype_key]
        underflow = (numpy.abs(left) < min_normal) & (numpy.abs(right) < min_normal)
        with numpy.errstate(invalid="ignore"):
            abs_close = numpy.abs(left - right) <= _TIE_ATOL
        base = base | underflow | abs_close
    close = numpy.where(any_inf, left == right, base)
    close = numpy.where(both_zero, True, close)
    return numpy.where(any_nan, False, close)


def _round_bfloat16(values):
    bits = numpy.ascontiguousarray(values, dtype=numpy.float32).view(numpy.uint32)
    exponent = bits & 0x7F800000
    mantissa = bits & 0x007FFFFF
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    nan_mask = (exponent == 0x7F800000) & (mantissa != 0)
    inf_mask = (exponent == 0x7F800000) & (mantissa == 0)
    rounded = numpy.where(nan_mask, (bits & 0x80000000) | 0x7FC00000, rounded)
    rounded = numpy.where(inf_mask, bits & 0xFFFF0000, rounded)
    return rounded.view(numpy.float32)


def _quantize_scores(values, dtype):
    values = numpy.asarray(values, dtype=numpy.float32)
    if _is_bfloat16(dtype):
        try:
            import ml_dtypes

            return values.astype(ml_dtypes.bfloat16).astype(numpy.float32)
        except (ImportError, TypeError):
            return _round_bfloat16(values)
    name = str(dtype).replace("torch.", "")
    try:
        return values.astype(numpy.dtype(name)).astype(numpy.float32)
    except (TypeError, ValueError):
        return values


def _shrink_scores(array, dtype):
    if _is_bfloat16(dtype):
        try:
            import ml_dtypes

            return array.astype(ml_dtypes.bfloat16)
        except (ImportError, TypeError):
            return array
    if "float16" in str(dtype):
        return array.astype(numpy.float16)
    return array


def _remember_ref(ref, renorm, out_dtype):
    global _LAST_REF, _LAST_NUM_EXPERT, _LAST_RENORM, _LAST_SIG
    array = _to_float32(ref)
    _LAST_REF = numpy.ascontiguousarray(_shrink_scores(array, out_dtype)).reshape(
        -1, array.shape[-1]
    )
    _LAST_NUM_EXPERT = int(_LAST_REF.shape[1])
    _LAST_RENORM = int(renorm)
    _LAST_SIG = None


def _signature(y_out, idx_out):
    y = _to_float32(y_out)
    idx = _as_numpy(idx_out)
    if y is None or idx is None or _LAST_NUM_EXPERT is None:
        return None
    digest = hashlib.blake2b(digest_size=16)
    digest.update(numpy.ascontiguousarray(idx, dtype=numpy.int32).tobytes())
    digest.update(numpy.ascontiguousarray(y, dtype=numpy.float32).tobytes())
    digest.update(f"{_LAST_NUM_EXPERT}:{_LAST_RENORM}:{idx.shape}".encode())
    return digest.hexdigest()


def _remember_signature(y_out, idx_out):
    global _LAST_SIG
    _LAST_SIG = _signature(y_out, idx_out)


def _align_ties(*args):
    if len(args) % 2:
        return list(args)
    n = len(args) // 2
    outputs = list(args[:n])
    goldens = list(args[n:])
    if (
        n < 2
        or len(outputs) != len(goldens)
        or _LAST_REF is None
        or _LAST_NUM_EXPERT is None
        or _LAST_SIG is None
    ):
        return outputs + goldens
    y, idx = outputs[0], outputs[1]
    y_gold, idx_gold = goldens[0], goldens[1]
    if y is None or idx is None or y_gold is None or idx_gold is None:
        return outputs + goldens
    idx_np = _as_numpy(idx)
    idx_gold_np = _as_numpy(idx_gold)
    if idx_np.ndim < 1 or idx_gold_np.ndim < 1:
        return outputs + goldens
    if idx_np.dtype.kind not in "iu" or idx_np.shape[-1] != idx_gold_np.shape[-1]:
        return outputs + goldens
    k = int(idx_np.shape[-1])
    if k < 1:
        return outputs + goldens
    act = idx_np.reshape(-1, k)
    gold = idx_gold_np.reshape(-1, k)
    rows = gold.shape[0]
    if act.shape[0] != rows:
        return outputs + goldens
    candidate = numpy.any(act != gold, axis=1)
    if not candidate.any():
        return outputs + goldens
    if _signature(y_gold, idx_gold) != _LAST_SIG:
        return outputs + goldens
    ref = _LAST_REF
    if ref.shape[0] != rows or ref.shape[1] < k:
        return outputs + goldens
    num_expert = _LAST_NUM_EXPERT
    candidate &= ~numpy.all(gold == num_expert, axis=1)
    if candidate.any():
        candidate &= (gold.min(axis=1) >= 0) & (gold.max(axis=1) < num_expert)
        candidate &= (act.min(axis=1) >= 0) & (act.max(axis=1) < num_expert)
    if k > 1 and candidate.any():
        ordered = numpy.sort(act, axis=1)
        candidate &= numpy.all(numpy.diff(ordered, axis=1) != 0, axis=1)
    picked = numpy.flatnonzero(candidate)
    if not picked.size:
        return outputs + goldens
    y_np = _to_float32(y)
    if y_np is None:
        return outputs + goldens
    y2 = y_np.reshape(-1, k)
    if y2.shape[0] != rows:
        return outputs + goldens
    out_dtype = getattr(y_gold, "dtype", numpy.float32)
    dtype_key = _dtype_key(out_dtype)
    score_max_ulp = _TIE_SCORE_MAX_ULP.get(dtype_key)
    y_max_ulp = _TIE_Y_MAX_ULP.get(dtype_key)
    if score_max_ulp is None or y_max_ulp is None:
        return outputs + goldens
    y_gold_np = _to_float32(y_gold)
    if y_gold_np is None:
        return outputs + goldens
    y_gold_2 = y_gold_np.reshape(-1, k)
    if y_gold_2.shape[0] != rows:
        return outputs + goldens
    selected = _quantize_scores(
        ref[picked[:, None], act[picked].astype(numpy.int64)], out_dtype
    )
    expected = _quantize_scores(
        ref[picked[:, None], gold[picked].astype(numpy.int64)], out_dtype
    )
    ok = numpy.all(
        _ulp_close(
            numpy.sort(selected, axis=1),
            numpy.sort(expected, axis=1),
            dtype_key,
            score_max_ulp,
            allow_tiny=True,
        ),
        axis=1,
    )
    actual_y = numpy.sort(_quantize_scores(y2[picked], out_dtype), axis=1)
    golden_y = numpy.sort(_quantize_scores(y_gold_2[picked], out_dtype), axis=1)
    ok &= numpy.all(
        _ulp_close(actual_y, golden_y, dtype_key, y_max_ulp, allow_tiny=True),
        axis=1,
    )
    picked = picked[ok]
    aligned = gold.copy()
    if picked.size:
        aligned[picked] = act[picked]
    aligned = aligned.reshape(idx_gold_np.shape)
    if hasattr(idx_gold, "copy_"):
        new_idx = torch.from_numpy(numpy.ascontiguousarray(aligned)).to(
            idx_gold.device, dtype=idx_gold.dtype
        )
    else:
        new_idx = numpy.ascontiguousarray(aligned, dtype=idx_gold_np.dtype)
    goldens[1] = new_idx
    return outputs + goldens


def _pre_compare_topk_ties(*args):
    try:
        return _align_ties(*args)
    except Exception:
        logging.exception("topk tie alignment skipped")
        return list(args)


def _softmax_numpy(x, axis=-1):
    if "float16" in x.dtype.name:
        x = x.astype(numpy.float32)
    x_max = x.max(axis=axis, keepdims=True)
    x_sub = x - x_max
    y = numpy.exp(x_sub)
    x_sum = y.sum(axis=axis, keepdims=True)
    return y / x_sum


def _softmax_torch(x, axis=-1):
    if x.dtype == torch.float16:
        x = x.to(torch.float32)
    x_max = x.max(dim=axis, keepdim=True).values
    x_sub = x - x_max
    y = torch.exp(x_sub)
    x_sum = y.sum(dim=axis, keepdim=True)
    return y / x_sum


def _argsort_desc_nan_first(values):
    nan_mask = numpy.isnan(values)
    sort_key = numpy.where(nan_mask, 0.0, -values)
    tie_index = numpy.broadcast_to(
        numpy.arange(values.shape[-1], dtype=numpy.int64), values.shape
    )
    return numpy.lexsort((tie_index, sort_key, ~nan_mask), axis=-1)


def _torch_cross_check(x, k, renorm, output_softmax_result_flag):
    """Compute floating outputs independently on the remote Torch device."""
    output_dtype = x.dtype
    gating = x.to(torch.float32)
    if gating.dim() == 3:
        gating = gating.reshape(-1, gating.shape[-1])
    softmax = torch.softmax(gating, dim=-1)
    if renorm == 1:
        indices = torch.argsort(gating, dim=-1, descending=True, stable=True)[:, :k]
        selected = torch.gather(gating, -1, indices)
        out = torch.softmax(selected, dim=-1)
    else:
        indices = torch.argsort(softmax, dim=-1, descending=True, stable=True)[:, :k]
        out = torch.gather(softmax, -1, indices)
    result = [out.to(output_dtype), None, None]
    if renorm == 0 and output_softmax_result_flag:
        result[2] = softmax
    return result


class _MoeGatingTopKSoftmaxV2TorchImpl:
    def __call__(
        self,
        x,
        finished,
        *,
        k,
        renorm=0,
        output_softmax_result_flag=False,
        **kwargs,
    ):
        return _torch_cross_check(x, k, renorm, output_softmax_result_flag)


class _AclnnMoeGatingTopKSoftmaxV2TorchImpl:
    def __call__(
        self,
        x,
        finishedOptional=None,
        k=1,
        renorm=0,
        outputSoftmaxResultFlag=False,
        *args,
        **kwargs,
    ):
        return _torch_cross_check(x, k, renorm, outputSoftmaxResultFlag)


class AclnnMoeGatingTopKSoftmaxV2TestSpec:
    third_party = {"torch": _AclnnMoeGatingTopKSoftmaxV2TorchImpl}
    tolerance = _TOLERANCE
    pre_compare = staticmethod(_pre_compare_topk_ties)

    @staticmethod
    def golden(
        x,
        finishedOptional=None,
        k=1,
        renorm=0,
        outputSoftmaxResultFlag=False,
        yOut=None,
        expertIdxOut=None,
        softmaxResultOutOptional=None,
        *args,
        **kwargs,
    ):
        ori_dtype = x.dtype
        gating = x.to(torch.float32)

        if gating.dim() == 3:
            gating = gating.reshape(-1, gating.shape[-1])
            if finishedOptional is not None:
                finishedOptional = finishedOptional.flatten()

        num_expert = gating.shape[-1]
        softmax = _softmax_torch(gating, -1)
        _remember_ref(softmax if renorm == 0 else gating, renorm, ori_dtype)

        if renorm == 1:
            indices = torch.argsort(gating, dim=-1, descending=True, stable=True)
            indices = indices[:, :k].to(torch.int64)
            values = torch.gather(gating, -1, indices)
            out = _softmax_torch(values, -1)
        else:
            indices = torch.argsort(softmax, dim=-1, descending=True, stable=True)
            indices = indices[:, :k].to(torch.int64)
            out = torch.gather(softmax, -1, indices)

        if finishedOptional is not None:
            finished = finishedOptional.to(torch.bool).reshape(-1, 1).expand(-1, k)
            indices = torch.where(
                finished, torch.full_like(indices, num_expert), indices
            )

        out = out.to(ori_dtype)
        indices = indices.to(torch.int32)
        _remember_signature(out, indices)

        if renorm == 0 and outputSoftmaxResultFlag:
            return [out, indices, softmax]
        else:
            return [out, indices, None]


class MoeGatingTopKSoftmaxV2TestSpec:
    third_party = {"torch": _MoeGatingTopKSoftmaxV2TorchImpl}
    tolerance = _TOLERANCE
    pre_compare = staticmethod(_pre_compare_topk_ties)

    @staticmethod
    def golden(x, finished, *, k, renorm=0, output_softmax_result_flag=False, **kwargs):
        ori_dtype = x.dtype
        gating = x.astype(numpy.float32)

        if len(gating.shape) == 3:
            gating = gating.reshape(-1, gating.shape[-1])
            if finished is not None:
                finished = finished.flatten()

        num_expert = gating.shape[-1]
        softmax = _softmax_numpy(gating, -1)
        _remember_ref(softmax if renorm == 0 else gating, renorm, ori_dtype)

        if renorm == 1:
            indices = _argsort_desc_nan_first(gating)
            indices = indices[:, :k]
            values = numpy.take_along_axis(gating, indices, axis=-1)
            out = _softmax_numpy(values, -1)
        else:
            indices = _argsort_desc_nan_first(softmax)
            indices = indices[:, :k]
            out = numpy.take_along_axis(softmax, indices, axis=-1)

        if finished is not None:
            finished_2d = finished.reshape(finished.shape[0], 1)
            finished_2d = numpy.tile(finished_2d, (1, k))
            indices = numpy.where(finished_2d, num_expert, indices)

        out = out.astype(ori_dtype)
        indices = indices.astype(numpy.int32)
        _remember_signature(out, indices)

        if renorm == 0 and output_softmax_result_flag:
            return [out, indices, softmax]
        else:
            return [out, indices, None]


class TorchNpuMoeGatingTopKSoftmaxV2TestSpec:
    tolerance = _TOLERANCE
    pre_compare = staticmethod(_pre_compare_topk_ties)

    @staticmethod
    def golden(x, k=1, finished=None, renorm=0, output_softmax=False, **kwargs):
        result = AclnnMoeGatingTopKSoftmaxV2TestSpec.golden(
            x, finished, k, renorm, output_softmax
        )
        if result[2] is None:
            result[2] = torch.empty(0, dtype=torch.float32)
        return result
