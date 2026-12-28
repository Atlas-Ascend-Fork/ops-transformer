# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""TTK CPU reference, FlashMLA calls and output checks for SMLA."""

import logging
import math
import re

import smla_ttk_gpu_preprocess as gpu_preprocess
import torch
from smla_ttk_golden import cpu_tensor, mixed_reference

logger = logging.getLogger(__name__)

TOLERANCE = {
    dtype: {"standard": "cross_check", "level": "L2"}
    for dtype in ("float16", "bfloat16", "float32")
}


def aclnn_names(arguments):
    return {
        re.sub(
            r"([a-z0-9])([A-Z])", r"\1_\2", name.removesuffix("Optional")
        ).lower(): value
        for name, value in arguments.items()
    }


def _flashmla_reference(q, **kwargs):
    count = math.prod(q.shape[:-2])
    start = 0
    attention = stats = None
    for query, kv, indices in gpu_preprocess.prefill_batches(q, **kwargs):
        out, lse = _prefill(query, kv, indices, kwargs)
        del indices
        stop = start + len(query)
        if len(query) == count:
            attention, stats = out, lse
        else:
            if start == 0:
                attention = out.new_empty((count, *out.shape[1:]))
                stats = None if lse is None else lse.new_empty((count, lse.shape[1]))
            attention[start:stop].copy_(out)
            if stats is not None:
                stats[start:stop].copy_(lse)
        start = stop
        del out, lse
    if start != count or attention is None:
        raise ValueError("FlashMLA did not cover every query")
    return attention.reshape(q.shape), (
        None if stats is None else stats.reshape(q.shape[:-1]).unsqueeze(-3)
    )


def _prefill(q, kv, indices, kwargs):
    query, sink, scale, lengths, lse_sink = gpu_preprocess.prepare_prefill(
        q, indices, kwargs
    )
    with_lse = kwargs.get("return_softmax_lse", False)
    import flash_mla

    with torch.cuda.device(q.device), torch.no_grad():
        method = "flash_mla_sparse_fwd"
        out, _, lse = flash_mla.flash_mla_sparse_fwd(
            q=query,
            kv=kv,
            indices=indices,
            sm_scale=scale,
            d_v=512,
            attn_sink=sink,
            topk_length=lengths,
        )
    if out.shape != query.shape or out.device != q.device or out.dtype != q.dtype:
        raise ValueError("unexpected FlashMLA attention shape, dtype or device")
    logger.info(
        "SMLA %s returned on %s, q=%s kv=%s indices=%s library=%s",
        method,
        q.device,
        tuple(query.shape),
        tuple(kv.shape),
        tuple(indices.shape),
        flash_mla.__file__,
    )
    out = out[..., : q.shape[-2], :].contiguous()
    if not with_lse:
        return out, None
    if (
        lse.shape != query.shape[:-1]
        or lse.device != q.device
        or lse.dtype != torch.float32
    ):
        raise ValueError("unexpected FlashMLA LSE shape, dtype or device")
    lse = lse[..., : q.shape[-2]].contiguous()
    # FlashMLA returns +inf for no visible KV. Verify the sentinel against
    # both streams before merging sinks. Never overwrite native attention.
    empty = lengths[:, None] == 0
    has_empty = bool(empty.any())
    if has_empty and not (torch.isposinf(lse) | ~empty).all():
        raise ValueError("expected FlashMLA +inf LSE on empty or padded rows")
    if lse_sink is not None:
        # FlashMLA already includes the sink in attention. Only CANN's LSE
        # includes its contribution to the normalizer.
        if not (torch.isfinite(lse) | empty).all():
            raise NotImplementedError("Cannot convert non-finite FlashMLA LSE")
        lse = torch.logaddexp(lse, lse_sink)
        logger.info(
            "SMLA LSE converted from FlashMLA with the original per-head sink stats_source=derived"
        )
    if has_empty:
        # Broadcast the original, unpadded head values on skipped rows only.
        if lse_sink is None and kwargs.get("sinks") is not None:
            raise NotImplementedError("empty-row LSE requires finite sinks")
        lse = torch.where(empty, lse_sink if lse_sink is not None else 0.0, lse)
        logger.info(
            "SMLA skipped=%d init=%s stats_source=derived",
            int(empty.sum()),
            "sink" if lse_sink is not None else "0",
        )
    return out, lse


class TorchReference:
    def __call__(self, q, **kwargs):
        if torch.is_tensor(q) and q.is_cuda:
            return _flashmla_reference(q, **kwargs)
        if torch.is_tensor(q) and q.device.type != "cpu":
            raise ValueError(
                f"third-party reference requires CPU or CUDA inputs, got {q.device}"
            )
        logger.info("SMLA CPU ordinary third-party reference")
        return mixed_reference(q, **kwargs)


class AclnnTorchReference:
    def __call__(self, q, **kwargs):
        values = aclnn_names(kwargs)
        return TorchReference()(q, **values)


def pre_compare(attention, lse, golden_attention, golden_lse, *, check_empty_lse=True):
    for index, (actual, expected) in enumerate(
        ((attention, golden_attention), (lse, golden_lse))
    ):
        if index == 1 and (
            expected is None or (check_empty_lse and expected.shape == (0,))
        ):
            if check_empty_lse and (
                actual is None
                or actual.shape != (0,)
                or cpu_tensor(actual).dtype != torch.float32
                or (
                    expected is not None and cpu_tensor(expected).dtype != torch.float32
                )
            ):
                raise ValueError("disabled LSE output must be an empty FP32 vector")
            continue
        if actual is None or expected is None or actual.shape != expected.shape:
            raise ValueError(
                f"MLA output {index} has a missing slot or mismatched shape"
            )
        for value in (actual, expected):
            if torch.isnan(cpu_tensor(value)).any():
                raise ValueError(f"MLA output {index} contains NaN")
    return attention, lse, golden_attention, golden_lse
