# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""TTK CPU reference, FlashMLA calls and output checks for SFA."""

import logging
import re

import numpy as np
import torch

from . import gpu_preprocess
from .golden import cpu_sparse_flash_attention, mixed_reference

logger = logging.getLogger(__name__)

TOLERANCE = {
    dtype: {"standard": "cross_check", "level": "L2"}
    for dtype in ("float16", "bfloat16", "float32")
}


def _with_torch_stats(outputs):
    """Match the Torch API's empty FP32 statistics when LSE is disabled."""
    attention, maximum, total = outputs
    if maximum is None and total is None:
        return (
            attention,
            torch.empty(0, dtype=torch.float32),
            torch.empty(0, dtype=torch.float32),
        )
    return outputs


def torch_golden(*args, testcase_name=None, **kwargs):
    outputs = cpu_sparse_flash_attention(*args, testcase_name=testcase_name, **kwargs)
    return _with_torch_stats(outputs)


def _fp16_dense_decode(q, kv, indices, scale_value):
    """Run one native SM90 dense decode sequence per already-masked query."""
    import flash_mla

    q, batch_size = gpu_preprocess.prepare_dense_query(q, indices)
    outputs = []
    for start in range(0, len(q), batch_size):
        rows = slice(start, start + batch_size)
        part, cache, table, lengths = gpu_preprocess.dense_batch(q, kv, indices, rows)
        metadata, _ = flash_mla.get_mla_metadata()
        out, _ = flash_mla.flash_mla_with_kvcache(
            part,
            cache,
            block_table=table,
            cache_seqlens=lengths,
            head_dim_v=512,
            tile_scheduler_metadata=metadata,
            softmax_scale=scale_value,
            causal=False,
            is_fp8_kvcache=False,
        )
        if (
            out.shape != (*part.shape[:-1], 512)
            or out.dtype != q.dtype
            or out.device != q.device
        ):
            raise ValueError("unexpected FlashMLA FP16 dense decode output")
        outputs.append(out[:, 0])
    logger.info(
        "SFA flash_mla_with_kvcache (FP16 dense decode) returned on %s, "
        "q=%s calls=%d batch_limit=%d library=%s",
        q.device,
        tuple(q.shape),
        len(outputs),
        batch_size,
        flash_mla.__file__,
    )
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)


def _flashmla_reference(query, key, value, sparse_indices, scale_value, **kwargs):
    q, kv, indices, padded_sink = gpu_preprocess.prepare_inputs(
        query, key, value, sparse_indices, scale_value, **kwargs
    )
    if query.dtype == torch.float16:
        with torch.cuda.device(query.device), torch.no_grad():
            out = _fp16_dense_decode(q, kv, indices, scale_value)
        return out.reshape(*query.shape[:-1], 512)
    import flash_mla

    with torch.cuda.device(query.device), torch.no_grad():
        out, logits_max, lse = flash_mla.flash_mla_sparse_fwd(
            q=q,
            kv=kv,
            indices=indices,
            sm_scale=scale_value,
            d_v=512,
            attn_sink=padded_sink,
        )
    if (
        out.shape != (*q.shape[:2], 512)
        or out.device != query.device
        or out.dtype != query.dtype
    ):
        raise ValueError("unexpected FlashMLA attention shape, dtype or device")
    logger.info(
        "SFA flash_mla_sparse_fwd returned on %s, q=%s kv=%s indices=%s library=%s",
        q.device,
        tuple(q.shape),
        tuple(kv.shape),
        tuple(indices.shape),
        flash_mla.__file__,
    )
    out = out[:, : query.shape[-2]].contiguous().reshape(*query.shape[:-1], 512)
    with_stats = kwargs.get("return_softmax_lse", False)
    if not with_stats:
        return out
    sink = kwargs.get("sinks")
    for stat in (logits_max, lse):
        if (
            stat.shape != q.shape[:-1]
            or stat.dtype != torch.float32
            or stat.device != q.device
        ):
            raise ValueError("unexpected FlashMLA prefill statistics")
    maximum = logits_max[:, : query.shape[-2]]
    lse = lse[:, : query.shape[-2]]
    visible = (indices >= 0).any(dim=-1).squeeze(1)
    has_empty = not visible.all()
    if has_empty:
        if not (
            torch.isneginf(maximum[~visible]) & torch.isposinf(lse[~visible])
        ).all():
            raise ValueError("expected FlashMLA (-inf, +inf) on skipped SFA rows")
        maximum, lse = maximum[visible], lse[visible]
    if not (torch.isfinite(maximum) & torch.isfinite(lse)).all():
        raise NotImplementedError("non-finite FlashMLA prefill statistics")
    # FlashMLA includes the sink in attention only. Recover the shifted
    # sum from its FP32 natural-log LSE, subject to log-domain rounding.
    if sink is None:
        total = torch.exp(lse - maximum)
    else:
        maximum = torch.maximum(maximum, sink)
        total = torch.exp(lse - maximum) + torch.exp(sink - maximum)
    if not torch.isfinite(total).all():
        raise NotImplementedError("non-finite sum reconstructed from FlashMLA")
    if has_empty:
        full_max = maximum.new_zeros((len(visible), query.shape[-2]))
        full_sum = torch.zeros_like(full_max)
        # A skipped row with a sink has one term in the shifted sum.
        if sink is not None:
            full_max[~visible] = sink
            full_sum[~visible] = 1.0
        full_max[visible], full_sum[visible] = maximum, total
        maximum, total = full_max, full_sum
    logger.info(
        "SFA statistics converted from FlashMLA max and FP32 LSE stats_source=derived"
    )
    shape = (*query.shape[:-3], 1, *query.shape[-3:-1])
    return out, maximum.contiguous().view(shape), total.view(shape)


class TorchReference:
    uses_torch_stats = True

    def __call__(self, query, key, value, sparse_indices, scale_value, **kwargs):
        if query.is_cuda:
            out = _flashmla_reference(
                query, key, value, sparse_indices, scale_value, **kwargs
            )
            if kwargs.get("return_softmax_lse", False):
                return out
            if not self.uses_torch_stats:
                return out, None, None
            return (
                out,
                out.new_empty(0, dtype=torch.float32),
                out.new_empty(0, dtype=torch.float32),
            )
        if query.device.type != "cpu":
            raise ValueError(
                f"third-party reference requires CPU inputs, got {query.device}"
            )
        outputs = mixed_reference(
            query, key, value, sparse_indices, scale_value, **kwargs
        )
        return _with_torch_stats(outputs) if self.uses_torch_stats else outputs


class AclnnTorchReference(TorchReference):
    uses_torch_stats = False

    def __call__(self, query, **kwargs):
        arguments = {}
        for name, value in kwargs.items():
            base = name.removesuffix("Optional")
            normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", base).lower()
            if normalized in arguments:
                raise ValueError(f"duplicate ACLNN reference argument: {normalized}")
            arguments[normalized] = value
        return super().__call__(query, **arguments)


def _is_empty_stat(value):
    return (
        isinstance(value, (torch.Tensor, np.ndarray))
        and value.shape == (0,)
        and value.dtype in (torch.float32, np.dtype("float32"))
    )


def pre_compare(*outputs, uses_torch_stats=True):
    """Validate output slots before TTK checks finite and special values."""
    count = 3
    if len(outputs) != count * 2:
        raise ValueError(f"expected {count} target and {count} golden outputs")
    for index, (actual, expected) in enumerate(zip(outputs[:count], outputs[count:])):
        if index > 0 and (
            expected is None or (uses_torch_stats and expected.shape == (0,))
        ):
            if uses_torch_stats and (
                not _is_empty_stat(actual)
                or (expected is not None and not _is_empty_stat(expected))
            ):
                raise ValueError(
                    f"disabled output {index} requires an empty FP32 vector"
                )
            continue
        if actual is None or expected is None:
            raise ValueError(f"output {index} is missing")
        actual_shape, expected_shape = np.shape(actual), np.shape(expected)
        if actual_shape != expected_shape:
            raise ValueError(
                f"output {index} shape mismatch: {actual_shape} vs {expected_shape}"
            )
    return outputs


def pre_compare_aclnn(*outputs):
    return pre_compare(*outputs, uses_torch_stats=False)
