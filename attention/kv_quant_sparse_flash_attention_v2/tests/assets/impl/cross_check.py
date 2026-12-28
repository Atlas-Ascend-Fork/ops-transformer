# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""TTK CPU reference, FlashMLA calls and output checks for QSFAV2."""

import logging

import numpy as np
import torch

from . import gpu_preprocess
from .compare import is_empty_stat
from .golden import mixed_reference

logger = logging.getLogger(__name__)

TOLERANCE = {
    dtype: {"standard": "cross_check", "level": "L2"}
    for dtype in ("float16", "bfloat16", "float32")
}


def _flashmla_reference(query, key, value, sparse_indices, scale_value, **kwargs):
    q, kv, indices, padded_sink, capability = gpu_preprocess.prepare_inputs(
        query, key, value, sparse_indices, scale_value, **kwargs
    )
    import flash_mla

    with_stats = kwargs.get("return_softmax_lse", False)
    case_id = kwargs.get("pytest_Testcase_Number", kwargs.get("testcase_name"))
    outputs, lses = [], []
    with torch.cuda.device(query.device), torch.no_grad():
        for part, batch_indices in gpu_preprocess.decode_batches(
            q, indices, capability
        ):
            metadata, _ = flash_mla.get_mla_metadata()
            out, lse = flash_mla.flash_mla_with_kvcache(
                part,
                kv,
                None,
                None,
                512,
                metadata,
                softmax_scale=scale_value,
                is_fp8_kvcache=True,
                indices=batch_indices,
                attn_sink=padded_sink,
            )
            if (
                out.shape != (*part.shape[:-1], 512)
                or out.dtype != q.dtype
                or out.device != q.device
            ):
                raise ValueError(
                    "unexpected FlashMLA V3.2 attention shape, dtype or device"
                )
            outputs.append(out[..., : query.shape[-2], :])
            if with_stats:
                if (
                    lse.shape != (len(part), q.shape[-2], 1)
                    or lse.dtype != torch.float32
                    or lse.device != q.device
                ):
                    raise ValueError("unexpected FlashMLA decode LSE")
                lses.append(lse[:, : query.shape[-2], 0])
    logger.info(
        "QSFAV2 flash_mla_with_kvcache (V3.2 656B) returned on %s, q=%s kv=%s indices=%s batches=%s "
        "case=%r library=%s",
        q.device,
        tuple(q.shape),
        tuple(kv.shape),
        tuple(indices.shape),
        [len(part) for part in outputs],
        case_id,
        flash_mla.__file__,
    )
    out = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
    out = out.contiguous().reshape(*query.shape[:-1], 512)
    if not with_stats:
        return out
    lse = lses[0] if len(lses) == 1 else torch.cat(lses)
    # Only skipped rows can have no indices after preprocessing.
    visible = (indices >= 0).any(dim=-1).squeeze(1)
    has_empty = not visible.all()
    if has_empty:
        if not torch.isposinf(lse[~visible]).all():
            raise ValueError("expected final FlashMLA +inf LSE on skipped QSFAV2 rows")
        lse = lse[visible]
    if not torch.isfinite(lse).all():
        raise NotImplementedError("non-finite FlashMLA decode LSE")
    # For one visible KV the native sink-free LSE is its scaled score.
    # The native attention already includes the sink.
    sink = kwargs.get("sinks")
    if sink is None:
        # The only shifted exponential is exp(score - score).
        maximum, total = lse, torch.ones_like(lse)
    else:
        maximum = torch.maximum(lse, sink)
        total = torch.exp(lse - maximum) + torch.exp(sink - maximum)
    if has_empty:
        full_max = maximum.new_full((len(visible), query.shape[-2]), -torch.inf)
        full_sum = torch.zeros_like(full_max)
        if sink is not None:
            full_max[~visible] = sink
            full_sum[~visible] = 1.0
        full_max[visible], full_sum[visible] = maximum, total
        maximum, total = full_max, full_sum
    logger.info("QSFAV2 FlashMLA zero/single-KV statistics stats_source=derived")
    shape = (*query.shape[:-3], 1, *query.shape[-3:-1])
    return out, maximum.contiguous().view(shape), total.view(shape)


class TorchReference:
    def __call__(
        self,
        query,
        key,
        value,
        sparse_indices,
        scale_value,
        key_quant_mode,
        value_quant_mode,
        **kwargs,
    ):
        if query.is_cuda:
            out = _flashmla_reference(
                query,
                key,
                value,
                sparse_indices,
                scale_value,
                key_quant_mode=key_quant_mode,
                value_quant_mode=value_quant_mode,
                **kwargs,
            )
            if kwargs.get("return_softmax_lse", False):
                return out
            return (
                out,
                out.new_empty(0, dtype=torch.float32),
                out.new_empty(0, dtype=torch.float32),
            )
        if query.device.type != "cpu":
            raise ValueError(
                f"third-party reference requires CPU inputs, got {query.device}"
            )
        return mixed_reference(
            query,
            key,
            value,
            sparse_indices,
            scale_value,
            key_quant_mode,
            value_quant_mode,
            **kwargs,
        )


def pre_compare(*outputs):
    """Validate output slots before TTK checks finite and special values."""
    count = 3
    if len(outputs) != count * 2:
        raise ValueError(f"expected {count} target and {count} golden outputs")
    for index, (actual, expected) in enumerate(zip(outputs[:count], outputs[count:])):
        if index > 0 and (expected is None or expected.shape == (0,)):
            if not is_empty_stat(actual) or (
                expected is not None and not is_empty_stat(expected)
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
