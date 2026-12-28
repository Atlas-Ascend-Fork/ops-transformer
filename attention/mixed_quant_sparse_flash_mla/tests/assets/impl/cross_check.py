# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""TTK CPU reference, FlashMLA calls and output checks for MQSMLA."""

import logging
import re

import mqsmla_ttk_gpu_preprocess as gpu_preprocess
import torch
from mqsmla_ttk_golden import cpu_tensor, mixed_reference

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


def _flashmla_reference(q, quant_mode, **kwargs):
    query, kv, original, extra_kv, extra = gpu_preprocess.prepare_decode(
        q, quant_mode, **kwargs
    )
    query, sink, scale, lse_sink, capability = gpu_preprocess.prepare_heads(
        query, kwargs
    )
    batches, width, total = gpu_preprocess.prepare_batches(
        query, original, extra, capability
    )
    with_lse = kwargs.get("return_softmax_lse", False)
    import flash_mla

    outputs, lses = [], []
    with torch.cuda.device(q.device), torch.no_grad():
        for part, indices, lengths, extra_indices, extra_lengths in batches:
            # Both streams already use absolute token IDs. Retain the complete
            # page pools and rebuild the schedule for each pair of length vectors.
            metadata, _ = flash_mla.get_mla_metadata()
            out, lse = flash_mla.flash_mla_with_kvcache(
                part,
                kv,
                None,
                None,
                512,
                metadata,
                softmax_scale=scale,
                is_fp8_kvcache=True,
                indices=indices,
                topk_length=lengths,
                extra_k_cache=extra_kv,
                extra_topk_length=extra_lengths,
                extra_indices_in_kvcache=extra_indices,
                attn_sink=sink,
            )
            del indices, extra_indices
            if (
                out.shape != part.shape
                or out.device != q.device
                or out.dtype != q.dtype
            ):
                raise ValueError("unexpected FlashMLA attention shape, dtype or device")
            outputs.append(out[..., : q.shape[-2], :])
            if with_lse:
                if (
                    lse.shape != (len(part), part.shape[-2], 1)
                    or lse.device != q.device
                    or lse.dtype != torch.float32
                ):
                    raise ValueError("unexpected FlashMLA LSE shape, dtype or device")
                lses.append(lse.transpose(1, 2)[..., : q.shape[-2]])
    logger.info(
        "MQSMLA flash_mla_with_kvcache (V4 584B) returned on %s, q=%s kv=%s indices=%s "
        "pitch=%s extra_kv=%s extra_pitch=%s batches=%s library=%s quant_mode=%s",
        q.device,
        tuple(query.shape),
        tuple(kv.shape),
        (len(query), 1, width),
        kv.stride(0),
        None if extra_kv is None else tuple(extra_kv.shape),
        None if extra_kv is None else extra_kv.stride(0),
        [len(part) for part in outputs],
        flash_mla.__file__,
        quant_mode,
    )
    out = outputs[0].contiguous() if len(outputs) == 1 else torch.cat(outputs)
    if not with_lse:
        return out.reshape(q.shape), None
    lse = lses[0].contiguous() if len(lses) == 1 else torch.cat(lses)
    # FlashMLA returns +inf for no visible KV. Verify the sentinel against
    # both streams before merging sinks. Never overwrite native attention.
    empty = total[:, None, None] == 0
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
            "MQSMLA LSE converted from FlashMLA with the original per-head sink stats_source=derived"
        )
    if has_empty:
        # Broadcast the original, unpadded head values on skipped rows only.
        if lse_sink is None and kwargs.get("sinks") is not None:
            raise NotImplementedError("empty-row LSE requires finite sinks")
        lse = torch.where(empty, lse_sink if lse_sink is not None else 0.0, lse)
        logger.info(
            "MQSMLA skipped=%d init=%s stats_source=derived",
            int(empty.sum()),
            "sink" if lse_sink is not None else "0",
        )
    lse_shape = (*q.shape[:-3], 1, *q.shape[-3:-1])
    return out.reshape(q.shape), lse.reshape(lse_shape)


class TorchReference:
    def __call__(self, q, quant_mode, **kwargs):
        if torch.is_tensor(q) and q.is_cuda:
            return _flashmla_reference(q, quant_mode, **kwargs)
        if torch.is_tensor(q) and q.device.type != "cpu":
            raise ValueError(
                f"third-party reference requires CPU or CUDA inputs, got {q.device}"
            )
        logger.info("MQSMLA CPU ordinary third-party reference")
        return mixed_reference(q, quant_mode, **kwargs)


class AclnnTorchReference:
    def __call__(self, q, **kwargs):
        values = aclnn_names(kwargs)
        if values.get("quant_mode") == 4:
            raise ValueError("MQSMLA mode 4 requires the Torch API")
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
