# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Materialize FAG metadata through the target vendor before the main NPU call."""


def metadata_arguments(inputs, attrs):
    q, k, v = inputs[:3]
    layout = attrs["layout_q"]
    if layout != attrs["layout_kv"] or layout != attrs["layout_out"]:
        raise ValueError("FAG requires matching layouts")
    if layout not in ("TND", "BNSD", "BSND"):
        raise ValueError(f"unsupported layout: {layout}")
    if layout == "TND":
        if inputs[6] is None or inputs[7] is None:
            raise ValueError("TND metadata requires both cumulative-length tensors")
        batch = int(inputs[6].numel()) - 1
    else:
        batch = int(q.shape[0])
    head_axis = 1 if layout in ("TND", "BNSD") else 2
    result = dict(
        num_heads_q=int(q.shape[head_axis]),
        num_heads_kv=int(k.shape[head_axis]),
        head_dim=int(q.shape[-1]),
        head_dim_v=int(v.shape[-1]),
        cu_seqlens_q=inputs[6],
        cu_seqlens_kv=inputs[7],
        seqused_q=inputs[8],
        seqused_kv=inputs[9],
        batch_size=batch,
        is_grad_enabled=True,
    )
    result.update(
        {
            name: attrs[name]
            for name in (
                "max_seqlen_q",
                "max_seqlen_kv",
                "mask_mode",
                "win_left",
                "win_right",
                "layout_q",
                "layout_kv",
                "layout_out",
            )
        }
    )
    return result


def run(inputs, attrs, *, key, case=None):
    if inputs[12] is not None:
        return None
    import torch
    import torch_npu
    import cann_ops_transformer  # noqa: F401; exact package selected by the isolated environment

    if case and case.get("noncontiguous"):
        import logging

        for name, tensor in zip(("q", "k", "v", "dout", "attn_out"), inputs[:5]):
            expected = []
            stride = 1
            storage_shape = tuple(tensor.shape[:-1]) + (tensor.shape[-1] + 1,)
            for size in reversed(storage_shape):
                expected.append(stride)
                stride *= max(int(size), 1)
            expected = tuple(reversed(expected))
            actual = tuple(tensor.stride())
            logging.info(
                "FAG_STRIDE name=%s device=%s shape=%s stride=%s expected=%s",
                name,
                tensor.device,
                tuple(tensor.shape),
                actual,
                expected,
            )
            if actual != expected:
                raise ValueError(
                    f"{name}: noncontiguous stride was not preserved: {actual} != {expected}"
                )
    # ACLNN hook inputs are host tensors. Current device is selected by its worker.
    device = (
        inputs[0].device
        if inputs[0].device.type != "cpu"
        else torch.device(f"npu:{torch_npu.npu.current_device()}")
    )
    arguments = metadata_arguments(inputs, attrs)
    for name in ("cu_seqlens_q", "cu_seqlens_kv", "seqused_q", "seqused_kv"):
        tensor = arguments[name]
        if tensor is not None:
            arguments[name] = tensor.to(device=device, dtype=torch.int32)
    metadata = torch.ops.cann_ops_transformer.flash_attn_metadata(**arguments)
    if metadata.dtype != torch.int32 or metadata.ndim != 1 or metadata.numel() < 432:
        raise ValueError("metadata API returned an invalid buffer")
    return {key: metadata.to(device=device)}
