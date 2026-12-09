# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is licensed under the CANN Open Software License Agreement Version 2.0.

import torch
from torch.library import impl

from cann_ops_transformer.op_builder import OpBuilder, get_as_library


class MlaPrologueMxfp8Builder(OpBuilder):
    def __init__(self):
        super().__init__("mla_prologue_mxfp8_tp4", category="attention")

    def sources(self):
        return ["csrc/attention/mla_prologue_mxfp8_tp4.cpp"]

    def schema(self):
        return (
            "mla_prologue_mxfp8_tp4(Tensor x, Tensor wqa, Tensor wqa_scale, "
            "Tensor wkv, Tensor wkv_scale, Tensor wqb, Tensor wqb_scale, "
            "Tensor q_gamma, Tensor qb_gamma, Tensor kv_gamma, Tensor cos, Tensor sin, "
            "Tensor slot_mapping, Tensor(a!) kv_cache, int m, int tp) "
            "-> (Tensor, Tensor, Tensor)"
        )

    def register_meta(self):
        impl(get_as_library(), self.name, "Meta")(_mla_prologue_meta)


def _mla_prologue_meta(
    x,
    wqa,
    wqa_scale,
    wkv,
    wkv_scale,
    wqb,
    wqb_scale,
    q_gamma,
    qb_gamma,
    kv_gamma,
    cos,
    sin,
    slot_mapping,
    kv_cache,
    m,
    tp,
):
    torch._check(m in (4, 8), lambda: "m must be 4 or 8")
    torch._check(tp in (4, 8), lambda: "tp must be 4 or 8")
    torch._check(
        x.ndim == 2 and x.shape[0] == m and x.shape[1] == 4096,
        lambda: "x must have shape [m, 4096]",
    )
    return (
        x.new_empty((m, (64 // tp) * 512), dtype=torch.bfloat16),
        x.new_empty((m, 1024), dtype=torch.uint8),
        x.new_empty((m, 16, 2), dtype=torch.uint8),
    )


_builder = MlaPrologueMxfp8Builder()
_builder.ensure_initialized()


@impl(get_as_library(), _builder.name, "PrivateUse1")
def _mla_prologue_npu(
    x,
    wqa,
    wqa_scale,
    wkv,
    wkv_scale,
    wqb,
    wqb_scale,
    q_gamma,
    qb_gamma,
    kv_gamma,
    cos,
    sin,
    slot_mapping,
    kv_cache,
    m,
    tp,
):
    return _builder.load().mla_prologue_mxfp8_tp4(
        x,
        wqa,
        wqa_scale,
        wkv,
        wkv_scale,
        wqb,
        wqb_scale,
        q_gamma,
        qb_gamma,
        kv_gamma,
        cos,
        sin,
        slot_mapping,
        kv_cache,
        m,
        tp,
    )


def mla_prologue_mxfp8_tp4(
    x,
    wqa,
    wqa_scale,
    wkv,
    wkv_scale,
    wqb,
    wqb_scale,
    q_gamma,
    qb_gamma,
    kv_gamma,
    cos,
    sin,
    slot_mapping,
    kv_cache,
    *,
    m,
    tp,
):
    """Run the fused DeepSeek-V4 MXFP8 MLA decode prologue.

    x is BF16 [m, 4096]. wqa/wkv/wqb are UINT8 FRACTAL_NZ with logical
    shapes [4096, 1024], [4096, 512], [1024, Q]. Their UINT8 ND scales are
    [64, 1024, 2], [64, 512, 2], [16, Q, 2], where Q = (64 // tp) * 512.
    The three BF16 gammas have lengths 1024, 512, 512. cos and sin are FP32
    [m, 1, 1, 64]. slot_mapping is INT32 [m]. Negative slots skip writes.
    Nonnegative slots must be distinct and within the UINT8 cache of shape
    [blocks, 128, 1, 608]. m and tp are each 4 or 8.

    Returns BF16 q [m, Q], UINT8 qr [m, 1024], and UINT8 qr_scale [m, 16, 2].
    The operator updates kv_cache in place.
    """
    return torch.ops.cann_ops_transformer.mla_prologue_mxfp8_tp4(
        x,
        wqa,
        wqa_scale,
        wkv,
        wkv_scale,
        wqb,
        wqb_scale,
        q_gamma,
        qb_gamma,
        kv_gamma,
        cos,
        sin,
        slot_mapping,
        kv_cache,
        m,
        tp,
    )
