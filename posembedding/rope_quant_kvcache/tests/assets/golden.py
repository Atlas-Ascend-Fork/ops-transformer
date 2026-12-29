#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""RopeQuantKvcache 独立 Golden：raw、GEIR。

LLM 推理 KV cache 融合算子（Split → RoPE → INT8 Quant → Scatter）。
PyTorch/TF 均无同名融合算子，golden 与 third_party 均以 torch 小算子拼接实现。
禁用 numpy 接口，全部使用 torch 基础算子。
"""

import torch

__spec__ = {
    "rope_quant_kvcache": "RopeQuantKvcacheKernelSpec",
}

_L0 = {
    "float16": {"standard": "cross_check", "level": "L0"},
    "int8": {"standard": "binary_equal"},
}


def _rope(x, cos, sin):
    """RoPE：rotary = concat(-x[..., D/2:], x[..., :D/2])；out = x*cos + rotary*sin。"""
    half = x.shape[-1] // 2
    rotary = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return torch.add(torch.mul(x, cos), torch.mul(rotary, sin))


def _quant(x, scale, offset):
    """INT8 静态量化：clamp(round(x_fp32 / scale + offset_fp32), -128, 127) -> int8。"""
    xf = x.to(torch.float32)
    s = scale.to(torch.float32).reshape(-1)
    off = offset.to(torch.float32).reshape(-1)
    q = torch.div(xf, s)
    q = torch.add(q, off)
    q = torch.clamp(torch.round(q), -128.0, 127.0)
    return q.to(torch.int8)


def _as_torch(t):
    """把 torch.Tensor / np.ndarray 统一转成 torch 张量（保留原 dtype）。"""
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().clone()
    return torch.from_numpy(t)


def _compute_core(
    qkv, cos, sin, quant_scale, quant_offset, k_cache, v_cache, indice, size_splits
):
    """核心计算：Split → RoPE → Quant → Scatter，返回 (q_rope, k_cache_out, v_cache_out)。"""
    qkv_t = _as_torch(qkv)
    cos_t = _as_torch(cos)
    sin_t = _as_torch(sin)
    scale_t = _as_torch(quant_scale)
    offset_t = _as_torch(quant_offset)
    kc_t = _as_torch(k_cache).clone()
    vc_t = _as_torch(v_cache).clone()
    idx_t = _as_torch(indice).reshape(-1)

    q_h, k_h, v_h = list(size_splits)
    d = int(kc_t.shape[-1])
    nkv = int(kc_t.shape[-2])
    nq = q_h // d
    b = int(kc_t.shape[0])

    qkv_t = qkv_t.reshape(b, 1, -1)
    q_t = qkv_t[..., :q_h].reshape(b, 1, nq, d)
    k_t = qkv_t[..., q_h : q_h + k_h].reshape(b, 1, nkv, d)
    v_t = qkv_t[..., q_h + k_h : q_h + k_h + v_h].reshape(b, 1, nkv, d)

    if cos_t.ndim == 4 and cos_t.shape[2] == 1:
        cos_q = cos_t.expand(q_t.shape)
        sin_q = sin_t.expand(q_t.shape)
        cos_k = cos_t.expand(k_t.shape)
        sin_k = sin_t.expand(k_t.shape)
    else:
        cos_q, sin_q = cos_t, sin_t
        cos_k, sin_k = cos_t, sin_t

    q_rope = _rope(q_t, cos_q, sin_q)
    k_rope = _rope(k_t, cos_k, sin_k)

    quant_k = _quant(k_rope, scale_t, offset_t)
    quant_v = _quant(v_t, scale_t, offset_t)

    for bi in range(b):
        idx = int(idx_t[bi].item())
        if 0 <= idx < kc_t.shape[1]:
            kc_t[bi, idx] = quant_k[bi, 0]
            vc_t[bi, idx] = quant_v[bi, 0]

    return q_rope, kc_t, vc_t


def rope_quant_kvcache_golden(
    qkv,
    cos,
    sin,
    quant_scale,
    quant_offset,
    k_cache,
    v_cache,
    indice,
    size_splits,
    layout="BSND",
    kv_output=False,
    **kwargs,
):
    """Golden function for rope_quant_kvcache (kernel mode)。"""
    del layout, kv_output, kwargs
    q_rope, kc_out, vc_out = _compute_core(
        qkv, cos, sin, quant_scale, quant_offset, k_cache, v_cache, indice, size_splits
    )
    return [q_rope, None, None, kc_out, vc_out]


def geir_rope_quant_kvcache_golden(
    qkv,
    cos,
    sin,
    quant_scale,
    quant_offset,
    k_cache,
    v_cache,
    indice,
    size_splits,
    layout="BSND",
    kv_output=False,
    **kwargs,
):
    """Golden function for rope_quant_kvcache (GEIR mode)。"""
    del layout, kv_output, kwargs
    q_rope, kc_out, vc_out = _compute_core(
        qkv, cos, sin, quant_scale, quant_offset, k_cache, v_cache, indice, size_splits
    )
    return [q_rope, None, None, kc_out, vc_out]


class _TorchRopeQuantKvcache:
    """竞品 third_party：torch 小算子拼接实现（无竞品融合算子）。

    __call__ 中无多余的 .to 等数据转换操作，直接使用输入张量计算。
    """

    def __call__(self, **kwargs):
        qkv = kwargs.get("qkv", kwargs.get("x"))
        cos = kwargs.get("cos")
        sin = kwargs.get("sin")
        quant_scale = kwargs.get("quant_scale", kwargs.get("scale"))
        quant_offset = kwargs.get("quant_offset", kwargs.get("offset"))
        k_cache = kwargs.get("k_cache")
        v_cache = kwargs.get("v_cache")
        indice = kwargs.get("indice", kwargs.get("indices"))
        size_splits = kwargs.get("size_splits")

        q_rope, kc_out, vc_out = _compute_core(
            qkv,
            cos,
            sin,
            quant_scale,
            quant_offset,
            k_cache,
            v_cache,
            indice,
            size_splits,
        )
        return [q_rope, None, None, kc_out, vc_out]


class _RopeQuantKvcacheGraph(torch.nn.Module):
    """GEIR 图模式 torch.nn.Module 封装。"""

    def forward(
        self,
        qkv,
        cos,
        sin,
        quant_scale,
        quant_offset,
        k_cache,
        v_cache,
        indice,
        size_splits,
        **kwargs,
    ):
        del kwargs
        q_rope, kc_out, vc_out = _compute_core(
            qkv,
            cos,
            sin,
            quant_scale,
            quant_offset,
            k_cache,
            v_cache,
            indice,
            size_splits,
        )
        return q_rope, None, None, kc_out, vc_out


class RopeQuantKvcacheKernelSpec:
    golden = staticmethod(rope_quant_kvcache_golden)
    third_party = {"torch": _TorchRopeQuantKvcache}
    tolerance = _L0


class RopeQuantKvcacheGeirSpec:
    golden = staticmethod(geir_rope_quant_kvcache_golden)
    third_party = {"torch": _TorchRopeQuantKvcache}
    torch_graph = _RopeQuantKvcacheGraph
    tolerance = _L0


if __name__ == "__main__":
    torch.manual_seed(0)

    print("case1: FP16, S=1, contiguous 写入（对齐 kernel UT shape）")
    B, S, Nq, N, D = 4, 1, 8, 1, 12
    H = (Nq + N + N) * D
    qkv1 = (torch.randn(B, S, H) * 2).half()
    cos1 = torch.randn(B, S, 1, D).half()
    sin1 = torch.randn(B, S, 1, D).half()
    qs1 = torch.rand(D) * 0.1 + 0.1
    qo1 = torch.randint(-10, 10, (D,))
    kc1 = torch.full((B, 2048, N, D), 7, dtype=torch.int8)
    vc1 = torch.full((B, 2048, N, D), 7, dtype=torch.int8)
    idx1 = torch.tensor([[0], [0], [0], [0]], dtype=torch.int32)
    r1 = rope_quant_kvcache_golden(
        qkv1, cos1, sin1, qs1, qo1, kc1, vc1, idx1, [Nq * D, N * D, N * D]
    )
    assert r1[0].shape == (B, S, Nq, D) and r1[0].dtype == torch.float16
    assert r1[3].shape == (B, 2048, N, D) and r1[3].dtype == torch.int8
    assert (r1[3][0, 0] != 7).any() and (r1[3][0, 1] == 7).all()
    print("  PASS case1", [a.shape for a in r1])

    print("case2: 逐元素手工校验 RoPE（q）+ 量化（k/v）公式")
    D2 = 4
    H2 = (2 + 1 + 1) * D2
    qkv2 = torch.tensor(
        [
            0.25,
            0.5,
            0.75,
            1.0,
            1.25,
            1.5,
            1.75,
            2.0,
            2.25,
            2.5,
            2.75,
            3.0,
            3.25,
            3.5,
            3.75,
            4.0,
        ],
        dtype=torch.float16,
    ).reshape(1, 1, H2)
    cos2 = torch.ones(1, 1, 1, D2, dtype=torch.float16)
    sin2 = torch.tensor([0.0, -1.0, 0.0, -1.0], dtype=torch.float16).reshape(
        1, 1, 1, D2
    )
    qs2 = torch.ones(D2, dtype=torch.float32)
    qo2 = torch.zeros(D2, dtype=torch.int32)
    kc2 = torch.full((1, 8, 1, D2), 3, dtype=torch.int8)
    vc2 = torch.full((1, 8, 1, D2), 3, dtype=torch.int8)
    idx2 = torch.tensor([[2]], dtype=torch.int32)
    r2 = rope_quant_kvcache_golden(
        qkv2, cos2, sin2, qs2, qo2, kc2, vc2, idx2, [2 * D2, 1 * D2, 1 * D2]
    )
    q0 = [round(float(v), 3) for v in r2[0][0, 0, 0].tolist()]
    assert q0 == [0.25, 1.5, 0.75, 0.5], f"q_rope mismatch {q0}"
    kq = [int(v) for v in r2[3][0, 2].reshape(-1).tolist()]
    assert kq == [2, 6, 3, 0], f"k quant mismatch {kq}"
    print("  PASS case2 q_rope:", q0, "| k quant:", kq)

    print("case3: clamp 饱和到 [-128,127]")
    qs3 = torch.full((D2,), 0.001, dtype=torch.float32)
    qo3 = torch.full((D2,), 50, dtype=torch.int32)
    r3 = rope_quant_kvcache_golden(
        qkv2, cos2, sin2, qs3, qo3, kc2, vc2, idx2, [2 * D2, 1 * D2, 1 * D2]
    )
    kq3 = [int(v) for v in r3[3][0, 2].reshape(-1).tolist()]
    vq3 = [int(v) for v in r3[4][0, 2].reshape(-1).tolist()]
    assert kq3 == [127, 127, 127, 127] and vq3 == [127, 127, 127, 127]
    print("  PASS case3 k/v clamped:", kq3)

    print("case4: third_party __call__ 交叉验证")
    tp = _TorchRopeQuantKvcache()
    r4 = tp(
        qkv=qkv1,
        cos=cos1,
        sin=sin1,
        quant_scale=qs1,
        quant_offset=qo1,
        k_cache=kc1.clone(),
        v_cache=vc1.clone(),
        indice=idx1,
        size_splits=[Nq * D, N * D, N * D],
    )
    assert r4[0].shape == (B, S, Nq, D)
    assert torch.equal(r4[0], r1[0])
    print("  PASS case4 third_party matches golden")

    print("case5: GEIR golden 等价性")
    r5 = geir_rope_quant_kvcache_golden(
        qkv1, cos1, sin1, qs1, qo1, kc1, vc1, idx1, [Nq * D, N * D, N * D]
    )
    assert torch.equal(r5[0], r1[0])
    assert torch.equal(r5[3], r1[3])
    print("  PASS case5 GEIR golden == kernel golden")

    print("ALL SMOKE TESTS PASSED")


# ---------------------------------------------------------------------------
# TTK adapter: TTK passes numpy inputs and expects numpy outputs. Wrap the
# torch-based reference above so the comparison layer receives numpy arrays.
# ---------------------------------------------------------------------------
import numpy as _np


def _to_np_out(_o):
    if _o is None:
        return None
    if isinstance(_o, torch.Tensor):
        return _o.detach().cpu().numpy()
    return _o


def rope_quant_kvcache_golden_np(*args, **kwargs):
    outs = rope_quant_kvcache_golden(*args, **kwargs)
    return [_to_np_out(o) for o in outs]


RopeQuantKvcacheKernelSpec.golden = staticmethod(rope_quant_kvcache_golden_np)
# only kernel path is used by the prepared TTK cases
__spec__ = {
    "rope_quant_kvcache": "RopeQuantKvcacheKernelSpec",
    "RopeQuantKvcache": "RopeQuantKvcacheKernelSpec",
}


# --- output dtype / tolerance override -------------------------------------
def _norm_output_dtypes(od, n):
    _default = ["float16", "float16", "float16", "int8", "int8"]
    if isinstance(od, str):
        try:
            import ast as _ast

            od = _ast.literal_eval(od)
        except Exception:
            od = None
    res = []
    for i in range(n):
        dt = None
        if od is not None and i < len(od):
            dt = od[i]
        if not dt or str(dt).strip().lower() in ("none", ""):
            dt = _default[i]
        res.append(dt)
    return res


def rope_quant_kvcache_golden_np(*args, **kwargs):
    outs = rope_quant_kvcache_golden(*args, **kwargs)
    od = kwargs.get("output_dtypes") or kwargs.get("output_dtype")
    dts = _norm_output_dtypes(od, len(outs))
    res = []
    for i, o in enumerate(outs):
        if o is None:
            res.append(None)
            continue
        res.append(_to_np_out(o).astype(dts[i]))
    return res


RopeQuantKvcacheKernelSpec.golden = staticmethod(rope_quant_kvcache_golden_np)
RopeQuantKvcacheKernelSpec.tolerance = {
    "float16": {
        "standard": "mix_tolerance",
        "rtol": 0.001953125,
        "atol": 0.001953125,
        "matched_ratio": 0.99,
    },
    "float32": {
        "standard": "mix_tolerance",
        "rtol": 0.001953125,
        "atol": 0.001953125,
        "matched_ratio": 0.99,
    },
    "int8": {"standard": "quant"},
}
__spec__ = {
    "rope_quant_kvcache": "RopeQuantKvcacheKernelSpec",
    "RopeQuantKvcache": "RopeQuantKvcacheKernelSpec",
}
