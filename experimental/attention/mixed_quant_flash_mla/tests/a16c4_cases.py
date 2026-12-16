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

"""Mode-specific inputs, CPU golden and device calls for the shared pytest runner."""

import importlib
import os

import torch
import torch_npu


def decode(packed, scales):
    table = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ]
    )
    codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2).long()
    return (table[codes] * scales.float().repeat_interleave(32, -1)).bfloat16()


def encode(values):
    v = values.float().reshape(*values.shape[:-1], -1, 32)
    scales = (v.abs().amax(-1) / 6).clamp_min(2**-120).bfloat16()
    normalized = v / scales.float().unsqueeze(-1)
    table = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    idx = (normalized.abs().unsqueeze(-1) - table).abs().argmin(-1).to(torch.uint8)
    idx |= (normalized < 0).to(torch.uint8) << 3
    idx = idx.flatten(-2)
    return (idx[..., ::2] | (idx[..., 1::2] << 4)).contiguous(), scales


def attention(q, nope, rope=None, scale=1.0, tile=128, round_probability=True):
    """One request: Q [T,N,D], K/V [S,512]; return [T,N,512], LSE [N,T]."""
    if len(nope) == 0:
        return torch.zeros((*q.shape[:2], 512), dtype=torch.bfloat16), torch.full(
            (q.shape[1], q.shape[0]), torch.inf
        )
    k = torch.cat((nope, rope), -1) if rope is not None else nope
    a = q.float().flatten(0, 1)
    m = torch.full((a.shape[0], 1), -torch.inf)
    l = torch.zeros_like(m)
    u = torch.zeros((a.shape[0], 512))
    for s in range(0, len(k), tile):
        z = (a @ k[s : s + tile].float().T) * scale
        new_m = torch.maximum(m, z.amax(-1, keepdim=True))
        p = (z - new_m).exp()
        alpha = (m - new_m).exp()
        p_cube = p.bfloat16().float() if round_probability else p
        u = u * alpha + p_cube @ nope[s : s + tile].float()
        l = l * alpha + p.sum(-1, keepdim=True)
        m = new_m
    return (u / l).reshape(*q.shape[:-1], 512).bfloat16(), (m + l.log()).reshape(
        q.shape[:2]
    ).T.contiguous()


def generate_inputs(case):
    lengths, queries = case["lengths"], case["queries"]
    heads, rope_dim = case["heads"], case["rope"]
    num_batches = len(lengths)
    max_pages = max(1, (max(lengths) + 127) // 128)
    rng = torch.Generator().manual_seed(41)
    if case.get("shared_pages"):
        num_pages = max_pages + 2
        block_table = torch.randperm(num_pages, generator=rng)[:max_pages]
        block_table = block_table.repeat(num_batches, 1).int()
    else:
        num_pages = num_batches * max_pages + 2
        block_table = torch.randperm(num_pages, generator=rng)[
            : num_batches * max_pages
        ]
        block_table = block_table.reshape(num_batches, max_pages).int()
    packed, scale = encode(
        (torch.randn(num_pages, 128, 512, generator=rng) * 0.5).bfloat16()
    )
    if case.get("all_codes"):
        packed[:] = torch.arange(256, dtype=torch.uint8).reshape(1, 1, 256)
        scale[:] = torch.linspace(0.02, 0.7, 16).bfloat16()
    rope = (
        (torch.randn(num_pages, 128, rope_dim, generator=rng) * 0.5).bfloat16()
        if rope_dim
        else None
    )
    q = (
        torch.randn(sum(queries), heads, 512 + rope_dim, generator=rng) * 0.5
    ).bfloat16()
    if case.get("all_codes"):
        q.zero_()
    if case.get("rope_only"):
        q[..., :512].zero_()
    cu = torch.tensor([0, *torch.tensor(queries).cumsum(0).tolist()], dtype=torch.int32)
    return dict(
        q=q, packed=packed, scale=scale, rope=rope, block_table=block_table, cu=cu
    )


def cpu_golden(case, data):
    lengths, queries = case["lengths"], case["queries"]
    used = case.get("used", queries)
    nope = decode(data["packed"], data["scale"])
    rope, q = data["rope"], data["q"]
    out = torch.zeros((*q.shape[:2], 512), dtype=torch.bfloat16)
    lse = torch.full((q.size(1), q.size(0)), torch.inf)
    is_fia = case.get("backend") == "fia"
    causal = case.get("mask_mode", 0) == 3
    scale = case.get("softmax_scale", q.size(-1) ** -0.5)
    for batch, (kv_len, q_len) in enumerate(zip(lengths, used)):
        pages = data["block_table"][batch].long()
        k = nope[pages].flatten(0, 1)[:kv_len]
        kr = rope[pages].flatten(0, 1)[:kv_len] if rope is not None else None
        start = int(data["cu"][batch])
        end = start + q_len
        if causal:
            # Slice the prefix independently for each row. Besides verifying
            # right alignment, this avoids exp(-inf - -inf) for empty rows.
            for i in range(q_len):
                visible = max(0, kv_len - q_len + i + 1)
                out[start + i : start + i + 1], lse[:, start + i : start + i + 1] = (
                    attention(
                        q[start + i : start + i + 1],
                        k[:visible],
                        kr[:visible] if kr is not None else None,
                        scale,
                        tile=max(1, visible) if is_fia else 128,
                        round_probability=not is_fia,
                    )
                )
            continue
        out[start:end], lse[:, start:end] = attention(
            q[start:end],
            k,
            kr,
            scale,
            tile=max(1, kv_len) if is_fia else 128,
            round_probability=not is_fia,
        )
    return out, torch.empty(0, dtype=torch.float32) if is_fia else lse


def qfmla_args(case, data, device):
    package = os.getenv("MIXED_QFMLA_TEST_PACKAGE", "cann_ops_transformer")
    api = importlib.import_module(package).ops
    lengths, queries = case["lengths"], case["queries"]
    max_q, max_kv = max(queries), max(1, max(lengths))
    layout = case.get("layout", "PA_BNBD")
    kv_axis = 2 if layout == "PA_BBND" else 1

    def cache_tensor(name):
        t = data[name]
        return t.unsqueeze(kv_axis).contiguous().to(device) if t is not None else None

    q = data["q"].to(device)
    kv_lens = torch.tensor(lengths, dtype=torch.int32, device=device)
    cu = data["cu"].to(device)
    used = (
        torch.tensor(case["used"], dtype=torch.int32, device=device)
        if "used" in case
        else None
    )
    mask_mode = case.get("mask_mode", 0)
    md = api.mixed_quant_flash_mla_metadata(
        kv_lens,
        q.size(1),
        1,
        case["quant_mode"],
        cu_seqlens_q=cu,
        seqused_q=used,
        max_seqlen_q=max_q,
        max_seqlen_kv=max_kv,
        head_dim_qk=q.size(-1),
        head_dim_v=512,
        layout_q="TND",
        mask_mode=mask_mode,
    )
    return api, dict(
        q=q,
        k_cache=cache_tensor("packed"),
        q_descale=None,
        k_descale=cache_tensor("scale"),
        block_table=data["block_table"].to(device),
        cache_seqlens=kv_lens,
        quant_mode=case["quant_mode"],
        cu_seqlens_q=cu,
        metadata=md,
        k_rope=cache_tensor("rope"),
        softmax_scale=case.get("softmax_scale", q.size(-1) ** -0.5),
        mask_mode=mask_mode,
        max_seqlen_q=max_q,
        max_seqlen_kv=max_kv,
        layout_kv=layout,
        return_softmax_lse=True,
        seqused_q=used,
    )


def device_call(case, data, device):
    if case.get("backend") == "fia":
        kv = decode(data["packed"], data["scale"]).unsqueeze(1).to(device)
        q = data["q"]
        kwargs = dict(
            query_rope=q[..., 512:].contiguous().to(device),
            key_rope=data["rope"].unsqueeze(1).to(device),
            actual_seq_lengths=data["cu"][1:].tolist(),
            actual_seq_lengths_kv=case["lengths"],
            block_table=data["block_table"].to(device),
            num_heads=q.size(1),
            num_key_value_heads=1,
            scale=q.size(-1) ** -0.5,
            input_layout="TND",
            block_size=128,
            softmax_lse_flag=False,
        )
        q_nope = q[..., :512].contiguous().to(device)

        def call():
            return torch_npu.npu_fused_infer_attention_score(q_nope, kv, kv, **kwargs)

        return call

    api, kwargs = qfmla_args(case, data, device)
    header = kwargs["metadata"].cpu().flatten()[:16].tolist()
    assert header[2:4] == [64, 128] and (header[6] & 0xFFFFFFFF) == 0xA16C4001, header
    if "cores" in case:
        hw_aic = torch.npu.get_device_properties().cube_core_num
        expected_aic = case["cores"]
        if expected_aic is None:
            m_tiles = (case["heads"] * max(case["queries"]) + 63) // 64
            kv_len = max(case["lengths"])
            expected_aic = m_tiles * (1 if kv_len <= 256 else (kv_len + 127) // 128)
        expected_aic = min(expected_aic, hw_aic)
        assert header[4:6] == [expected_aic, 2 * expected_aic], header
    if case.get("split_m32_check"):
        # 三页 SplitM32 分支条件：16 < M = max_q * Nq <= 32 且 M 为 8 的倍数，KV ∈ (256, 384]。
        m_rows = max(case["queries"]) * case["heads"]
        assert 16 < m_rows <= 32 and m_rows % 8 == 0
        assert 256 < max(case["lengths"]) <= 384
        # 三页调度使用单 AIC、无 FD，校验 metadata 头部与目标分支条件一致。
        assert header[0:2] == [1, 0] and header[4:6] == [1, 2], header

    def call():
        return api.mixed_quant_flash_mla(**kwargs)

    return call
