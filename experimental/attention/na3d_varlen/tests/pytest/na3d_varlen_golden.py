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

"""Na3dVarlen 的 CPU 参考实现（golden）。

语义（与算子契约一致）：
  每个 packed 样本是独立的 (T, H, W) 网格；query 在 (t,h,w) 处的邻域是三个轴窗口
  的笛卡尔积。每轴的有效窗口 k_eff = min(k_axis, L_axis)：
    - causal 轴：左锚定前缀 [max(q-(k_eff-1), 0), q]，左边界不足的邻居被排除；
    - 非 causal 轴：窗口在边界内移，保证恰有 k_eff 个邻居（k_eff == L 时为整轴）。

精度口径：输入按算子 dtype 收窄后提升到 float32 计算，输出保持 float32，
因此 golden 是"更高精度的实现"，用于与被测输出做混合容差比较。
"""

import torch

__all__ = ["na3d_varlen_golden", "axis_window"]


def axis_window(length: int, kernel: int, causal: bool, device="cpu"):
    """返回某轴的邻居坐标 [length, k_eff] 与有效性掩码。"""
    k_eff = min(int(kernel), int(length))
    pos = torch.arange(length, device=device)
    offs = torch.arange(k_eff, device=device)
    if causal:
        start = (pos - (k_eff - 1)).clamp(min=0)
        coords = start.unsqueeze(1) + offs.unsqueeze(0)
        valid = coords <= pos.unsqueeze(1)
    else:
        left = k_eff // 2
        right = k_eff - 1 - left
        center = pos.clamp(min=left, max=length - 1 - right)
        coords = (center - left).unsqueeze(1) + offs.unsqueeze(0)
        valid = torch.ones(length, k_eff, dtype=torch.bool, device=device)
    return coords.clamp(min=0, max=length - 1), valid


def _neighbor_table(grid, kernel, causal, device="cpu"):
    """扁平邻域索引表 [num_pos, kt*kh*kw] 与掩码。"""
    gt, gh, gw = grid
    ct, vt = axis_window(gt, kernel[0], causal[0], device)
    ch, vh = axis_window(gh, kernel[1], causal[1], device)
    cw, vw = axis_window(gw, kernel[2], causal[2], device)

    kt, kh, kw = ct.shape[1], ch.shape[1], cw.shape[1]
    t_idx = ct.view(gt, 1, 1, kt, 1, 1)
    h_idx = ch.view(1, gh, 1, 1, kh, 1)
    w_idx = cw.view(1, 1, gw, 1, 1, kw)
    flat = (t_idx * (gh * gw) + h_idx * gw + w_idx).reshape(gt * gh * gw, kt * kh * kw)

    m = (
        vt.view(gt, 1, 1, kt, 1, 1)
        & vh.view(1, gh, 1, 1, kh, 1)
        & vw.view(1, 1, gw, 1, 1, kw)
    )
    return flat, m.reshape(gt * gh * gw, kt * kh * kw)


@torch.no_grad()
def na3d_varlen_golden(
    query, key, value, sample_shapes, kernel, causal, scale=None, query_chunk=256
):
    """返回 float32 的 golden 输出，shape 同输入。"""
    kernel = tuple(int(k) for k in kernel)
    causal = tuple(bool(c) for c in causal)
    shapes = tuple(tuple(int(v) for v in s) for s in sample_shapes)
    tokens = sum(t * h * w for t, h, w in shapes)
    if int(query.shape[0]) != tokens:
        raise ValueError(
            "token count mismatch: %d vs %d" % (int(query.shape[0]), tokens)
        )

    heads, dim = int(query.shape[1]), int(query.shape[2])
    scale = float(scale) if scale else dim**-0.5
    q = query.float()
    k = key.float()
    v = value.float()
    out = torch.empty(tokens, heads, dim, dtype=torch.float32)

    offset = 0
    for grid in shapes:
        glen = grid[0] * grid[1] * grid[2]
        idx, mask = _neighbor_table(grid, kernel, causal)
        nbr = idx.shape[1]
        q_s = q[offset : offset + glen].permute(1, 0, 2)  # [H, L, D]
        k_s = k[offset : offset + glen].permute(1, 0, 2)
        v_s = v[offset : offset + glen].permute(1, 0, 2)

        step = int(query_chunk) if int(query_chunk) > 0 else glen
        for start in range(0, glen, step):
            end = min(glen, start + step)
            cnt = end - start
            sel = idx[start:end].reshape(-1)
            kn = k_s.index_select(1, sel).view(heads, cnt, nbr, dim)
            vn = v_s.index_select(1, sel).view(heads, cnt, nbr, dim)
            score = (
                torch.matmul(q_s[:, start:end].unsqueeze(2), kn.permute(0, 1, 3, 2))
                * scale
            )
            score = score.masked_fill(
                ~mask[start:end].unsqueeze(0).unsqueeze(2), float("-inf")
            )
            weight = torch.nan_to_num(torch.softmax(score, dim=-1), 0.0)
            out[offset + start : offset + end] = (
                torch.matmul(weight, vn).squeeze(2).permute(1, 0, 2)
            )
        offset += glen
    return out
