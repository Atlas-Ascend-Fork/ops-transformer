#!/usr/bin/python3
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
"""arch92 MxFP8 Softmax FP16 (quant_mode=3) 的布局搬运原语（torch 侧）。

``impl/inputs.py`` 用它做 TND 搬运和 PA 块表生成；PA 的 BnNBsD scatter 直接用
attention assets 的 ``mxfp8_pa_preprocessing``。``impl/golden.py`` 用这里的逆变换把
算子入参还原回 BNSD。两侧共用同一份实现，保证「写进 slot 的数据」与
「golden 读到的数据」逐位一致。

约定：所有张量的第 0/1 维为 (B, N)，序列轴在第 2 维；非序列维原样跟随。
"""

import torch


def ceil_div(a, b):
    return -(-int(a) // int(b))


def bnsd_to_tnd(tensor, seq_lens):
    """(B, N, S, ...) → (sum(seq_lens), N, ...)，按 batch 取前 len 行拼接。"""
    parts = [tensor[b, :, : int(length)] for b, length in enumerate(seq_lens)]
    return torch.cat([part.transpose(0, 1) for part in parts], dim=0).contiguous()


def tnd_to_bnsd(tensor, seq_lens, seq_out=None, valid_lens=None):
    """(sum(seq_lens), N, ...) → (B, N, seq_out, ...)，seq_out 之外的行补 0。

    ``valid_lens`` 给每 batch 实际拷贝行数（缺省 = ``seq_lens``）；偏移始终按
    ``seq_lens`` 累加，用于 TND slot 有 padding 段时只取可见行。
    """
    seq_lens = [int(x) for x in seq_lens]
    valid_lens = seq_lens if valid_lens is None else [int(x) for x in valid_lens]
    batch = len(seq_lens)
    seq_out = int(max(seq_lens)) if seq_out is None else int(seq_out)
    tail = tuple(tensor.shape[2:])
    out = torch.zeros(
        (batch, int(tensor.shape[1]), seq_out) + tail,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    offset = 0
    for b, (length, valid) in enumerate(zip(seq_lens, valid_lens)):
        take = min(length, valid, seq_out)
        if take > 0:
            out[b, :, :take] = tensor[offset : offset + take, :].transpose(0, 1)
        offset += length
    return out


def bnsd_to_tnd_vscale(scale, seq_lens, group=64, pad_odd_group=False):
    """V scale (B, N, Sg, D, 2) → (sum(ceil(L/group)), N, D, 2)。

    ``pad_odd_group=True`` 时按 attention 的 TND 规则：每 batch 的 32-group
    数为奇数时，把最后一组的第二列写成 E8M0_MIN_POSITIVE（e8m0 字节 0）。
    """
    parts = []
    for b, length in enumerate(seq_lens):
        need = ceil_div(int(length), group)
        part = scale[b, :, :need]
        half = ceil_div(int(length), group // 2)
        if pad_odd_group and half % 2 == 1 and need > 0:
            part = part.clone()
            if "e8m0" in str(scale.dtype):
                part[:, -1, :, 1] = 0
            else:
                part[:, -1, :, 1] = 2.0**-127
        parts.append(part.transpose(0, 1))
    return torch.cat(parts, dim=0).contiguous()


def tnd_vscale_to_bnsd(scale, seq_lens, group=64):
    """V scale (sum(ceil(L/group)), N, D, 2) → (B, N, ceil(max(L)/group), D, 2)。"""
    groups = [ceil_div(int(length), group) for length in seq_lens]
    scale_out = max(groups) if groups else 0
    tail = tuple(scale.shape[2:])
    out = torch.zeros(
        (len(seq_lens), int(scale.shape[1]), scale_out) + tail,
        dtype=scale.dtype,
        device=scale.device,
    )
    offset = 0
    for b, group_num in enumerate(groups):
        if group_num <= 0:
            continue
        out[b, :, :group_num] = scale[offset : offset + group_num, :].transpose(0, 1)
        offset += group_num
    return out


def pa_block_table(blocks, shuffle=False, seed=None):
    """块表 [B, max_blocks]: 顺序分配或按 seed 打散；未用槽位填 -1。"""
    max_blocks = max(blocks)
    table = torch.full((len(blocks), max_blocks), -1, dtype=torch.int32)
    total = int(sum(blocks))
    if shuffle:
        generator = torch.Generator().manual_seed(
            int(seed if seed is not None else 1234)
        )
        order = torch.randperm(total, generator=generator).to(torch.int32)
    else:
        order = torch.arange(total, dtype=torch.int32)
    index = 0
    for b, block_num in enumerate(blocks):
        table[b, :block_num] = order[index : index + block_num]
        index += block_num
    return table


def pa_restore(tensor, block_size, seq_lens, block_table, seq_out=None):
    """(sum(blocks), N, block_size, ...) → (B, N, seq_out, ...)，有效区外补 0。

    逐块只写 ``min(block_size, L_b - offset)`` 行（与 attention 的
    ``pa_to_bnsd_data`` / ``_pa_k_scale_to_bnsd_grouped`` 同口径），块内
    padding 行不会搬进结果。
    """
    block_size = int(block_size)
    seq_lens = [int(x) for x in seq_lens]
    batch = len(seq_lens)
    seq_out = int(max(seq_lens)) if seq_out is None else int(seq_out)
    tail = tuple(tensor.shape[3:])
    out = torch.zeros(
        (batch, int(tensor.shape[1]), seq_out) + tail,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    for b, length in enumerate(seq_lens):
        block_num = ceil_div(length, block_size)
        for j in range(block_num):
            low = j * block_size
            valid = min(block_size, length - low)
            if valid <= 0:
                continue
            block_id = int(block_table[b, j])
            out[b, :, low : low + valid] = tensor[block_id, :, :valid]
    return out


def pa_descale_restore(scale, block_size, seq_lens, block_table, group=64):
    """V descale (blocks, N, block_size//group, D, 2) → (B, N, ceil(max(L)/group), D, 2)。"""
    groups = [ceil_div(int(length), group) for length in seq_lens]
    return pa_restore(
        scale,
        ceil_div(block_size, group),
        groups,
        block_table,
        seq_out=max(groups) if groups else 0,
    )


def group_count(seq_len, group=64):
    return ceil_div(int(seq_len), group)
