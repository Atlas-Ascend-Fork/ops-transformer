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

import test
import torch

try:
    import torch_npu
except ImportError:
    torch_npu = None
import pytest
import random
import numpy as np
import math
import ctypes
import copy
import ast
import re
import os
from liv2_parameter_normalization import normalize_liv2_params

try:
    import cann_ops_transformer
except ImportError:
    cann_ops_transformer = None
from cann_ops_transformer.ops import lightning_indexer, lightning_indexer_metadata

DISCONTINUOUS_KEYS = True  # key非连续
DEFAULT_SPLIT_S1 = False  # golden切分S1Flag
DEFAULT_S1SIZE = 4  # s1切分基本块大小


# INF/NAN 用例支持：非有限datarange的解析与生成，以及golden与NPU
# 排序语义（FloatToSortableKey / LiTopKVF）的对齐
_INF_NAN_TOKEN_RE = re.compile(r"(?<![\w.'\"])(-?)(inf|nan)(?![\w.'\"])")

# canonical正NAN的float32位模式
_CANONICAL_NAN_BITS = np.uint32(0x7FC00000)
_ALL_ONE_KEY = np.uint32(0xFFFFFFFF)
_SIGN_BIT = np.uint32(0x80000000)
_CANONICAL_NAN_F32 = np.array(0x7FC00000, dtype=np.uint32).view(np.float32)
_CANONICAL_NAN_TORCH = torch.from_numpy(_CANONICAL_NAN_F32.copy())


def extended_literal_val(s):
    """ast.literal_eval 的扩展：支持 inf / -inf / nan 字面量"""
    if s is None or not isinstance(s, str):
        return s
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError):
        pass
    token_map = {}

    def _replace_token(match):
        sign, token = match.group(1), match.group(2)
        placeholder = "__EXTENDED_LITERAL_{0}__".format(len(token_map))
        if token == "inf":
            token_map[placeholder] = -math.inf if sign == "-" else math.inf
        else:
            token_map[placeholder] = math.nan
        return "'{0}'".format(placeholder)

    substituted = _INF_NAN_TOKEN_RE.sub(_replace_token, s)
    value = ast.literal_eval(substituted)

    def _restore(node):
        if isinstance(node, str) and node in token_map:
            return token_map[node]
        if isinstance(node, list):
            return [_restore(item) for item in node]
        if isinstance(node, tuple):
            return tuple(_restore(item) for item in node)
        return node

    return _restore(value)


def sample_datarange(low, high, shape):
    """按 datarange 生成数据，支持 inf / -inf / nan 非有限边界

    - 双有限：与原逻辑一致，np.random.uniform(low, high, shape)
    - inf,inf / -inf,-inf：常量填充对应极值
    - nan,nan：全部填充nan
    - -inf,inf（或一端有限一端无限）：按位置交替填充 -inf / +inf
    """
    low = float(low)
    high = float(high)
    if math.isfinite(low) and math.isfinite(high):
        return np.random.uniform(low, high, shape)
    if math.isnan(low) or math.isnan(high):
        return np.full(shape, math.nan, dtype=np.float64)
    if low == math.inf and high == math.inf:
        return np.full(shape, math.inf, dtype=np.float64)
    if low == -math.inf and high == -math.inf:
        return np.full(shape, -math.inf, dtype=np.float64)
    count = int(np.prod(shape)) if np.asarray(shape).size else 1
    flat = np.full(count, -math.inf, dtype=np.float64)
    flat[1::2] = math.inf
    return flat.reshape(shape)


def float_to_sortable_key(scores):
    """float32 分数 -> NPU topk 的 uint32 可排序 key
    canonical NaN > 带 payload 的正 Nan > +inf > 正有限 > +0 > -0 > 负有限 > -inf > 负NaN
    """
    bits = np.ascontiguousarray(scores, dtype=np.float32).view(np.uint32)
    keys = np.where(
        bits == _CANONICAL_NAN_BITS,
        _ALL_ONE_KEY,
        np.where((bits & _SIGN_BIT) != 0, ~bits, bits | _SIGN_BIT),
    )
    return keys.astype(np.uint32)


def stable_desc_order_by_key(scores):
    """按 sortbale key 稳定降序排序，返回原位置索引数组"""
    keys = float_to_sortable_key(scores)
    return np.argsort(-keys.astype(np.int64), kind="stable")


def topk_order_by_key(scores, k):
    """按 NPU LiTopkVF 两段式选点顺序返回前 k 个原始索引"""
    keys = float_to_sortable_key(scores)
    n = keys.shape[-1]
    k = min(int(k), n)
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    kth = np.partition(keys, n - k)[n - k]
    gt = np.flatnonzero(keys > kth)
    eq = np.flatnonzero(keys == kth)[: k - gt.size]
    return np.concatenate([gt, eq]).astype(np.int64)


def sort_f32_desc_by_key(values):
    """按 sortable key 降序重排最后一维，返回重排后的数值"""
    values = np.array(values, dtype=np.float32, copy=True)
    values[np.isnan(values)] = _CANONICAL_NAN_F32
    keys = float_to_sortable_key(values)
    order = np.argsort(-keys.astype(np.int64), axis=-1, kind="stable")
    return np.take_along_axis(values, order, axis=-1)


def canonicalize_nan_f32(scores):
    """将 float32 tensor 中的全部 NaN 样例转化为 canonical 正 NaN"""
    nan_mask = torch.isnan(scores)
    if nan_mask.any():
        scores[nan_mask] = _CANONICAL_NAN_TORCH
    return scores


def _is_ascend950():
    soc = os.getenv("SOC_VERSION")
    if not soc:
        try:
            soc = torch.npu.get_device_properties().name
        except (AttributeError, RuntimeError):
            return False
    return "ascend950" in soc.lower()


def _cube_bmm_950(query, key):
    """Model the 950 FP16/BF16 Cube's 16-product groups with bounded CPU scratch."""
    output_tiny = torch.finfo(torch.float32).tiny
    result = query.new_zeros((query.shape[0], query.shape[1], key.shape[2]))
    for row in range(0, query.shape[1], 16):
        for col in range(0, key.shape[2], 256):
            tile = result[:, row : row + 16, col : col + 256]
            for d in range(0, query.shape[-1], 16):
                q = query[:, row : row + 16, d : d + 16].double().unsqueeze(-2)
                k = key[:, d : d + 16, col : col + 256].double().transpose(-1, -2)
                products = q * k.unsqueeze(-3)
                _, exponent = torch.frexp(products.abs().amax(dim=-1))
                shift = 29 - exponent
                aligned = torch.trunc(torch.ldexp(products, shift.unsqueeze(-1)))
                partial = torch.ldexp(aligned.sum(dim=-1), -shift)
                tile.copy_((tile.double() + partial).float())
                tile.masked_fill_(tile.abs() < output_tiny, 0.0)
    return result


def _ordered_weighted_sum(weights, scores):
    result = scores.new_zeros((scores.shape[0], 1, scores.shape[-1]))
    for head in range(scores.shape[1]):
        result.addcmul_(weights[:, :, head : head + 1], scores[:, head : head + 1, :])
    return result


def _weighted_sum_950(weights, scores, sparse_count, unpaired_rows=None):
    # Above G=32 a two-query tile gives each AIV one row. Otherwise only tail rows are unpaired.
    unpaired = (
        weights.shape[0]
        if weights.shape[-1] > 32 or sparse_count > 2048
        else (0, 1, 2, 1)[weights.shape[0] % 4]
    )
    if unpaired_rows is not None and weights.shape[-1] <= 32 and sparse_count <= 2048:
        unpaired = unpaired_rows
    if not unpaired:
        return _ordered_weighted_sum(weights, scores)
    paired = weights.shape[0] - unpaired
    ordered = _ordered_weighted_sum(weights[:paired], scores[:paired])
    even = _ordered_weighted_sum(weights[paired:, :, ::2], scores[paired:, ::2, :])
    odd = _ordered_weighted_sum(weights[paired:, :, 1::2], scores[paired:, 1::2, :])
    return torch.cat((ordered, even + odd))


class GeneralizedLIV2:
    def __init__(
        self,
        batch_size,
        q_seq,
        k_seq,
        q_t_size,
        k_t_size,
        q_head_num,
        k_head_num,
        head_dim,
        block_size,
        block_num,
        qk_dtype,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        cmp_residual_k,
        layout_query,
        layout_key,
        topk,
        max_seqlen_q,
        mask_mode,
        cmp_ratio,
        return_value,
        split_s1=DEFAULT_SPLIT_S1,
        s1size=DEFAULT_S1SIZE,
    ):
        self.batch_size = batch_size
        self.q_seq = q_seq
        self.k_seq = k_seq
        self.q_t_size = q_t_size
        self.k_t_size = k_t_size
        self.q_head_num = q_head_num
        self.k_head_num = k_head_num
        self.group_size = q_head_num // k_head_num
        self.head_dim = head_dim
        self.block_size = block_size
        self.block_num = block_num
        self.qk_dtype = qk_dtype
        self.cu_seqlens_q = cu_seqlens_q
        self.cu_seqlens_k = cu_seqlens_k
        self.seqused_q = seqused_q
        self.seqused_k = seqused_k
        self.cmp_residual_k = cmp_residual_k
        self.layout_query = layout_query
        self.layout_key = layout_key
        self.topk = topk
        self.max_seqlen_q = max_seqlen_q
        self.mask_mode = mask_mode
        self.cmp_ratio = cmp_ratio
        self.return_value = return_value
        self.split_s1 = split_s1  # 是否切分S1轴 / Whether to split the S1 axis
        self.s1size = s1size  # S1轴切分块大小 / S1 axis chunk size

        if layout_query == "BSND":
            self.q_shape = [batch_size, q_seq, q_head_num, head_dim]
            self.w_shape = [batch_size, q_seq, q_head_num]
            self.q_tnd_flag = 0
        elif layout_query == "TND":
            self.q_shape = [q_t_size, q_head_num, head_dim]
            self.w_shape = [q_t_size, q_head_num]
            self.q_tnd_flag = 1

        if layout_key == "BSND":
            self.k_shape = [batch_size, k_seq, k_head_num, head_dim]
        elif layout_key == "TND":
            self.k_shape = [k_t_size, k_head_num, head_dim]

        if layout_query == "BSND":
            self.out_shape = [batch_size, q_seq, k_head_num, topk]
            self.output_idx_offset_shape = [batch_size, q_seq, k_head_num]
        elif layout_query == "TND":
            self.out_shape = [q_t_size, k_head_num, topk]
            self.output_idx_offset_shape = [q_t_size, k_head_num]

    def cal_atten_bnsd(self, output_idx_offset):
        batch_size = self.batch_size
        qs = self.q_seq
        ks = self.k_seq
        n1 = self.q_head_num
        n2 = self.k_head_num
        cu_seqlens_q = self.cu_seqlens_q
        cu_seqlens_k = self.cu_seqlens_k
        seqused_q = self.seqused_q
        seqused_k = self.seqused_k
        cmp_residual_k = self.cmp_residual_k
        q_bnsd_tensor = self.q_bnsd_tensor
        k_bnsd_tensor = self.k_bnsd_tensor
        wt_bnsd_tensor = self.wt_bnsd_tensor
        mask_tensor = self.m_tensor
        cmp_ratio = self.cmp_ratio

        out_shape_bnsd = copy.deepcopy(self.q_bnsd_shape)
        out_shape_bnsd[1] = n2
        out_shape_bnsd[-1] = self.topk

        out_shape_bnss = copy.deepcopy(self.q_bnsd_shape)
        out_shape_bnss[1] = n2
        out_shape_bnss[-1] = math.floor(max(seqused_k)) if seqused_k is not None else ks

        y = torch.full(out_shape_bnsd, -1, dtype=torch.int32)
        y_value = torch.full(out_shape_bnss, -float("inf"), dtype=torch.float32)
        y_value_np = np.full(out_shape_bnsd, -np.inf, dtype=np.float32)

        prefix = 0
        for b_idx in range(batch_size):
            if self.layout_query == "TND":
                if seqused_q is not None:
                    curr_actualSeq_q = seqused_q[b_idx]
                else:
                    # 已被处理为shape为(B,)的tensor
                    curr_actualSeq_q = cu_seqlens_q[b_idx]
            elif self.layout_query == "BSND":
                if seqused_q is not None:
                    curr_actualSeq_q = seqused_q[b_idx]
                else:
                    curr_actualSeq_q = qs

            if self.layout_key == "TND":
                if seqused_k is not None:
                    curr_actualSeq_k = seqused_k[b_idx]
                else:
                    curr_actualSeq_k = cu_seqlens_k[b_idx]
            elif self.layout_key == "PA_BBND":
                curr_actualSeq_k = seqused_k[b_idx]
            elif self.layout_key == "BSND":
                if seqused_k is not None:
                    curr_actualSeq_k = seqused_k[b_idx]
                else:
                    curr_actualSeq_k = ks
            self.cur_actseq_q = curr_actualSeq_q
            self.cur_actseq_k = curr_actualSeq_k
            self.cur_b_idx = b_idx
            tail_rows = (0, 1, 2, 1)[curr_actualSeq_q % 4]
            self._reference_unpaired_rows = tail_rows
            if self.split_s1:
                # 切分S1轴以减小中间结果内存占用
                # Split S1 axis to reduce intermediate result memory usage
                num_s1_chunks = (
                    math.ceil(curr_actualSeq_q / self.s1size)
                    if curr_actualSeq_q > 0
                    else 1
                )
                for s1_chunk_idx in range(num_s1_chunks):
                    s1_start = s1_chunk_idx * self.s1size
                    s1_end = min(s1_start + self.s1size, curr_actualSeq_q)
                    cur_chunk_s1 = s1_end - s1_start
                    self._reference_unpaired_rows = max(
                        0, s1_end - max(s1_start, curr_actualSeq_q - tail_rows)
                    )

                    self.cur_q = q_bnsd_tensor[
                        b_idx : (b_idx + 1), :, s1_start:s1_end, :
                    ]
                    self.cur_k = k_bnsd_tensor[
                        b_idx : (b_idx + 1), :, :curr_actualSeq_k, :
                    ]
                    self.cur_wt = wt_bnsd_tensor[
                        b_idx : (b_idx + 1), :, s1_start:s1_end, :
                    ]
                    if self.mask_mode != 0:
                        self.cur_m = mask_tensor[
                            b_idx : (b_idx + 1), s1_start:s1_end, :curr_actualSeq_k
                        ]
                    self.cur_b_idx = b_idx

                    if cur_chunk_s1 != 0:
                        actual_selected_count = min(curr_actualSeq_k, self.topk)
                        if self.qk_dtype == torch.bfloat16:
                            (
                                y[
                                    b_idx : (b_idx + 1),
                                    :,
                                    s1_start:s1_end,
                                    :actual_selected_count,
                                ],
                                y_value[
                                    b_idx : (b_idx + 1),
                                    :,
                                    s1_start:s1_end,
                                    :curr_actualSeq_k,
                                ],
                            ) = self.cal_atten_per_batch_bf16(b_idx)
                        elif self.qk_dtype == torch.float16:
                            (
                                y[
                                    b_idx : (b_idx + 1),
                                    :,
                                    s1_start:s1_end,
                                    :actual_selected_count,
                                ],
                                y_value[
                                    b_idx : (b_idx + 1),
                                    :,
                                    s1_start:s1_end,
                                    :curr_actualSeq_k,
                                ],
                            ) = self.cal_atten_per_batch_fp16(b_idx)
                        if output_idx_offset is not None:
                            if self.layout_query == "TND":
                                offset = output_idx_offset.flatten()[
                                    prefix + s1_start : prefix + s1_end
                                ].reshape(1, -1, 1)
                            else:
                                offset = output_idx_offset.flatten()[
                                    b_idx * qs + s1_start : b_idx * qs + s1_end
                                ].reshape(1, -1, 1)
                            offset_mask = (
                                y[
                                    b_idx : (b_idx + 1),
                                    :,
                                    s1_start:s1_end,
                                    :actual_selected_count,
                                ]
                                != -1
                            )
                            y[
                                b_idx : (b_idx + 1),
                                :,
                                s1_start:s1_end,
                                :actual_selected_count,
                            ] += offset * offset_mask
                        y_value_np[
                            b_idx : (b_idx + 1),
                            :,
                            s1_start:s1_end,
                            :actual_selected_count,
                        ] = sort_f32_desc_by_key(y_value.numpy())[
                            b_idx : (b_idx + 1),
                            :,
                            s1_start:s1_end,
                            :actual_selected_count,
                        ]
                y[
                    b_idx : (b_idx + 1),
                    :,
                    curr_actualSeq_q:,
                    : min(curr_actualSeq_k, self.topk),
                ] = -1
            else:
                self.cur_q = q_bnsd_tensor[b_idx : (b_idx + 1), :, :curr_actualSeq_q, :]
                self.cur_k = k_bnsd_tensor[b_idx : (b_idx + 1), :, :curr_actualSeq_k, :]
                self.cur_wt = wt_bnsd_tensor[
                    b_idx : (b_idx + 1), :, :curr_actualSeq_q, :
                ]
                if self.mask_mode != 0:
                    self.cur_m = mask_tensor[
                        b_idx : (b_idx + 1), :curr_actualSeq_q, :curr_actualSeq_k
                    ]

                if curr_actualSeq_q != 0:
                    actual_selected_count = min(curr_actualSeq_k, self.topk)
                    if self.qk_dtype == torch.bfloat16:
                        (
                            y[
                                b_idx : (b_idx + 1),
                                :,
                                :curr_actualSeq_q,
                                :actual_selected_count,
                            ],
                            y_value[
                                b_idx : (b_idx + 1),
                                :,
                                :curr_actualSeq_q,
                                :curr_actualSeq_k,
                            ],
                        ) = self.cal_atten_per_batch_bf16(b_idx)
                    elif self.qk_dtype == torch.float16:
                        (
                            y[
                                b_idx : (b_idx + 1),
                                :,
                                :curr_actualSeq_q,
                                :actual_selected_count,
                            ],
                            y_value[
                                b_idx : (b_idx + 1),
                                :,
                                :curr_actualSeq_q,
                                :curr_actualSeq_k,
                            ],
                        ) = self.cal_atten_per_batch_fp16(b_idx)
                    y[
                        b_idx : (b_idx + 1),
                        :,
                        curr_actualSeq_q:,
                        :actual_selected_count,
                    ] = -1
                    if output_idx_offset is not None:
                        if self.layout_query == "TND":
                            offset = output_idx_offset.flatten()[
                                prefix : prefix + curr_actualSeq_q
                            ].reshape(1, -1, 1)
                        else:
                            offset = output_idx_offset.flatten()[
                                b_idx * qs : b_idx * qs + curr_actualSeq_q
                            ].reshape(1, -1, 1)
                        offset_mask = (
                            y[
                                b_idx : (b_idx + 1),
                                :,
                                :curr_actualSeq_q,
                                :actual_selected_count,
                            ]
                            != -1
                        )
                        y[
                            b_idx : (b_idx + 1),
                            :,
                            :curr_actualSeq_q,
                            :actual_selected_count,
                        ] += offset * offset_mask
                    y_value_np[
                        b_idx : (b_idx + 1),
                        :,
                        :curr_actualSeq_q,
                        :actual_selected_count,
                    ] = sort_f32_desc_by_key(y_value.numpy())[
                        b_idx : (b_idx + 1),
                        :,
                        :curr_actualSeq_q,
                        :actual_selected_count,
                    ]
                else:
                    pass
            if self.layout_query == "TND":
                prefix += cu_seqlens_q[b_idx]
        return y, y_value, y_value_np

    def trans_shape_to_bnsd(
        self,
        tensor,
        shape,
        layout,
        headnums=None,
        act_seq=None,
        is_weights=False,
        tensor_name=None,
    ):
        if layout in ["BSND"]:
            B = shape[0]
            S = shape[1]
            N = shape[2]
            D = 1
            if is_weights:
                tensor = torch.unsqueeze(tensor, dim=-1)
            else:
                D = shape[3]
            tensor = tensor.reshape(B, S, N, D).permute(0, 2, 1, 3)
            return tensor, [B, N, S, D]
        elif layout == "BSN":
            print("shape", shape)
            B = shape[0]
            S = shape[1]
            N = shape[2]
            if is_weights:
                D = 1
                tensor = torch.unsqueeze(tensor, dim=-1)  # 补D轴
                tensor = tensor.reshape(B, S, N, D).permute(0, 2, 1, 3)
                return tensor, [B, N, S, D]
            else:
                tensor = tensor.reshape(B, S, N).permute(0, 2, 1)
                return tensor, [B, N, S]
        elif layout in ["TND"]:
            T = shape[0]
            N = shape[1]
            D = 1
            if is_weights:
                tensor = torch.unsqueeze(tensor, dim=-1)
            else:
                D = shape[2]
            B = len(act_seq)
            S = max(act_seq)
            new_tensor = torch.zeros((B, N, S, D), dtype=tensor.dtype)
            t_start = 0
            for b_index in range(B):
                act_s = act_seq[b_index]
                t_end = t_start + act_s
                if act_s == 0:
                    continue
                for n_index in range(N):
                    new_tensor[b_index, n_index, 0:act_s, :] = tensor[
                        t_start:t_end, n_index, :
                    ]
                t_start += act_s
            return new_tensor, [B, N, S, D]
        elif layout == "TN":
            T = shape[0]
            N = shape[1]
            D = 1
            B = len(act_seq)
            S = max(act_seq)
            new_tensor = torch.zeros((B, N, S), dtype=tensor.dtype)
            t_start = 0
            for b_index in range(B):
                act_s = act_seq[b_index]
                t_end = t_start + act_s
                if act_s == 0:
                    continue
                for n_index in range(N):
                    new_tensor[b_index, n_index, 0:act_s] = tensor[
                        t_start:t_end, n_index
                    ]
                t_start += act_s
            return new_tensor, [B, N, S]
        else:
            return tensor, shape

    def trans_tnd_actseq(self, list):
        list_len = len(list)
        if list_len == 0:
            raise ValueError("cu_seqlens is required for TND layout")
        list_new = []
        list_new.append(list[0])
        for i in range(list_len - 1):
            new_item = list[i + 1] - list[i]
            if new_item >= 0:
                list_new.append(new_item)
            else:
                raise ValueError(
                    f"cu_seqlens must be nondecreasing for TND layout, got {list}"
                )
        return list_new

    def cal_atten_per_batch_fp16(self, b_idx):
        return self._cal_atten_per_batch_float(b_idx)

    def cal_atten_per_batch_bf16(self, b_idx):
        return self._cal_atten_per_batch_float(b_idx)

    def _cal_atten_per_batch_float(self, b_idx):
        cur_q = self.cur_q
        cur_k = self.cur_k
        cur_w = self.cur_wt.to(dtype=torch.float32)
        sparse_count = self.topk
        sparse_mode = self.mask_mode
        cmp_ratio = self.cmp_ratio
        normal_950 = (
            self.k_head_num == 1
            and self.head_dim == 128
            and cur_k.shape[-2] > 0
            and _is_ascend950()
        )
        query = cur_q.to(dtype=torch.float32).squeeze(0)
        key = cur_k.to(dtype=torch.float32).permute(0, 1, 3, 2).squeeze(0)
        qk_bmm_res = torch.bmm(query, key)
        if normal_950:
            q_abs, k_abs = query.abs(), key[0].abs()
            product_max = q_abs.amax(dim=(0, 2)).double() * k_abs.amax().double()
            q_min = q_abs.masked_fill(q_abs == 0, torch.inf).amin(dim=(0, 2))
            k_min = k_abs.masked_fill(k_abs == 0, torch.inf).amin()
            product_min = q_min.double() * k_min.double()
            # Screen for overflow, flushed subnormals and small terms near the alignment cutoff.
            fp32 = torch.finfo(torch.float32)
            cube_risk = (
                ~torch.isfinite(product_max)
                | (product_max * self.head_dim > fp32.max)
                | (product_min < fp32.tiny)
            )
            # A wide input range matters here only when the dot product nearly cancels.
            alignment_gap = 22 if cur_q.dtype == torch.float16 else 26
            near_zero = (
                qk_bmm_res.abs()
                <= (product_max * 2**-alignment_gap).float()[None, :, None]
            )
            alignment_risk = (product_max >= product_min * 2**alignment_gap)[
                None, :, None
            ] & near_zero
            # The row bounds can combine extrema from different head/key pairs.
            # Confirm the spread against the products of each candidate dot.
            alignment_risk &= ~cube_risk[None, :, None]
            for candidates in alignment_risk.nonzero().split(512):
                h, q_idx, k_idx = candidates.unbind(dim=1)
                products = (query[h, q_idx].double() * key[h, :, k_idx].double()).abs()
                largest = products.amax(dim=1)
                smallest = products.masked_fill(products == 0, torch.inf).amin(dim=1)
                alignment_risk[h, q_idx, k_idx] = largest >= smallest * 2**alignment_gap
            cube_risk = cube_risk[None, :, None] | alignment_risk
            cube_rows = cube_risk.any(dim=(0, 2))
            if cube_rows.any():
                cube_result = _cube_bmm_950(query[:, cube_rows], key)
                qk_bmm_res[:, cube_rows] = torch.where(
                    cube_risk[:, cube_rows], cube_result, qk_bmm_res[:, cube_rows]
                )
        qk_bmm_res = qk_bmm_res.unsqueeze(0)
        qk_relu_out = (qk_bmm_res.to(dtype=torch.float32)).clamp_min(0.0)
        weights = cur_w.permute(0, 2, 3, 1).to(dtype=torch.float32).squeeze(0)
        scores = qk_relu_out.permute(0, 2, 1, 3).to(dtype=torch.float32).squeeze(0)
        brc_vmul = torch.bmm(weights, scores)
        if normal_950:
            w_abs = weights.abs().squeeze(1)
            w_max = w_abs.amax(dim=1).double()
            w_min = w_abs.masked_fill(w_abs == 0, torch.inf).amin(dim=1).double()
            weighted_bound = w_max * scores.amax(dim=(1, 2)).double()
            contribution_max = w_abs.double() * scores.amax(dim=2).double()
            largest_contribution = contribution_max.amax(dim=1)
            smallest_contribution = contribution_max.masked_fill(
                contribution_max == 0, torch.inf
            ).amin(dim=1)
            mixed_signs = (weights > 0).any(dim=(1, 2)) & (weights < 0).any(dim=(1, 2))
            # A small term can round away before opposite-signed heads cancel.
            weight_risk = (
                ~torch.isfinite(weighted_bound)
                | (weighted_bound * self.group_size > torch.finfo(torch.float32).max)
                | (
                    mixed_signs
                    & (
                        (w_max >= w_min * 2**24)
                        | (largest_contribution >= smallest_contribution * 2**24)
                    )
                )
            )
            if weight_risk.any():
                brc_vmul[weight_risk] = _weighted_sum_950(
                    weights,
                    scores,
                    sparse_count,
                    unpaired_rows=getattr(self, "_reference_unpaired_rows", None),
                )[weight_risk]
        brc_vmul = brc_vmul.unsqueeze(0)
        temp_b, temp_s1, temp_n1, temp_s2 = brc_vmul.shape
        temp_g = self.group_size
        temp_n2 = self.k_head_num
        temp_b_idx = self.cur_b_idx
        actual_selected_count = min(temp_s2, sparse_count)
        reduce_sum = brc_vmul.reshape(temp_b, temp_n2, temp_s1, temp_s2)

        if sparse_mode == 3:
            cur_m = self.cur_m
            cur_m_broadcasted = cur_m.reshape(1, 1, temp_s1, temp_s2)
            cur_m_broadcasted = torch.broadcast_to(
                cur_m_broadcasted, (1, temp_n2, temp_s1, temp_s2)
            )
            # 根据布尔矩阵置-inf
            reduce_sum[cur_m_broadcasted.to(dtype=torch.bool)] = -torch.inf

        to_be_sort_ele = reduce_sum.clone()
        to_be_sort_ele = to_be_sort_ele.to(torch.float32)
        # INF/NAN 用例：NaN 转化为 canonical 正 NaN，对齐 NPU 排序语义
        to_be_sort_ele = canonicalize_nan_f32(to_be_sort_ele)
        # 稳定排序
        b_sorted_indices = torch.full(to_be_sort_ele.shape, -1, dtype=torch.int32)
        if sparse_mode == 3:
            for i in range(temp_s1):
                row_mask = cur_m_broadcasted[0, 0, i, :].to(dtype=torch.bool)
                true_indices = torch.where(~row_mask)[0]
                row_ele = to_be_sort_ele[0, 0, i, true_indices]
                # 按 NPU sortable key稳定降序排序
                order = torch.from_numpy(stable_desc_order_by_key(row_ele.numpy()))
                b_sorted_indices[0, 0, i, true_indices] = true_indices[order].to(
                    torch.int32
                )
        else:
            for i in range(temp_s1):
                row_ele = to_be_sort_ele[0, 0, i, :]
                order = topk_order_by_key(row_ele.numpy(), actual_selected_count)
                b_sorted_indices[0, 0, i, :actual_selected_count] = torch.from_numpy(
                    order
                ).to(torch.int32)
        topk_indices = b_sorted_indices[..., :actual_selected_count]
        return topk_indices, to_be_sort_ele

    def trans_bnsd_to_layout(self, tensor, shape, layout, act_q=None):
        # 此时的输出D轴是K轴
        if layout == "BSH":
            output = tensor.permute(0, 2, 1, 3).contiguous().view(shape)
            return output
        elif layout == "BSND":
            output = tensor.permute(0, 2, 1, 3).contiguous()
            return output
        elif layout in ["BSND_NBSD", "BNSD_NBSD", "BSH_NBSD"]:
            output = tensor.permute(1, 0, 2, 3).contiguous()
            return output
        elif layout in ["TND", "TND_NTD"]:
            T = sum(act_q)
            B = tensor.shape[0]
            N = tensor.shape[1]
            D = tensor.shape[3]
            output = torch.full(size=(T, N, D), fill_value=-1, dtype=tensor.dtype)
            t_start = 0
            for b_index in range(B):
                act_s = act_q[b_index]
                t_end = t_start + act_s
                if act_s == 0:
                    continue
                for n_index in range(N):
                    output[t_start:t_end, n_index, :] = tensor[
                        b_index, n_index, :act_s, :
                    ]
                t_start += act_s
            if layout == "TND_NTD":
                output = output.permute(1, 0, 2).contiguous()
            return output
        else:
            return tensor

    def broadcast_n_axis(self, n1, n2, temp_tensor, input_dtype):
        g = n1 // n2
        temp_shape = temp_tensor.shape
        B = temp_shape[0]
        S = temp_shape[2]
        D = temp_shape[3]
        modify_tensor = torch.zeros([B, n1, S, D], dtype=temp_tensor.dtype)
        for i in range(n1):
            j = i // g
            modify_tensor[:, i : i + 1, :, :] = temp_tensor[:, j : j + 1, :, :]
        return modify_tensor, modify_tensor.shape

    def create_mask(self, m_shape, act_k, S1, residual):
        atten_masks = torch.zeros(tuple(m_shape), dtype=torch.uint8)
        cmp_ratio = self.cmp_ratio
        tmp_pos_orig = act_k * cmp_ratio + residual - S1

        for i in range(S1):
            if ((tmp_pos_orig + i + 1) / cmp_ratio) < 0:
                atten_masks[i, :] = 1
            else:
                atten_masks[i, math.floor((tmp_pos_orig + i + 1) / cmp_ratio) :] = 1
        return atten_masks

    def create_mask_right_down(
        self, m_shape, actualSeqLengthsQ, actualSeqLengthsK, cmpResidualK, batch
    ):
        mask_s_q = m_shape[0]
        mask_s_kv = m_shape[1]
        cmp_ratio = self.cmp_ratio
        next_tokens_list = []
        re_mask_batch = []
        pre_tokens = 214748647
        for i in range(batch):
            if len(actualSeqLengthsQ) == 0:
                S1 = mask_s_q
            else:
                S1 = actualSeqLengthsQ[i]

            if len(actualSeqLengthsK) == 0:
                S2 = mask_s_kv
            else:
                S2 = math.floor(actualSeqLengthsK[i])
            next_tokens = S2 - S1
            next_tokens_list.append(next_tokens)
            act_k = actualSeqLengthsK[i]
            residual = cmpResidualK[i] if cmpResidualK is not None else 0
            atten_masks = self.create_mask(m_shape, act_k, S1, residual)
            re_mask_batch.append(np.array(atten_masks, dtype=np.bool_))
        re_mask_np = np.array(re_mask_batch, dtype=np.bool_)
        cpu_mask = torch.from_numpy(re_mask_np)
        return cpu_mask, next_tokens_list

    def forward(
        self,
        query,
        key,
        weights,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        cmp_residual_k,
        block_table,
        output_idx_offset,
    ):
        print("Running on CPU...")

        # 参数的初始化
        batch_size = self.batch_size
        q_seq = self.q_seq
        k_seq = self.k_seq
        layout_query = self.layout_query
        layout_key = self.layout_key
        topk = self.topk
        sparse_mode = self.mask_mode
        out_shape = self.out_shape
        q_shape = self.q_shape
        head_dim = self.head_dim
        q_head_num = self.q_head_num
        k_head_num = self.k_head_num
        q_t_size = self.q_t_size
        k_t_size = self.k_t_size
        block_size = self.block_size
        block_num = self.block_num
        q_dtype = self.qk_dtype
        k_dtype = self.qk_dtype
        w_shape = self.w_shape
        cmp_ratio = self.cmp_ratio
        return_value = self.return_value

        if layout_query == "TND":
            self.cu_seqlens_q = self.trans_tnd_actseq(cu_seqlens_q[1:])
            actualSeqLengths_q = self.cu_seqlens_q
            if seqused_q is not None:
                self.seqused_q = seqused_q
                self.has_seqused_q = True
                actualSeqLengths_q = self.seqused_q
        elif layout_query == "BSND":
            if seqused_q is not None:
                self.seqused_q = seqused_q
                actual_seq_lengths_query = seqused_q
                self.has_seqused_q = True
            else:
                actual_seq_lengths_query = torch.tensor(
                    np.random.uniform(q_seq, q_seq, batch_size)
                ).to(torch.int32)
            actualSeqLengths_q = actual_seq_lengths_query

        if layout_key == "TND":
            self.cu_seqlens_k = self.trans_tnd_actseq(cu_seqlens_k[1:])
            actualSeqLengths_k = self.cu_seqlens_k
            k_shape = self.k_shape
            if seqused_k is not None:
                self.seqused_k = seqused_k
                self.has_seqused_k = True
                actualSeqLengths_k = self.seqused_k
        elif layout_key == "BSND":
            if seqused_k is not None:
                self.seqused_k = seqused_k
                actual_seq_lengths_key = seqused_k
                self.has_seqused_k = True
            else:
                actual_seq_lengths_key = torch.tensor(
                    np.random.uniform(k_seq, k_seq, batch_size)
                ).to(torch.int32)
            actualSeqLengths_k = actual_seq_lengths_key
            k_shape = self.k_shape

        elif layout_key == "PA_BBND":
            self.actual_seq_lengths_key = seqused_k
            actualSeqLengths_k = self.actual_seq_lengths_key
            k_max_s2 = math.floor(max(actualSeqLengths_k))
            k_shape = [batch_size, k_head_num, k_max_s2, head_dim]
        query = query.cpu()
        key = key.cpu()
        weights = weights.cpu()
        if output_idx_offset is not None:
            output_idx_offset = output_idx_offset.cpu()
        # 将输入转化为BNSD
        ## BSND / TND -> BNSD
        if self.layout_query == "TND":
            q_bnsd_tensor, q_bnsd_shape = self.trans_shape_to_bnsd(
                query, q_shape, layout_query, q_head_num, self.cu_seqlens_q
            )
        else:
            q_bnsd_tensor, q_bnsd_shape = self.trans_shape_to_bnsd(
                query, q_shape, layout_query, q_head_num, actualSeqLengths_q
            )

        ## BSND/TND/ -> BNSD
        if self.layout_key == "TND":
            k_bnsd_tensor, k_bnsd_shape = self.trans_shape_to_bnsd(
                key, k_shape, layout_key, k_head_num, self.cu_seqlens_k
            )
        else:
            k_bnsd_tensor, k_bnsd_shape = self.trans_shape_to_bnsd(
                key, k_shape, layout_key, k_head_num, actualSeqLengths_k
            )

        ## BSN1 -> BNS1   TN1 -> BNS1
        is_weights = True
        if self.layout_query == "TND":
            wt_bnsd_tensor, wt_bnsd_shape = self.trans_shape_to_bnsd(
                weights,
                w_shape,
                layout_query,
                q_head_num,
                self.cu_seqlens_q,
                is_weights,
            )
        else:
            wt_bnsd_tensor, wt_bnsd_shape = self.trans_shape_to_bnsd(
                weights,
                w_shape,
                layout_query,
                q_head_num,
                actualSeqLengths_q,
                is_weights,
            )

        # 将 k n2轴 广播为 n1
        if q_head_num != k_head_num:
            k_bnsd_tensor, k_bnsd_shape = self.broadcast_n_axis(
                q_head_num, k_head_num, k_bnsd_tensor, k_dtype
            )
        self.q_bnsd_tensor = q_bnsd_tensor
        self.q_bnsd_shape = q_bnsd_shape
        self.k_bnsd_tensor = k_bnsd_tensor
        self.k_bnsd_shape = k_bnsd_shape
        self.wt_bnsd_tensor = wt_bnsd_tensor
        self.wt_bnsd_shape = wt_bnsd_shape
        # 生成mask, sparse_mode=3时使能
        m_shape_std = [q_bnsd_shape[2], k_bnsd_shape[2]]  # m_shape应该是[s1,s2]
        batch = q_bnsd_shape[0]
        m_tensor = []
        if sparse_mode == 3:
            m_tensor, next_tokens_list = self.create_mask_right_down(
                m_shape_std,
                actualSeqLengths_q,
                actualSeqLengths_k,
                cmp_residual_k,
                batch,
            )
        elif sparse_mode == 0:
            pass
        else:
            raise ValueError("unsupported sparse_mode!")
        self.m_tensor = m_tensor
        y, y_value, y_value_np = self.cal_atten_bnsd(output_idx_offset)
        sparse_value = torch.from_numpy(y_value_np)

        # TND & PA 需要传入out_shape为BNSD
        out_shape_bnsd = copy.deepcopy(self.q_bnsd_shape)
        out_shape_bnsd[1] = k_head_num
        out_shape_bnsd[-1] = topk
        if self.layout_query == "TND":
            y = self.trans_bnsd_to_layout(
                y, out_shape_bnsd, layout_query, self.cu_seqlens_q
            )
            if return_value:
                sparse_value = self.trans_bnsd_to_layout(
                    sparse_value, out_shape_bnsd, layout_query, self.cu_seqlens_q
                )
        else:
            y = self.trans_bnsd_to_layout(y, out_shape_bnsd, layout_query, q_seq)
            if return_value:
                sparse_value = self.trans_bnsd_to_layout(
                    sparse_value, out_shape_bnsd, layout_query, q_seq
                )

        return y, y_value, sparse_value


def trans_prefix_actseq(self, list):
    list_len = len(list)
    if list_len == 0:
        raise ValueError("act_seq is required for paged attention")
    list_new = []
    list_new.append(list[0])
    for i in range(list_len - 1):
        new_item = list[i + 1] - list[i]
        if new_item >= 0:
            list_new.append(new_item)
        else:
            raise ValueError(
                f"act_seq must be nondecreasing for paged attention, got {list}"
            )
    return list_new


def liv2_output_single(
    params,
    is_batch=False,
    split_s1=DEFAULT_SPLIT_S1,
    s1size=DEFAULT_S1SIZE,
    generate_golden=True,
    force_discontiguous_key=False,
):
    if is_batch:
        params = normalize_liv2_params(params)
    (
        batch_size,
        q_seq,
        k_seq,
        q_t_size,
        k_t_size,
        q_head_num,
        k_head_num,
        head_dim,
        block_size,
        block_num,
        qk_dtype,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        cmp_residual_k,
        output_idx_offset,
        layout_query,
        layout_key,
        topk,
        mask_mode,
        query_datarange,
        key_datarange,
        weights_datarange,
        cmp_ratio,
        return_value,
        max_seqlen_q,
    ) = params

    if is_batch:
        if qk_dtype == "FP16" or qk_dtype == torch.float16:
            qk_dtype = torch.float16
        else:
            qk_dtype = torch.bfloat16

        if cu_seqlens_q is not None and isinstance(cu_seqlens_q, str):
            cu_seqlens_q = ast.literal_eval(cu_seqlens_q)
        if cu_seqlens_k is not None and isinstance(cu_seqlens_k, str):
            cu_seqlens_k = ast.literal_eval(cu_seqlens_k)
        if seqused_q is not None and isinstance(seqused_q, str):
            seqused_q = ast.literal_eval(seqused_q)
        if seqused_k is not None and isinstance(seqused_k, str):
            seqused_k = ast.literal_eval(seqused_k)
        if cmp_residual_k is not None and isinstance(cmp_residual_k, str):
            cmp_residual_k = ast.literal_eval(cmp_residual_k)
        if query_datarange is not None and isinstance(query_datarange, str):
            query_datarange = extended_literal_val(query_datarange)
        if key_datarange is not None and isinstance(key_datarange, str):
            key_datarange = extended_literal_val(key_datarange)
        if weights_datarange is not None and isinstance(weights_datarange, str):
            weights_datarange = extended_literal_val(weights_datarange)
        if output_idx_offset is not None and isinstance(output_idx_offset, str):
            output_idx_offset = ast.literal_eval(output_idx_offset)
            output_idx_offset = [int(x) for x in output_idx_offset]
            if layout_query == "TND":
                output_idx_offset_size = q_t_size * 1
            else:
                output_idx_offset_size = batch_size * q_seq * 1
            output_idx_offset = [
                [
                    random.randint(output_idx_offset[0], output_idx_offset[1])
                    for _ in range(output_idx_offset_size)
                ]
                for _ in range(1)
            ]

    # ======================== 核心推导：从 cu_seqlens / seqused 推导个体长度 ========================
    # 辅助函数：从前缀和 cu_seqlens [B+1] 推导个体长度 [B]
    def _cu_seqlens_to_lengths(cu_list):
        return [cu_list[i + 1] - cu_list[i] for i in range(len(cu_list) - 1)]

    # Q 侧个体长度（CPU golden 用）
    if layout_query == "TND":
        # TND: 必传 cu_seqlens_q，从差分推导个体长度
        assert cu_seqlens_q is not None, "TND layout requires cu_seqlens_q"
        lengths_q_list = _cu_seqlens_to_lengths(cu_seqlens_q)
    else:
        # BSND: 从 seqused_q 获取，若 None 则用 q_seq 填满
        if seqused_q is not None:
            lengths_q_list = list(seqused_q)
        else:
            lengths_q_list = [q_seq] * batch_size

    # K 侧个体长度（CPU golden 用）
    if layout_key == "TND":
        # TND: 必传 cu_seqlens_k，从差分推导个体长度
        assert cu_seqlens_k is not None, "TND layout requires cu_seqlens_k"
        lengths_k_list = _cu_seqlens_to_lengths(cu_seqlens_k)
    elif layout_key == "PA_BBND":
        # PA_BBND: 从 seqused_k 获取
        assert seqused_k is not None, f"{layout_key} layout requires seqused_k"
        lengths_k_list = list(seqused_k)
    else:
        # BSND: 从 seqused_k 获取，若 None 则用 q_seq 填满
        if seqused_k is not None:
            lengths_k_list = list(seqused_k)
        else:
            lengths_k_list = [k_seq] * batch_size

    # ======================== 构造 NPU 输入 tensor ========================
    # cu_seqlens tensor（仅 TND 传入）
    if layout_query == "TND":
        cu_seqlens_query = torch.tensor(cu_seqlens_q).to(torch.int32)
    else:
        cu_seqlens_query = None

    if layout_key == "TND":
        cu_seqlens_key = torch.tensor(cu_seqlens_k).to(torch.int32)
    else:
        cu_seqlens_key = None

    # seqused tensor
    if seqused_q is not None:
        seqused_q_tensor = torch.tensor(seqused_q).to(torch.int32)
    else:
        seqused_q_tensor = None
    if seqused_k is not None:
        seqused_k_tensor = torch.tensor(seqused_k).to(torch.int32)
    else:
        seqused_k_tensor = None

    # ======================== CPU golden forward 用的 actual_seq ========================
    # TND:     actual_seq 是前缀和格式，即 cu_seqlens[1:]（去掉首位 0）
    #          golden.forward 内部会 trans_tnd_actseq 差分为个体长度
    # BSND/PA: actual_seq 是个体长度，即 seqused
    # （actual_seq始终传入，CPU golden 也需要）
    if layout_query == "TND":
        actual_seq_lengths_query = torch.tensor(cu_seqlens_q[1:]).to(torch.int32)
    else:
        actual_seq_lengths_query = torch.tensor(lengths_q_list).to(torch.int32)

    if layout_key == "TND":
        actual_seq_lengths_key = torch.tensor(cu_seqlens_k[1:]).to(torch.int32)
    else:
        actual_seq_lengths_key = torch.tensor(lengths_k_list).to(torch.int32)

    # PA_BBND key 构造用的 act_seq_k 列表
    act_seq_k = lengths_k_list

    # 检查 cmp_residual_k 参数
    if (mask_mode == 0 or cmp_ratio == 1) and cmp_residual_k is not None:
        print(
            f"Warning: mask_mode={mask_mode} or cmp_ratio={cmp_ratio}, "
            f"cmp_residual_k={cmp_residual_k}, should be None"
        )
        print("Hint: set cmp_residual_k to None when mask_mode==0 or cmp_ratio==1")

    # cmp_residual_k for CPU golden (always a list with zeros when cmp_ratio==1 or mask_mode==0)
    if cmp_ratio == 1 or mask_mode == 0:
        cmp_residual_k_for_cpu = [0] * batch_size
    else:
        cmp_residual_k_for_cpu = list(cmp_residual_k)

    # cmp_residual_k for NPU (None when cmp_ratio==1 or mask_mode==0, tensor otherwise)
    if cmp_ratio == 1 or mask_mode == 0:
        cmp_residual_k_for_npu = None
    else:
        cmp_residual_k_for_npu = torch.tensor(cmp_residual_k).to(torch.int32)

    if cu_seqlens_q is not None:
        cu_seqlens_q = torch.tensor(cu_seqlens_q).to(torch.int32)
    if cu_seqlens_k is not None:
        cu_seqlens_k = torch.tensor(cu_seqlens_k).to(torch.int32)
    if seqused_q is not None:
        seqused_q = torch.tensor(seqused_q).to(torch.int32)
    if seqused_k is not None:
        seqused_k = torch.tensor(seqused_k).to(torch.int32)
    if cmp_residual_k is not None:
        cmp_residual_k = torch.tensor(cmp_residual_k).to(torch.int32)

    test_liv2 = GeneralizedLIV2(
        batch_size,
        q_seq,
        k_seq,
        q_t_size,
        k_t_size,
        q_head_num,
        k_head_num,
        head_dim,
        block_size,
        block_num,
        qk_dtype,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        cmp_residual_k,
        layout_query,
        layout_key,
        topk,
        max_seqlen_q,
        mask_mode,
        cmp_ratio,
        return_value,
        split_s1=split_s1,
        s1size=s1size,
    )

    if layout_query == "BSND":
        query = torch.tensor(
            sample_datarange(
                query_datarange[0],
                query_datarange[1],
                (batch_size, q_seq, q_head_num, head_dim),
            )
        ).to(qk_dtype)
        weights = torch.tensor(
            sample_datarange(
                weights_datarange[0],
                weights_datarange[1],
                (batch_size, q_seq, q_head_num),
            )
        ).to(torch.float32)
        if output_idx_offset is not None:
            output_idx_offset = (
                torch.tensor(output_idx_offset)
                .reshape(batch_size, q_seq, 1)
                .to(torch.int32)
            )
    elif layout_query == "TND":
        query = torch.tensor(
            sample_datarange(
                query_datarange[0], query_datarange[1], (q_t_size, q_head_num, head_dim)
            )
        ).to(qk_dtype)
        weights = torch.tensor(
            sample_datarange(
                weights_datarange[0], weights_datarange[1], (q_t_size, q_head_num)
            )
        ).to(torch.float32)
        if output_idx_offset is not None:
            output_idx_offset = (
                torch.tensor(output_idx_offset).reshape(q_t_size, 1).to(torch.int32)
            )
    blockFusion = None
    cpu_key = None
    cpu_block_table = None
    if layout_key == "BSND":
        key = torch.tensor(
            sample_datarange(
                key_datarange[0],
                key_datarange[1],
                (batch_size, k_seq, k_head_num, head_dim),
            )
        ).to(qk_dtype)
        block_table = None
        cpu_key = key
        if generate_golden:
            cpu_result, topk_value, cpu_topk_value = test_liv2.forward(
                query,
                key,
                weights,
                cu_seqlens_q,
                cu_seqlens_k,
                seqused_q,
                seqused_k,
                cmp_residual_k,
                block_table,
                output_idx_offset,
            )
        else:
            cpu_result, topk_value, cpu_topk_value = None, None, None

    elif layout_key == "TND":
        key = torch.tensor(
            sample_datarange(
                key_datarange[0], key_datarange[1], (k_t_size, k_head_num, head_dim)
            )
        ).to(qk_dtype)
        block_table = None
        cpu_key = key
        if generate_golden:
            cpu_result, topk_value, cpu_topk_value = test_liv2.forward(
                query,
                key,
                weights,
                cu_seqlens_q,
                cu_seqlens_k,
                seqused_q,
                seqused_k,
                cmp_residual_k,
                block_table,
                output_idx_offset,
            )
        else:
            cpu_result, topk_value, cpu_topk_value = None, None, None

    elif layout_key == "PA_BBND":
        # 以不同batch中最大seq为标准初始化key(bnsd)
        k_max_s2 = math.floor(max(seqused_k))
        k_max_block_num_per_batch = math.ceil(
            k_max_s2 / block_size
        )  # 遍历batch得到的最大的block num

        key_bnsd = torch.tensor(
            sample_datarange(
                key_datarange[0],
                key_datarange[1],
                (batch_size, k_head_num, k_max_s2, head_dim),
            )
        ).to(qk_dtype)
        key_block_num_per_batch = []
        key_block_num_sum = 0
        for cur_act_k in seqused_k:
            cur_cmp_act_k = math.floor(cur_act_k)
            cur_key_block_num = math.ceil(cur_cmp_act_k / block_size)
            key_block_num_per_batch.append(cur_key_block_num)
            key_block_num_sum += cur_key_block_num
        if block_num < key_block_num_sum:
            raise ValueError("key actual block num < needed block num")
        # 构建block table
        block_id_list = np.arange(block_num)
        block_id_list = np.random.permutation(block_id_list).astype(np.int32)
        cur_block_id = 0
        block_table = np.full(
            (batch_size, k_max_block_num_per_batch), fill_value=-1, dtype=np.int32
        )
        batch_idx = 0
        for cur_block_id_threshold in key_block_num_per_batch:
            for i_block_id in range(cur_block_id_threshold):
                block_table[batch_idx][i_block_id] = block_id_list[cur_block_id]
                cur_block_id += 1
            batch_idx += 1
        # 构建PA场景的key
        # [batch_size, s2, k_head_num, head_dim] expand to [batch_size, k_max_block_num_per_batch * block_size, k_head_num, head_dim]
        key_expand = torch.zeros(
            (batch_size, k_head_num, k_max_block_num_per_batch * block_size, head_dim),
            dtype=qk_dtype,
        )
        key_expand[:, :, :k_max_s2, :] = key_bnsd
        key = torch.zeros((block_num, block_size, k_head_num, head_dim), dtype=qk_dtype)
        for i_batch in range(batch_size):
            for i_block, cur_block_id in enumerate(block_table[i_batch]):
                block_start_pos = i_block * block_size
                if cur_block_id == -1:
                    continue
                else:
                    for i_n in range(k_head_num):
                        key[cur_block_id, :, i_n, :] = key_expand[
                            i_batch,
                            i_n,
                            block_start_pos : block_start_pos + block_size,
                            :,
                        ]
        properties = torch.npu.get_device_properties() if generate_golden else None
        blockFusion = None
        # PA key 0轴非连续覆盖：950/960/350/910B/910_93 均原生支持非连续key（910b无stride信息时host回退打包布局）
        device_supports_noncontig = properties is not None and any(
            marker in properties.name
            for marker in (
                "Ascend950",
                "Ascend960",
                "Ascend350",
                "Ascend910B",
                "Ascend910_93",
            )
        )
        if DISCONTINUOUS_KEYS and (
            device_supports_noncontig or force_discontiguous_key
        ):
            key_stride = 10  # 0轴非连续增加stride
            bytes_per_token = head_dim + key_stride  # 整个非连续的长度
            blockFusion = torch.zeros(
                (block_num, block_size * k_head_num * bytes_per_token), dtype=qk_dtype
            )
            key_flat = key.view(block_num, block_size * k_head_num * head_dim)
            blockFusion[:, : block_size * k_head_num * head_dim] = key_flat
            blockFusion = blockFusion
            key = blockFusion[:, : block_size * k_head_num * head_dim].view(
                block_num, block_size, k_head_num, head_dim
            )
        if generate_golden:
            cpu_result, topk_value, cpu_topk_value = test_liv2.forward(
                query,
                key_bnsd,
                weights,
                cu_seqlens_q,
                cu_seqlens_k,
                seqused_q,
                seqused_k,
                cmp_residual_k,
                block_table,
                output_idx_offset,
            )
        else:
            cpu_result, topk_value, cpu_topk_value = None, None, None
        # The physical PA cache and the logical BNSD key are both needed later:
        # the former is copied to TTK inputs, while the latter is the exact CPU
        # reference input produced by pytest before block-table indirection.
        cpu_key = key_bnsd
        cpu_block_table = block_table
        block_table = torch.from_numpy(block_table).to(dtype=torch.int32)

    max_seqlen_q_meta = q_seq if layout_query == "BSND" else max_seqlen_q
    if layout_key == "TND":
        if seqused_k is not None:
            max_seqlen_k = max(seqused_k).item()
        else:
            seqlen = []
            for b_idx in range(batch_size):
                seqlen.append(cu_seqlens_k[b_idx + 1] - cu_seqlens_k[b_idx])
            max_seqlen_k = max(seqlen).item()
    elif layout_key == "PA_BBND":
        max_seqlen_k = max(seqused_k).item()
    else:
        max_seqlen_k = k_seq

    if is_batch:
        query = query.to(qk_dtype)
        key = key.to(qk_dtype)
        if blockFusion is not None:
            blockFusion = blockFusion.to(qk_dtype)
        output_tensors = {
            "params": params,
            "cpu_result": cpu_result,
            "topk_value": topk_value,
            "cpu_topk_value": cpu_topk_value,
            "query": query,
            "key": key,
            "cpu_key": cpu_key,
            "weights": weights,
            "output_idx_offset": output_idx_offset,
            "cu_seqlens_q": cu_seqlens_q,
            "cu_seqlens_k": cu_seqlens_k,
            "seqused_q": seqused_q,
            "seqused_k": seqused_k,
            "cmp_residual_k_for_npu": cmp_residual_k_for_npu,
            "block_table": block_table,
            "cpu_block_table": cpu_block_table,
            "max_seqlen_q_meta": max_seqlen_q_meta,
            "max_seqlen_k_meta": max_seqlen_k,
            "layout_query": layout_query,
            "layout_key": layout_key,
            "cmp_ratio": cmp_ratio,
            "max_seqlen_q": max_seqlen_q,
            "topk": topk,
            "mask_mode": mask_mode,
            "blockFusion": blockFusion,
            "split_s1": split_s1,
            "s1size": s1size,
        }
        return output_tensors
    else:
        metadata = lightning_indexer_metadata(
            num_heads_q=q_head_num,
            num_heads_k=k_head_num,
            head_dim=head_dim,
            topk=topk,
            cu_seqlens_q=cu_seqlens_q.npu() if cu_seqlens_q is not None else None,
            cu_seqlens_k=cu_seqlens_k.npu() if cu_seqlens_k is not None else None,
            seqused_q=seqused_q.npu() if seqused_q is not None else None,
            seqused_k=seqused_k.npu() if seqused_k is not None else None,
            cmp_residual_k=cmp_residual_k.npu() if cmp_residual_k is not None else None,
            batch_size=batch_size,
            max_seqlen_q=max_seqlen_q_meta,
            max_seqlen_k=max_seqlen_k,
            layout_q=layout_query,
            layout_k=layout_key,
            mask_mode=mask_mode,
            cmp_ratio=cmp_ratio,
        )
        # kv_cache 0轴非连续：将key和key_dequant_scale融合到blockFusion (ref v1 commit keyStride0)
        if blockFusion is not None:
            blockFusion = blockFusion.npu()
            key = blockFusion[:, : block_size * k_head_num * head_dim].view(
                block_num, block_size, k_head_num, head_dim
            )
            if block_num > 1:
                assert key.stride(0) > block_size * k_head_num * head_dim, (
                    "PA key must have a padded stride on axis 0"
                )
        else:
            key = key.npu()
        npu_result, npu_topk_value = lightning_indexer(
            query.npu(),
            key.npu(),
            weights.npu(),
            cu_seqlens_q=cu_seqlens_q.npu() if cu_seqlens_q is not None else None,
            cu_seqlens_k=cu_seqlens_k.npu() if cu_seqlens_k is not None else None,
            seqused_q=seqused_q.npu() if seqused_q is not None else None,
            seqused_k=seqused_k.npu() if seqused_k is not None else None,
            cmp_residual_k=cmp_residual_k.npu() if cmp_residual_k is not None else None,
            block_table=block_table.npu() if block_table is not None else None,
            output_idx_offset=output_idx_offset.npu()
            if output_idx_offset is not None
            else None,
            metadata=metadata.npu(),
            topk=topk,
            max_seqlen_q=max_seqlen_q,
            layout_q=layout_query,
            layout_k=layout_key,
            mask_mode=mask_mode,
            cmp_ratio=cmp_ratio,
            return_value=return_value,
        )
        torch.npu.synchronize()
        return cpu_result, npu_result, topk_value, cpu_topk_value, npu_topk_value


def build_liv2_metadata_input(params, tensor_dict):
    """Return the canonical metadata arguments produced by the pytest case."""
    return {
        "num_heads_q": int(params[5]),
        "num_heads_k": int(params[6]),
        "head_dim": int(params[7]),
        "topk": int(tensor_dict["topk"]),
        "cu_seqlens_q": tensor_dict["cu_seqlens_q"],
        "cu_seqlens_k": tensor_dict["cu_seqlens_k"],
        "seqused_q": tensor_dict["seqused_q"],
        "seqused_k": tensor_dict["seqused_k"],
        "cmp_residual_k": tensor_dict["cmp_residual_k_for_npu"],
        "batch_size": int(params[0]),
        "max_seqlen_q": int(tensor_dict["max_seqlen_q_meta"]),
        "max_seqlen_k": int(tensor_dict["max_seqlen_k_meta"]),
        "layout_q": tensor_dict["layout_query"],
        "layout_k": tensor_dict["layout_key"],
        "mask_mode": int(tensor_dict["mask_mode"]),
        "cmp_ratio": int(tensor_dict["cmp_ratio"]),
    }


def generate_liv2_test_data(
    params,
    split_s1=DEFAULT_SPLIT_S1,
    s1size=DEFAULT_S1SIZE,
    generate_golden=True,
):
    """Generate LI_V2 inputs and optionally materialize the CPU Golden."""
    data = liv2_output_single(
        params,
        is_batch=True,
        split_s1=split_s1,
        s1size=s1size,
        generate_golden=generate_golden,
    )
    data["metadata_input"] = build_liv2_metadata_input(data["params"], data)
    return data


def generate_cpu_golden(data):
    """Materialize the CPU reference from the input-stage pytest data only."""
    if data.get("cpu_result") is not None:
        return data

    (
        batch_size,
        q_seq,
        k_seq,
        q_t_size,
        k_t_size,
        q_head_num,
        k_head_num,
        head_dim,
        block_size,
        block_num,
        _qk_dtype,
        _cu_seqlens_q,
        _cu_seqlens_k,
        _seqused_q,
        _seqused_k,
        _cmp_residual_k,
        _output_idx_offset,
        layout_query,
        layout_key,
        topk,
        mask_mode,
        _query_datarange,
        _key_datarange,
        _weights_datarange,
        cmp_ratio,
        return_value,
        max_seqlen_q,
    ) = data["params"]

    cpu_key = data.get("cpu_key")
    if cpu_key is None:
        if layout_key == "PA_BBND":
            raise ValueError(
                "LI_V2 PA pytest state lacks cpu_key; regenerate input data before Golden"
            )
        cpu_key = data["key"]
    model = GeneralizedLIV2(
        batch_size,
        q_seq,
        k_seq,
        q_t_size,
        k_t_size,
        q_head_num,
        k_head_num,
        head_dim,
        block_size,
        block_num,
        data["query"].dtype,
        data["cu_seqlens_q"],
        data["cu_seqlens_k"],
        data["seqused_q"],
        data["seqused_k"],
        data["cmp_residual_k_for_npu"],
        layout_query,
        layout_key,
        topk,
        max_seqlen_q,
        mask_mode,
        cmp_ratio,
        return_value,
        split_s1=data.get("split_s1", DEFAULT_SPLIT_S1),
        s1size=data.get("s1size", DEFAULT_S1SIZE),
    )
    cpu_result, topk_value, cpu_topk_value = model.forward(
        data["query"],
        cpu_key,
        data["weights"],
        data["cu_seqlens_q"],
        data["cu_seqlens_k"],
        data["seqused_q"],
        data["seqused_k"],
        data["cmp_residual_k_for_npu"],
        data.get("cpu_block_table"),
        data["output_idx_offset"],
    )
    data["cpu_result"] = cpu_result
    data["topk_value"] = topk_value
    data["cpu_topk_value"] = cpu_topk_value
    return data


# -----------------------------------------------------------------------------------------------------------
# candidate (source / candidate_mode==1) golden + NPU driver
#
# The candidate golden is computed in the fp32 score domain (after w-sum + causal mask, before
# sort) directly from the score matrix that GeneralizedLIV2.forward already returns as
# ``topk_value`` (BNSD [B,N2,S1,S2max], -inf at unreachable positions).  This keeps the
# sparse_indices golden bit-identical (the "two independent accumulators" carrier) and adds the
# block golden non-invasively.
#
# 算子句柄按受控导入模式从 cann_ops_transformer.ops 惰性解析（见 resolve_candidate_op）；
# metadata 构造沿用 liv2_output_single 的 lightning_indexer_metadata 直调方式。
# -----------------------------------------------------------------------------------------------------------

import liv2_candidate_golden as _cand_golden

# Re-export the pure candidate golden helpers: the dependency-light implementation lives in
# liv2_candidate_golden (importable on a pure-CPU host without torch_npu /
# cann_ops_transformer, for the golden self-check), while model tests import them from here.
select_candidate_blocks_ref = _cand_golden.select_candidate_blocks_ref
select_candidate_blocks_torch = _cand_golden.select_candidate_blocks_torch
compute_candidate_golden_bnsd = _cand_golden.compute_candidate_golden_bnsd
derive_compress_lens = _cand_golden.derive_compress_lens
CANDIDATE_TOPK_BLOCKS_OFF = _cand_golden.CANDIDATE_TOPK_BLOCKS_OFF


class CandidateOpUnavailableError(RuntimeError):
    """Raised when the candidate torch op is not registered yet (kernel under development)."""


def compute_candidate_golden(
    score_bnsd,
    candidate_topk_blocks,
    candidate_block_size,
    layout_q,
    cu_seqlens_q=None,
):
    """Build the candidate golden + block-amax matrix in the operator output layout.

    Args:
        score_bnsd: [B,N2,S1,S2max] fp32 score (== ``topk_value`` from GeneralizedLIV2.forward).
        candidate_topk_blocks: K (output width); -1 (off) -> empty (0,) candidate.
        candidate_block_size: candidate block size ([2,64] power of two).
        layout_q: "BSND" or "TND".
        cu_seqlens_q: per-batch q lengths (prefix-sum size B+1, or lengths size B); TND only.

    Returns:
        (cand torch.int32, blk torch.float32) where
          cand: BSND [B,S1,N2,K] / TND [T,N2,K] (off -> shape (0,))
          blk : row-major [total_rows, NBmax] block-amax (pin == +inf), same row order as cand.
    """
    score = (
        score_bnsd.detach().cpu().numpy() if torch.is_tensor(score_bnsd) else score_bnsd
    )
    score = np.asarray(score, dtype=np.float32)
    if candidate_topk_blocks == CANDIDATE_TOPK_BLOCKS_OFF:
        empty = torch.zeros(0, dtype=torch.int32)
        return empty, torch.zeros(0, dtype=torch.float32)
    cand_bnsd, blk_bnsd = _cand_golden.compute_candidate_golden_bnsd(
        score, candidate_topk_blocks, candidate_block_size, return_block_scores=True
    )
    cand = _cand_golden.bnsd_to_output_layout(
        cand_bnsd, layout_q, cu_seqlens_q, fill=-1
    )
    blk = _cand_golden.bnsd_to_output_layout(
        blk_bnsd, layout_q, cu_seqlens_q, fill=_cand_golden.NEG_INF
    )
    return (
        torch.from_numpy(np.ascontiguousarray(cand)).to(torch.int32),
        torch.from_numpy(np.ascontiguousarray(blk)).to(torch.float32),
    )


# Candidate torch op binding name.  candidate（两级 TopK source）能力已融合进
# ``lightning_indexer`` 主入口：传入 candidate_topk_blocks 即返回 4 输出（torch
# overload lightning_indexer.candidate），未传入保持 2 输出（兼容）。
_CANDIDATE_OP_NAMES = ("lightning_indexer",)
# 融合入口的 candidate 开关形参名，用于甄别旧版包（未收录融合改造的构建）
_CANDIDATE_OP_KWARG = "candidate_topk_blocks"


def resolve_candidate_op():
    """Return (callable, name) for the candidate-capable torch op, or (None, None) if unavailable.

    candidate 能力随 ``cann_ops_transformer.ops.lightning_indexer`` 发布（torch_extension/
    __init__ 导出主入口，candidate_topk_blocks 可选参数即开关）。沿用
    ``from cann_ops_transformer.ops import ...`` 的受控导入模式：从 ops 子包惰性解析
    符号并校验签名接受 candidate 参数；旧版包（未收录融合改造，主入口无该形参）解析
    失败返回 (None, None)，caller skips，测试侧不做 torch.ops 探测。
    """
    import inspect

    for name in _CANDIDATE_OP_NAMES:
        try:
            fn = getattr(cann_ops_transformer.ops, name, None)
        except Exception:  # noqa: BLE001 - lazy attr may raise for unregistered op
            fn = None
        if fn is None:
            continue
        try:
            if _CANDIDATE_OP_KWARG not in inspect.signature(fn).parameters:
                continue
        except (TypeError, ValueError):
            continue
        return fn, name
    return None, None


def candidate_ops_unavailable_reason():
    """Skip reason when the candidate torch op is unusable; None when usable.

    与发布包接口可用性（模块级 from cann_ops_transformer.ops import，缺包即 ImportError）
    解耦：candidate 测试套在仅安装未收录 candidate 的旧版主包环境下应可收集并 skip。
    """
    fn, _ = resolve_candidate_op()
    return (
        None
        if fn is not None
        else (
            "candidate torch op unavailable: %s missing in cann_ops_transformer.ops"
            % (list(_CANDIDATE_OP_NAMES),)
        )
    )


def _candidate_to_npu(tensor):
    if tensor is None:
        return None
    if torch.is_tensor(tensor):
        return tensor.npu()
    return torch.as_tensor(tensor).npu()


def _prepare_candidate_npu_args(
    params, data, candidate_topk_blocks, candidate_block_size, return_value=0
):
    """Build the kwargs for the candidate torch op from generate_liv2_test_data() output.

    return_value 已在 candidate 模式放开（∈{0,1}）：rv=1 时 sparse_values 输出位置级 topk
    真实分（shape 与 sparse_indices 相同），与现网 lightning_indexer 入口 rv=1 语义一致。
    """
    qk_dtype = data["query"].dtype
    query = data["query"].to(qk_dtype)
    key = data["key"].to(qk_dtype)
    block_fusion = data.get("blockFusion")
    if block_fusion is not None:
        block_size = int(params[8])
        block_num = int(params[9])
        head_dim = int(params[7])
        k_head_num = int(params[6])
        block_fusion = block_fusion.to(qk_dtype).npu()
        key = block_fusion[:, : block_size * k_head_num * head_dim].view(
            block_num, block_size, k_head_num, head_dim
        )
    else:
        key = key.npu()

    # metadata inputs are CPU tensors in the pytest data dict; the metadata op runs on NPU,
    # so move every tensor argument to npu first (mirrors the eager / acl_graph paths).
    # 构造方式沿用 liv2_output_single：lightning_indexer_metadata 直调（前置算子
    # 在发布包内恒可用）。
    meta_in = {
        mk: (mv.npu() if torch.is_tensor(mv) else mv)
        for mk, mv in data["metadata_input"].items()
    }
    metadata = lightning_indexer_metadata(**meta_in)
    return {
        "q": query.npu(),
        "k": key,
        "w": data["weights"].npu(),
        "topk": int(data["topk"]),
        "cu_seqlens_q": _candidate_to_npu(data.get("cu_seqlens_q")),
        "cu_seqlens_k": _candidate_to_npu(data.get("cu_seqlens_k")),
        "seqused_q": _candidate_to_npu(data.get("seqused_q")),
        "seqused_k": _candidate_to_npu(data.get("seqused_k")),
        "cmp_residual_k": _candidate_to_npu(data.get("cmp_residual_k_for_npu")),
        "block_table": _candidate_to_npu(data.get("block_table")),
        "output_idx_offset": _candidate_to_npu(data.get("output_idx_offset")),
        "metadata": metadata.npu(),
        "max_seqlen_q": int(data["max_seqlen_q"]),
        "layout_q": data["layout_query"],
        "layout_k": data["layout_key"],
        "mask_mode": int(data["mask_mode"]),
        "cmp_ratio": int(data["cmp_ratio"]),
        "return_value": int(return_value),
        "candidate_topk_blocks": int(candidate_topk_blocks),
        "candidate_block_size": int(candidate_block_size),
    }


def liv2_output_candidate_single(
    params,
    candidate_topk_blocks,
    candidate_block_size=8,
    generate_golden=True,
    return_value=0,
):
    """Run the CPU candidate golden and (when available) the NPU candidate op.

    return_value：candidate 模式已放开（∈{0,1}）。rv=1 时 NPU sparse_values 为位置级 topk
    真实分（float32，shape 与 sparse_indices 相同，无效槽 -inf），golden 取
    ``data["cpu_topk_value"]``（params 携带 return_value=1 时由 GeneralizedLIV2 产出）。

    Returns a dict with: cpu_sparse, cpu_candidate, cpu_blk, npu_sparse, npu_sparse_value,
    npu_candidate, npu_candidate_block_length, topk_value(score), op_name.  Raises
    CandidateOpUnavailableError when the candidate torch op is not registered yet (so callers
    can pytest.skip).
    """
    data = generate_liv2_test_data(params, generate_golden=generate_golden)
    score = data["topk_value"]
    layout_q = data["layout_query"]
    cu_seqlens_q = data.get("cu_seqlens_q")

    cpu_candidate, cpu_blk = compute_candidate_golden(
        score, candidate_topk_blocks, candidate_block_size, layout_q, cu_seqlens_q
    )

    op, op_name = resolve_candidate_op()
    if op is None:
        raise CandidateOpUnavailableError(
            "candidate torch op not registered (looked for "
            f"{list(_CANDIDATE_OP_NAMES)}); kernel/op_api still under development"
        )

    run_kwargs = _prepare_candidate_npu_args(
        params, data, candidate_topk_blocks, candidate_block_size, return_value
    )
    q = run_kwargs.pop("q")
    k = run_kwargs.pop("k")
    w = run_kwargs.pop("w")
    topk = run_kwargs.pop("topk")
    outputs = op(q, k, w, topk, **run_kwargs)
    if not isinstance(outputs, (tuple, list)) or len(outputs) != 4:
        raise CandidateOpUnavailableError(
            f"candidate op '{op_name}' returned {type(outputs)} (expected a 4-tuple: "
            "sparse_indices, sparse_values, candidate_block_indices, candidate_block_length)"
        )
    npu_sparse, npu_sparse_value, npu_candidate, npu_cand_len = outputs
    torch.npu.synchronize()

    return {
        "params": params,
        "data": data,
        "op_name": op_name,
        "cpu_sparse": data["cpu_result"],
        "cpu_topk_value": data["cpu_topk_value"],
        "topk_value": score,
        "cpu_candidate": cpu_candidate,
        "cpu_blk": cpu_blk,
        "npu_sparse": npu_sparse,
        "npu_sparse_value": npu_sparse_value,
        "npu_candidate": npu_candidate,
        "npu_candidate_block_length": npu_cand_len,
    }


def liv2_output_candidate_rv_pair(
    params,
    candidate_topk_blocks,
    candidate_block_size=8,
    generate_golden=True,
):
    """Run the candidate op twice (return_value=0 vs 1) on IDENTICAL inputs.

    candidate 模式放开 return_value 后的核心一致性探针：rv 开关不得影响位置级 topk 管线，
    即 rv=1 与 rv=0 的 sparse_indices / candidate_block_indices 须逐位一致；rv=1 的
    sparse_values 为位置级 topk 真实分（golden 由 params[25]=1 驱动的 cpu_topk_value 提供）。

    Returns (data, out_rv0, out_rv1) where each out is the 4-tuple
    (sparse_indices, sparse_values, candidate_block_indices, candidate_block_length).
    Raises CandidateOpUnavailableError when the candidate torch op is not registered.
    """
    data = generate_liv2_test_data(params, generate_golden=generate_golden)
    op, op_name = resolve_candidate_op()
    if op is None:
        raise CandidateOpUnavailableError(
            "candidate torch op not registered (looked for "
            f"{list(_CANDIDATE_OP_NAMES)}); kernel/op_api still under development"
        )
    run_kwargs = _prepare_candidate_npu_args(
        params, data, candidate_topk_blocks, candidate_block_size, return_value=0
    )
    q = run_kwargs.pop("q")
    k = run_kwargs.pop("k")
    w = run_kwargs.pop("w")
    topk = run_kwargs.pop("topk")
    out_rv0 = op(q, k, w, topk, **run_kwargs)
    run_kwargs["return_value"] = 1
    out_rv1 = op(q, k, w, topk, **run_kwargs)
    if (
        not isinstance(out_rv0, (tuple, list))
        or not isinstance(out_rv1, (tuple, list))
        or len(out_rv0) != 4
        or len(out_rv1) != 4
    ):
        raise CandidateOpUnavailableError(
            f"candidate op '{op_name}' did not return 4-tuples "
            "(sparse_indices, sparse_values, candidate_block_indices, candidate_block_length)"
        )
    torch.npu.synchronize()
    return data, out_rv0, out_rv1


def liv2_candidate_host_reject(
    params, candidate_topk_blocks, candidate_block_size, return_value=0
):
    """Assert the host validation rejects an illegal candidate configuration.

    Builds the NPU inputs WITHOUT materializing the CPU golden (generate_golden=False), then
    calls the candidate op expecting it to raise.  Returns (rejected: bool, message: str).
    Raises CandidateOpUnavailableError when the op is not registered yet (caller skips).

    return_value 随调用透传：candidate 模式已放开 rv∈{0,1}（rv=1 为合法组合，不应拒绝）；
    rv=2 的值域拒绝由融合 torch 入口 lightning_indexer 的 candidate 路径 TORCH_CHECK 触发。

    950 拒绝路径探针：在 ascend950（DAV_3510）环境上以 candidate_topk_blocks != -1 调用，
    host 侧 tiling 入口守卫应返回 GRAPH_FAILED（表现为 torch RuntimeError），本探针据此
    断言"950 上启用 candidate 模式被明确拒绝"。
    """
    op, op_name = resolve_candidate_op()
    if op is None:
        raise CandidateOpUnavailableError(
            "candidate torch op not registered (looked for "
            f"{list(_CANDIDATE_OP_NAMES)}); kernel/op_api still under development"
        )
    data = generate_liv2_test_data(params, generate_golden=False)
    run_kwargs = _prepare_candidate_npu_args(
        params, data, candidate_topk_blocks, candidate_block_size, return_value
    )
    q = run_kwargs.pop("q")
    k = run_kwargs.pop("k")
    w = run_kwargs.pop("w")
    topk = run_kwargs.pop("topk")
    try:
        op(q, k, w, topk, **run_kwargs)
        torch.npu.synchronize()
    except Exception as exc:  # noqa: BLE001 - host validation surfaces as a torch RuntimeError
        return True, f"{op_name} rejected as expected: {type(exc).__name__}: {exc}"
    return (
        False,
        f"{op_name} did NOT reject candidate_topk_blocks={candidate_topk_blocks}, "
        f"candidate_block_size={candidate_block_size}, return_value={return_value}",
    )
