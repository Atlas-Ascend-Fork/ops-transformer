#!/usr/bin/python
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

import importlib
import os
import sys
import types

import pytest
import torch

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

try:
    importlib.import_module("torch_npu")
except ImportError:
    # 纯 CPU 环境下安全提供 torch_npu 占位，避免导入 cpu_impl 时阻塞回归
    sys.modules["torch_npu"] = types.ModuleType("torch_npu")

cpu_impl = importlib.import_module("cpu_impl")


@pytest.mark.parametrize(
    "score", [-30.0, -40000.0, -50000.0, torch.finfo(torch.float32).min]
)
def test_forward_diagonal_mask_keeps_only_visible_keys(score):
    q = torch.ones(1, 2, 2, 1)
    k = torch.full_like(q, score)
    v = torch.tensor([[[[0.0], [2.0]], [[3.0], [7.0]]]])
    mask = ~torch.eye(2, dtype=torch.bool)

    out, x_max, x_sum = cpu_impl.forward(q, k, v, None, mask, 1, None, 1.0, 1.0)

    assert torch.equal(out, v)
    assert torch.equal(x_max, torch.full((1, 2, 2, 8), score))
    assert torch.equal(x_sum, torch.ones(1, 2, 2, 8))


@pytest.mark.parametrize("score", [-40000.0, torch.finfo(torch.float32).min])
def test_tforward_normal_distinguishes_fully_masked_and_valid_rows(score):
    # Right-aligned causal attention exposes zero, one and two keys, respectively.
    q = torch.ones(1, 1, 3, 1)
    k = torch.full((1, 1, 2, 1), score)
    v = torch.tensor([[[[2.0], [4.0]]]])

    out, x_max, x_sum = cpu_impl.tforward_normal(
        q, k, v, None, B=1, N1=1, Sq=3, Skv=2, D=1, sparse_mode=3
    )

    limits = torch.finfo(torch.float32)
    assert torch.equal(out.flatten(), torch.tensor([0.0, 2.0, 3.0]))
    expected_max = torch.tensor([limits.min, score, score])
    expected_sum = torch.tensor([limits.max, 1.0, 2.0])
    assert torch.equal(x_max, expected_max.view(1, 1, 3, 1).expand(1, 1, 3, 8))
    assert torch.equal(x_sum, expected_sum.view(1, 1, 3, 1).expand(1, 1, 3, 8))


def test_forward_corrects_fully_masked_rows_per_head():
    q = torch.zeros(1, 2, 2, 1)
    k = torch.zeros_like(q)
    v = torch.tensor([[[[2.0], [4.0]], [[6.0], [8.0]]]])
    # The same query is fully masked in one head and has one visible key in the other.
    mask = torch.tensor(
        [[[[True, True], [False, True]], [[True, False], [True, True]]]]
    )

    out, x_max, x_sum = cpu_impl.forward(
        q, k, v, None, mask, 1, None, 1.0, 1.0, skip_invalid_row=True
    )

    limits = torch.finfo(torch.float32)
    expected_max = torch.tensor([[[limits.min, 0.0], [0.0, limits.min]]])
    expected_sum = torch.tensor([[[limits.max, 1.0], [1.0, limits.max]]])
    assert torch.equal(out, torch.tensor([[[[0.0], [2.0]], [[8.0], [0.0]]]]))
    assert torch.equal(x_max, expected_max.unsqueeze(-1).expand(1, 2, 2, 8))
    assert torch.equal(x_sum, expected_sum.unsqueeze(-1).expand(1, 2, 2, 8))


def test_forward_fully_masked_row_without_invalid_row_correction():
    q = torch.ones(1, 1, 2, 1)
    k = torch.full_like(q, -50000.0)
    v = torch.tensor([[[[0.0], [2.0]]]])
    mask = torch.tensor([[[[1, 1], [1, 0]]]], dtype=torch.uint8)

    out, x_max, x_sum = cpu_impl.forward(q, k, v, None, mask, 1, None, 1.0, 1.0)

    assert torch.equal(out.flatten(), torch.tensor([1.0, 2.0]))
    assert (x_max[:, :, 0] == torch.finfo(torch.float32).min).all()
    assert (x_max[:, :, 1] == -50000.0).all()
    assert (x_sum[:, :, 0] == 2.0).all()
    assert (x_sum[:, :, 1] == 1.0).all()


def test_tforward_tnd_causal_mask_preserves_large_negative_scores():
    q = torch.ones(1, 1, 2, 1)
    k = torch.full_like(q, -50000.0)
    v = torch.tensor([[[[1.0], [5.0]]]])

    out, x_max, x_sum = cpu_impl.tforward_tnd(
        q, k, v, None, N1=1, D=1, actual_seq_qlen=[2], sparse_mode=3
    )

    assert torch.equal(out.flatten(), torch.tensor([1.0, 3.0]))
    assert torch.equal(x_max, torch.full((16,), -50000.0))
    assert torch.equal(x_sum, torch.tensor([1.0, 2.0]).repeat_interleave(8))


@pytest.mark.parametrize(
    "q_ends, kv_ends, prefix, expected, visible_counts",
    [
        ([3], [2], [0], [0, 2, 3], [0, 1, 2]),
        ([3, 6], [2, 4], [0, 1], [0, 2, 3, 6, 6, 7], [0, 1, 2, 1, 1, 2]),
        ([3, 6], [2, 4], [1, 0], [2, 2, 3, 0, 6, 7], [1, 1, 2, 0, 1, 2]),
        ([3, 6], [2, 4], [1, 2], [2, 2, 3, 7, 7, 7], [1, 1, 2, 2, 2, 2]),
        # Only the second sequence has more queries than keys, despite q_ends[-1] < kv_ends[-1].
        ([1, 4], [3, 5], [2, 0], [4, 0, 8, 9], [3, 0, 1, 2]),
    ],
)
def test_tforward_tnd_prefix_per_sequence(
    q_ends, kv_ends, prefix, expected, visible_counts
):
    # Equal logits give the mean of the visible values for each nonempty row.
    q = torch.zeros(1, 1, q_ends[-1], 1)
    k = torch.zeros(1, 1, kv_ends[-1], 1)
    v = torch.arange(1, kv_ends[-1] + 1, dtype=q.dtype).view_as(k) * 2

    out, x_max, x_sum = cpu_impl.tforward_tnd(
        q,
        k,
        v,
        None,
        N1=1,
        D=1,
        actual_seq_qlen=q_ends,
        actual_seq_kvlen=kv_ends,
        sparse_mode=6,
        prefix=prefix,
    )

    counts = torch.tensor(visible_counts, dtype=q.dtype).repeat_interleave(8)
    limits = torch.finfo(q.dtype)
    assert torch.equal(out.flatten(), torch.tensor(expected, dtype=q.dtype))
    assert torch.equal(x_max, torch.where(counts == 0, limits.min, 0.0))
    assert torch.equal(x_sum, torch.where(counts == 0, limits.max, counts))


def test_tforward_tnd_all_empty_kv_tensor():
    n1, n2, d = 2, 1, 4
    q = torch.randn(1, n1, 3, d, dtype=torch.float16)
    k = torch.empty(1, n2, 0, d, dtype=torch.float16)
    v = torch.empty(1, n2, 0, d, dtype=torch.float16)

    out, x_max, x_sum = cpu_impl.tforward_tnd(
        q,
        k,
        v,
        None,
        N1=n1,
        N2=n2,
        D=d,
        actual_seq_qlen=[2, 3],
        actual_seq_kvlen=[0, 0],
    )

    assert out.shape == (1, n1, 3, d)
    assert out.dtype == q.dtype
    assert torch.equal(out, torch.zeros((1, n1, 3, d), dtype=q.dtype))
    assert x_max.shape == (3 * n1 * 8,)
    assert x_sum.shape == (3 * n1 * 8,)
    assert x_max.dtype == torch.float32
    assert x_sum.dtype == torch.float32
    assert torch.equal(x_max, torch.zeros_like(x_max))
    assert torch.equal(x_sum, torch.zeros_like(x_sum))


def test_tforward_tnd_partial_empty_kv_batches():
    torch.manual_seed(42)
    n1, d = 2, 4
    # batch 0: q=2, kv=0; batch 1: q=0, kv=0; batch 2: q=3, kv=2; batch 3: q=2, kv=0
    q = torch.randn(1, n1, 7, d, dtype=torch.float32)
    k = torch.randn(1, n1, 2, d, dtype=torch.float32)
    v = torch.randn(1, n1, 2, d, dtype=torch.float32)

    out, x_max, x_sum = cpu_impl.tforward_tnd(
        q,
        k,
        v,
        None,
        N1=n1,
        D=d,
        actual_seq_qlen=[2, 2, 5, 7],
        actual_seq_kvlen=[0, 0, 2, 2],
    )

    assert out.shape == (1, n1, 7, d)
    assert x_max.shape == (7 * n1 * 8,)
    assert x_sum.shape == (7 * n1 * 8,)

    b0_elems = 2 * n1 * 8
    b2_end_elems = 5 * n1 * 8
    assert torch.equal(out[:, :, :2, :], torch.zeros((1, n1, 2, d), dtype=q.dtype))
    assert torch.equal(x_max[:b0_elems], torch.zeros(b0_elems, dtype=torch.float32))
    assert torch.equal(x_sum[:b0_elems], torch.zeros(b0_elems, dtype=torch.float32))

    assert torch.equal(out[:, :, 5:7, :], torch.zeros((1, n1, 2, d), dtype=q.dtype))
    assert torch.equal(
        x_max[b2_end_elems:], torch.zeros(2 * n1 * 8, dtype=torch.float32)
    )
    assert torch.equal(
        x_sum[b2_end_elems:], torch.zeros(2 * n1 * 8, dtype=torch.float32)
    )

    ref_out, ref_max, ref_sum = cpu_impl.tforward_tnd(
        q[:, :, 2:5, :].contiguous(),
        k,
        v,
        None,
        N1=n1,
        D=d,
        actual_seq_qlen=[3],
        actual_seq_kvlen=[2],
    )
    assert torch.allclose(out[:, :, 2:5, :], ref_out)
    assert torch.allclose(x_max[b0_elems:b2_end_elems], ref_max)
    assert torch.allclose(x_sum[b0_elems:b2_end_elems], ref_sum)


def test_tforward_tnd_nonempty_kv_tensor_with_all_zero_kvlen():
    n1, d = 1, 4
    q = torch.randn(1, n1, 3, d, dtype=torch.float32)
    # K/V Tensor 自身包含 padding 元素非空，但所有 batch 的有效 KV 长度为 0
    k = torch.randn(1, n1, 4, d, dtype=torch.float32)
    v = torch.randn(1, n1, 4, d, dtype=torch.float32)

    out, x_max, x_sum = cpu_impl.tforward_tnd(
        q,
        k,
        v,
        None,
        N1=n1,
        D=d,
        actual_seq_qlen=[1, 3],
        actual_seq_kvlen=[0, 0],
    )

    assert out.shape == (1, n1, 3, d)
    assert torch.equal(out, torch.zeros((1, n1, 3, d), dtype=q.dtype))
    assert x_max.shape == (3 * n1 * 8,)
    assert x_sum.shape == (3 * n1 * 8,)
    assert torch.equal(x_max, torch.zeros_like(x_max))
    assert torch.equal(x_sum, torch.zeros_like(x_sum))
