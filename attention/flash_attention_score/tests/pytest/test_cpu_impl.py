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
