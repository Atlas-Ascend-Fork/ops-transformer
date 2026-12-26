# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compare the arch22 SCFA backward kernel with independent CPU autograd."""

import pytest
import torch

import cann_ops_transformer_custom as ops


def _inputs(dtype, heads, rows, topk, rope, *, compressed=None, residual=0):
    rng = torch.Generator().manual_seed(17908)
    scale = (576 if rope else 512) ** -0.5
    ori_len, cmp_len = rows + 140, compressed or topk + rows
    shapes = [(1, rows, heads), (1, ori_len, 1), (1, cmp_len, 1)]

    def rand(shape):
        return (
            (torch.randn(shape, generator=rng) * 0.5)
            .to(dtype)
            .double()
            .requires_grad_()
        )

    inputs = [rand((*s, 512)) for s in shapes]
    q, ori, cmp = inputs
    if rope:
        inputs.extend(rand((*s, 64)) for s in shapes)
    dy = rand(q.shape).detach()
    visible = ((4 * cmp_len + residual - rows + torch.arange(rows) + 1) // 4).clamp(
        0, min(topk, cmp_len)
    )
    indices = torch.full((rows, topk), -1, dtype=torch.long)
    for i, count in enumerate(visible.tolist()):
        indices[i, :count] = torch.randperm(count, generator=rng)
    window = (
        torch.arange(128)[None, :]
        + (ori_len - rows - 127)
        + torch.arange(rows)[:, None]
    )

    def select(a, b):
        return torch.cat((a[0, window, 0], b[0, indices, 0]), dim=1)

    values = select(ori, cmp)
    logits = q[0] @ values.transpose(-1, -2)
    if rope:
        qr, kr, cr = inputs[3:]
        logits = logits + qr[0] @ select(kr, cr).transpose(-1, -2)
    logits = logits * scale
    logits[..., 128:].masked_fill_(indices[:, None, :] < 0, -torch.inf)
    prob = logits.softmax(-1)
    out = (prob @ values).unsqueeze(0)
    grads = torch.autograd.grad(out, inputs, dy)
    lse = logits.logsumexp(-1)[None, None]
    l1 = prob[..., 128:].mean(1)[None, :, None]

    def device(x):
        return x.detach().to(dtype).npu()

    args = (device(q), device(dy), device(out), lse.detach().float().npu())
    kwargs = dict(
        ori_kv=device(ori),
        cmp_kv=device(cmp),
        cmp_sparse_indices=indices[None, :, None].int().npu(),
        cmp_residual_kv=torch.tensor([residual], dtype=torch.int32).npu(),
        cmp_ratio=4,
        softmax_scale=scale,
    )
    if rope:
        kwargs.update(q_rope=device(qr), ori_k_rope=device(kr), cmp_k_rope=device(cr))
    return args, kwargs, grads, l1.detach()


@pytest.mark.parametrize(
    "dtype,heads,rows,topk,rope",
    [
        (torch.float16, 64, 3, 128, False),
        (torch.float16, 64, 3, 128, True),
        (torch.bfloat16, 96, 4, 512, True),
        (torch.bfloat16, 128, 2, 128, True),
        (torch.float16, 64, 4, 1024, True),
    ],
)
@pytest.mark.parametrize("layout,deterministic", [("BSND", False), ("TND", True)])
def test_scfa(dtype, heads, rows, topk, rope, layout, deterministic):
    args, kwargs, grads, l1 = _inputs(dtype, heads, rows, topk, rope)
    if layout == "TND":
        args = tuple(x.squeeze(0) for x in args)
        grads = tuple(x.squeeze(0) for x in grads)
        l1 = l1.squeeze(0)
        for key, value in kwargs.items():
            if isinstance(value, torch.Tensor) and value.ndim == 4:
                kwargs[key] = value.squeeze(0)
        kwargs.update(layout_q="TND", layout_kv="TND")
        for name, tensor in (
            ("q", args[0]),
            ("ori_kv", kwargs["ori_kv"]),
            ("cmp_kv", kwargs["cmp_kv"]),
        ):
            kwargs["cu_seqlens_" + name] = torch.tensor(
                [0, tensor.size(0)], dtype=torch.int32
            ).npu()

    if rope:
        call = ops.sparse_flash_mla_grad_scfa_rope
    else:
        call = ops.sparse_flash_mla_grad
    if not rope or layout == "TND":
        kwargs.update(
            ori_mask_mode=4, cmp_mask_mode=3, ori_win_left=127, ori_win_right=0
        )
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(deterministic)
        result = call(*args, **kwargs)
        if deterministic:
            repeated = call(*args, **kwargs)
            for actual, other in zip(result, repeated):
                assert torch.equal(actual.cpu(), other.cpu())
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)
    assert len(result) == (9 if rope else 6)
    assert result[3].numel() == result[4].numel() == 0
    for actual, expected in zip(result[:3] + result[6:], grads):
        assert actual.dtype == dtype
        torch.testing.assert_close(
            actual.cpu().float(), expected.float(), atol=0.001, rtol=0.025
        )
    torch.testing.assert_close(result[5].cpu(), l1.float(), atol=0.0001, rtol=0.01)


@pytest.mark.parametrize(
    "name,expected",
    [
        ("ori_mask_mode", 4),
        ("cmp_mask_mode", 3),
        ("ori_win_left", 127),
        ("ori_win_right", 0),
    ],
)
def test_conflicting_rope_parameter(name, expected):
    args, kwargs, _, _ = _inputs(torch.float16, 64, 2, 128, True)
    kwargs[name] = expected + 1
    with pytest.raises(ValueError, match=f"{name}={expected}"):
        ops.sparse_flash_mla_grad_scfa_rope(*args, **kwargs)


def test_invalid_rope_shape():
    args, kwargs, _, _ = _inputs(torch.float16, 64, 2, 128, True)
    kwargs["cmp_k_rope"] = kwargs["cmp_k_rope"][..., :-1]
    with pytest.raises(ValueError, match="64-channel"):
        ops.sparse_flash_mla_grad_scfa_rope(*args, **kwargs)


@pytest.mark.parametrize("layout", ["BSND", "TND"])
def test_short_compressed_prefix(layout):
    # Different residuals change the visible prefix within a batch. In TND
    # the second sequence also has a different length and independent indices.
    samples = [
        _inputs(torch.float16, 64, rows, 128, True, compressed=10, residual=residual)
        for rows, residual in ((7, 0), (5 if layout == "TND" else 7, 3))
    ]

    def join(values, lse=False):
        if layout == "BSND":
            return torch.cat(values)
        return torch.cat([x.squeeze(0) for x in values], dim=1 if lse else 0)

    args = [
        join([a, b], lse=i == 3)
        for i, (a, b) in enumerate(zip(samples[0][0], samples[1][0]))
    ]
    kwargs = dict(layout_q=layout, layout_kv=layout)
    for name, value in samples[0][1].items():
        other = samples[1][1][name]
        if name == "cmp_residual_kv":
            kwargs[name] = torch.cat([value, other])
        else:
            kwargs[name] = (
                join([value, other]) if isinstance(value, torch.Tensor) else value
            )
    if layout == "TND":
        for name, sizes in (
            ("q", [0, 7, 12]),
            ("ori_kv", [0, 147, 292]),
            ("cmp_kv", [0, 10, 20]),
        ):
            kwargs["cu_seqlens_" + name] = torch.tensor(sizes, dtype=torch.int32).npu()
    result = ops.sparse_flash_mla_grad_scfa_rope(*args, **kwargs)
    for actual, pair in zip(result[:3] + result[6:], zip(samples[0][2], samples[1][2])):
        torch.testing.assert_close(
            actual.cpu().float(), join(pair).float(), atol=0.001, rtol=0.025
        )
    expected_l1 = join([s[3] for s in samples])
    torch.testing.assert_close(
        result.cmp_softmax_l1_norm.cpu(), expected_l1.float(), atol=0.0001, rtol=0.01
    )


@pytest.mark.parametrize("mode", ["swa", "cfa", "ori_sparse"])
def test_content_only(mode):
    rng = torch.Generator().manual_seed(123)
    q, ori, cmp, dy = [
        (torch.randn(1, length, heads, 512, generator=rng) * 0.5)
        .half()
        .double()
        .requires_grad_()
        for length, heads in ((1, 64), (128, 1), (16, 1), (1, 64))
    ]
    kwargs = dict(ori_mask_mode=4, ori_win_left=127, ori_win_right=0)
    leaves = [q, ori]
    values = ori[0, :, 0]
    if mode == "cfa":
        kwargs.update(
            cmp_kv=cmp.detach().half().npu(),
            cmp_ratio=8,
            cmp_mask_mode=3,
            cmp_residual_kv=torch.zeros(1, dtype=torch.int32).npu(),
        )
        leaves.append(cmp)
        values = torch.cat((values, cmp[0, :, 0]))
    elif mode == "ori_sparse":
        idx = torch.randperm(128, generator=rng)
        kwargs.update(
            ori_mask_mode=0,
            ori_sparse_indices=idx.int().view(1, 1, 1, 128).npu(),
            ori_topk_length=torch.tensor([[[128]]], dtype=torch.int32).npu(),
        )
        values = values[idx]
    scale = 512**-0.5
    logits = (q @ values.T) * scale
    out = logits.softmax(-1) @ values
    grads = torch.autograd.grad(out, leaves, dy)
    args = [x.detach().half().npu() for x in (q, dy, out)]
    result = ops.sparse_flash_mla_grad(
        *args,
        logits.logsumexp(-1).unsqueeze(1).detach().float().npu(),
        ori_kv=ori.detach().half().npu(),
        softmax_scale=scale,
        **kwargs,
    )
    for actual, expected in zip(result, grads):
        torch.testing.assert_close(
            actual.cpu().float(), expected.float(), atol=0.001, rtol=0.025
        )
    assert all(x.numel() == 0 for x in result[len(grads) :])
