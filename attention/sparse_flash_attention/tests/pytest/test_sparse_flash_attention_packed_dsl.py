# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Automatic packed DSL dispatch, Meta contract and independent numerical regression."""

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_npu

entry = import_module("cann_ops_transformer.ops.attention.sparse_flash_attention")
dsl = entry.dsl


@pytest.fixture
def a5_meta():
    with (
        patch.object(torch_npu.npu, "is_available", return_value=True),
        patch.object(torch_npu.npu, "get_device_name", return_value="Ascend950DT_9584"),
    ):
        yield


@pytest.mark.parametrize(
    "ql,kl", [("BSND", "BSND"), ("BSND", "PA_BSND"), ("TND", "TND"), ("TND", "PA_BSND")]
)
@pytest.mark.parametrize("heads", [64, 96, 128])
@pytest.mark.parametrize("mode", [None, 0, 2, 3])
def test_packed_meta(ql, kl, heads, mode, a5_meta):
    q = torch.empty(
        (2, 1, heads, 576) if ql == "BSND" else (2, heads, 576),
        device="meta",
        dtype=torch.bfloat16,
    )
    key_shapes = {
        "BSND": (2, 4, 1, 576),
        "PA_BSND": (2, 16, 1, 576),
        "TND": (8, 1, 576),
    }
    k = torch.empty(key_shapes[kl], device="meta", dtype=q.dtype)
    idx = torch.empty((*q.shape[:-2], 1, 4), device="meta", dtype=torch.int32)
    op = torch.ops.cann_ops_transformer.sparse_flash_attention
    kwargs = dict(layout_query=ql, layout_kv=kl, return_softmax_lse=True)
    if mode is not None:
        kwargs["attention_mode"] = mode
    if mode != 2:
        with pytest.raises(ValueError, match="Attention_mode only supports 2"):
            op(q, k, None, idx, 576**-0.5, **kwargs)
        return
    out, maximum, total = op(q, k, None, idx, 576**-0.5, **kwargs)
    assert out.shape == (*q.shape[:-1], 512)
    assert (
        maximum.shape
        == total.shape
        == ((2, 1, 1, heads) if ql == "BSND" else (1, 2, heads))
    )


@pytest.mark.parametrize("heads", [32, 64, 96, 128, 256])
@pytest.mark.parametrize("mode", [None, 0, 2, 3])
@pytest.mark.parametrize("rope_side", [None, "query_rope", "key_rope", "both"])
def test_automatic_dispatch(heads, mode, rope_side):
    from contextlib import nullcontext

    q = SimpleNamespace(
        ndim=4,
        shape=(1, 1, heads, 576),
        dtype=torch.bfloat16,
        device=torch.device("npu:0"),
    )
    k = torch.zeros(1, 2, 1, 576, dtype=q.dtype)
    idx = torch.zeros(1, 1, 1, 1, dtype=torch.int32)
    kwargs = {} if mode is None else {"attention_mode": mode}
    rope = torch.zeros(1, 1, 1, 64, dtype=q.dtype)
    if rope_side in ("query_rope", "both"):
        kwargs["query_rope"] = rope
    if rope_side in ("key_rope", "both"):
        kwargs["key_rope"] = rope
    sentinel = object()
    with (
        patch.object(torch_npu.npu, "get_device_name", return_value="Ascend950DT_9584"),
        patch.object(torch.npu, "device", return_value=nullcontext()),
        patch.object(dsl, "sparse_flash_attention", return_value=sentinel) as run,
        patch.object(entry.sparse_flash_attention_op_builder, "load") as load,
    ):
        load.return_value.sparse_flash_attention.return_value = sentinel
        use_dsl = heads in (64, 96, 128) and rope_side is None
        assert entry.sparse_flash_attention(q, k, None, idx, 1.0, **kwargs) is sentinel
        if use_dsl:
            run.assert_called_once()
            assert run.call_args.kwargs["attention_mode"] == (
                0 if mode is None else mode
            )
            load.assert_not_called()
        else:
            run.assert_not_called()
            load.assert_called_once()
            assert load.return_value.sparse_flash_attention.call_args.args[-2] == (
                0 if mode is None else mode
            )


@pytest.mark.parametrize(
    "device_name,q_width",
    [
        ("Ascend350", 576),
        ("Ascend960DT", 576),
        ("Ascend950DT_9584", 512),
        ("Ascend950DT_9584", 577),
    ],
)
def test_asc_fallback_for_soc_or_query_width(device_name, q_width):
    q = SimpleNamespace(ndim=4, shape=(1, 1, 64, q_width), device=torch.device("npu:1"))
    k = torch.empty(1, 2, 1, 576, dtype=torch.bfloat16)
    idx = torch.empty(1, 1, 1, 1, dtype=torch.int32)
    with (
        patch.object(
            torch_npu.npu,
            "get_device_name",
            side_effect=lambda index=None: device_name
            if index == 1
            else "Ascend950DT_9584",
        ) as soc,
        patch.object(dsl, "sparse_flash_attention") as run,
        patch.object(entry.sparse_flash_attention_op_builder, "load") as load,
    ):
        result = entry.sparse_flash_attention(q, k, None, idx, 1.0, attention_mode=2)
        assert result is load.return_value.sparse_flash_attention.return_value
        soc.assert_called_once_with(1)
        load.return_value.sparse_flash_attention.assert_called_once()
        run.assert_not_called()


def test_unsupported_soc_still_rejected():
    q = SimpleNamespace(ndim=4, shape=(1, 1, 64, 576), device=torch.device("npu:1"))
    with (
        patch.object(torch_npu.npu, "get_device_name", return_value="Ascend910B"),
        pytest.raises(RuntimeError, match="not supported on this device"),
    ):
        entry.sparse_flash_attention(q, q, None, q, 1.0, attention_mode=2)


@pytest.mark.parametrize("available", [True, False])
def test_meta_without_a5_uses_asc_shape(available):
    q = torch.empty(1, 1, 64, 576, device="meta", dtype=torch.bfloat16)
    k = torch.empty(1, 2, 1, 576, device="meta", dtype=q.dtype)
    idx = torch.empty(1, 1, 1, 1, device="meta", dtype=torch.int32)
    with (
        patch.object(torch_npu.npu, "is_available", return_value=available),
        patch.object(torch_npu.npu, "get_device_name", return_value="Ascend960DT"),
    ):
        out, _, _ = torch.ops.cann_ops_transformer.sparse_flash_attention(
            q, k, None, idx, 1.0
        )
    assert out.shape == q.shape


@pytest.mark.parametrize(
    "soc_name, width", [("Ascend950DT_9584", 512), ("Ascend960DT", 576)]
)
def test_fake_query_uses_its_target_soc(soc_name, width):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    mode = FakeTensorMode()
    device = torch.device("npu:1")
    q, k, idx = [
        FakeTensor(mode, torch.empty(shape, dtype=dtype, device="meta"), device)
        for shape, dtype in [
            ((1, 1, 64, 576), torch.bfloat16),
            ((1, 2, 1, 576), torch.bfloat16),
            ((1, 1, 1, 1), torch.int32),
        ]
    ]
    with (
        mode,
        patch.object(torch_npu.npu, "get_device_name", return_value=soc_name) as soc,
    ):
        out, _, _ = torch.ops.cann_ops_transformer.sparse_flash_attention(
            q, k, None, idx, 1.0, attention_mode=2
        )
    soc.assert_called_once_with(1)
    assert out.shape[-1] == width


def test_direct_packed_dsl_rejects_cpu_before_launch():
    q = torch.empty(1, 1, 64, 576, dtype=torch.bfloat16)
    k = torch.empty(1, 2, 1, 576, dtype=q.dtype)
    idx = torch.empty(1, 1, 1, 1, dtype=torch.int32)
    with patch.object(dsl, "_construct_workspace") as workspace:
        with pytest.raises(RuntimeError, match="requires an NPU tensor"):
            dsl.sparse_flash_attention(q, k, None, idx, 1.0, attention_mode=2)
        workspace.assert_not_called()


@pytest.mark.parametrize(
    "heads,rope_side",
    [
        (32, None),
        (64, None),
        (64, "query_rope"),
        (96, "key_rope"),
        (128, "both"),
    ],
)
@pytest.mark.parametrize("mode", [0, 2, 3])
def test_legacy_meta_shape(heads, rope_side, mode):
    q = torch.empty(1, 1, heads, 512, dtype=torch.bfloat16, device="meta")
    k = torch.empty(1, 2, 1, 512, dtype=q.dtype, device="meta")
    idx = torch.empty(1, 1, 1, 1, dtype=torch.int32, device="meta")
    rope = torch.empty(1, 1, 1, 64, dtype=q.dtype, device="meta")
    kwargs = {}
    if rope_side in ("query_rope", "both"):
        kwargs["query_rope"] = rope
    if rope_side in ("key_rope", "both"):
        kwargs["key_rope"] = rope
    out, _, _ = torch.ops.cann_ops_transformer.sparse_flash_attention(
        q, k, None, idx, 1.0, attention_mode=mode, **kwargs
    )
    assert out.shape == q.shape


@pytest.mark.parametrize("k_width", [512, 577])
def test_packed_rejects_key_width(k_width, a5_meta):
    q = torch.empty(1, 1, 64, 576, dtype=torch.bfloat16, device="meta")
    k = torch.empty(1, 2, 1, k_width, dtype=q.dtype, device="meta")
    idx = torch.empty(1, 1, 1, 1, dtype=torch.int32, device="meta")
    with pytest.raises(ValueError, match="576-dimensional key"):
        torch.ops.cann_ops_transformer.sparse_flash_attention(
            q, k, None, idx, 1.0, attention_mode=2
        )


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize(
    "q_dtype,k_dtype,kv_heads,mode,message",
    [
        (torch.float32, torch.float32, 1, 2, "matching FP16/BF16"),
        (torch.bfloat16, torch.float16, 1, 2, "matching FP16/BF16"),
        (torch.float16, torch.float16, 2, 2, "one KV head"),
        (torch.bfloat16, torch.bfloat16, 1, 3, "Attention_mode only supports 2"),
    ],
)
def test_packed_contract_in_dsl_and_meta(
    device, q_dtype, k_dtype, kv_heads, mode, message, a5_meta,
):  # fmt: skip
    q = torch.empty(1, 1, 64, 576, dtype=q_dtype, device=device)
    k = torch.empty(1, 2, kv_heads, 576, dtype=k_dtype, device=device)
    idx = torch.empty(1, 1, 1, 1, dtype=torch.int32, device=device)
    op = (
        dsl.sparse_flash_attention
        if device == "cpu"
        else torch.ops.cann_ops_transformer.sparse_flash_attention
    )
    with pytest.raises(ValueError, match=message):
        op(q, k, None, idx, 1.0, attention_mode=mode)


def test_packed_bsnd_rejects_rank_three_query():
    q = torch.empty(2, 64, 576, dtype=torch.bfloat16)
    k = torch.empty(1, 16, 1, 576, dtype=q.dtype)
    idx = torch.empty(1, 2, 1, 4, dtype=torch.int32)
    with pytest.raises(ValueError, match="Query requires its layout rank"):
        dsl.sparse_flash_attention(
            q,
            k,
            None,
            idx,
            1.0,
            layout_query="BSND",
            layout_kv="BSND",
            attention_mode=2,
        )


def test_aot_variant_coverage():
    variants = list(dsl._variant_calls())
    assert len(variants) == len(set(variants)) == 56
    assert {v[-1:] + (v[4],) for v in variants} == {
        ("BSND", "BSND"),
        ("BSND", "PA_BSND"),
        ("TND", "TND"),
        ("TND", "PA_BSND"),
    }


@pytest.mark.parametrize(
    "ql,kl", [("BSND", "BSND"), ("BSND", "PA_BSND"), ("TND", "TND"), ("TND", "PA_BSND")]
)
@pytest.mark.parametrize("heads", [64, 96, 128])
def test_packed_device_golden_with_independent_value(ql, kl, heads):
    if not torch.npu.is_available():
        pytest.skip("NPU required")
    if "Ascend950" not in torch.npu.get_device_name():
        pytest.skip("packed DSL currently targets Ascend950")
    torch.manual_seed(314)
    q_cpu = torch.randn(2, 1, heads, 576, dtype=torch.bfloat16) * 0.1
    k_cpu = torch.randn(2, 5, 1, 576, dtype=torch.bfloat16) * 0.1
    q = (q_cpu if ql == "BSND" else q_cpu.view(2, heads, 576)).npu()
    if kl == "PA_BSND":
        page_stride_tokens = 17 if heads == 96 else 16
        k = torch.nn.functional.pad(
            k_cpu, (0, 0, 0, 0, 0, page_stride_tokens - 5)
        ).npu()[:, :16]
    else:
        k = (k_cpu if kl == "BSND" else k_cpu.view(10, 1, 576)).npu()
    value = torch.full_like(k, 0.5)
    idx = (
        torch.arange(5, dtype=torch.int32)
        .view(1, 1, 1, 5)
        .expand(2, 1, 1, 5)
        .contiguous()
    )
    idx = (idx if ql == "BSND" else idx.view(2, 1, 5)).npu()
    aq = torch.tensor([1, 2] if ql == "TND" else [1, 1], dtype=torch.int32).npu()
    ak = torch.tensor([5, 10] if kl == "TND" else [5, 5], dtype=torch.int32).npu()
    table = (
        torch.tensor([[0], [1]], dtype=torch.int32).npu() if kl == "PA_BSND" else None
    )
    with patch.object(
        entry.sparse_flash_attention_op_builder,
        "load",
        side_effect=AssertionError("packed DSL reached legacy ACLNN"),
    ):
        out, maximum, total = torch.ops.cann_ops_transformer.sparse_flash_attention(
            q,
            k,
            value,
            idx,
            576**-0.5,
            layout_query=ql,
            layout_kv=kl,
            block_table=table,
            actual_seq_lengths_query=aq,
            actual_seq_lengths_kv=ak,
            sparse_mode=0,
            attention_mode=2,
            return_softmax_lse=True,
        )
    torch.npu.synchronize()
    score = torch.einsum(
        "bh d,bk d->bhk", q_cpu[:, 0].float(), k_cpu[:, :, 0].float()
    ) * (576**-0.5)
    expected = torch.einsum(
        "bhk,bkd->bhd", score.softmax(-1), k_cpu[:, :, 0, :512].float()
    )
    torch.testing.assert_close(
        out.cpu().float().view(2, heads, 512), expected, atol=2e-3, rtol=2e-2
    )
    torch.testing.assert_close(
        maximum.cpu().float().view(2, heads), score.max(-1).values, atol=2e-3, rtol=2e-2
    )
    torch.testing.assert_close(
        total.cpu().float().view(2, heads),
        (score - score.max(-1, keepdim=True).values).exp().sum(-1),
        atol=2e-3,
        rtol=2e-2,
    )


@pytest.mark.parametrize("page_size", [1, 15, 17, 1040])
def test_packed_rejects_invalid_page_size(page_size, a5_meta):
    q = torch.empty((1, 1, 64, 576), dtype=torch.bfloat16, device="meta")
    k = torch.empty((1, page_size, 1, 576), dtype=q.dtype, device="meta")
    idx = torch.empty((1, 1, 1, 1), dtype=torch.int32, device="meta")
    with pytest.raises(ValueError, match="PA block size"):
        torch.ops.cann_ops_transformer.sparse_flash_attention(
            q, k, None, idx, 1.0, attention_mode=2, layout_kv="PA_BSND"
        )


@pytest.mark.parametrize("value_shape", [(1, 2, 1, 512), (1, 3, 1, 576)])
@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_packed_rejects_incompatible_value(value_shape, device, a5_meta):
    q = torch.empty(1, 1, 64, 576, dtype=torch.bfloat16, device=device)
    k = torch.empty(1, 2, 1, 576, dtype=q.dtype, device=device)
    idx = torch.empty(1, 1, 1, 1, dtype=torch.int32, device=device)
    value = torch.empty(value_shape, dtype=k.dtype, device=device)
    op = (
        dsl.sparse_flash_attention
        if device == "cpu"
        else torch.ops.cann_ops_transformer.sparse_flash_attention
    )
    with pytest.raises(ValueError, match="Value must match key.*576"):
        op(q, k, value, idx, 1.0, attention_mode=2)


@pytest.mark.parametrize("layout,prefix", [("TND", (2,)), ("BSND", (1, 2))])
@pytest.mark.parametrize("width", [512, 576])
@pytest.mark.parametrize("empty", [False, True])
def test_meta_rejects_scalar_and_empty_indices(layout, prefix, width, empty, a5_meta):
    q = torch.empty((*prefix, 64, width), dtype=torch.bfloat16, device="meta")
    k = torch.empty((*prefix, 1, width), dtype=q.dtype, device="meta")
    shape = (*prefix, 1, 0) if empty else ()
    indices = torch.empty(shape, dtype=torch.int32, device="meta")
    message = (
        "Input sparse_indices should not be empty"
        if empty
        else f"sparse_indices dimension must be {len(prefix) + 2}, but got 0"
    )
    with pytest.raises(ValueError, match=message):
        torch.ops.cann_ops_transformer.sparse_flash_attention(
            q,
            k,
            None,
            indices,
            1.0,
            layout_query=layout,
            layout_kv=layout,
            attention_mode=2,
        )


@pytest.mark.parametrize(
    "index_shape,dtype,message",
    [
        ((), torch.int32, "Invalid sparse_indices shape"),
        ((1, 1, 1, 1), torch.int64, "Sparse_indices must be an int32"),
        (
            (1, 1, 1, 0),
            torch.int32,
            "The shape size of sparse_indices should be greater than 0",
        ),
        (
            (0, 1, 1, 4),
            torch.int32,
            "The shape size of sparse_indices should be greater than 0",
        ),
        (
            (1, 0, 1, 4),
            torch.int32,
            "The shape size of sparse_indices should be greater than 0",
        ),
        (
            (1, 1, 0, 4),
            torch.int32,
            "The shape size of sparse_indices should be greater than 0",
        ),
    ],
)
def test_packed_validates_indices_before_contiguous(index_shape, dtype, message):
    q = torch.empty(1, 1, 64, 576, dtype=torch.bfloat16)
    k = torch.empty(1, 2, 1, 576, dtype=q.dtype)
    indices = torch.empty(index_shape, dtype=dtype)
    with patch.object(
        torch.Tensor, "contiguous", side_effect=AssertionError("unexpected copy")
    ):
        with pytest.raises(ValueError, match=message):
            dsl.sparse_flash_attention(q, k, None, indices, 1.0, attention_mode=2)


@pytest.mark.parametrize(
    "stride,message",
    [
        ((16 * 1152, 1152, 1152, 2), "page dimensions must be contiguous"),
        ((15 * 576, 576, 576, 1), "page stride must be at least"),
    ],
)
def test_packed_validates_pa_key_before_byte_view(stride, message):
    q = torch.empty(1, 1, 64, 576, dtype=torch.bfloat16)
    k = torch.empty_strided((2, 16, 1, 576), stride, dtype=q.dtype)
    indices = torch.empty(1, 1, 1, 1, dtype=torch.int32)
    table = torch.tensor([[0, 1]], dtype=torch.int32)
    actual_kv = torch.tensor([32], dtype=torch.int32)
    with patch.object(
        torch.Tensor, "view", side_effect=AssertionError("unexpected view")
    ):
        with pytest.raises(ValueError, match=message):
            dsl.sparse_flash_attention(
                q,
                k,
                None,
                indices,
                1.0,
                layout_kv="PA_BSND",
                block_table=table,
                actual_seq_lengths_kv=actual_kv,
                attention_mode=2,
            )
