# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Native pytest coverage; imports no TTK asset, runner, or comparator.

Run from the repository root with PYTHONPATH=. and the arch35 DSL environment:
  python -m pytest -q -s attention/flash_gdn/tests/pytest/test_flash_gdn_redline_native.py
"""

import ast
import csv
import math
from pathlib import Path

import pytest
import torch
import torch_npu  # noqa: F401

from attention.flash_gdn.op_dsl.flash_gdn import flash_gdn, flash_gdn_fwd
from attention.flash_gdn.op_dsl.flash_gdn_metadata import (
    HEADER_STAGE12_ROUND_NUM,
    HEADER_TEMPLATE,
    TEMPLATE_PERSISTENT,
    TEMPLATE_STAGED,
    _build_flash_gdn_fwd_metadata,
)


CSV = Path(__file__).resolve().parents[1] / "assets/cases/flash_gdn_a5_redline.csv"
FLAGS = (
    "layout",
    "scale",
    "output_final_state",
    "return_intermediate_states",
    "use_qk_l2norm_in_kernel",
    "use_gate_in_kernel",
    "use_beta_sigmoid_in_kernel",
    "allow_neg_eigval",
    "disable_recompute",
)


def smallest_cases():
    with CSV.open(newline="", encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if r["is_enabled"].lower() == "true"]
    return sorted(
        rows,
        key=lambda r: sum(
            math.prod(s) for s in ast.literal_eval(r["tensor_view_shapes"])[:3]
        ),
    )[:5]


CASES = smallest_cases()


@pytest.fixture(scope="module", autouse=True)
def runtime():
    threads = torch.get_num_threads()
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    yield
    torch.npu.synchronize()
    torch.set_num_threads(threads)


def recurrent_reference(q, k, v, g, beta, state, *, scale, normalize):
    """Independent FP32 token recurrence, state [B,Hv,Dv,Dk]."""
    q, k, v, g, beta = [x.float() for x in (q, k, v, g, beta)]
    if normalize:
        q = q * (q.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        k = k * (k.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
    batch, length, heads, dim = v.shape
    groups = heads // q.shape[2]
    q = q.repeat_interleave(groups, dim=2)
    k = k.repeat_interleave(groups, dim=2)
    h = state.float().clone().reshape(batch * heads, dim, dim)
    out = torch.empty_like(v)
    chunks = []
    for t in range(length):
        if t % 64 == 0:
            chunks.append(h.reshape(batch, heads, dim, dim).clone())
        kt = k[:, t].reshape(batch * heads, dim, 1)
        qt = q[:, t].reshape(batch * heads, dim, 1)
        h.mul_(g[:, t].exp().reshape(-1, 1, 1))
        delta = v[:, t].reshape(-1, dim, 1) - torch.bmm(h, kt)
        delta.mul_(beta[:, t].reshape(-1, 1, 1))
        h.add_(torch.bmm(delta, kt.transpose(1, 2)))
        out[:, t] = torch.bmm(h, qt).reshape(batch, heads, dim) * scale
    return out, h.reshape(batch, heads, dim, dim), torch.stack(chunks, dim=1)


def check_close(actual, expected, name):
    actual = actual.detach().cpu().float()
    expected = expected.float()
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all(), name
    difference = actual - expected
    relative_rms = (
        difference.square().mean().sqrt()
        / expected.square().mean().sqrt().clamp_min(1e-8)
    ).item()
    normalized_max = (
        difference.abs().max() / expected.abs().max().clamp_min(1e-8)
    ).item()
    print(
        f"{name}: relative_rms={relative_rms:.6g}, normalized_max={normalized_max:.6g}",
        flush=True,
    )
    # BF16 Cube operands and caches introduce rounding beyond the FP32 recurrence.
    assert relative_rms < 0.01, (name, relative_rms)
    assert normalized_max < 0.03, (name, normalized_max)


@pytest.fixture(scope="module", params=CASES, ids=lambda row: row["testcase_name"])
def redline_case(request):
    row = request.param
    shapes = ast.literal_eval(row["tensor_view_shapes"])
    dtypes = ast.literal_eval(row["tensor_dtypes"])
    ranges = ast.literal_eval(row["input_data_ranges"])
    attrs = ast.literal_eval(row["attributes"])
    assert attrs["layout"] == "BSND" and attrs["inference"]
    assert not attrs["use_gate_in_kernel"] and not attrs["use_beta_sigmoid_in_kernel"]
    assert attrs["cu_seqlens_value"] is None
    assert attrs["seqused_value"] == [shapes[0][1]] * shapes[0][0]
    assert attrs["initial_state_mode"] == "random" and attrs["distribution"] == 1.0
    gen = torch.Generator().manual_seed(attrs["seed"])
    values = []
    for i in (0, 1, 2, 3, 4, 6):
        low, high = ranges[i]
        value = torch.rand(shapes[i], generator=gen).mul_(high - low).add_(low)
        values.append(value.to(getattr(torch, dtypes[i])))
    reference = recurrent_reference(
        *values, scale=attrs["scale"], normalize=attrs["use_qk_l2norm_in_kernel"]
    )
    return row["testcase_name"], values, {key: attrs[key] for key in FLAGS}, reference


@pytest.mark.parametrize("template", ["persistent", "staged"])
def test_redline_five_smallest(redline_case, template):
    case_id, cpu_values, flags, reference = redline_case
    with torch.inference_mode():
        q, k, v, g, beta, state = [t.npu() for t in cpu_values]
        flags = dict(
            flags, seqused=torch.full((q.shape[0],), q.shape[1], dtype=torch.int32)
        )
        metadata = _build_flash_gdn_fwd_metadata(
            seqused=flags["seqused"],
            batch_size=q.shape[0],
            nheads_qk=q.shape[2],
            nheads_v=v.shape[2],
            seqlens=q.shape[1],
            layout=flags["layout"],
            template=template,
        )
        expected_template = (
            TEMPLATE_PERSISTENT if template == "persistent" else TEMPLATE_STAGED
        )
        assert metadata[HEADER_TEMPLATE].item() == expected_template
        outputs = flash_gdn_fwd(q, k, v, g, beta, metadata, state, **flags)
        torch.npu.synchronize()
        assert len(outputs) == 14 and all(x is None for x in outputs[2:])
        assert outputs[0].dtype == torch.bfloat16
        assert outputs[1].dtype == state.dtype
        assert torch.equal(state.cpu(), cpu_values[-1]), (
            "initial_state must not be modified"
        )
        check_close(outputs[0], reference[0], f"{case_id}/{template}/out")
        check_close(outputs[1], reference[1], f"{case_id}/{template}/final_state")


@pytest.mark.parametrize("template", ["persistent", "staged"])
@pytest.mark.parametrize("layout", ["BNSD", "BSND", "TND"])
@pytest.mark.parametrize("disable_recompute", [False, True])
def test_fused_training_contract(template, layout, disable_recompute):
    gen = torch.Generator().manual_seed(2026)
    q = torch.randn(1, 65, 2, 128, generator=gen).bfloat16()
    k = torch.randn(q.shape, generator=gen).bfloat16()
    v = torch.randn(1, 65, 4, 128, generator=gen).bfloat16()
    g = torch.randn(1, 65, 4, generator=gen).bfloat16()
    beta = torch.randn(g.shape, generator=gen).bfloat16()
    alog = torch.linspace(-2, -1, 4)
    bias = torch.linspace(-0.1, 0.1, 4)
    gate_input = g.float() + bias
    effective_g = -alog.exp() * torch.nn.functional.softplus(gate_input)
    effective_beta = beta.float().sigmoid() * 2
    state = torch.randn(1, 4, 128, 128, generator=gen) * 0.01
    reference = recurrent_reference(
        q, k, v, effective_g, effective_beta, state, scale=0.125, normalize=True
    )

    def pack(t):
        if layout == "TND":
            return t[0].contiguous().npu()
        return (t.transpose(1, 2).contiguous() if layout == "BNSD" else t).npu()

    cu = (
        torch.tensor([0, 65], dtype=torch.int32, device="npu")
        if layout == "TND"
        else None
    )
    used = None if layout == "TND" else torch.tensor([65], dtype=torch.int32)
    with torch.no_grad():
        m = _build_flash_gdn_fwd_metadata(
            cu_seqlens=cu,
            seqused=used,
            batch_size=1,
            nheads_qk=2,
            nheads_v=4,
            seqlens=65,
            enable_grad=True,
            layout=layout,
            template=template,
        )
        result = flash_gdn_fwd(
            pack(q),
            pack(k),
            pack(v),
            (g[0] if layout == "TND" else g).npu(),
            (beta[0] if layout == "TND" else beta).npu(),
            m,
            state.npu(),
            alog.npu(),
            bias.npu(),
            cu,
            seqused=used,
            scale=0.125,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=True,
            disable_recompute=disable_recompute,
            layout=layout,
        )
        torch.npu.synchronize()
    check_close(
        result[0], reference[0][0] if layout == "TND" else reference[0], "fused/out"
    )
    check_close(result[1], reference[1], "fused/final_state")
    assert result[3].shape == ((4, 65, 64) if layout == "TND" else (1, 4, 65, 64))
    assert result[3].dtype == torch.bfloat16
    norm_shape = (
        (65, 2, 128)
        if layout == "TND"
        else ((1, 2, 65, 128) if layout == "BNSD" else (1, 65, 2, 128))
    )
    rstd_shape = (2, 65) if layout == "TND" else (1, 2, 65)
    assert result[9].shape == norm_shape and result[11].shape == norm_shape
    assert result[10].shape == rstd_shape and result[12].shape == rstd_shape
    assert all(x is not None for x in result[9:])
    expected_beta = effective_beta.transpose(1, 2)
    torch.testing.assert_close(
        result[13].cpu(), expected_beta[0] if layout == "TND" else expected_beta
    )
    if disable_recompute:
        assert result[2].dtype == torch.bfloat16
        assert all(x is not None for x in result[4:9])
        gc = torch.cat(
            [s.cumsum(1) for s in effective_g.split(64, dim=1)], dim=1
        ).transpose(1, 2)
        torch.testing.assert_close(
            result[8].cpu(), gc[0] if layout == "TND" else gc, rtol=1e-5, atol=1e-5
        )
    else:
        assert all(x is None for x in (result[2], *result[4:9]))


@pytest.mark.parametrize("template", ["persistent", "staged"])
@pytest.mark.parametrize("layout", ["BNSD", "BSND", "TND"])
@pytest.mark.parametrize("state_dtype", [None, torch.float32, torch.bfloat16])
def test_variable_lengths_and_chunk_states(template, layout, state_dtype):
    gen = torch.Generator().manual_seed(91)
    lengths = [65, 17]
    q = torch.nn.functional.normalize(
        torch.randn(2, 65, 1, 128, generator=gen), dim=-1
    ).bfloat16()
    k = torch.nn.functional.normalize(
        torch.randn(q.shape, generator=gen), dim=-1
    ).bfloat16()
    v = torch.randn(2, 65, 2, 128, generator=gen).bfloat16()
    g = torch.full((2, 65, 2), -0.2)
    beta = torch.full_like(g, 0.4)
    state = (torch.randn(2, 2, 128, 128, generator=gen) * 0.01).to(
        torch.float32 if state_dtype is None else state_dtype
    )
    if state_dtype is None:
        state.zero_()
    refs = [
        recurrent_reference(
            q[b : b + 1, :n],
            k[b : b + 1, :n],
            v[b : b + 1, :n],
            g[b : b + 1, :n],
            beta[b : b + 1, :n],
            state[b : b + 1],
            scale=1.0,
            normalize=False,
        )
        for b, n in enumerate(lengths)
    ]

    def pack(t):
        if layout == "TND":
            return torch.cat([t[b, :n] for b, n in enumerate(lengths)]).npu()
        if layout == "BNSD" and t.ndim == 4:
            t = t.transpose(1, 2).contiguous()
        return t.npu()

    cu = (
        torch.tensor([0, 65, 82], dtype=torch.int32, device="npu")
        if layout == "TND"
        else None
    )
    used = None if layout == "TND" else torch.tensor(lengths, dtype=torch.int32)
    with torch.inference_mode():
        m = _build_flash_gdn_fwd_metadata(
            cu_seqlens=cu,
            seqused=used,
            batch_size=2,
            nheads_qk=1,
            nheads_v=2,
            seqlens=82 if layout == "TND" else 65,
            layout=layout,
            template=template,
        )
        out, final, chunks = flash_gdn(
            *[pack(t) for t in (q, k, v, g, beta)],
            m,
            initial_state=None if state_dtype is None else state.npu(),
            cu_seqlens=cu,
            seqused=used,
            layout=layout,
            scale=1.0,
            output_final_state=True,
            return_intermediate_states=True,
        )
        torch.npu.synchronize()
    expected_out = torch.zeros(2, 65, 2, 128)
    for b, n in enumerate(lengths):
        expected_out[b, :n] = refs[b][0][0]
    if layout == "TND":
        expected_out = torch.cat([r[0][0] for r in refs])
        check_close(out, expected_out, "varlen/out")
    else:
        # Only effective tokens have public values; dense tail storage is undefined.
        check_close(
            torch.cat([out[b, :n] for b, n in enumerate(lengths)]),
            torch.cat([expected_out[b, :n] for b, n in enumerate(lengths)]),
            "varlen/out",
        )
    assert final.dtype == state.dtype
    check_close(
        final, torch.cat([r[1] for r in refs]).to(state.dtype), "varlen/final_state"
    )
    assert chunks.dtype == torch.bfloat16
    if layout == "TND":
        assert chunks.shape == (4, 2, 128, 128)
        check_close(chunks[:2], refs[0][2][0], "varlen/chunks0")
        torch.testing.assert_close(chunks[2].cpu(), refs[1][2][0, 0].bfloat16())
    else:
        assert chunks.shape == (2, 2, 2, 128, 128)
        check_close(chunks[0], refs[0][2][0], "varlen/chunks0")
        torch.testing.assert_close(chunks[1, 0].cpu(), refs[1][2][0, 0].bfloat16())


def test_meta_validation_and_dispatcher(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[4] / "torch_extension")
    )
    from attention.flash_gdn.torch_extension.flash_gdn import (
        flash_gdn_fwd as dispatched_fwd,
        flash_gdn_metadata as dispatched_metadata,
    )

    q = torch.empty(1, 2, 65, 128, dtype=torch.bfloat16, device="meta")
    g = torch.empty(1, 65, 2, dtype=torch.float32, device="meta")
    used = torch.empty(1, dtype=torch.int32, device="meta")
    m = dispatched_metadata(
        seqused=used, batch_size=1, nheads_qk=2, nheads_v=2, seqlens=65, layout="BNSD"
    )
    with pytest.raises(ValueError, match="metadata is required"):
        flash_gdn_fwd(q, q, q, g, g, None, layout="BNSD")
    with torch.no_grad():
        result = dispatched_fwd(
            q, q, q, g, g, m, layout="BNSD", seqused=used, cu_seqlens_cpu=None
        )
    assert result[0].shape == (1, 65, 2, 128)
    assert result[3].shape == (1, 2, 65, 64)
    assert result[8].shape == (1, 2, 65)
    with pytest.raises(ValueError, match="cu_seqlens_cpu must be None"):
        dispatched_fwd(q, q, q, g, g, m, layout="BNSD", cu_seqlens_cpu=[0, 65])
    with pytest.raises(ValueError, match="positive integer"):
        dispatched_metadata(
            seqused=used,
            batch_size=0,
            nheads_qk=2,
            nheads_v=2,
            seqlens=65,
            layout="BNSD",
        )


@pytest.mark.parametrize("template", ["staged", "persistent"])
@pytest.mark.parametrize("layout", ["BSND", "BNSD", "TND"])
@pytest.mark.parametrize(
    "gate,sigmoid", [(False, False), (False, True), (True, False), (True, True)]
)
@pytest.mark.parametrize("inference", [False, True])
def test_public_state_and_activation_dtypes(template, layout, gate, sigmoid, inference):
    """Mixed state dtypes share FP32 kernels; reference starts from quantized inputs."""
    from attention.flash_gdn.torch_extension.flash_gdn import (
        flash_gdn as public_gdn,
        flash_gdn_fwd as public_fwd,
    )

    gen = torch.Generator().manual_seed(20261125)
    q = torch.nn.functional.normalize(
        torch.randn(1, 65, 1, 128, generator=gen), dim=-1
    ).bfloat16()
    k = torch.nn.functional.normalize(
        torch.randn(q.shape, generator=gen), dim=-1
    ).bfloat16()
    v = torch.randn(1, 65, 2, 128, generator=gen).bfloat16()
    g_raw = torch.randn(1, 65, 2, generator=gen).bfloat16()
    beta_raw = torch.randn(g_raw.shape, generator=gen).bfloat16()
    alog = torch.tensor([-1.0, -0.7])
    bias = torch.tensor([0.1, -0.2])
    effective_g = -alog.exp() * torch.nn.functional.softplus(g_raw.float() + bias)
    effective_beta = beta_raw.float().sigmoid()
    g, beta = (
        (g_raw if gate else effective_g),
        (beta_raw if sigmoid else effective_beta),
    )

    def pack(t):
        if layout == "TND":
            t = t[0]
        elif layout == "BNSD" and t.ndim == 4:
            t = t.transpose(1, 2)
        return t.contiguous().npu()

    cu = (
        torch.tensor([0, 65], dtype=torch.int32, device="npu")
        if layout == "TND"
        else None
    )
    used = None if layout == "TND" else torch.tensor([65], dtype=torch.int32)
    values = [pack(t) for t in (q, k, v, g, beta)]
    flags = dict(
        layout=layout,
        cu_seqlens=cu,
        seqused=used,
        scale=1.0,
        output_final_state=True,
        return_intermediate_states=True,
        disable_recompute=True,
        use_gate_in_kernel=gate,
        use_beta_sigmoid_in_kernel=sigmoid,
        A_log=alog.npu() if gate else None,
        dt_bias=bias.npu() if gate else None,
    )
    with torch.no_grad(), torch.inference_mode(inference):
        metadata = _build_flash_gdn_fwd_metadata(
            cu_seqlens=cu,
            seqused=used,
            batch_size=1,
            nheads_qk=1,
            nheads_v=2,
            seqlens=65,
            layout=layout,
            template=template,
        )
        # FP32 -> BF16 -> FP32 must reuse the same compiled template safely.
        for dtype in (torch.float32, torch.bfloat16, torch.float32, None):
            state = torch.randn(1, 2, 128, 128, generator=gen) * 0.01
            state = state.to(dtype) if dtype is not None else torch.zeros_like(state)
            initial = state.npu() if dtype is not None else None
            before = None if initial is None else initial.clone()
            reference = recurrent_reference(
                q, k, v, effective_g, effective_beta, state, scale=1.0, normalize=False
            )
            result = public_fwd(*values, metadata, initial_state=initial, **flags)
            integrated = public_gdn(*values, metadata, initial_state=initial, **flags)
            torch.npu.synchronize()
            assert result[1].dtype == state.dtype
            assert result[2].dtype == torch.bfloat16
            check_close(
                result[0],
                reference[0][0] if layout == "TND" else reference[0],
                "dtype/out",
            )
            check_close(result[1], reference[1].to(state.dtype), "dtype/final")
            if layout == "TND":
                # Packed capacity includes an extra boundary slot, not a real chunk.
                assert result[2].shape == (3, 2, 128, 128)
                check_close(result[2][:2], reference[2][0], "dtype/chunks")
                # The extra capacity slot is not a valid chunk and has no value contract.
            else:
                check_close(result[2], reference[2], "dtype/chunks")
            for slot, (actual, expected) in enumerate(zip(integrated, result[:3])):
                if slot == 2 and layout == "TND":
                    actual, expected = actual[:2], expected[:2]
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            if initial is not None:
                assert torch.equal(initial, before), "initial_state modified"
        initial = state.bfloat16().npu()
        before = initial.clone()
        flags.update(
            output_final_state=False,
            disable_recompute=False,
            return_intermediate_states=False,
        )
        result = public_fwd(*values, metadata, initial_state=initial, **flags)
        torch.npu.synchronize()
        assert result[1] is None and result[2] is None
        assert torch.equal(initial, before)


def test_bf16_state_keeps_fp32_carry_across_staged_rounds():
    gen = torch.Generator().manual_seed(35)
    length, heads = 1793, 32
    q = torch.nn.functional.normalize(
        torch.randn(1, length, 1, 128, generator=gen), dim=-1
    ).bfloat16()
    k = torch.nn.functional.normalize(
        torch.randn(q.shape, generator=gen), dim=-1
    ).bfloat16()
    v = torch.randn(1, length, heads, 128, generator=gen).bfloat16()
    g = torch.full((1, length, heads), -0.01)
    beta = torch.full_like(g, 0.4)
    state = (torch.randn(1, heads, 128, 128, generator=gen) * 0.02).bfloat16()
    reference = recurrent_reference(q, k, v, g, beta, state, scale=1.0, normalize=False)
    used = torch.tensor([length], dtype=torch.int32)
    with torch.inference_mode():
        metadata = _build_flash_gdn_fwd_metadata(
            seqused=used,
            batch_size=1,
            nheads_qk=1,
            nheads_v=heads,
            seqlens=length,
            layout="BSND",
            template="staged",
        )
        assert metadata[HEADER_STAGE12_ROUND_NUM].item() > 1
        values = [t.npu() for t in (q, k, v, g, beta)]
        initial = state.npu()
        flags = dict(
            layout="BSND",
            seqused=used,
            output_final_state=True,
            return_intermediate_states=True,
            scale=1.0,
        )
        bf16 = flash_gdn_fwd(*values, metadata, initial, **flags)
        fp32 = flash_gdn_fwd(*values, metadata, initial.float(), **flags)
        torch.npu.synchronize()
        torch.testing.assert_close(bf16[0], fp32[0], rtol=0, atol=0)
        torch.testing.assert_close(bf16[1], fp32[1].bfloat16(), rtol=0, atol=0)
        torch.testing.assert_close(bf16[2], fp32[2], rtol=0, atol=0)
        assert torch.equal(initial.cpu(), state)
        check_close(bf16[0], reference[0], "multi-round/out")
        check_close(bf16[1], reference[1].bfloat16(), "multi-round/final")


@pytest.mark.parametrize("template", ["staged", "persistent"])
@pytest.mark.parametrize("layout", ["TND", "BSND", "BNSD"])
def test_metadata_rejects_changed_valid_lengths(template, layout):
    packed = layout == "TND"
    shape = (
        (82, 1, 128)
        if packed
        else ((2, 1, 65, 128) if layout == "BNSD" else (2, 65, 1, 128))
    )
    q = torch.zeros(shape, dtype=torch.bfloat16, device="npu")
    g = torch.full((82, 1) if packed else (2, 65, 1), -0.2, device="npu")
    cu = torch.tensor([0, 65, 82], dtype=torch.int32, device="npu") if packed else None
    used = None if packed else torch.tensor([65, 17], dtype=torch.int32)
    with torch.inference_mode():
        metadata = _build_flash_gdn_fwd_metadata(
            cu_seqlens=cu,
            seqused=used,
            batch_size=2,
            nheads_qk=1,
            nheads_v=1,
            seqlens=82 if packed else 65,
            layout=layout,
            template=template,
        )
        changed = (
            dict(cu_seqlens=torch.tensor([0, 64, 82], dtype=torch.int32, device="npu"))
            if packed
            else dict(seqused=torch.tensor([64, 17], dtype=torch.int32))
        )
        with pytest.raises(ValueError, match="metadata.*(range|length)"):
            flash_gdn_fwd(q, q, q, g, g, metadata, layout=layout, **changed)
