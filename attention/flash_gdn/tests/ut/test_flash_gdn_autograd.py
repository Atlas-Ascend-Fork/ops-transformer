# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Autograd contract and NPU end-to-end tests for FlashGDN."""

import importlib
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


@pytest.fixture
def extension(request, monkeypatch):
    # Forward-only builds can check the autograd wiring on Meta. Device
    # comparisons always dispatch to the real backward extension.
    if request.node.get_closest_marker("npu") is None:
        binding = importlib.import_module(
            "attention.flash_gdn.torch_extension.flash_gdn"
        )
        monkeypatch.setattr(binding, "_grad_ops", lambda: _MetaBackward)
        return binding
    if not os.environ.get("GDN_TORCH_PACKAGE"):
        importlib.import_module("attention.flash_gdn_grad.torch_extension")
        return importlib.import_module("attention.flash_gdn.torch_extension")
    return importlib.import_module(
        os.environ.get("GDN_TORCH_PACKAGE", "cann_ops_transformer")
    )


class _MetaBackward:
    @staticmethod
    def flash_gdn_grad_metadata(batch, hq, hv, length, **kwargs):
        return torch.empty(8 + 7 * batch * hv, dtype=torch.int32, device="meta")

    @staticmethod
    def flash_gdn_grad(q, k, v, g, beta, do, akk, metadata, **kwargs):
        assert not kwargs["disable_recompute"]
        assert do.shape == (
            v.transpose(1, 2).shape if kwargs["layout"] == "BNSD" else v.shape
        )
        assert akk.shape[-1] == 64
        inputs = (
            q,
            k,
            v,
            kwargs["initial_state"],
            g,
            beta,
            kwargs["A_log"],
            kwargs["dt_bias"],
        )
        return tuple(None if x is None else torch.empty_like(x) for x in inputs)


def _npu_ready():
    try:
        import torch_npu  # noqa: F401
    except (ImportError, RuntimeError):
        return False
    try:
        return torch.npu.is_available()
    except (AttributeError, RuntimeError):
        return False


def _golden_autograd(
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    A_log,
    dt_bias,
    cu_seqlens,
    seqused,
    *,
    scale=None,
    output_final_state=False,
    use_l2norm=False,
    use_gate=False,
    use_beta=False,
    allow_neg_eigval=False,
    layout="TND",
    grad_out=None,
    grad_final=None,
):
    q_ref = q.detach().cpu().double().requires_grad_(True)
    k_ref = k.detach().cpu().double().requires_grad_(True)
    v_ref = v.detach().cpu().double().requires_grad_(True)
    g_ref = g.detach().cpu().double().requires_grad_(True)
    beta_ref = beta.detach().cpu().double().requires_grad_(True)
    h0_ref = (
        initial_state.detach().cpu().double().requires_grad_(True)
        if initial_state is not None
        else None
    )
    a_ref = (
        A_log.detach().cpu().double().requires_grad_(True)
        if (use_gate and A_log is not None)
        else None
    )
    b_ref = (
        dt_bias.detach().cpu().double().requires_grad_(True)
        if (use_gate and dt_bias is not None)
        else None
    )

    if layout == "TND":
        cu = cu_seqlens.cpu().tolist()
        batch = len(cu) - 1
        hq, hv = q_ref.shape[1], v_ref.shape[1]
    elif layout == "BSND":
        batch, length, hq, _ = q_ref.shape
        hv = v_ref.shape[2]
        used = seqused.cpu().tolist()
    else:
        batch, hq, length, _ = q_ref.shape
        hv = v_ref.shape[1]
        used = seqused.cpu().tolist()

    scale_val = (q_ref.shape[-1] ** -0.5) if scale is None else float(scale)
    ratio = hv // hq
    out_ref = (
        torch.zeros_like(v_ref)
        if layout == "TND"
        else torch.zeros((batch, length, hv, v_ref.shape[-1]), dtype=torch.float64)
    )

    final_states = []
    for b in range(batch):
        if layout == "TND":
            s, e = cu[b], cu[b + 1]
            qb, kb, vb, gb, bb = (
                q_ref[s:e],
                k_ref[s:e],
                v_ref[s:e],
                g_ref[s:e],
                beta_ref[s:e],
            )
            seq_len = e - s
        elif layout == "BSND":
            seq_len = used[b]
            qb, kb, vb = q_ref[b, :seq_len], k_ref[b, :seq_len], v_ref[b, :seq_len]
            gb, bb = g_ref[b, :seq_len], beta_ref[b, :seq_len]
        else:
            seq_len = used[b]
            qb = q_ref[b, :, :seq_len].transpose(0, 1)
            kb = k_ref[b, :, :seq_len].transpose(0, 1)
            vb = v_ref[b, :, :seq_len].transpose(0, 1)
            gb, bb = g_ref[b, :seq_len], beta_ref[b, :seq_len]

        if use_l2norm:
            qb = qb * torch.rsqrt((qb * qb).sum(-1, keepdim=True) + 1e-6)
            kb = kb * torch.rsqrt((kb * kb).sum(-1, keepdim=True) + 1e-6)
        if ratio > 1:
            qb = qb.repeat_interleave(ratio, dim=1)
            kb = kb.repeat_interleave(ratio, dim=1)
        if use_gate:
            x = gb + (b_ref[None, :] if b_ref is not None else 0.0)
            gb = -torch.exp(a_ref)[None, :] * F.softplus(x)
        if use_beta:
            bb = torch.sigmoid(bb)
            if allow_neg_eigval:
                bb = bb * 2.0

        state = (
            h0_ref[b]
            if h0_ref is not None
            else torch.zeros(
                (hv, v_ref.shape[-1], q_ref.shape[-1]), dtype=torch.float64
            )
        )
        outs = []
        for t in range(seq_len):
            state = state * torch.exp(gb[t])[:, None, None]
            pred = (state * kb[t][:, None, :]).sum(-1)
            corr = bb[t][:, None] * (vb[t] - pred)
            state = state + corr[:, :, None] * kb[t][:, None, :]
            outs.append((state * qb[t][:, None, :]).sum(-1) * scale_val)
        seq_out = torch.stack(outs, dim=0)
        if layout == "TND":
            out_ref[s:e] = seq_out
        else:
            out_ref[b, :seq_len] = seq_out
        final_states.append(state)

    final_ref = torch.stack(final_states, dim=0)
    loss = (out_ref * grad_out.cpu().double()).sum()
    if output_final_state and grad_final is not None:
        loss = loss + (final_ref * grad_final.cpu().double()).sum()
    leaves = [
        x
        for x in (q_ref, k_ref, v_ref, g_ref, beta_ref, h0_ref, a_ref, b_ref)
        if x is not None
    ]
    grads = torch.autograd.grad(loss, leaves)
    it = iter(grads)
    return (
        out_ref,
        final_ref if output_final_state else None,
        {
            name: next(it) if x is not None else None
            for name, x in zip(
                ("q", "k", "v", "g", "beta", "h0", "a", "b"),
                (q_ref, k_ref, v_ref, g_ref, beta_ref, h0_ref, a_ref, b_ref),
            )
        },
    )


def test_combined_metadata_capture_identity(monkeypatch):
    """A second split must reuse the warmed tail and detect in-place edits."""
    binding = importlib.import_module("attention.flash_gdn.torch_extension.flash_gdn")
    producer = binding._dsl_module("flash_gdn_metadata")
    cu = torch.tensor([0, 65], dtype=torch.int32)
    v = torch.empty(65, 4, 128)
    capacity = producer.metadata_capacity_upper_bound(
        1, 65, is_packed=True, value_heads=4
    )
    forward = torch.zeros(capacity, dtype=torch.int32)
    forward._flash_gdn_schedule = dict(
        owner=id(forward),
        spec="spec",
        core_num=32,
        cu_seqlens=cu,
        seqused=None,
        lengths=(65,),
        template=2,
    )
    backward = torch.zeros(36, dtype=torch.int32)
    backward._gdn_graph_metadata = dict(
        owner=id(backward),
        spec=("cpu", "TND", 1, 2, 4, 65),
        lengths=(cu, None),
        versions=(backward._version, cu._version, None),
        info=None,
    )
    monkeypatch.setattr(producer, "flash_gdn_fwd_metadata", lambda *a, **kw: forward)
    ops = SimpleNamespace(flash_gdn_grad_metadata=lambda *a, **kw: backward)
    monkeypatch.setattr(binding, "_grad_ops", lambda: ops)
    md = binding._metadata(
        cu, batch_size=1, nheads_qk=2, nheads_v=4, seqlens=65, enable_grad=True
    )
    _, warm = binding._split_metadata(v, md, cu, "TND")
    warm._gdn_graph_metadata["info"] = object()
    head, tail = binding._split_metadata(v, md, cu, "TND")
    assert producer._capture_schedule(head, "spec", cu, None, v.device, 32) == (
        (65,),
        2,
    )
    assert tail is warm and tail._gdn_graph_metadata["owner"] == id(tail)
    assert tail._gdn_graph_metadata["versions"][0] == tail._version
    md[-1] += 1
    assert tail._gdn_graph_metadata["versions"][0] != tail._version
    with pytest.raises(ValueError, match="changed"):
        producer._capture_schedule(head, "spec", cu, None, v.device, 32)


@pytest.mark.parametrize("layout", ["TND", "BSND", "BNSD"])
@pytest.mark.parametrize("disable_recompute", [False, True])
def test_meta_autograd_contract(extension, layout, disable_recompute):
    batch, length, hq, hv, dim = 2, 65, 2, 4, 128
    if layout == "TND":
        q_s, v_s, g_s = (length, hq, dim), (length, hv, dim), (length, hv)
        cu = torch.tensor([0, 30, 65], dtype=torch.int32, device="meta")
        seqused = None
    elif layout == "BSND":
        q_s, v_s, g_s = (
            (batch, length, hq, dim),
            (batch, length, hv, dim),
            (batch, length, hv),
        )
        cu = None
        seqused = torch.tensor([length, length], dtype=torch.int32, device="meta")
    else:
        q_s, v_s, g_s = (
            (batch, hq, length, dim),
            (batch, hv, length, dim),
            (batch, length, hv),
        )
        cu = None
        seqused = torch.tensor([length, length], dtype=torch.int32, device="meta")

    md = extension.flash_gdn_metadata(
        cu,
        seqused,
        batch_size=batch,
        nheads_qk=hq,
        nheads_v=hv,
        seqlens=length,
        enable_grad=True,
        layout=layout,
    )
    assert md.device.type == "meta"

    q = torch.empty(q_s, dtype=torch.bfloat16, device="meta", requires_grad=True)
    k = torch.empty(q_s, dtype=torch.bfloat16, device="meta", requires_grad=True)
    v = torch.empty(v_s, dtype=torch.bfloat16, device="meta", requires_grad=True)
    g = torch.empty(g_s, dtype=torch.bfloat16, device="meta", requires_grad=True)
    beta = torch.empty(g_s, dtype=torch.bfloat16, device="meta", requires_grad=True)
    h0 = torch.empty(
        (batch, hv, dim, dim), dtype=torch.bfloat16, device="meta", requires_grad=True
    )
    a_log = torch.empty((hv,), dtype=torch.float32, device="meta", requires_grad=True)
    dt_bias = torch.empty((hv,), dtype=torch.float32, device="meta", requires_grad=True)

    out, final, chunks = extension.flash_gdn(
        q,
        k,
        v,
        g,
        beta,
        md,
        h0,
        a_log,
        dt_bias,
        cu,
        None,
        seqused,
        output_final_state=True,
        return_intermediate_states=not disable_recompute,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        disable_recompute=disable_recompute,
        layout=layout,
    )
    assert out.device.type == "meta" and final.dtype == torch.bfloat16
    assert (chunks is not None) == disable_recompute
    if chunks is not None:
        assert not chunks.requires_grad
    (out.sum() + final.sum()).backward()
    assert q.grad.shape == q.shape
    assert g.grad.shape == g.shape
    assert h0.grad.dtype == torch.bfloat16
    assert a_log.grad.shape == (hv,)
    assert dt_bias.grad.shape == (hv,)

    # Only the final state contributes to the loss. BNSD still needs a BSND
    # zero output gradient, and only q should participate in the backward.
    _, final_only, _ = extension.flash_gdn(
        q,
        k.detach(),
        v.detach(),
        g.detach().float(),
        beta.detach().float(),
        md,
        cu_seqlens=cu,
        seqused=seqused,
        layout=layout,
        output_final_state=True,
        disable_recompute=disable_recompute,
    )
    assert torch.autograd.grad(final_only.sum(), q)[0].shape == q.shape

    with torch.no_grad():
        plain, _, intermediate = extension.flash_gdn(
            q,
            k,
            v,
            g.float(),
            beta.float(),
            md,
            cu_seqlens=cu,
            seqused=seqused,
            layout=layout,
            disable_recompute=disable_recompute,
            return_intermediate_states=not disable_recompute,
        )
        assert not plain.requires_grad
        assert (intermediate is not None) == (not disable_recompute)

    md_inf = extension.flash_gdn_metadata(
        cu,
        seqused,
        batch_size=batch,
        nheads_qk=hq,
        nheads_v=hv,
        seqlens=length,
        enable_grad=False,
        layout=layout,
    )
    with pytest.raises(ValueError, match="enable_grad=True"):
        extension.flash_gdn(
            q, k, v, g, beta, md_inf, cu_seqlens=cu, seqused=seqused, layout=layout
        )

    with pytest.raises(NotImplementedError, match="Use flash_gdn for autograd"):
        extension.flash_gdn_fwd(
            q, k, v, g, beta, md_inf, cu_seqlens=cu, seqused=seqused, layout=layout
        )

    with torch.inference_mode():
        md_im = extension.flash_gdn_metadata(
            cu,
            seqused,
            batch_size=batch,
            nheads_qk=hq,
            nheads_v=hv,
            seqlens=length,
            enable_grad=True,
            layout=layout,
        )
        assert md_im.numel() == md_inf.numel()
        out_im, _, _ = extension.flash_gdn(
            q,
            k,
            v,
            g,
            beta,
            md_im,
            h0,
            a_log,
            dt_bias,
            cu,
            None,
            seqused,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            layout=layout,
        )
        assert not out_im.requires_grad


@pytest.mark.npu
@pytest.mark.skipif(not _npu_ready(), reason="NPU device required")
@pytest.mark.parametrize(
    "cfg",
    [
        dict(
            layout="TND",
            disable_recompute=False,
            use_l2norm=False,
            use_gate=False,
            use_beta=False,
            has_bias=False,
            allow_neg_eigval=False,
            init_dtype=torch.float32,
            output_final_state=True,
            use_seqused=False,
        ),
        dict(
            layout="TND",
            disable_recompute=True,
            use_l2norm=True,
            use_gate=True,
            use_beta=True,
            has_bias=True,
            allow_neg_eigval=True,
            init_dtype=torch.bfloat16,
            output_final_state=True,
            use_seqused=False,
        ),
        dict(
            layout="BSND",
            disable_recompute=True,
            use_l2norm=True,
            use_gate=True,
            use_beta=True,
            has_bias=False,
            allow_neg_eigval=False,
            init_dtype=torch.float32,
            output_final_state=True,
            use_seqused=True,
        ),
        dict(
            layout="BNSD",
            disable_recompute=False,
            use_l2norm=False,
            use_gate=True,
            use_beta=True,
            has_bias=True,
            allow_neg_eigval=False,
            init_dtype=torch.bfloat16,
            output_final_state=True,
            use_seqused=False,
        ),
        dict(
            layout="TND",
            disable_recompute=True,
            use_l2norm=True,
            use_gate=True,
            use_beta=True,
            has_bias=True,
            allow_neg_eigval=False,
            init_dtype=torch.float32,
            output_final_state=False,
            use_seqused=False,
        ),
    ],
)
def test_npu_autograd_matches_golden(extension, cfg):
    torch.npu.set_device(0)
    torch.manual_seed(123)
    batch, length, hq, hv, dim = 2, 70, 2, 4, 128
    layout = cfg["layout"]
    if layout == "TND":
        q_s, v_s, g_s = (length, hq, dim), (length, hv, dim), (length, hv)
        cu = torch.tensor([0, length // 2, length], dtype=torch.int32, device="npu")
        seqused = None
    elif layout == "BSND":
        q_s, v_s, g_s = (
            (batch, length, hq, dim),
            (batch, length, hv, dim),
            (batch, length, hv),
        )
        cu = None
        seqused = torch.tensor(
            [length, length - 3] if cfg["use_seqused"] else [length, length],
            dtype=torch.int32,
            device="npu",
        )
    else:
        q_s, v_s, g_s = (
            (batch, hq, length, dim),
            (batch, hv, length, dim),
            (batch, length, hv),
        )
        cu = None
        seqused = torch.tensor(
            [length, length - 3] if cfg["use_seqused"] else [length, length],
            dtype=torch.int32,
            device="npu",
        )

    q = (
        (torch.randn(q_s, dtype=torch.float32) * 0.25)
        .to(torch.bfloat16)
        .npu()
        .requires_grad_(True)
    )
    k = (
        (torch.randn(q_s, dtype=torch.float32) * 0.25)
        .to(torch.bfloat16)
        .npu()
        .requires_grad_(True)
    )
    v = (
        (torch.randn(v_s, dtype=torch.float32) * 0.5)
        .to(torch.bfloat16)
        .npu()
        .requires_grad_(True)
    )
    g = (
        (-torch.rand(g_s, dtype=torch.float32) * 0.25 - 0.05)
        .to(torch.bfloat16 if cfg["use_gate"] else torch.float32)
        .npu()
        .requires_grad_(True)
    )
    beta = (
        (torch.rand(g_s, dtype=torch.float32) * 0.6 + 0.1)
        .to(torch.bfloat16 if cfg["use_beta"] else torch.float32)
        .npu()
        .requires_grad_(True)
    )
    h0 = (
        (torch.randn((batch, hv, dim, dim), dtype=torch.float32) * 0.05)
        .to(cfg["init_dtype"])
        .npu()
        .requires_grad_(True)
    )
    a_log = (
        (torch.randn((hv,), dtype=torch.float32) * 0.2).npu().requires_grad_(True)
        if cfg["use_gate"]
        else None
    )
    dt_bias = (
        (torch.randn((hv,), dtype=torch.float32) * 0.1).npu().requires_grad_(True)
        if (cfg["use_gate"] and cfg["has_bias"])
        else None
    )

    md = extension.flash_gdn_metadata(
        cu,
        seqused,
        batch_size=batch,
        nheads_qk=hq,
        nheads_v=hv,
        seqlens=length,
        enable_grad=True,
        layout=layout,
    )
    out, final, chunks = extension.flash_gdn(
        q,
        k,
        v,
        g,
        beta,
        md,
        h0,
        a_log,
        dt_bias,
        cu,
        None,
        seqused,
        output_final_state=cfg["output_final_state"],
        use_qk_l2norm_in_kernel=cfg["use_l2norm"],
        use_gate_in_kernel=cfg["use_gate"],
        use_beta_sigmoid_in_kernel=cfg["use_beta"],
        allow_neg_eigval=cfg["allow_neg_eigval"],
        disable_recompute=cfg["disable_recompute"],
        layout=layout,
    )
    assert (chunks is not None) == cfg["disable_recompute"]
    grad_out = (torch.randn_like(out, dtype=torch.float32) * 0.2).to(torch.bfloat16)
    grad_final = (
        (torch.randn_like(final, dtype=torch.float32) * 0.1).to(cfg["init_dtype"])
        if cfg["output_final_state"]
        else None
    )
    loss = (out.float() * grad_out.float()).sum()
    if cfg["output_final_state"]:
        loss = loss + (final.float() * grad_final.float()).sum()
    loss.backward()
    torch.npu.synchronize()

    out_ref, final_ref, grads_ref = _golden_autograd(
        q,
        k,
        v,
        g,
        beta,
        h0,
        a_log,
        dt_bias,
        cu,
        seqused,
        output_final_state=cfg["output_final_state"],
        use_l2norm=cfg["use_l2norm"],
        use_gate=cfg["use_gate"],
        use_beta=cfg["use_beta"],
        allow_neg_eigval=cfg["allow_neg_eigval"],
        layout=layout,
        grad_out=grad_out,
        grad_final=grad_final,
    )

    torch.testing.assert_close(
        out.detach().cpu().float(), out_ref.float(), atol=2e-2, rtol=2e-2
    )
    if cfg["output_final_state"]:
        torch.testing.assert_close(
            final.detach().cpu().float(), final_ref.float(), atol=2e-2, rtol=2e-2
        )

    checks = [
        (q.grad, grads_ref["q"], 3e-2, 3e-2),
        (k.grad, grads_ref["k"], 3e-2, 3e-2),
        (v.grad, grads_ref["v"], 3e-2, 3e-2),
        (g.grad, grads_ref["g"], 3e-2, 3e-2),
        (beta.grad, grads_ref["beta"], 3e-2, 3e-2),
        (
            h0.grad,
            grads_ref["h0"],
            2e-2 if cfg["init_dtype"] == torch.bfloat16 else 5e-3,
            2e-2,
        ),
    ]
    if cfg["use_gate"]:
        checks.append((a_log.grad, grads_ref["a"], 3e-2, 3e-2))
        if cfg["has_bias"]:
            checks.append((dt_bias.grad, grads_ref["b"], 3e-2, 3e-2))

    for actual, ref, atol, rtol in checks:
        assert actual is not None
        torch.testing.assert_close(
            actual.cpu().float(), ref.float(), atol=atol, rtol=rtol
        )
