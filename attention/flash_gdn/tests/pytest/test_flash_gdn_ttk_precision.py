# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU-only precision-policy, input-generation, and independent-reference checks."""

import importlib.util
import itertools
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def _load_spec():
    spec = importlib.util.spec_from_file_location(
        "_gdn_ut_precision_spec", ASSETS / "spec.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SPEC = _load_spec()
INPUTS = SPEC.load_impl_module("inputs")
GOLDEN = SPEC.load_impl_module("golden")
NPU_PREPROCESS = SPEC.load_impl_module("npu_preprocess")
OUTPUT_CONTRACT = SPEC.load_impl_module("output_contract")
CROSS_CHECK = SPEC.load_impl_module("cross_check")


def _case(layout, flags, length=65, *, inference=True, disable_recompute=True):
    gen = torch.Generator().manual_seed(71)
    lengths = [length, max(1, length - 2)]
    attrs = dict(
        layout=layout,
        inference=inference,
        disable_recompute=disable_recompute,
        valid_lengths=lengths,
        cu_seqlens_value=[0, lengths[0], sum(lengths)] if layout == "TND" else None,
        seqused_value=None if layout == "TND" else lengths,
        initial_state_mode="random",
        dt_bias_mode="random",
        output_final_state=True,
        return_intermediate_states=True,
        use_qk_l2norm_in_kernel=flags[0],
        use_gate_in_kernel=flags[1],
        use_beta_sigmoid_in_kernel=flags[2],
        allow_neg_eigval=flags[2],
    )

    def rand(shape):
        return torch.randn(shape, generator=gen)

    def pack(value, *, scalar=False):
        if layout == "TND":
            return torch.cat([value[b, :n] for b, n in enumerate(lengths)]).contiguous()
        if layout == "BNSD" and not scalar:
            return value.transpose(1, 2).contiguous()
        return value

    q, k = [(rand((2, length, 1, 128)) * 0.08).bfloat16() for _ in range(2)]
    v = rand((2, length, 2, 128)).bfloat16()
    g = rand((2, length, 2)) if flags[1] else -rand((2, length, 2)).abs() * 0.1
    beta = rand((2, length, 2)) if flags[2] else rand((2, length, 2)).sigmoid()
    g = g.bfloat16() if flags[1] else g
    beta = beta.bfloat16() if flags[2] else beta
    # Neither CPU reference reads metadata content or launches its producer.
    inputs = [
        pack(q),
        pack(k),
        pack(v),
        pack(g, scalar=True),
        pack(beta, scalar=True),
        torch.zeros(14, dtype=torch.int32),
        rand((2, 2, 128, 128)) * 0.02,
        torch.tensor([-1.2, -0.7]),
        torch.tensor([0.1, -0.2]),
        torch.tensor([0, lengths[0], sum(lengths)], dtype=torch.int32)
        if layout == "TND"
        else None,
        None if layout == "TND" else torch.tensor(lengths, dtype=torch.int32),
    ]
    return inputs, attrs


@pytest.mark.parametrize("layout", ["TND", "BSND", "BNSD"])
@pytest.mark.parametrize("flags", list(itertools.product([False, True], repeat=3)))
def test_npu_chunk_peer_matches_high_precision_golden(layout, flags):
    inputs, attrs = _case(layout, flags)
    before = [x.clone() if x is not None else None for x in inputs]
    config = INPUTS.configuration(inputs, attrs)
    high = GOLDEN.reference(
        inputs,
        config,
        kind="high_precision",
        device_mode="cpu",
        promote_low_precision=False,
    )
    peer = GOLDEN.reference(
        inputs, config, kind="npu_chunk", device_mode="cpu", promote_low_precision=False
    )
    assert len(high) == len(peer) == 3
    for index, (actual, expected) in enumerate(zip(peer, high)):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        a, b = actual.float(), expected.float()
        delta = a - b
        assert (
            delta.square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-8)
        ).item() < 0.01
        assert (delta.abs().max() / b.abs().max().clamp_min(1e-8)).item() < 0.03
    for actual, expected in zip(inputs, before):
        if expected is None:
            assert actual is None
        else:
            assert torch.equal(actual, expected)


@pytest.mark.parametrize("kind", ["high_precision", "npu_chunk"])
def test_tnd_chunk_state_slots_for_aligned_sequence_boundary(kind):
    inputs, attrs = _case("TND", (False, False, False), length=64)
    config = INPUTS.configuration(inputs, attrs)
    chunks = GOLDEN.reference(
        inputs, config, kind=kind, device_mode="cpu", promote_low_precision=False
    )[2]
    assert chunks.dtype == torch.bfloat16
    assert torch.equal(chunks[0], inputs[6][0].bfloat16())
    assert torch.count_nonzero(chunks[1]) == 0
    assert torch.equal(chunks[2], inputs[6][1].bfloat16())


def test_golden_matches_scalar_recurrence_across_chunk_boundary():
    inputs, attrs = _case("BNSD", (False, False, False), length=65)
    for tensor in inputs[:3]:
        tensor.zero_()
    inputs[0][..., 0] = inputs[1][..., 0] = 1
    inputs[2] = inputs[2].float()
    inputs[2][..., 0] = 4
    inputs[3].fill_(-0.25)
    inputs[3][:, 4, :] = -1e18
    inputs[4].fill_(0.5)
    inputs[6] = torch.zeros_like(inputs[6], dtype=torch.float64)
    inputs[6][..., 0, 0] = 2
    attrs.update(scale=1.0)
    config = INPUTS.configuration(inputs, attrs)

    expected = []
    state = 2.0
    for log_gate in inputs[3][0, :, 0].tolist():
        state = 0.5 * (state * math.exp(log_gate) + 4.0)
        expected.append(state)

    out, final, chunks = GOLDEN.reference(
        inputs,
        config,
        kind="high_precision",
        device_mode="cpu",
        promote_low_precision=True,
    )
    torch.testing.assert_close(
        out[0, :, 0, 0], torch.tensor(expected, dtype=torch.float32)
    )
    assert final[0, 0, 0, 0].item() == pytest.approx(expected[-1], rel=1e-13)
    assert chunks[0, 1, 0, 0, 0].item() == pytest.approx(expected[63], rel=1e-7)


def test_npu_chunk_peer_analytic_two_token_case():
    inputs, attrs = _case("TND", (False, False, False), length=2)
    for tensor in inputs[:3]:
        tensor.zero_()
    inputs[0][..., 0] = inputs[1][..., 0] = 1
    inputs[2][:, :, 0] = torch.tensor([1.0, 4.0, 7.0])[:, None]
    inputs[3].zero_()
    inputs[4].fill_(0.5)
    attrs.update(initial_state_mode="none", scale=1.0)
    config = INPUTS.configuration(inputs, attrs)
    result = GOLDEN.reference(
        inputs, config, kind="npu_chunk", device_mode="cpu", promote_low_precision=False
    )
    assert result[0][:, 0, 0].tolist() == [0.5, 2.25, 3.5]
    assert result[1][:, 0, 0, 0].tolist() == [2.25, 3.5]
    assert torch.count_nonzero(result[2]) == 0


@pytest.mark.parametrize(
    "state,chunk,state_dtype",
    [
        (False, False, torch.float32),
        (True, False, torch.float32),
        (True, True, torch.float32),
        (True, True, torch.bfloat16),
    ],
)
def test_op_golden_ci_no_promote_and_promote_both_return_promoted_dtypes(
    state, chunk, state_dtype
):
    inputs, attrs = _case("BSND", (True, True, True), length=3)
    inputs[6] = inputs[6].to(state_dtype)
    attrs.update(output_final_state=state, return_intermediate_states=chunk)
    op_spec = SPEC.FlashGdnOpTestSpec

    promoted = [
        None
        if x is None
        else x.float()
        if x.dtype == torch.bfloat16
        else x.double()
        if x.dtype == torch.float32
        else x
        for x in inputs
    ]
    # 1. Explicit Promote mode (remote cross_check)
    high_promoted = op_spec.golden(
        *promoted[:10],
        cu_seqlens_cpu=None,
        seqused=promoted[10],
        **attrs,
        device_mode="cpu",
    )
    # 2. CI ops_st_test.sh mode (NO --golden-mode Promote: raw BF16/FP32 inputs)
    high_ci = op_spec.golden(
        *inputs[:10],
        cu_seqlens_cpu=None,
        seqused=inputs[10],
        **attrs,
        device_mode="cpu",
    )
    peer = op_spec.third_party["torch"](
        *inputs[:10],
        cu_seqlens_cpu=None,
        seqused=inputs[10],
        **attrs,
        device_mode="cpu",
    )

    expected_final_promoted = (
        torch.float32 if state_dtype == torch.bfloat16 else torch.float64
    )
    assert len(high_promoted) == len(high_ci) == len(peer) == 3
    for high in (high_promoted, high_ci):
        assert high[0].dtype == torch.float32
        assert (high[1] is not None) == state
        assert (high[2] is not None) == chunk
        if state:
            assert high[1].dtype == expected_final_promoted
        if chunk:
            assert high[2].dtype == torch.float32
    assert peer[0].dtype == torch.bfloat16
    if state:
        assert peer[1].dtype == state_dtype
    if chunk:
        assert peer[2].dtype == torch.bfloat16


def test_non_inference_forward_chunk_states_and_direct_u():
    # Outside inference_mode, no_grad still follows the explicit output request.
    inputs, attrs = _case(
        "BSND", (True, True, True), length=65, inference=False, disable_recompute=True
    )
    attrs["return_intermediate_states"] = True
    cfg_on = INPUTS.configuration(inputs, attrs)
    assert INPUTS.chunk_states_enabled(cfg_on)
    # Populate persistent metadata header so npu_chunk exercises direct_u=True.
    inputs[5][INPUTS.HEADER_MAGIC] = INPUTS.MAGIC
    inputs[5][INPUTS.HEADER_TEMPLATE] = 2
    high_on = GOLDEN.reference(
        inputs,
        cfg_on,
        kind="high_precision",
        device_mode="cpu",
        promote_low_precision=False,
    )
    peer_on = GOLDEN.reference(
        inputs, cfg_on, kind="npu_chunk", device_mode="cpu", promote_low_precision=False
    )
    assert high_on[2] is not None and peer_on[2] is not None
    assert high_on[2].shape == peer_on[2].shape

    attrs["return_intermediate_states"] = False
    cfg_off = INPUTS.configuration(inputs, attrs)
    assert not INPUTS.chunk_states_enabled(cfg_off)
    high_off = GOLDEN.reference(
        inputs,
        cfg_off,
        kind="high_precision",
        device_mode="cpu",
        promote_low_precision=False,
    )
    assert high_off[2] is None
    attrs["disable_recompute"] = False
    attrs["return_intermediate_states"] = True
    assert INPUTS.chunk_states_enabled(INPUTS.configuration(inputs, attrs))


def test_direct_op_spec_perf_inputs_normal_bias_and_pre_compare():
    op_spec = SPEC.FlashGdnOpTestSpec

    t, hq, hv = 16, 1, 2
    slots = [
        torch.empty((t, hq, 128), dtype=torch.bfloat16),
        torch.empty((t, hq, 128), dtype=torch.bfloat16),
        torch.empty((t, hv, 128), dtype=torch.bfloat16),
        torch.empty((t, hv), dtype=torch.bfloat16),
        torch.empty((t, hv), dtype=torch.bfloat16),
        None,  # dynamic (-1,) metadata slot
        torch.empty((1, hv, 128, 128), dtype=torch.float32),
        torch.empty((hv,), dtype=torch.float32),
        torch.empty((hv,), dtype=torch.float32),
        torch.empty((2,), dtype=torch.int32),
        None,
    ]
    attrs = dict(
        layout="TND",
        inference=True,
        valid_lengths=[t],
        initial_state_mode="zero",
        dt_bias_mode="normal",
        seed=101,
        cu_seqlens_value=[0, t],
        seqused_value=None,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        output_final_state=True,
        return_intermediate_states=False,
        disable_recompute=True,
        allow_neg_eigval=False,
        scale=128**-0.5,
        test_config='{"kind":"performance","warmup_count":10,"sample_count":50,"category":"profiling"}',
        testcase_name="GDN-PERF-SYNTH",
    )
    assert (
        op_spec.customize_inputs(
            *slots[:10], cu_seqlens_cpu=None, seqused=slots[10], **attrs
        )
        is None
    )
    expected_bias = torch.randn(
        (hv,),
        generator=torch.Generator(device="cpu").manual_seed(101),
        dtype=torch.float32,
    )
    assert torch.equal(slots[8], expected_bias)
    assert torch.equal(slots[6], torch.zeros_like(slots[6]))
    assert slots[9].tolist() == [0, t]

    # pre_compare resets inference_mode and masks out-of-contract BSND padding.
    NPU_PREPROCESS.enter_mode({"inference": True, "no_grad": True})
    assert torch.is_inference_mode_enabled()
    NPU_PREPROCESS.set_active_case(
        dict(
            id="MASK-CHECK",
            layout="BSND",
            batch_size=2,
            seqlens=4,
            nheads_v=2,
            valid_lengths=[2, 1],
        )
    )
    dirty_out = torch.ones((2, 4, 2, 128), dtype=torch.bfloat16)
    masked = op_spec.pre_compare(dirty_out, None, None, dirty_out.float(), None, None)
    assert not torch.is_inference_mode_enabled()
    assert torch.count_nonzero(masked[0][0, 2:]) == 0
    assert torch.count_nonzero(masked[0][1, 1:]) == 0
    assert torch.count_nonzero(masked[3][0, 2:]) == 0
    assert torch.count_nonzero(masked[3][1, 1:]) == 0

    # Stale active-case shape mismatch must raise instead of silently masking wrong dims.
    NPU_PREPROCESS.set_active_case(
        dict(
            id="STALE-CHECK",
            layout="BSND",
            batch_size=3,
            seqlens=4,
            nheads_v=2,
            valid_lengths=[2, 1, 1],
        )
    )
    with pytest.raises(ValueError, match="out shape mismatch"):
        op_spec.pre_compare(dirty_out, None, None, dirty_out.float(), None, None)
    NPU_PREPROCESS.clear_active_case()


def test_expect_error_passthrough_and_nonfinite_inputs():
    # expect_error=True bypasses inputs.configuration() and populates matching 1D lengths.
    bad_q = torch.zeros((2, 2, 128), dtype=torch.float32)  # illegal rank/dtype for BSND
    seqused = torch.zeros((2,), dtype=torch.int32)
    assert (
        INPUTS.customize_op_inputs(
            bad_q,
            bad_q,
            bad_q,
            torch.zeros((2, 2)),
            torch.zeros((2, 2)),
            None,
            None,
            None,
            None,
            None,
            None,
            seqused,
            layout="BSND",
            expect_error=True,
            seqused_value=[5, 7],
        )
        is None
    )
    assert seqused.tolist() == [5, 7]

    # Non-finite ranges skip L2Norm / gate / sigmoid pre-transforms so inf/nan reach the op.
    inputs, attrs = _case("BSND", (False, False, False), length=4)
    c = INPUTS.configuration(inputs, attrs)
    ranges = (
        (float("inf"), float("inf")),
        (float("-inf"), float("-inf")),
        (float("nan"), float("nan")),
        (float("inf"), float("inf")),
        (float("nan"), float("nan")),
        (0, 0),
        (0.0, 0.0),
        (None, None),
        (None, None),
        (None, None),
        (None, None),
    )
    generated = INPUTS.make(c, input_ranges=ranges)
    assert torch.isposinf(generated[0]).all()
    assert torch.isneginf(generated[1]).all()
    assert torch.isnan(generated[2]).all()
    assert torch.isposinf(generated[3]).all()
    assert torch.isnan(generated[4]).all()


def test_length_priority_and_csv_dim_overrides():
    inputs, attrs = _case("BSND", (False, False, False), length=10)
    # seqused_value takes precedence over valid_lengths
    attrs["valid_lengths"] = [10, 10]
    attrs["seqused_value"] = [4, 7]
    c = INPUTS.configuration(inputs, attrs)
    assert c["valid_lengths"] == [4, 7]
    assert c["cu"] == [0, 4, 11]

    # TND cu_seqlens_value takes precedence over valid_lengths
    tnd_inputs, tnd_attrs = _case("TND", (False, False, False), length=10)
    tnd_attrs["valid_lengths"] = [1, 17]
    tnd_attrs["cu_seqlens_value"] = [0, 8, 18]
    c_tnd = INPUTS.configuration(tnd_inputs, tnd_attrs)
    assert c_tnd["valid_lengths"] == [8, 10]

    # 11-positional-arg call shape (installed schema without positional cu_seqlens_cpu):
    # seqused Tensor passed at positional slot 10 is normalized into seqused.
    _, extracted_inputs, extracted_cfg = INPUTS.extract_op_inputs_and_config(
        *inputs,
        extra_kwargs=attrs,
        layout="BSND",
    )
    assert extracted_inputs[10] is inputs[10]
    assert extracted_cfg["valid_lengths"] == [4, 7]


def test_native_ttk_l2_resolution_and_local_cross_check_cache():
    resolve = pytest.importorskip("ttk.core_modules.common.comparison.resolve")
    cross = pytest.importorskip("ttk.core_modules.common.comparison.cross_check")
    import numpy as np

    remote_tol = SPEC.FlashGdnOpTestSpec.__dict__["tolerance"]._remote_tol
    standards = resolve.resolve_tolerance(
        remote_tol, None, None, ["bfloat16", "float32"], None
    )
    assert resolve.needs_promote_golden(standards)
    for standard, small, atol in zip(standards, [2**-8, 2**-14], [2**-16, 2**-30]):
        assert standard.token == "cross_check"
        options = standard.params
        assert options["level"] == "L2"
        assert [options[k] for k in ("mare_ratio", "mere_ratio", "rmse_ratio")] == [
            2.0,
            1.2,
            1.2,
        ]
        assert options["small_value"] == small and options["small_value_atol"] == atol
        kwargs = dict(output_idx=0, output_dtype="float32", options=options)
        golden = np.ones(8)
        peer = golden + 0.01
        good = cross.CrossCheckComparison(
            peer, golden, third_party=peer, **kwargs
        ).compare_impl()
        bad = cross.CrossCheckComparison(
            golden + 0.03, golden, third_party=peer, **kwargs
        ).compare_impl()
        missing = cross.CrossCheckComparison(
            peer, golden, third_party=None, **kwargs
        ).compare_impl()
        assert good.is_pass and not bad.is_pass and not missing.is_pass

    # Local cross_check fallback: per-case cache & empty/bool handling.
    CROSS_CHECK._THIRD_PARTY_CACHE.clear()
    inputs, attrs = _case("BSND", (True, True, True), length=3)
    c = INPUTS.configuration(inputs, attrs)
    golden_out = GOLDEN.reference(
        inputs, c, kind="high_precision", device_mode="cpu", promote_low_precision=True
    )
    peer_out = GOLDEN.reference(
        inputs, c, kind="npu_chunk", device_mode="cpu", promote_low_precision=False
    )
    ctx = SimpleNamespace(
        testcase_name="LOCAL-CACHE-TEST",
        input_tensors=tuple(inputs),
        attributes=attrs,
        api_name="torch.ops.cann_ops_transformer.flash_gdn",
    )
    results = CROSS_CHECK.compare_op(*peer_out, *golden_out, compare_context=ctx)
    assert isinstance(results, list) and len(results) == 3
    assert all(r["pass"] for r in results), results
    assert len(CROSS_CHECK._THIRD_PARTY_CACHE) == 1
    # Bool binary_equal path for invalid/meta adapter outputs.
    bool_res = CROSS_CHECK.compare_adapter(
        torch.ones(1, dtype=torch.bool),
        torch.ones(1, dtype=torch.bool),
        compare_context=SimpleNamespace(testcase_name="BOOL-TEST"),
    )
    assert bool_res["pass"]
    CROSS_CHECK._THIRD_PARTY_CACHE.clear()
