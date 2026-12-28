# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host graph-boundary regression and opt-in installed-Native replay tests."""

import importlib
import json
import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def modules(request):
    # Source Host tests and installed-public-API NPU tests must not register
    # two copies of the Torch binding in the same process.
    prefix = (
        "cann_ops_transformer.ops.attention.flash_gdn."
        if request.node.get_closest_marker("npu") is not None
        else "attention.flash_gdn."
    )
    forward = importlib.import_module(prefix + "op_dsl.flash_gdn")
    metadata = importlib.import_module(prefix + "op_dsl.flash_gdn_metadata")
    staged = importlib.import_module(prefix + "op_dsl.flash_gdn_staged")
    spec = importlib.import_module("attention.flash_gdn.tests.assets.spec")
    return (
        forward,
        metadata,
        staged,
        spec.load_impl_module("graph"),
        spec.load_impl_module("npu_preprocess"),
    )


@pytest.fixture
def compile_factory(modules, monkeypatch):
    """Use the SDK's real cache keys and lifetime rules without compiling on Host."""
    forward = modules[0]
    factory = forward.compile_cache(forward._get_compiled_kernel.__wrapped__)
    monkeypatch.setattr(forward, "_get_compiled_kernel", factory)
    compiler = Mock(
        side_effect=lambda *args: SimpleNamespace(closed=False, close=Mock())
    )
    monkeypatch.setattr(factory, "_compile", compiler)
    yield forward, compiler
    forward.clear_caches()


@pytest.mark.parametrize("state", ["missing", "closed", "opp", "collecting", "fork"])
def test_capture_provider_lookup_never_compiles_or_closes(
    compile_factory, monkeypatch, state
):
    forward, compiler = compile_factory
    monkeypatch.setenv("CANNBOTDSL_BINARY_MODE", "require")
    args = (forward.TEMPLATE_STAGED, True, False, True)
    provider = forward._get_compiled_kernel(*args)
    assert forward._get_cached_kernel(*args) is provider
    if state == "missing":
        args = (*args[:-1], False)
    elif state == "closed":
        provider.closed = True
    elif state == "opp":
        monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", "/other/vendor")
    elif state == "collecting":
        monkeypatch.setattr(forward, "current_collection", lambda: object())
    elif state == "fork":
        monkeypatch.setattr(forward._get_compiled_kernel, "_pid", -1)
    with pytest.raises(ValueError, match="warm up|AOT collection"):
        forward._get_cached_kernel(*args)
    compiler.assert_called_once()
    provider.close.assert_not_called()


def test_compile_cache_reuse_and_release(compile_factory):
    forward, compiler = compile_factory
    factory = forward._get_compiled_kernel
    staged = factory(forward.TEMPLATE_STAGED)
    assert factory(forward.TEMPLATE_STAGED, True, True, True) is staged
    persistent = factory(forward.TEMPLATE_PERSISTENT)
    assert persistent is not staged
    assert compiler.call_count == 2
    forward.clear_caches()
    staged.close.assert_called_once()
    persistent.close.assert_called_once()
    with pytest.raises(ValueError, match="warm up"):
        forward._get_cached_kernel(forward.TEMPLATE_PERSISTENT, True, True, True)
    assert factory(forward.TEMPLATE_PERSISTENT) is not persistent


@pytest.mark.parametrize("cached", [False, True])
def test_capture_constants_are_lookup_only(modules, monkeypatch, cached):
    staged = modules[2]
    ref = torch.empty(1)
    constant = object()
    key = ("cpu", None, torch.float16)
    monkeypatch.setattr(
        staged, "_STAGE1_CONSTANTS_CACHE", {key: constant} if cached else {}
    )
    eye = Mock(side_effect=AssertionError("capture must not initialize constants"))
    monkeypatch.setattr(staged.torch, "eye", eye)
    if cached:
        assert staged._stage1_constants_for(ref, capture=True) is constant
    else:
        with pytest.raises(ValueError, match="flash_gdn: warm up constants"):
            staged._stage1_constants_for(ref, capture=True)
    eye.assert_not_called()


def test_metadata_generation_rejects_capture_before_data_read(modules, monkeypatch):
    metadata = modules[1]
    real_device = torch.device

    def device(*args):
        return (
            real_device("privateuseone:0") if args[0] == "npu" else real_device(*args)
        )

    monkeypatch.setattr(metadata.torch, "device", device)
    monkeypatch.setattr(
        metadata.torch, "npu", SimpleNamespace(current_device=lambda: 0), raising=False
    )
    monkeypatch.setattr(metadata, "_is_graph_capturing", lambda _: True)
    read = Mock(side_effect=AssertionError("must reject before host read"))
    compile_aicpu = Mock(side_effect=AssertionError("must reject before AICPU compile"))
    monkeypatch.setattr(metadata, "read_lengths", read)
    monkeypatch.setattr(metadata, "_get_aicpu_kernel", compile_aicpu)
    with pytest.raises(ValueError, match="outside NPU Graph capture"):
        metadata.flash_gdn_metadata(
            torch.tensor([0, 2], dtype=torch.int32),
            batch_size=1,
            nheads_qk=1,
            nheads_v=1,
            seqlens=2,
        )
    read.assert_not_called()
    compile_aicpu.assert_not_called()


def test_capture_query_uses_requested_device(modules, monkeypatch):
    metadata = modules[1]
    select = Mock(return_value=nullcontext())
    query = Mock(return_value=True)
    monkeypatch.setattr(
        metadata.torch,
        "npu",
        SimpleNamespace(
            device=select,
            is_current_stream_capturing=query,
        ),
        raising=False,
    )
    device = torch.device("privateuseone:1")
    assert metadata._is_graph_capturing(device)
    select.assert_called_once_with(device)
    assert not metadata._is_graph_capturing("meta")
    query.assert_called_once()


def _schedule(metadata, cu, spec, template=1, seqused=None):
    metadata._flash_gdn_schedule = dict(
        owner=id(metadata),
        spec=tuple(spec),
        core_num=32,
        cu_seqlens=cu,
        seqused=seqused,
        lengths=(2,),
        template=template,
        versions=tuple(
            None if t is None else t._version for t in (metadata, cu, seqused)
        ),
    )


@pytest.mark.parametrize(
    "change", ["none", "metadata_clone", "length_clone", "mutated", "shape"]
)
def test_capture_schedule_requires_original_unchanged_objects(modules, change):
    metadata = modules[1]
    spec = metadata.SequenceSpec(1, 1, 1, 2, "TND")
    md = torch.empty(32, dtype=torch.int32)
    cu = torch.tensor([0, 2], dtype=torch.int32)
    _schedule(md, cu, spec)
    if change == "metadata_clone":
        md = md.clone()
    elif change == "length_clone":
        cu = cu.clone()
    elif change == "mutated":
        cu.add_(1)
    elif change == "shape":
        spec = metadata.SequenceSpec(1, 1, 1, 3, "TND")
    if change == "none":
        assert metadata._capture_schedule(md, spec, cu, None, md.device, 32) == (
            (2,),
            1,
        )
    else:
        with pytest.raises(ValueError, match="capture|changed"):
            metadata._capture_schedule(md, spec, cu, None, md.device, 32)


@pytest.mark.parametrize("layout", ["TND", "BSND", "BNSD"])
def test_dynamic_npu_preprocess_preserves_producer_metadata_identity(
    modules, monkeypatch, layout
):
    npu_pre = modules[4]
    shape = (
        (2, 1, 128)
        if layout == "TND"
        else ((1, 1, 2, 128) if layout == "BNSD" else (1, 2, 1, 128))
    )
    q = torch.empty(shape, dtype=torch.bfloat16)
    scalar = torch.empty((2, 1) if layout == "TND" else (1, 2, 1), dtype=torch.float32)
    length = torch.tensor([0, 2] if layout == "TND" else [2], dtype=torch.int32)
    generated = torch.empty(32, dtype=torch.int32)
    producer = Mock(return_value=generated)
    monkeypatch.setattr(npu_pre.runtime, "load", lambda: None)
    monkeypatch.setattr(npu_pre, "_produce_for_config", producer)
    lengths = {"cu_seqlens" if layout == "TND" else "seqused": length}
    try:
        result = npu_pre.run(
            q,
            q,
            q,
            scalar,
            scalar,
            None,
            **lengths,
            layout=layout,
            valid_lengths=[2],
        )
        assert result is not None and result["metadata"] is generated
    finally:
        npu_pre.reset_mode()
        npu_pre.clear_active_case()


def test_graph_forward_only_calls_public_op_with_pinned_schedule(modules, monkeypatch):
    metadata, graph = modules[1], modules[3]
    cu = torch.tensor([0, 2], dtype=torch.int32)
    md = torch.empty(32, dtype=torch.int32)
    _schedule(md, cu, metadata.SequenceSpec(1, 1, 1, 2, "TND"))
    output = torch.empty(2, 1, 128)
    operator = Mock(return_value=(output, None, None))
    monkeypatch.setattr(
        graph.torch,
        "ops",
        SimpleNamespace(
            cann_ops_transformer=SimpleNamespace(flash_gdn=operator),
        ),
    )
    module = graph.FlashGdnAclGraph(metadata=md, cu_seqlens=cu, layout="TND")
    q = torch.empty(2, 1, 128)
    assert module(q, q, q, q[..., 0], q[..., 0]) == (output, None, None)
    assert module.metadata is md and module.cu_seqlens is cu
    assert operator.call_args.args[5] is md
    assert operator.call_args.kwargs["cu_seqlens"] is cu
    assert operator.call_args.kwargs["initial_state"] is None


def test_graph_rejects_copied_metadata(modules):
    with pytest.raises(ValueError, match="original metadata"):
        modules[3].FlashGdnAclGraph(metadata=torch.empty(32, dtype=torch.int32))


def test_enter_mode_restores_caller_context(modules):
    npu_pre = modules[4]
    before = torch.is_inference_mode_enabled(), torch.is_grad_enabled()
    try:
        npu_pre.enter_mode({"inference": True, "no_grad": True})
        assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
        npu_pre.enter_mode({"inference": False, "no_grad": True})
        assert not torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
    finally:
        npu_pre.reset_mode()
    assert (torch.is_inference_mode_enabled(), torch.is_grad_enabled()) == before


@pytest.mark.npu
@pytest.mark.skipif(
    os.environ.get("RUN_GDN_NPU") != "1",
    reason="explicit installed-RUN NPU opt-in required",
)
@pytest.mark.parametrize("layout", ["TND", "BSND", "BNSD"])
@pytest.mark.parametrize("template", ["staged", "persistent"])
def test_installed_graph_replay_matches_eager_and_scalar_recurrence(
    modules, layout, template, record_property
):
    """Real replay; never run as part of Host-only verification."""
    import torch_npu  # noqa: F401

    report = Path(os.environ["CANNBOTDSL_NATIVE_BINARY_REPORT"])
    torch.npu.set_device(os.environ.get("GDN_DEVICE", "npu:0"))
    _, producer, _, graph, _ = modules
    api = importlib.import_module(
        "cann_ops_transformer.ops.attention.flash_gdn.flash_gdn"
    )
    shape = (
        (2, 1, 128)
        if layout == "TND"
        else ((1, 1, 2, 128) if layout == "BNSD" else (1, 2, 1, 128))
    )
    q = torch.zeros(shape, dtype=torch.bfloat16, device="npu")
    q[..., 0] = 1
    v = q.clone()
    v.reshape(2, 128)[1, 0] = 4
    scalar_shape = (2, 1) if layout == "TND" else (1, 2, 1)
    g = torch.zeros(scalar_shape, dtype=torch.float32, device="npu")
    beta = torch.full_like(g, 0.5)
    length = torch.tensor(
        [0, 2] if layout == "TND" else [2], dtype=torch.int32, device="npu"
    )
    lengths = {"cu_seqlens" if layout == "TND" else "seqused": length}
    with torch.inference_mode():
        # Internal selector is used only to cover both installed templates.
        md = producer._build_flash_gdn_fwd_metadata(
            batch_size=1,
            nheads_qk=1,
            nheads_v=1,
            seqlens=2,
            layout=layout,
            template=template,
            **lengths,
        )
        model = graph.FlashGdnAclGraph(
            metadata=md,
            layout=layout,
            scale=1.0,
            output_final_state=True,
            **lengths,
        )
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            for _ in range(3):
                model(q, q, v, g, beta)
        torch.npu.current_stream().wait_stream(stream)
        captured = torch.npu.NPUGraph()
        with torch.npu.graph(captured, stream=stream):
            actual = model(q, q, v, g, beta)
        for multiplier in (1.0, 2.0):
            v.copy_(q)
            v.reshape(2, 128)[1, 0] = 4
            v.mul_(multiplier)
            captured.replay()
            eager = api.flash_gdn(
                q,
                q,
                v,
                g,
                beta,
                md,
                layout=layout,
                scale=1.0,
                output_final_state=True,
                **lengths,
            )
            torch.npu.synchronize()
            torch.testing.assert_close(actual[0], eager[0], atol=0, rtol=0)
            torch.testing.assert_close(actual[1], eager[1], atol=0, rtol=0)
            expected = torch.tensor([0.5, 2.25]) * multiplier
            torch.testing.assert_close(
                actual[0].cpu().reshape(2, 128)[:, 0].float(), expected
            )
            final = actual[1].cpu()[0, 0, 0, 0]
            torch.testing.assert_close(final, expected[-1])
            record_property(
                f"replay_v_scale_{multiplier}",
                json.dumps(
                    {
                        "out_first_channel": actual[0]
                        .cpu()
                        .reshape(2, 128)[:, 0]
                        .float()
                        .tolist(),
                        "final_state_00": final.item(),
                        "expected": expected.tolist(),
                    }
                ),
            )
        counts = json.loads(report.read_text())["counts"]
        assert counts.get("installed_hit", 0) >= 1
        assert not counts.get("installed_miss", 0) and not counts.get(
            "backend_pipeline", 0
        )
        record_property("native_counts", json.dumps(counts))
        vendor = os.environ["ASCEND_CUSTOM_OPP_PATH"]
        providers = sorted(
            {
                line.split()[-1]
                for line in Path("/proc/self/maps").read_text().splitlines()
                if vendor in line and "libcust_opmaster_rt2.0.so" in line
            }
        )
        assert providers
        record_property("provider_paths", json.dumps(providers))
