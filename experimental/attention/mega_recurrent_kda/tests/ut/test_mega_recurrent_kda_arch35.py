# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Mega Recurrent KDA tests for arch35."""

import importlib
import itertools
import sys
import types
from collections import Counter
from pathlib import Path

import pytest
import torch


# Output gate inputs
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
main = importlib.import_module("op_dsl.arch35.mega_recurrent_kda")
InputValidation = main.InputValidation


def arguments():
    def tensor(shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype, device="meta")

    return dict(
        hidden_states=tensor((6, 4096)),
        qkv_projection_weight=tensor((24576, 4096)),
        decay_projection_a_weight=tensor((128, 4096)),
        decay_projection_b_weight=tensor((8192, 128)),
        beta_projection_weight=tensor((64, 4096)),
        output_gate_projection_weight=tensor((8192, 4096)),
        output_gate_a_projection_weight=None,
        output_gate_b_projection_weight=None,
        output_norm_weight=tensor((128,), torch.float32),
        output_projection_weight=tensor((4096, 8192)),
        conv1d_weight=tensor((4, 24576)),
        conv_state=tensor((2, 8, 24576)),
        checkpoint_state=tensor((2, 64, 128, 128), torch.float32),
        replay_u=tensor((2, 64, 6, 128), torch.float32),
        replay_k=tensor((2, 64, 6, 128), torch.float16),
        replay_decay=tensor((2, 64, 6, 128), torch.float32),
        state_indices=tensor((1,), torch.int32),
        conv_num_accepted_tokens=tensor((1,), torch.int32),
        A_log=tensor((64,), torch.float32),
        dt_bias=tensor((64, 128), torch.float32),
        cu_seqlens=tensor((2,), torch.int32),
        scale=128**-0.5,
        lower_bound=-5.0,
        rms_norm_eps=1e-5,
    )


@pytest.mark.parametrize(
    "full,has_a,has_b", list(itertools.product((False, True), repeat=3))
)
def test_gate_representations_are_mutually_exclusive(full, has_a, has_b):
    args = arguments()
    if not full:
        args["output_gate_projection_weight"] = None
    if has_a:
        args["output_gate_a_projection_weight"] = args["decay_projection_a_weight"]
    if has_b:
        args["output_gate_b_projection_weight"] = args["decay_projection_b_weight"]
    if (full, has_a, has_b) in ((True, False, False), (False, True, True)):
        InputValidation.validate_inputs(args)
    else:
        with pytest.raises(ValueError, match="output_gate_projection_weight"):
            InputValidation.validate_inputs(args)


@pytest.mark.parametrize(
    "name,shape,dtype",
    [
        ("output_gate_a_projection_weight", (64, 4096), torch.bfloat16),
        ("output_gate_b_projection_weight", (8192, 64), torch.bfloat16),
        ("output_gate_a_projection_weight", (128, 4096), torch.float32),
        ("output_gate_b_projection_weight", (8192, 128), torch.float32),
    ],
)
def test_low_rank_gate_shape_and_dtype(name, shape, dtype):
    args = arguments()
    args["output_gate_projection_weight"] = None
    args["output_gate_a_projection_weight"] = args["decay_projection_a_weight"]
    args["output_gate_b_projection_weight"] = args["decay_projection_b_weight"]
    args[name] = torch.empty(shape, dtype=dtype, device="meta")
    with pytest.raises((ValueError, TypeError), match=name):
        InputValidation.validate_inputs(args)


# MXFP8 routing and scale storage
def mx_arguments(paired=False, dtype=torch.uint8):
    args = arguments()
    args["qkv_projection_weight"] = torch.empty(
        (24576, 4096), dtype=torch.float8_e4m3fn, device="meta"
    )
    shape = (24576, 64, 2) if paired else (24576, 128)
    args["mx_scale"] = torch.empty(shape, dtype=dtype, device="meta")
    return args


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float8_e8m0fnu])
def test_scale_storage_contract(paired, dtype):
    args = mx_arguments(paired, dtype)
    result = main.InputValidation.validate_inputs(args)
    assert result["mx_scale"] is args["mx_scale"]


@pytest.mark.parametrize(
    "kind",
    [
        "missing",
        "bf16_with_scale",
        "e5m2",
        "raw_uint8",
        "scale_dtype",
        "scale_shape",
        "scale_rank",
        "scale_stride",
        "scale_device",
        "payload_stride",
        "payload_grad",
    ],
)
def test_invalid_mxfp8_inputs(kind):
    args = mx_arguments()
    if kind == "missing":
        args["mx_scale"] = None
    elif kind == "bf16_with_scale":
        args["qkv_projection_weight"] = args["qkv_projection_weight"].to(torch.bfloat16)
    elif kind == "e5m2":
        args["qkv_projection_weight"] = args["qkv_projection_weight"].to(
            torch.float8_e5m2
        )
    elif kind == "raw_uint8":
        args["qkv_projection_weight"] = args["qkv_projection_weight"].to(torch.uint8)
    elif kind == "scale_dtype":
        args["mx_scale"] = args["mx_scale"].float()
    elif kind == "scale_shape":
        args["mx_scale"] = args["mx_scale"][:, :64].contiguous()
    elif kind == "scale_rank":
        args["mx_scale"] = args["mx_scale"].view(-1)
    elif kind == "scale_stride":
        args["mx_scale"] = torch.empty((24576, 256), dtype=torch.uint8, device="meta")[
            :, ::2
        ]
    elif kind == "scale_device":
        args["mx_scale"] = torch.empty((24576, 128), dtype=torch.uint8)
    elif kind == "payload_stride":
        args["qkv_projection_weight"] = torch.empty(
            (24576, 8192), dtype=torch.float8_e4m3fn, device="meta"
        )[:, ::2]
    elif kind == "payload_grad":
        args["qkv_projection_weight"].requires_grad_(True)
    with pytest.raises((TypeError, ValueError)):
        main.InputValidation.validate_inputs(args)


@pytest.mark.parametrize("use_mx", [False, True])
def test_paths_are_independent(monkeypatch, use_mx):
    args = mx_arguments() if use_mx else arguments()
    expected = torch.empty_like(args["hidden_states"])
    calls = []
    monkeypatch.setattr(main.InputValidation, "real_boundary", lambda *args: 32)
    monkeypatch.setattr(
        main.InputValidation, "validate_mega_values", lambda *args: [0, 6]
    )

    def bf16(*args):
        calls.append("bf16")
        return expected, ()

    def mxfp8(*args):
        calls.append("mxfp8")
        return expected, ()

    monkeypatch.setattr(main, "_execute_unified_variable", bf16)
    monkeypatch.setattr(main, "execute_mxfp8", mxfp8)
    assert main._execute_mega(args) is expected
    assert calls == ["mxfp8" if use_mx else "bf16"]


@pytest.mark.parametrize("length", [4, 8])
def test_mxfp8_n64_requires_s6(monkeypatch, length):
    args = mx_arguments()
    monkeypatch.setattr(main.InputValidation, "real_boundary", lambda *args: 32)
    monkeypatch.setattr(
        main.InputValidation, "validate_mega_values", lambda *args: [0, length]
    )
    with pytest.raises(ValueError, match="N=64 requires every sequence length to be 6"):
        main._execute_mega(args)


def test_scale_requires_no_grad():
    args = mx_arguments(dtype=torch.float8_e8m0fnu)
    args["mx_scale"].requires_grad_(True)
    with pytest.raises(ValueError, match="inference-only"):
        main.InputValidation.validate_inputs(args)


def test_arch35_native_export_coverage(monkeypatch):
    """核对完整导出的各类规格和去重结果，避免分批准备遗漏模板。"""
    requests = []
    factory = main._compile_native

    def capture(**spec):
        args, kwargs = factory.bind_call(**spec)
        requests.append((args, tuple(sorted(kwargs.items()))))

    monkeypatch.setattr(main, "_compile_native", capture)
    main.export_mega_recurrent_kda()
    assert len(requests) == len(set(requests)) == 382
    assert Counter(args[0] for args, _ in requests) == {
        "fixed": 18,
        "window": 237,
        "window_aux24": 6,
        "h7168": 25,
        "mxfp8": 96,
    }


def test_h4096_tp4_export_specs():
    """两条低秩 TH 路径都应覆盖三种卷积布局和两种前缀类型。"""
    specs = [s for s in main._native_specs() if s["heads"] == 16]
    assert len(specs) == 12
    for spec in specs:
        assert spec["hidden_size"] == 4096
        assert spec["low_rank_gate"] and not spec.get("uniform", False)
    assert {(s["path"], s["conv_rank"], s["cu_dtype"]) for s in specs} == {
        (path, rank, dtype)
        for path in ("window", "window_aux24")
        for rank in (2, 3, 4)
        for dtype in (main.dtypes.int32, main.dtypes.int64)
    }


@pytest.mark.parametrize(
    "batch, length, cores, path",
    [
        (4, 6, 28, "window_aux24"),
        (4, 6, 32, "window"),
        (4, 5, 28, "window"),
        (6, 4, 28, "window"),
    ],
)
@pytest.mark.parametrize("layout", ["flat", "shared", "per_head"])
@pytest.mark.parametrize("cu_dtype", ["int32", "int64"])
def test_h4096_tp4_runtime_key_is_exported(
    monkeypatch, batch, length, cores, path, layout, cu_dtype
):
    """通过实际分发入口核对缓存键，包括 28 核特化和普通窗口边界。"""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from assets.impl import inputs

    config = dict(
        layout="TH",
        H=4096,
        N=16,
        B=batch,
        S=length,
        lengths=[length] * batch,
        blocks=batch + 1,
        L=8,
        capacity=6,
        low_rank_gate=True,
        conv_weight_layout=layout,
        cu_dtype=cu_dtype,
    )
    args = inputs.make(config, device="meta")[0]
    bind = main._compile_native.bind_call
    exported = [bind(**s) for s in main._native_specs() if s["heads"] == 16]
    requests = []

    def capture(*args, **kwargs):
        requests.append(bind(*args, **kwargs))
        return lambda *tensors: None

    monkeypatch.setattr(main, "_compile_native", capture)
    main._execute_unified_variable(args, 16, cores)
    (request,) = requests
    assert request[0][0] == path
    assert request in exported


def test_h4096_tp4_input_and_dispatch(monkeypatch):
    """按单卡 16 个头构造输入，核对通用低秩路径及不支持的组合。"""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from assets.impl import inputs

    config = dict(
        layout="TH", H=4096, N=16, B=1, S=6, lengths=[6], blocks=2, L=8, capacity=6
    )
    args = inputs.make(config, device="meta")[0]
    with pytest.raises(ValueError, match="beta_projection_weight"):
        InputValidation.validate_inputs(args)
    args["output_gate_projection_weight"] = None
    args["output_gate_a_projection_weight"] = args["decay_projection_a_weight"]
    args["output_gate_b_projection_weight"] = args["decay_projection_b_weight"]
    InputValidation.validate_inputs(args)
    monkeypatch.setattr(main, "_last_backend", None)
    monkeypatch.setattr(main, "_execute_unified_variable", lambda a, n, cores: (n, ()))
    assert main._launch_mega(args, 16, [6], 32) == 16
    assert main._last_backend == "variable_length_low_rank_gate"
    args["mx_scale"] = torch.empty((6144, 128), device="meta", dtype=torch.uint8)
    args["qkv_projection_weight"] = torch.empty(
        (6144, 4096), device="meta", dtype=torch.float8_e4m3fn
    )
    with pytest.raises(ValueError, match="beta_projection_weight"):
        InputValidation.validate_inputs(args)


# Native export contracts
@pytest.fixture
def sequence(monkeypatch):
    name = "_integrated_s16_contract"
    package = types.ModuleType(name)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "op_dsl/arch35")]
    monkeypatch.setitem(sys.modules, name, package)
    module = importlib.import_module(name + ".mega_recurrent_kda")
    try:
        yield module
    finally:
        module._compile_native.cache_clear()
        for key in tuple(sys.modules):
            if key.startswith(name + "."):
                del sys.modules[key]


def _request_runtime_handles(sequence):
    from cannbotdsl import dtypes

    for heads in (6, 12, 24):
        flat = (4, 3 * heads * 128)
        for wide in (False, True) if heads == 6 else (False,):
            for balanced in (True,) if wide else (False, True):
                sequence._compile_native(
                    "h7168",
                    heads,
                    7168,
                    True,
                    dtypes.int32,
                    len(flat),
                    pipelined=True,
                    fast_s16=True,
                    wide_s16=wide,
                    balanced_s16_output=balanced,
                )
        for shape in (flat, (3, heads, 4, 128), (3, 4, 128)):
            for dtype in (dtypes.int32, dtypes.int64):
                sequence._compile_native("h7168", heads, 7168, False, dtype, len(shape))


@pytest.fixture
def native_contracts(sequence, monkeypatch):
    from cannbotdsl.aot.collection import observe
    from cannbotdsl.core.compiler import builder
    from cannbotdsl.core.contracts.codec import contract_digest

    contracts = {}

    @observe
    def compile_only(function, *_args, bound_call, **_kwargs):
        if function.__module__ == sequence.__package__ + ".mega_recurrent_kda_kernel":
            receiver = bound_call.trace_arguments[bound_call.receiver_parameter]
            key = (function.__name__, contract_digest(bound_call.contract)[:32])
            assert key not in contracts, f"Duplicate Native symbol and contract {key}"
            contracts[key] = dict(vars(receiver))
        return types.SimpleNamespace(
            so_path="",
            binary_key="",
            content_key="",
            symbol_name=function.__name__,
            contract=bound_call.contract,
        )

    monkeypatch.setattr(builder, "compile_to_artifact", compile_only)
    return contracts


def test_h4096_tp4_native_symbols_are_unique(sequence, native_contracts):
    """普通窗口和 24 行特化共用 run，必须生成不同的 Native 符号。"""
    for spec in sequence._native_specs():
        if spec["heads"] == 16:
            sequence._compile_native(**spec)
    assert Counter(item["aux24"] for item in native_contracts.values()) == {
        False: 6,
        True: 6,
    }


def test_h7168_native_exports_match_runtime_schedules(sequence, native_contracts):
    contracts = native_contracts
    for spec in sequence._h7168_specs():
        sequence._compile_native(**spec)
    sequence._compile_native.cache_clear()
    exported = contracts.copy()
    contracts.clear()
    _request_runtime_handles(sequence)
    # Only the aligned output schedule can use wide windows. TH covers three layouts and two prefix dtypes per head count.
    assert len(contracts) == 7 + 3 * 3 * 2
    assert exported == contracts


# H4096 installed operator precision
def _assert_double_five_per_mille(actual, reference, name):
    """At most 0.5% of elements may have relative error greater than 0.5%."""
    assert actual.shape == reference.shape, name
    assert actual.dtype == reference.dtype, name
    assert actual.numel() > 0, name
    value = actual.detach().cpu().double()
    expected = reference.detach().cpu().double()
    assert torch.isfinite(value).all(), f"{name}: nonfinite actual"
    assert torch.isfinite(expected).all(), f"{name}: nonfinite reference"
    absolute_error = (value - expected).abs()
    # Multiplication avoids division by zero: reference=0 permits only actual=0.
    bad_count = int((absolute_error > 0.005 * expected.abs()).sum().item())
    total = value.numel()
    ratio = bad_count / total
    print(
        "PRECISION",
        name,
        "bad",
        bad_count,
        "total",
        total,
        "bad_ratio",
        ratio,
        "max_abs",
        absolute_error.max().item(),
    )
    # Integer comparison keeps the 0.5% boundary exact.
    assert bad_count * 200 <= total, f"{name}: bad_ratio={ratio} exceeds 0.005"


@pytest.mark.parametrize("kind", ["exact", "boundary", "excess", "zero", "nan", "inf"])
def test_double_five_per_mille_rule(kind):
    reference = torch.ones(200, dtype=torch.float64)
    actual = reference.clone()
    if kind == "boundary":
        actual[0] = 2.0  # One out of 200 errors is allowed.
    elif kind == "excess":
        actual[:2] = 2.0
    elif kind == "zero":
        reference.zero_()
        actual.zero_()
        actual[:2] = 1e-30  # No absolute tolerance may hide zero-reference errors.
    elif kind == "nan":
        actual[0] = float("nan")
    elif kind == "inf":
        reference[0] = float("inf")
    if kind in ("excess", "zero", "nan", "inf"):
        with pytest.raises(AssertionError):
            _assert_double_five_per_mille(actual, reference, kind)
    else:
        _assert_double_five_per_mille(actual, reference, kind)


@pytest.fixture(scope="module")
def installed_runtime():
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    stream = torch.npu.current_stream()
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
        patch.setenv("CANNBOTDSL_NATIVE_BINARY_MODE", "require")
        patch.setenv("CANNBOTDSL_BINARY_MODE", "require")
        import cannbotdsl
        from assets.mega_recurrent_kda_spec import adapter as runtime

        if cannbotdsl.get_platform_info(stream=stream).npu_arch != "dav-3510":
            pytest.skip("The H4096 S6 tests require arch35")
        inputs = runtime.fixtures
        peer = runtime.golden
        module = inputs.load_operator()
        adapter = importlib.import_module(module._implementation_for_device.__module__)
        assert (
            not Path(adapter.__file__)
            .resolve()
            .is_relative_to(Path(__file__).resolve().parents[2])
        )
        schema = str(module.mega_recurrent_kda._schema)
        assert "output_gate_a_projection_weight" in schema
        assert "output_gate_b_projection_weight" in schema
        try:
            yield inputs, peer, torch_npu, module, stream
        finally:
            stream.synchronize()


@pytest.mark.npu
@pytest.mark.parametrize("batch", range(1, 81), ids=lambda b: f"B{b:03d}")
@pytest.mark.parametrize("gate_mode", ("low_rank", "full"))
@torch.inference_mode()
def test_installed_custom_precision(installed_runtime, batch, gate_mode):
    _check_installed_precision(installed_runtime, 64, gate_mode, batch)


@pytest.mark.npu
@pytest.mark.parametrize("batch", range(1, 17), ids=lambda b: f"B{b:03d}")
@torch.inference_mode()
def test_h4096_tp4_precision(installed_runtime, batch):
    """核对低秩 Gate 的 TP4 分片及实际写入的回放记录。"""
    _check_installed_precision(installed_runtime, 16, "low_rank", batch)


@pytest.mark.npu
@torch.inference_mode()
def test_h4096_tp4_aux24_native_precision(installed_runtime):
    """模型 B=1 对应四条 S6 序列，在独立流上验证 28 核 Native 特化。"""
    inputs, peer, torch_npu, module, _ = installed_runtime
    ref = torch.empty(0, device="npu")
    impl = module._implementation_for_device(ref)
    if impl.resolve_core_count(ref) < 28:
        pytest.skip("The TP4 auxiliary window requires 28 Cube cores")
    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, cube_num=28, vector_num=56)
    try:
        with torch.npu.stream(stream):
            assert impl.resolve_core_count(ref) == 28
            runtime = inputs, peer, torch_npu, module, stream
            _check_installed_precision(runtime, 16, "low_rank", 4)
    finally:
        torch.npu.reset_stream_limit(stream)


def test_h4096_capture_shape_checks(monkeypatch):
    """捕获时只使用形状，不允许回读设备上的控制值。"""
    monkeypatch.setattr(
        torch,
        "npu",
        types.SimpleNamespace(is_current_stream_capturing=lambda: True),
        raising=False,
    )
    args = {
        "hidden_states": torch.empty(12, 4096, device="meta"),
        "state_indices": torch.empty(2, device="meta"),
        "beta_projection_weight": torch.empty(64, 4096, device="meta"),
        "replay_u": torch.empty(4, 64, 6, 128, device="meta"),
        "conv_state": torch.empty(4, 8, 24576, device="meta"),
        "cu_seqlens": torch.empty(3, device="meta"),
    }
    assert InputValidation.validate_mega_values(args) is None
    args["hidden_states"] = args["hidden_states"][:11]
    with pytest.raises(ValueError, match="N=64"):
        InputValidation.validate_mega_values(args)
    args["beta_projection_weight"] = args["beta_projection_weight"][:16]
    args["replay_u"] = args["replay_u"][:, :16, :5]
    with pytest.raises(ValueError, match="replay_u"):
        InputValidation.validate_mega_values(args)


@pytest.mark.npu
@pytest.mark.parametrize("heads", [16, 64])
@torch.inference_mode()
def test_h4096_graph_replay(installed_runtime, heads):
    """固定地址回放，更新序列边界和物理块号后对照普通执行的五个输出。"""
    inputs, _, _, module, _ = installed_runtime
    config = dict(
        layout="TH",
        H=4096,
        N=heads,
        B=2,
        S=6,
        lengths=[6, 6],
        blocks=4,
        capacity=8,
        L=10,
    )
    host = inputs.make(config)[0]
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        args = inputs.to_npu(host)
        args["output_gate_projection_weight"] = None
        for stage in ("a", "b"):
            weight = args[f"decay_projection_{stage}_weight"]
            args[f"output_gate_{stage}_projection_weight"] = weight
        op = module.mega_recurrent_kda
        op(**args)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            outputs = op(**args)
        pools = ("conv_state", "replay_u", "replay_k", "replay_decay")
        for first_length, slots in [(6, [0, 1]), (4 if heads == 16 else 6, [2, 3])]:
            args["state_indices"].copy_(torch.tensor(slots, dtype=torch.int32))
            args["cu_seqlens"][1] = first_length
            for name in pools:
                args[name].copy_(host[name])
            expected = [t.clone() for t in op(**args)]
            for name in pools:
                args[name].copy_(host[name])
            graph.replay()
            stream.synchronize()
            for actual, reference in zip(outputs, expected, strict=True):
                torch.testing.assert_close(actual, reference, atol=0, rtol=0)


def _check_installed_precision(installed_runtime, heads, gate_mode, batch):
    inputs, peer, torch_npu, module, stream = installed_runtime
    config = dict(
        layout="TH",
        H=4096,
        N=heads,
        B=batch,
        S=6,
        lengths=[6] * batch,
        blocks=batch + 1,
        state_indices=list(reversed(range(batch))),
        conv_accepted=[2] * batch,
        capacity=9,
        L=11,
        cu_dtype="int32",
        seed=3,
    )
    host, _, _ = inputs.make(config)
    args = inputs.to_npu(host)
    if gate_mode == "low_rank":
        for target, source in (
            ("output_gate_a_projection_weight", "decay_projection_a_weight"),
            ("output_gate_b_projection_weight", "decay_projection_b_weight"),
        ):
            host[target] = host[source].flip(0).contiguous()
            args[target] = torch_npu.npu_format_cast(host[target].to("npu"), 29)
        host["output_gate_projection_weight"] = None
        args["output_gate_projection_weight"] = None
    # The reference clones inputs and uses only independent torch_npu operations.
    expected = tuple(
        value.cpu()
        for value in peer.run_aligned(**host, device_kind="npu", architecture="arch35")
    )
    checkpoint = args["checkpoint_state"].cpu()
    result = module.mega_recurrent_kda(**args)
    stream.synchronize()
    names = ("out", "conv_state", "replay_u", "replay_k", "replay_decay")
    failures = []

    def check(actual, reference, label):
        try:
            _assert_double_five_per_mille(actual, reference, label)
        except AssertionError as error:
            failures.append(str(error))

    for name, actual, reference in zip(names, result, expected, strict=True):
        if name != "out":
            assert actual is args[name]
        value = actual.cpu()
        label = f"N{heads}/{gate_mode}/B{batch}/{name}"
        check(value, reference, label)
        if name.startswith("replay_"):
            selected = host["state_indices"].long()
            check(
                value[selected, :, :6, :],
                reference[selected, :, :6, :],
                label + "/written_records",
            )
    torch.testing.assert_close(
        args["checkpoint_state"].cpu(), checkpoint, atol=0, rtol=0
    )
    assert not failures, "\n".join(failures)


@pytest.mark.npu
@torch.inference_mode()
def test_installed_custom_preserves_current_qkv_precision(installed_runtime):
    inputs, _, torch_npu, module, stream = installed_runtime
    ref = torch.empty(0, device="npu")
    if module._implementation_for_device(ref).resolve_core_count(ref) != 32:
        pytest.skip("The tuned S6 pipeline requires 32 Cube cores")
    heads, channels, batch, length = 64, 128, 43, 6
    kv_width = heads * channels
    slots = list(range(batch))
    host, _, _ = inputs.make(
        dict(
            layout="TH",
            H=4096,
            N=heads,
            B=batch,
            S=length,
            lengths=[length] * batch,
            blocks=batch + 1,
            state_indices=slots,
            conv_accepted=[1] * batch,
            capacity=length,
            L=length + 2,
            cu_dtype="int32",
            seed=3,
        )
    )
    key_columns = slice(kv_width, 2 * kv_width)
    host["hidden_states"].zero_()
    host["hidden_states"][::length, 0] = 1.0
    host["hidden_states"][::length, 1] = 2**-9
    host["qkv_projection_weight"].zero_()
    host["qkv_projection_weight"][key_columns, :2] = 1.0
    host["conv_state"].zero_()
    host["conv_state"][:, 2, key_columns] = 1.0
    host["conv1d_weight"] = torch.zeros(4, 3 * kv_width, dtype=torch.bfloat16)
    host["conv1d_weight"][2, key_columns] = -1.0
    host["conv1d_weight"][3, key_columns] = 1.0
    host["output_gate_projection_weight"] = None
    args = inputs.to_npu(host)
    args["output_gate_a_projection_weight"] = torch_npu.npu_format_cast(
        host["decay_projection_a_weight"].to("npu"), 29
    )
    args["output_gate_b_projection_weight"] = torch_npu.npu_format_cast(
        host["decay_projection_b_weight"].to("npu"), 29
    )
    _, _, _, replay_k, _ = module.mega_recurrent_kda(**args)
    stream.synchronize()

    # The current FP32 dot product is 1 + 2**-9. Rounding it before the
    # convolution would erase its difference from the most recent history.
    key = torch.nn.functional.silu(torch.full((channels,), 2**-9)).bfloat16().float()
    normalized = (key * torch.rsqrt(key.square().sum() + 1e-6)).half()
    actual = replay_k.cpu()[slots, :, 0]
    torch.testing.assert_close(
        actual, normalized.expand_as(actual), rtol=0.005, atol=0.0025
    )
