# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Independent CPU precision and parameterized PA/TH contract tests.

Run host diagnostics with pytest -m "not npu".
Use -m functional or -m interception with the NPU runtime enabled.
Logs/provenance are collected by the external validation command, not test helpers.
"""

from __future__ import annotations

import ast
import csv
import ctypes
import fcntl
import hashlib
import importlib.util
import json
import logging
import math
import os
import re
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def _load_peer_spec():
    path = ROOT / "tests/assets/mega_recurrent_kda_spec.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


adapter = _load_peer_spec().adapter
designed_cases = adapter.fixtures


def test_xpu_wait_resumes_after_large_log_and_split_marker(tmp_path, monkeypatch):
    process = Mock()
    process.poll.side_effect = [None] * 10 + [1]
    response = Mock(status=200)
    response.read.return_value = b'{"hardware":"npu","providers":["torch"]}'
    connection = Mock()
    connection.getresponse.return_value = response
    monkeypatch.setattr(
        adapter.http.client, "HTTPConnection", lambda *a, **kw: connection
    )
    monkeypatch.setattr(adapter.time, "sleep", lambda seconds: None)
    with (tmp_path / "server.log").open("w+b") as log:
        log.write(
            b"x" * (2 * 65536 - 8)
            + b"\nxpu_server listening on 127.0.0.1:5678 (dry_run=False)\n"
        )
        log.flush()
        position = log.tell()
        adapter.wait_ready(process, 5678, log)
        assert log.tell() == position
    connection.request.assert_called_once_with("GET", "/v1/heartbeat")
    connection.close.assert_called_once()


def test_xpu_heartbeat_retries_until_ready(tmp_path, monkeypatch):
    unavailable = Mock(status=503)
    unavailable.read.side_effect = AssertionError("Do not parse an HTTP 503 body")
    responses = [unavailable]
    for body in (
        b"",
        b"[]",
        b'{"hardware":"npu"}',
        b'{"hardware":"npu","providers":"torch"}',
        b'{"hardware":"npu","providers":["torch"]}',
    ):
        response = Mock(status=200)
        response.read.return_value = body
        responses.append(response)
    connection = Mock()
    connection.getresponse.side_effect = responses
    monkeypatch.setattr(
        adapter.http.client, "HTTPConnection", lambda *a, **kw: connection
    )
    monkeypatch.setattr(adapter.time, "sleep", lambda seconds: None)
    process = Mock()
    process.poll.side_effect = [None] * 10 + [1]
    with (tmp_path / "server.log").open("w+b") as log:
        log.write(b"xpu_server listening on 127.0.0.1:5678 (dry_run=False)\n")
        log.flush()
        adapter.wait_ready(process, 5678, log)
    assert connection.close.call_count == len(responses)


def test_xpu_failure_keeps_last_reason_and_bounded_log_tail(tmp_path, monkeypatch):
    connection = Mock()
    connection.getresponse.return_value = Mock(status=503)
    monkeypatch.setattr(
        adapter.http.client, "HTTPConnection", lambda *a, **kw: connection
    )
    monkeypatch.setattr(adapter.time, "sleep", lambda seconds: None)
    process = Mock()
    process.poll.side_effect = [None, 2, 2]
    tail = "测" * 4094 + "尾\n"
    with (tmp_path / "server.log").open("w+b") as log:
        log.write(b"xpu_server listening on 127.0.0.1:5678 (dry_run=False)\n")
        log.write(b"x" * 100000 + b"\xff" + tail.encode())
        log.flush()
        position = log.tell()
        reader = Mock(wraps=os.pread)
        monkeypatch.setattr(adapter.os, "pread", reader)
        with pytest.raises(RuntimeError, match="503") as exc:
            adapter.wait_ready(process, 5678, log)
        assert str(exc.value).endswith(tail)
        assert reader.call_args.args[1] <= 4 * 4096
        assert reader.call_args.args[2] >= position - 4 * 4096
        assert log.tell() == position


@pytest.mark.parametrize("failure", [None, "start", "body"])
def test_local_xpu_restores_config(monkeypatch, failure):
    remote = {"endpoints": [], "xpu_overlap": True}
    config = {"remote": remote, "runtime_only": 17}

    def reload_config(path):
        config.clear()
        config.update(adapter.yaml.safe_load(Path(path).read_text()))

    loader = SimpleNamespace(get_config=lambda: config, load_config=reload_config)
    monkeypatch.setitem(sys.modules, "ttk.config.loader", loader)
    switches = SimpleNamespace(
        config_path="original.yaml",
        validate_only=False,
        no_prof=False,
        device_blacklist=[],
        device_count=1,
    )
    process = Mock()
    process.poll.return_value = 0
    monkeypatch.setattr(adapter.subprocess, "Popen", Mock(return_value=process))
    wait = Mock()
    if failure == "start":
        wait.side_effect = RuntimeError("start")
    monkeypatch.setattr(adapter, "wait_ready", wait)

    def run():
        with adapter.local_xpu(switches):
            client = Path(switches.config_path)
            assert client.is_file()
            assert config["remote"]["endpoints"][0]["host"] == "127.0.0.1"
            assert adapter.yaml.safe_load(client.read_text()) == config
            if failure == "body":
                raise RuntimeError("body")
        assert not client.exists()

    if failure:
        with pytest.raises(RuntimeError, match=failure):
            run()
    else:
        run()
        run()
    assert switches.config_path == "original.yaml"
    assert config["remote"] is remote
    assert config == {
        "remote": {"endpoints": [], "xpu_overlap": True},
        "runtime_only": 17,
    }


def test_local_xpu_reuses_configured_endpoint(monkeypatch):
    config = {"remote": {"endpoints": [{"host": "127.0.0.1", "port": 9091}]}}
    loader = SimpleNamespace(get_config=lambda: config, load_config=Mock())
    monkeypatch.setitem(sys.modules, "ttk.config.loader", loader)
    switches = SimpleNamespace(config_path=None, validate_only=False, no_prof=False)
    popen = Mock()
    monkeypatch.setattr(adapter.subprocess, "Popen", popen)
    with adapter.local_xpu(switches):
        assert switches.config_path is None
    popen.assert_not_called()


def test_xpu_import_isolated_from_cann_impl(monkeypatch):
    cann_impl = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "impl", cann_impl)
    monkeypatch.setattr(
        adapter, "register_ttk_api", lambda: pytest.fail("Client registration on XPU")
    )
    spec = _load_peer_spec()
    assert sys.modules["impl"] is cann_impl
    assert (
        spec.MegaRecurrentKdaTestSpec.third_party["torch"]
        is adapter.MegaRecurrentKdaThirdParty
    )


def test_xpu_resolves_reference_with_another_spec_loaded(monkeypatch):
    other_spec = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "spec", other_spec)
    monkeypatch.syspath_prepend(str(ROOT / "tests/assets"))
    entry = Path(_load_peer_spec().__file__)
    monkeypatch.delitem(sys.modules, entry.stem, raising=False)
    try:
        remote = importlib.import_module(entry.stem)
        name = remote.__spec__["torch.ops.cann_ops_transformer.mega_recurrent_kda"]
        reference = getattr(remote, name).third_party["torch"]
        assert reference is adapter.MegaRecurrentKdaThirdParty
        assert sys.modules["spec"] is other_spec
    finally:
        sys.modules.pop(entry.stem, None)


def test_only_megakda_reuses_registered_package(monkeypatch, tmp_path):
    custom = SimpleNamespace(__name__="cann_ops_transformer_custom")
    table = tmp_path / "cases.csv"
    table.write_text(
        "api_name\ntorch.ops.cann_ops_transformer.mega_recurrent_kda\n",
        encoding="utf-8-sig",
    )
    modules = {}
    monkeypatch.setattr(
        adapter, "sys", SimpleNamespace(modules=modules, argv=["pytest"])
    )
    monkeypatch.setenv("TTK_PARENT_PID", str(os.getpid()))
    adapter._reuse_ttk_extension(custom, [table])
    assert not modules
    adapter.sys.argv = ["ttk", "e2e"]
    adapter._reuse_ttk_extension(custom, [table])
    assert modules["cann_ops_transformer"] is custom
    existing = SimpleNamespace()
    modules["cann_ops_transformer"] = existing
    adapter._reuse_ttk_extension(custom, [table])
    assert modules["cann_ops_transformer"] is existing


def test_mixed_csv_keeps_normal_discovery(monkeypatch, tmp_path):
    custom = SimpleNamespace(__name__="cann_ops_transformer_custom")
    table = tmp_path / "mixed.csv"
    table.write_text(
        "api_name\ntorch.ops.cann_ops_transformer.mega_recurrent_kda\n"
        "torch.ops.cann_ops_transformer.flash_attn\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TTK_PARENT_PID", str(os.getpid()))
    monkeypatch.setattr(
        adapter, "sys", SimpleNamespace(modules={}, argv=["ttk", "e2e"])
    )
    for files in ([table], [tmp_path / "missing.csv"], [], None):
        adapter._reuse_ttk_extension(custom, files)
        assert "cann_ops_transformer" not in adapter.sys.modules


def test_xpu_named_inputs_preserve_none(monkeypatch):
    names = (*designed_cases.NAMES, "cu_seqlens")
    values = {name: object() for name in reversed(names)}
    values["replay_k"] = values["cu_seqlens"] = None
    monkeypatch.setattr(
        adapter, "verify_csv_peer", lambda *args, case_config: (args, case_config)
    )
    peer = adapter.MegaRecurrentKdaTestSpec.third_party["torch"]()
    arguments, config = peer(case_config="{}", **values)
    assert config == "{}"
    assert arguments == tuple(values[name] for name in names)
    assert len(arguments) == 19


@pytest.mark.parametrize("architecture", ["arch35", "arch92"])
def test_xpu_uses_request_architecture(monkeypatch, architecture):
    # A long-lived server may have been started with a different default.
    other = "arch92" if architecture == "arch35" else "arch35"
    monkeypatch.setenv("KDA_ARCH", other)
    config = dict(
        cores=0, expected="PASS_NUMERIC", scale=1.0, lower_bound=-5.0, rms_norm_eps=1e-5
    )
    if architecture == "arch92":
        config["architecture"] = architecture
    aligned = importlib.import_module(f"{adapter.__package__}.golden")
    inputs = {name: object() for name in (*designed_cases.NAMES, "cu_seqlens")}

    class ReferenceReached(Exception):
        pass

    def check_reference(**kwargs):
        assert kwargs["architecture"] == architecture
        assert kwargs["device_kind"] == "npu"
        assert kwargs["reference_cores"] == (28 if architecture == "arch35" else 0)
        assert all(kwargs[name] is value for name, value in inputs.items())
        raise ReferenceReached

    def call_with_quota(sample, *args, architecture):
        assert architecture == "arch35"
        return sample()

    monkeypatch.setattr(aligned, "run_aligned", check_reference)
    monkeypatch.setattr(
        adapter, "_available_core_quota", lambda arch: {"arch35": 28}[arch]
    )
    monkeypatch.setattr(adapter, "_call_with_quota", call_with_quota)
    peer = adapter.MegaRecurrentKdaTestSpec.third_party["torch"]()
    with pytest.raises(ReferenceReached):
        peer(case_config=json.dumps(config), **inputs)
    assert os.environ["KDA_ARCH"] == other


@pytest.fixture(scope="session")
def npu_session(request):
    import torch_npu  # noqa: F401 - registers the NPU backend

    if getattr(request.config, "_kda_device0_lock", None) is None:
        path = Path("/var/lock/cannbot-ci/npu-test.lock.device-0")
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("a")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX)
            torch.npu.set_device(0)
            torch.npu.init()
            assert torch.npu.is_available()
        except BaseException:
            handle.close()
            raise
        request.config._kda_device0_lock = handle
        request.addfinalizer(lambda: (torch.npu.synchronize(), handle.close()))


@pytest.fixture(autouse=True)
def require_real_npu(request):
    if request.node.get_closest_marker("npu"):
        request.getfixturevalue("npu_session")


@pytest.fixture(autouse=True)
def external_evidence(tmp_path_factory, monkeypatch):
    if not os.environ.get("MKDA_RUN_DIR"):
        monkeypatch.setenv(
            "MKDA_RUN_DIR", str(tmp_path_factory.getbasetemp() / "mega_kda_evidence")
        )


_selected = designed_cases.select("pytest_smoke")
if os.environ.get("MEGA_KDA_SUITE"):
    wanted = {c["case_id"] for c in designed_cases.select(os.environ["MEGA_KDA_SUITE"])}
    _selected = [c for c in _selected if c["case_id"] in wanted]
_parameters = [
    pytest.param(
        c["case_id"],
        id=c["case_id"],
        marks=[
            pytest.mark.npu,
            pytest.mark.interception
            if c["expected"] == "REJECT_ATOMIC"
            else pytest.mark.functional,
        ],
    )
    for c in _selected
]


@pytest.mark.parametrize("case_id", _parameters)
def test_designed_case(case_id):
    torch.set_num_threads(4)
    adapter.run_pytest_case(case_id)


# Host validation and diagnostic checks run without an NPU.
def _validation_source(arch):
    return ROOT / "op_dsl" / arch / "mega_recurrent_kda_validation.py"


def _validate_inputs(validation, arguments):
    if hasattr(validation, "validate_inputs"):
        return validation.validate_inputs(arguments)
    return validation.mega_metadata(arguments)


def definitions(path, names, namespace):
    # 单独提取校验类时不会执行模块导入，补齐 arch35 的模型常量。
    if path == _validation_source("arch35") and "InputValidation" in names:
        namespace.update(
            H7168=7168,
            H4096=4096,
            HEAD_DIM=128,
            CONV_KERNEL_SIZE=4,
            _S6_HEADS=64,
            H4096_TP4_HEADS=16,
        )
    tree = ast.parse(path.read_text())
    nodes = [
        n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names
    ]
    assert {n.name for n in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


@pytest.fixture
def helpers():
    ns = {"torch": torch, "hashlib": hashlib}
    definitions(ROOT / "tests/assets/impl/inputs.py", {"digest"}, ns)
    ns["fixtures"] = SimpleNamespace(
        digest=ns["digest"],
        REPLAY_POOLS=("replay_u", "replay_k", "replay_decay"),
        selected_architecture=lambda: "arch35",
    )
    definitions(
        ROOT / "tests/assets/impl/mega_recurrent_kda_ttk.py",
        {"_span", "_unchanged", "_pool_untouched", "_check_bsh_lengths", "_check_mega"},
        ns,
    )
    return ns


def test_bsh_lengths_checked_before_protected_storage(helpers):
    a = {"hidden_states": torch.empty(3, 8, 1)}
    with pytest.raises(ValueError) as error:
        helpers["_check_mega"](a, {"lengths": [8, 4, 8]}, {}, None, None)
    assert str(error.value) == (
        "BSH layout requires equal sequence lengths across all batch entries; "
        "got lengths=[8, 4, 8]. Batch entry 1 has length 4"
    )
    # Only equality across batch entries is required by this diagnostic.
    helpers["_check_bsh_lengths"](a, {"lengths": [4, 4, 4]})
    helpers["_check_bsh_lengths"](
        {"hidden_states": torch.empty(20, 1)}, {"lengths": [8, 4, 8]}
    )


def sample(helpers):
    a = {"hidden_states": torch.zeros(1, 4, 1, dtype=torch.bfloat16)}
    a["conv_state"] = torch.zeros(6, 8, 6)[::2]
    a["checkpoint_state"] = torch.zeros(3, 6, 128, 128)
    for key in ("replay_u", "replay_k", "replay_decay"):
        a[key] = torch.zeros(6, 6, 8, 128)[::2]
    before = {
        key: helpers["_span"](t).clone()
        for key, t in a.items()
        if key != "hidden_states"
    }
    config = {"lengths": [4], "state_indices": [1], "N": 6, "B": 1, "cores": 28}
    implementation = SimpleNamespace(
        OPTIMIZED_CORE_COUNTS=(8, 16, 24, 28, 32), _last_backend="variable_length"
    )
    module = SimpleNamespace(_implementation_for_device=lambda _: implementation)
    result = (
        a["hidden_states"],
        a["conv_state"],
        *(a[key] for key in ("replay_u", "replay_k", "replay_decay")),
    )
    return a, before, config, module, result


@pytest.mark.parametrize(
    "key,region",
    [
        ("conv_state", "tail"),
        ("conv_state", "unselected"),
        ("conv_state", "padding"),
        ("conv_state", "storage_tail"),
        ("replay_u", "tail"),
        ("replay_k", "tail"),
        ("replay_decay", "tail"),
        ("replay_k", "unselected"),
        ("replay_u", "padding"),
        ("replay_decay", "storage_tail"),
        ("checkpoint_state", "readonly"),
    ],
)
def test_protected_regions_report_tensor_shape_and_reason(helpers, key, region):
    a, before, c, module, result = sample(helpers)
    t = a[key]
    expected = {
        "tail": "protected rows [6, 8)"
        if key == "conv_state"
        else "protected positions [4, 8)",
        "unselected": "slot 0 was not selected",
        "padding": "storage padding between slots 0 and 1",
        "storage_tail": "storage after the last slot",
        "readonly": "entire storage must remain unchanged",
    }[region]
    if region == "tail":
        if key == "conv_state":
            t[1, 6, 0] = 1
        else:
            t[1, 0, 4, 0] = 1
    elif region == "unselected":
        t[0].flatten()[0] = 1
    elif region == "padding":
        helpers["_span"](t)[t[0].numel()] = 1
    elif region == "storage_tail":
        helpers["_span"](t)[-1] = 1
    else:
        t[0, 0, 0, 0] = 1
    with pytest.raises(AssertionError) as error:
        helpers["_check_mega"](a, c, before, result, module)
    message = str(error.value)
    assert message.startswith(
        f"Unexpected modification in {key} with shape {list(t.shape)}:"
    )
    assert expected in message
    assert not message.endswith(".")


def test_allowed_writes_and_unchanged_nan_pass(helpers):
    a, before, c, module, result = sample(helpers)
    a["conv_state"][1, :6] = 1
    for key in ("replay_u", "replay_k", "replay_decay"):
        a[key][1, :, :4] = 1
    helpers["_check_mega"](a, c, before, result, module)
    t = torch.tensor([float("nan"), 0.0])
    kwargs = dict(name="replay_u", shape=t.shape, region="protected region changed")
    helpers["_unchanged"](t, t.clone(), **kwargs)
    changed = t.clone()
    changed[1] = -0.0
    with pytest.raises(AssertionError):
        helpers["_unchanged"](changed, t, **kwargs)


@pytest.mark.parametrize("arch", ["arch35", "arch92"])
@pytest.mark.parametrize(
    "batch,blocks,length,message",
    [
        (
            0,
            2,
            10,
            "Expected hidden_states.shape[0] (batch) to be positive for BSH layout, but got 0",
        ),
        (
            0,
            0,
            2,
            "Expected hidden_states.shape[0] (batch) to be positive for BSH layout, but got 0",
        ),
        (
            1,
            0,
            10,
            "Expected conv_state.shape[0] (block count) to be positive, but got 0",
        ),
        (1, 2, 2, "Expected conv_state.shape[1] (L) to be at least 3, but got 2"),
        (
            1,
            0,
            2,
            "Expected conv_state.shape[0] (block count) to be positive, but got 0",
        ),
        (
            3,
            2,
            10,
            "Expected batch size to be at most checkpoint_state.shape[0] (block count=2), but got batch=3",
        ),
    ],
)
def test_independent_host_errors(arch, batch, blocks, length, message):
    ns = dict(
        torch=torch,
        math=math,
        HIDDEN_SIZE=7168,
        D=128,
        TP16_HEADS=6,
        TP8_HEADS=12,
        TP4_HEADS=24,
        CONV_KERNEL=4,
    )
    definitions(_validation_source(arch), {"InputValidation"}, ns)
    validation = ns["InputValidation"]
    # Tensor format checks require NPU; retain the actual pool shape and scalar checks.
    check = "check_tensor" if arch == "arch35" else "tensor_metadata"
    setattr(validation, check, staticmethod(lambda *args: None))
    a = {
        name: None
        for name in (
            "qkv_projection_weight",
            "decay_projection_a_weight",
            "decay_projection_b_weight",
            "output_gate_projection_weight",
            "output_norm_weight",
            "output_projection_weight",
            "state_indices",
            "conv_num_accepted_tokens",
            "A_log",
            "dt_bias",
        )
    }
    a.update(
        hidden_states=torch.empty(batch, 8, 7168, device="meta", dtype=torch.bfloat16),
        beta_projection_weight=torch.empty(6, 7168, device="meta"),
        conv_state=torch.empty(
            blocks, length, 2304, device="meta", dtype=torch.bfloat16
        ),
        checkpoint_state=torch.empty(blocks, 6, 128, 128, device="meta"),
        replay_u=torch.empty(blocks, 6, 8, 128, device="meta"),
        replay_k=torch.empty(blocks, 6, 8, 128, device="meta", dtype=torch.float16),
        replay_decay=torch.empty(blocks, 6, 8, 128, device="meta"),
    )
    with pytest.raises(ValueError) as error:
        _validate_inputs(validation, a)
    assert str(error.value) == message


@pytest.mark.parametrize("arch,ratio", [("arch35", 2), ("arch92", 1)])
@pytest.mark.parametrize("quota", [1, 12, 20, 28, 30, 32])
def test_stream_quota_is_preserved(arch, ratio, quota, monkeypatch):
    hardware = SimpleNamespace(cube_core_num=32, vector_core_num=64)
    info = SimpleNamespace(
        cube_core_num=quota, vector_core_num=quota * ratio, npu_arch="dav-9201"
    )
    fake_torch = SimpleNamespace(
        npu=SimpleNamespace(
            get_device_properties=lambda _: hardware, current_stream=lambda _: None
        )
    )
    ns = {
        "torch": fake_torch,
        "cannbotdsl": SimpleNamespace(get_platform_info=lambda **_: info),
        "InputValidation": SimpleNamespace(
            require=lambda condition, message: None
            if condition
            else (_ for _ in ()).throw(ValueError(message))
        ),
    }
    monkeypatch.setattr(torch, "npu", fake_torch.npu, raising=False)
    monkeypatch.setitem(sys.modules, "cannbotdsl", ns["cannbotdsl"])
    if arch == "arch92":
        platform = definitions(
            ROOT / "op_dsl/arch92/mega_recurrent_kda_common.py",
            {"available_aic"},
            dict(ns, _TARGET=SimpleNamespace(name="dav-9201", aiv_per_aic=1)),
        )
        ns["available_aic"] = platform["available_aic"]
    definitions(_validation_source(arch), {"resolve_core_count"}, ns)
    ref = SimpleNamespace(device=SimpleNamespace(type="npu"))
    assert ns["resolve_core_count"](ref) == quota


@pytest.mark.parametrize("arch", ["arch35", "arch92"])
def test_ttk_auto_quota_preserves_current_stream(arch, monkeypatch):
    # No stream creation or limit changes should occur on the automatic path.
    npu = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(adapter, "_available_core_quota", lambda architecture: 28)

    def sample():
        return adapter._available_core_quota(arch)

    assert adapter._call_with_quota(sample, (), (), 0, architecture=arch) == 28
    with pytest.raises(ValueError, match="Requested AIC quota 32"):
        adapter._call_with_quota(sample, (), (), 32, architecture=arch)
    monkeypatch.setattr(adapter, "_available_core_quota", lambda architecture: 0)
    with pytest.raises(RuntimeError, match="no usable AIC/AIV core pair"):
        adapter._call_with_quota(sample, (), (), 0, architecture=arch)


def test_rejected_input_keeps_detailed_atomic_errors(helpers):
    tensor = torch.zeros(2, 3)
    config = dict(
        case_id="atomic-diagnostic",
        expected="REJECT_ATOMIC",
        cores=0,
        mutation=None,
        exception_types=["ValueError"],
        match_all=["Invalid input"],
    )
    records = []

    def operator(**kwargs):
        kwargs["conv_state"][0, 0] = 1
        raise ValueError("Invalid input")

    fixtures = SimpleNamespace(
        NAMES=("conv_state",),
        to_npu=lambda a: a,
        mutate=lambda *args: None,
        manifest=lambda a: {},
        load_operator=lambda: SimpleNamespace(mega_recurrent_kda=operator),
    )
    ns = dict(
        helpers,
        logging=logging,
        json=json,
        re=re,
        traceback=traceback,
        fixtures=fixtures,
        _assert_environment=lambda _: None,
        _case_configuration=lambda *args: config,
        prepare=lambda *args: ({"conv_state": tensor}, config),
        save=lambda kind, case_id, value: records.append((kind, value)),
        _snapshot=lambda a: {"conv_state": tensor.clone()},
        _pool_storage=lambda t: t,
        _call_with_quota=lambda sample, *args: sample(),
    )
    tree = ast.parse((ROOT / "tests/assets/impl/mega_recurrent_kda_ttk.py").read_text())
    reject = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "reject"
    )
    definitions(
        ROOT / "tests/assets/impl/mega_recurrent_kda_ttk.py", {"_binding_detail"}, ns
    )
    exec(compile(ast.Module(body=[reject], type_ignores=[]), "<reject>", "exec"), ns)
    marker = SimpleNamespace(device=SimpleNamespace(type="npu"))
    with pytest.raises(AssertionError) as error:
        ns["reject"](marker, case_id=config["case_id"])
    report = json.loads(str(error.value))
    assert report["flags"] == [True, True, False]
    assert report["atomic_errors"] == [
        "Unexpected modification in conv_state with shape [2, 3]: the entire "
        "monitored region must remain unchanged when an input is rejected, "
        "but a change was detected"
    ]
    assert records[-1] == ("contract_rows", report)

    def fail_stream(sample, *args):
        raise RuntimeError("No usable AIC/AIV core pair")

    ns["_call_with_quota"] = fail_stream
    with pytest.raises(RuntimeError, match="No usable AIC/AIV core pair"):
        ns["reject"](marker, case_id=config["case_id"])
    assert records[-1][0] == "input_manifests"


_NONE_TARGETS = (
    "hidden_states",
    "qkv_projection_weight",
    "decay_projection_a_weight",
    "decay_projection_b_weight",
    "beta_projection_weight",
    "output_gate_projection_weight",
    "output_norm_weight",
    "output_projection_weight",
    "conv1d_weight",
    "conv_state",
    "checkpoint_state",
    "replay_u",
    "replay_k",
    "replay_decay",
    "state_indices",
    "conv_num_accepted_tokens",
    "A_log",
    "dt_bias",
    "cu_seqlens",
)


@pytest.fixture(scope="module")
def explicit_none_inputs():
    import importlib.util

    path = ROOT / "tests/assets/impl/inputs.py"
    spec = importlib.util.spec_from_file_location("explicit_none_fixtures", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    inputs = {}
    for layout in ("BSH", "TH"):
        config = dict(
            B=1,
            N=6,
            S=4,
            H=7168,
            layout=layout,
            lengths=[4],
            blocks=3,
            L=6,
            capacity=4,
            seed=3,
            state_indices=[1],
            conv_accepted=[0],
        )
        inputs[layout] = module.make(config)[0]
    return module, inputs


@pytest.mark.parametrize("architecture", ["arch35", "arch92"])
@pytest.mark.parametrize("target", _NONE_TARGETS)
def test_explicit_none_reaches_host_validation(
    explicit_none_inputs, architecture, target
):
    module, inputs = explicit_none_inputs
    layout = "TH" if target == "cu_seqlens" else "BSH"
    arguments = dict(inputs[layout])
    module.mutate(arguments, "generic", {"op": "set_none", "target": target})
    assert target in arguments and arguments[target] is None
    ns = dict(
        torch=torch,
        math=math,
        HIDDEN_SIZE=7168,
        D=128,
        TP16_HEADS=6,
        TP8_HEADS=12,
        TP4_HEADS=24,
        CONV_KERNEL=4,
    )
    definitions(_validation_source(architecture), {"InputValidation"}, ns)
    expected = (
        "Expected cu_seqlens for TH layout, but got None"
        if target == "cu_seqlens"
        else f"Expected {target} to be a torch.Tensor, but got None"
    )
    with pytest.raises(TypeError) as error:
        _validate_inputs(ns["InputValidation"], arguments)
    assert str(error.value) == expected
    arguments[target] = 1
    with pytest.raises(TypeError) as error:
        _validate_inputs(ns["InputValidation"], arguments)
    assert str(error.value) == f"Expected {target} to be a torch.Tensor, but got int"


@pytest.mark.parametrize("architecture", ["arch35", "arch92"])
def test_existing_interception_csv_preserves_explicit_none(
    explicit_none_inputs, architecture, monkeypatch, tmp_path
):
    import ast
    import csv

    module, _ = explicit_none_inputs
    monkeypatch.setenv("KDA_ARCH", architecture)
    module.catalogue.cache_clear()
    prefix = "arch92-" if architecture == "arch92" else ""
    ids = [prefix + f"I-{index:03d}" for index in range(182, 201)]
    cases = module.select(ids=ids)
    assert len(cases) == 19
    path = tmp_path / "runtime.csv"
    module.write_csv(path, cases, for_ttk=True)
    rows = list(csv.DictReader(path.open()))
    for row in rows:
        config = json.loads(ast.literal_eval(row["attributes"])["case_config"])
        assert row["api_name"] == "torch.ops.cann_ops_transformer.mega_recurrent_kda"
        assert not config["mutation"]
        target = _NONE_TARGETS[int(row["testcase_name"].split("-")[-1]) - 182]
        index = (*module.NAMES, "cu_seqlens").index(target)
        for field in (
            "tensor_view_shapes",
            "input_dtypes",
            "tensor_formats",
            "tensor_storage_shapes",
            "tensor_view_strides",
            "tensor_view_offsets",
        ):
            assert ast.literal_eval(row[field])[index] is None
        assert ast.literal_eval(row["input_data_ranges"])[index] == (None, None)


def test_none_hidden_states_reaches_validation_router():
    ns = dict(torch=torch, _load_implementation=lambda arch: arch)
    definitions(
        ROOT / "torch_extension/mega_recurrent_kda.py",
        {"_implementation_for_device"},
        ns,
    )
    assert ns["_implementation_for_device"](None) == "arch35"


def _execution_key(row, config):
    # Test selection and display metadata do not affect execution.
    metadata = {
        "case_id",
        "source_case_id",
        "category",
        "aliases",
        "coverage",
        "ordinal",
        "title",
    }
    inputs = {k: v for k, v in config.items() if k not in metadata}
    labels = {"testcase_name", "remark", "attributes"}
    columns = {k: v for k, v in row.items() if k not in labels}
    return json.dumps((inputs, columns), sort_keys=True)


@pytest.mark.parametrize("architecture", ["arch35", "arch92"])
def test_original_csv_stock_ttk_entrypoints(architecture):
    import csv

    root = ROOT / "tests/assets/cases" / architecture
    assert list(root.glob("ttk_cases_redline*.csv")) == [root / "ttk_cases_redline.csv"]
    for suite in ("redline", "interception", "generalization", "performance", "stc"):
        seen = {}
        with (root / f"ttk_cases_{suite}.csv").open(encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                config = json.loads(ast.literal_eval(row["attributes"])["case_config"])
                assert config.get("architecture", "arch35") == architecture
                assert config["cores"] == 0
                key = _execution_key(row, config)
                assert key not in seen, (suite, seen.get(key), row["testcase_name"])
                seen[key] = row["testcase_name"]
                assert (
                    row["api_name"]
                    == "torch.ops.cann_ops_transformer.mega_recurrent_kda"
                )
                slots = 21 if config.get("low_rank_gate") else 19
                assert len(ast.literal_eval(row["tensor_view_shapes"])) == slots
                assert len(ast.literal_eval(row["input_dtypes"])) == slots


@pytest.mark.parametrize("heads,tp", [(64, 1), (16, 4)])
def test_h4096_performance_batches(plugin, heads, tp):
    """TH 展平后每条序列占 6 行，实际序列数为模型批量乘 TP。"""
    cases = plugin.fixtures.select("performance", arch="arch35")
    rows = [c for c in cases if c["H"] == 4096 and c["N"] == heads]
    assert len(rows) == 50
    for mb, case in enumerate(rows, 1):
        batch = mb * tp
        assert case["model_batch"] == mb and case["TP"] == tp
        assert case["B"] == batch and case["lengths"] == [6] * batch
        args = plugin.fixtures.make(case, device="meta")[0]
        assert args["hidden_states"].shape == (batch * 6, 4096)
        assert args["cu_seqlens"].shape == (batch + 1,)
        assert args["output_gate_projection_weight"] is None
        assert args["output_gate_a_projection_weight"].shape == (128, 4096)
        assert args["output_gate_b_projection_weight"].shape == (heads * 128, 128)


def test_stock_ttk_ranges_match_original_csv(explicit_none_inputs):
    import csv

    fixtures, _ = explicit_none_inputs
    with (ROOT / "tests/assets/cases/arch35/ttk_cases_redline.csv").open() as stream:
        row = next(csv.DictReader(stream))
    config = json.loads(ast.literal_eval(row["attributes"])["case_config"])
    ranges = ast.literal_eval(row["input_data_ranges"])
    fixtures.apply_input_ranges(config, ranges)
    spec = config["input_specs"]["hidden_states"]
    assert (spec["low"], spec["high"]) == ranges[0]
    assert config["input_specs"]["cu_seqlens"] is None


@pytest.mark.parametrize("architecture", ["arch35", "arch92"])
def test_tensor_contract_rows(explicit_none_inputs, architecture, monkeypatch):
    module, inputs = explicit_none_inputs
    monkeypatch.setenv("KDA_ARCH", architecture)
    module.catalogue.cache_clear()
    prefix = "arch92-" if architecture == "arch92" else ""
    ns = dict(
        torch=torch,
        HIDDEN_SIZE=7168,
        D=128,
        TP16_HEADS=6,
        TP8_HEADS=12,
        TP4_HEADS=24,
        CONV_KERNEL=4,
    )
    definitions(_validation_source(architecture), {"InputValidation"}, ns)
    validation = ns["InputValidation"]
    seen = {"dtype": set(), "bad_rank": set()}
    for index in (*range(39, 93, 3), *range(222, 242)):
        config = module.get(prefix + f"I-{index:03d}")
        args = dict(inputs[config["layout"]])
        details = config["mutation_args"]
        target = details["target"]
        seen[details["op"]].add(target)
        if details["op"] == "dtype":
            args[target] = torch.empty_like(
                args[target], dtype=getattr(torch, details["dtype"])
            )
        else:
            module.mutate(args, "generic", details)
        with pytest.raises(ValueError) as error:
            _validate_inputs(validation, args)
        assert str(error.value).startswith(f"Expected {target} to have ")
        assert all(re.search(p, str(error.value)) for p in config["match_all"]), (
            config["case_id"],
            str(error.value),
        )
    assert seen["dtype"] == seen["bad_rank"] == set(_NONE_TARGETS)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", None, "invalid"])
def test_csv_scalar_decoding(value):
    config = dict(scale=value, lower_bound=-5.0, rms_norm_eps=value)
    args = adapter._csv_arguments((None,) * 19, config)
    for name in ("scale", "rms_norm_eps"):
        if value == "nan":
            assert math.isnan(args[name])
        elif value in ("inf", "-inf"):
            assert args[name] == float(value)
        else:
            assert args[name] == value
    assert args["lower_bound"] == -5.0


@pytest.mark.parametrize("arch", ["arch35", "arch92"])
def test_runtime_diagnostics(arch, monkeypatch):
    ns = dict(torch=torch, HIDDEN_SIZE=7168, math=math, ctypes=ctypes)
    definitions(_validation_source(arch), {"InputValidation"}, ns)
    validation = ns["InputValidation"]
    with pytest.raises(ValueError) as error:
        validation._check_shape(
            "conv1d_weight", torch.empty(3, 12, 4, 127), (3, 12, 4, 128)
        )
    assert str(error.value) == (
        "Expected conv1d_weight to have shape [3, 12, 4, 128], but got [3, 12, 4, 127]. "
        "Axis 3 must have size 128, got 127"
    )
    with pytest.raises(ValueError) as error:
        validation._bounded([0, 1, 7], 0, 5, "state_indices")
    assert str(error.value) == "Expected state_indices[2] in [0, 5], but got 7"
    with pytest.raises(ValueError) as error:
        validation.runtime_scalars(1e39, -5, 1e-5)
    assert "1e+39 (FP32: +inf)" in str(error.value)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(is_current_stream_capturing=lambda: False),
        raising=False,
    )
    args = dict(
        hidden_states=torch.empty(8, 7168),
        cu_seqlens=torch.tensor([0, 5, 5, 8]),
        state_indices=torch.tensor([0, 1, 2]),
    )
    with pytest.raises(ValueError) as error:
        validation.validate_mega_values(args)
    assert "cu_seqlens[2]" in str(error.value)
    assert "TH batch entry 1 has length 0" in str(error.value)


def test_binding_error_detail_keeps_original_exception():
    ns = definitions(
        ROOT / "tests/assets/impl/mega_recurrent_kda_ttk.py",
        {"_binding_detail"},
        {"re": re},
    )
    detail = ns["_binding_detail"]
    target = SimpleNamespace(
        _schema=torch._C.parse_schema(
            "test::mega_recurrent_kda(Tensor replay_k, float scale) -> Tensor"
        )
    )
    for name, kind in (("replay_k", "tensor"), ("scale", "floating-point scalar")):
        text = f"test::mega_recurrent_kda() is missing value for argument '{name}'."
        exc = RuntimeError(text)
        assert detail(exc, target, {}) == f"Missing required {kind} argument '{name}'"
        assert str(exc) == text
        assert detail(TypeError(text), target, {}) is None
    exc = RuntimeError(
        "test::mega_recurrent_kda() expected at most 2 argument(s) but received 3 argument(s)."
    )
    assert (
        detail(exc, target, {"max_batch": -1})
        == "Unexpected argument max_batch=-1. Remove max_batch from the call"
    )
    assert detail(exc, target, {}) is None
    assert detail(RuntimeError("Device failed"), target, {"max_batch": 1}) is None


def test_repeated_cu_end_keeps_original_offsets():
    offsets = torch.tensor([0, 8, 16], dtype=torch.int32)
    for _ in range(3):
        args = {"cu_seqlens": offsets}
        designed_cases.mutate(args, "cu_end")
        assert args["cu_seqlens"].tolist() == [0, 8, 15]
    assert offsets.tolist() == [0, 8, 16]


@pytest.mark.parametrize("arch", ["arch35", "arch92"])
def test_csv_infinity_matches_survive_ttk_parsing(arch):
    import csv

    path = ROOT / "tests/assets/cases" / arch / "ttk_cases_interception.csv"
    checked = set()
    with path.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            case_id = row["testcase_name"].removeprefix("arch92-")
            if case_id not in ("I-174", "I-180"):
                continue
            config = json.loads(ast.literal_eval(row["attributes"])["case_config"])
            name = "scale" if case_id == "I-174" else "rms_norm_eps"
            message = (
                f"Expected {name} to be finite after conversion to FP32, but got +inf"
            )
            for pattern in config["match_all"]:
                # TTK rewrites standalone non-finite literals in the attributes field.
                assert not re.search(r"\b(?:inf|nan)\b", pattern)
                assert re.search(pattern, message)
                assert not re.search(pattern, message.replace("+inf", "-inf"))
            checked.add(case_id)
    assert checked == {"I-174", "I-180"}


@pytest.mark.parametrize("arch", ["arch35", "arch92"])
def test_decreasing_th_offsets_preserve_endpoints(arch, monkeypatch):
    import csv

    path = ROOT / "tests/assets/cases" / arch / "ttk_cases_interception.csv"
    with path.open(encoding="utf-8-sig") as stream:
        row = next(
            r for r in csv.DictReader(stream) if r["testcase_name"].endswith("I-242")
        )
    config = json.loads(ast.literal_eval(row["attributes"])["case_config"])
    assert config["exception_types"] == ["ValueError"]
    ns = dict(torch=torch, HIDDEN_SIZE=7168)
    definitions(_validation_source(arch), {"InputValidation"}, ns)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(is_current_stream_capturing=lambda: False),
        raising=False,
    )
    offsets = torch.tensor([0, *config["lengths"]], dtype=torch.int64).cumsum(0)
    for _ in range(3):
        args = dict(
            hidden_states=torch.empty(16, 7168),
            state_indices=torch.tensor(config["state_indices"]),
            cu_seqlens=offsets,
        )
        designed_cases.mutate(args, config["mutation"], config["mutation_args"])
        assert args["cu_seqlens"].tolist() == [0, 8, 7, 16]
        assert offsets.tolist() == [0, 8, 12, 16]
        with pytest.raises(ValueError) as error:
            ns["InputValidation"].validate_mega_values(args)
        assert all(re.search(p, str(error.value)) for p in config["match_all"])


# TTK runtime and architecture selection
@pytest.fixture
def plugin(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    for name in ("KDA_ARCH", "MKDA_TORCH_PACKAGE", "MKDA_RUN_DIR"):
        monkeypatch.delenv(name, raising=False)
    from assets.mega_recurrent_kda_spec import adapter as runtime

    fixtures = runtime.fixtures
    fixtures.load_operator.cache_clear()
    yield runtime
    fixtures.load_operator.cache_clear()


@pytest.mark.parametrize(
    "name",
    ["cann_ops_transformer_custom", "cann_ops_transformer", "cann_ops_transformer_lab"],
)
def test_discover_installed_package(plugin, monkeypatch, name):
    if name.endswith("_lab"):
        monkeypatch.setenv("MKDA_TORCH_PACKAGE", name)
    custom = name.endswith("_custom")
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda package: object() if custom else None
    )
    adapter = SimpleNamespace(
        InputValidation=object(), _implementation_for_device=object()
    )
    op = SimpleNamespace(default=object())
    namespace = SimpleNamespace(mega_recurrent_kda=op)
    monkeypatch.setattr(plugin.torch.ops, "cann_ops_transformer", namespace)
    extension = object()

    def load(path):
        if path == name:
            return extension
        assert path == name + ".ops.attention.mega_recurrent_kda.mega_recurrent_kda"
        return adapter

    monkeypatch.setattr(importlib, "import_module", load)
    module = plugin.fixtures.load_operator()
    assert module.extension is extension
    assert module.mega_recurrent_kda is op.default
    assert module.InputValidation is adapter.InputValidation


@pytest.mark.parametrize(
    "override,missing", [(None, "torch_npu"), ("missing_vendor", "missing_vendor")]
)
def test_no_silent_fallback(plugin, monkeypatch, override, missing):
    if override:
        monkeypatch.setenv("MKDA_TORCH_PACKAGE", override)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: object())
    load = Mock(side_effect=ModuleNotFoundError(name=missing))
    monkeypatch.setattr(importlib, "import_module", load)
    with pytest.raises(ModuleNotFoundError) as exc:
        plugin.fixtures.load_operator()
    assert exc.value.name == missing
    load.assert_called_once()


def test_catalogue_switch(plugin, monkeypatch):
    fixtures = plugin.fixtures
    arch35_cases = fixtures.catalogue("arch35")
    arch92_cases = fixtures.catalogue("arch92")
    assert arch35_cases is fixtures.catalogue("arch35")
    assert arch92_cases is fixtures.catalogue("arch92")
    assert not arch35_cases[0].keys() & arch92_cases[0].keys()
    monkeypatch.setenv("KDA_ARCH", "arch92")
    assert fixtures.catalogue() is arch92_cases
    assert fixtures.get("arch92-C64-G-128")["architecture"] == "arch92"


@pytest.mark.parametrize("arch", ["arch35", "arch92"])
def test_csv_drives_both_references(plugin, monkeypatch, arch):
    monkeypatch.setenv("KDA_ARCH", arch)
    monkeypatch.setattr(plugin, "_available_core_quota", lambda _: 32)
    config = plugin.fixtures.select("redline", arch=arch)[0]
    payload = json.dumps(config)
    aligned = importlib.import_module(plugin.fixtures.__package__ + ".golden")
    run = Mock(return_value=(SimpleNamespace(device=SimpleNamespace(type="npu")),))
    monkeypatch.setattr(aligned, "run_aligned", run)
    monkeypatch.setattr(plugin.fixtures, "manifest", lambda _: {})
    quota = Mock(side_effect=lambda action, *args, **kwargs: action())
    monkeypatch.setattr(plugin, "_call_with_quota", quota)
    tensors = [None] * (len(plugin.fixtures.NAMES) + 1)
    plugin.verify_csv_hp(*tensors, case_config=payload)
    plugin.verify_csv_peer(*tensors, case_config=payload)
    assert [
        (c.kwargs["device_kind"], c.kwargs["architecture"]) for c in run.call_args_list
    ] == [("cpu", arch), ("npu", arch)]
    assert quota.call_count == int(arch == "arch35")


def test_reject_conflicting_architecture(plugin, monkeypatch):
    monkeypatch.setenv("KDA_ARCH", "arch35")
    with pytest.raises(ValueError, match="Use KDA_ARCH=arch92"):
        plugin._case_configuration(
            None, json.dumps(dict(architecture="arch92", case_id="example"))
        )


@pytest.mark.parametrize("arch", ["arch35", "arch92"])
def test_named_suites_match_files(plugin, arch, tmp_path):
    fixtures = plugin.fixtures
    directory = Path(__file__).resolve().parents[1] / "assets" / "cases" / arch
    for suite in ("generalization", "interception", "redline", "stc", "performance"):
        path = directory / f"ttk_cases_{suite}.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            expected = {row["testcase_name"]: row for row in csv.DictReader(stream)}
        cases = fixtures.select(suite, arch=arch)
        assert len(cases) == len(expected) > 0
        assert {c["case_id"] for c in cases} == expected.keys()
        assert all(c.get("architecture", "arch35") == arch for c in cases)
        target = tmp_path / path.name
        fixtures.write_csv(target, cases, arch=arch)
        with target.open(encoding="utf-8", newline="") as stream:
            assert {
                row["testcase_name"]: row for row in csv.DictReader(stream)
            } == expected


@pytest.mark.parametrize("arch", ["arch35", "arch92"])
def test_generalization_filter_keeps_th_and_excludes_performance(plugin, arch):
    fixtures = plugin.fixtures
    th = fixtures.select("th_generalization", arch=arch)[0]["case_id"]
    perf = fixtures.select("performance", arch=arch)[0]["case_id"]
    cases = fixtures.select("generalization", ids=[th, perf], arch=arch)
    assert [c["case_id"] for c in cases] == [th]


def test_negative_case_propagates_error(plugin, monkeypatch):
    monkeypatch.setenv("KDA_ARCH", "arch92")
    monkeypatch.delenv("MKDA_ACTIVE_CASE", raising=False)
    config = plugin.fixtures.select("interception")[0]

    def fail_mutation(*args, **kwargs):
        assert plugin.os.environ["MKDA_ACTIVE_CASE"] == config["case_id"]
        raise RuntimeError("test mutation")

    monkeypatch.setattr(plugin, "_negative_before_observation", fail_mutation)
    with pytest.raises(RuntimeError, match="test mutation"):
        plugin.reject(None, case_config=json.dumps(config))
