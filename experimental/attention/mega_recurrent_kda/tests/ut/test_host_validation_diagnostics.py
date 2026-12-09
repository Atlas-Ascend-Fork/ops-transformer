# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""CPU regressions for host validation, stream quotas and protected-region diagnostics.

Load source definitions without importing the NPU-only operator/plugin modules.
Run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest <this file>.
"""

import ast
import hashlib
import math
import json
import re
import traceback
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def definitions(path, names, namespace):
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
    definitions(ROOT / "tests/assets/inputs.py", {"digest"}, ns)
    ns["fixtures"] = SimpleNamespace(
        digest=ns["digest"],
        REPLAY_POOLS=("replay_u", "replay_k", "replay_decay"),
        selected_architecture=lambda: "arch35",
    )
    definitions(
        ROOT / "tests/kda_ttk_ops.py",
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
        (0, 2, 10, "Batch must be positive; got batch=0"),
        (0, 0, 2, "Batch must be positive; got batch=0"),
        (1, 0, 10, "Paged-state block count must be positive; got block_num=0"),
        (1, 2, 2, "Conv_state L must be >= 3; got L=2"),
        (1, 0, 2, "Paged-state block count must be positive; got block_num=0"),
        (
            3,
            2,
            10,
            "Batch must not exceed paged-state block count; got batch=3, block_num=2",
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
    definitions(ROOT / f"op_dsl/{arch}/mega_recurrent_kda.py", {"InputValidation"}, ns)
    validation = ns["InputValidation"]
    # Tensor format checks require NPU; retain the actual pool geometry and scalar checks.
    validation.tensor_metadata = staticmethod(lambda *args: None)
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
        validation.mega_metadata(a)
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
            ROOT / "op_dsl/arch92/_kda_platform.py",
            {"available_aic"},
            dict(ns, _TARGET=SimpleNamespace(name="dav-9201", aiv_per_aic=1)),
        )
        ns["_platform"] = SimpleNamespace(available_aic=platform["available_aic"])
    definitions(
        ROOT / f"op_dsl/{arch}/mega_recurrent_kda.py", {"resolve_core_count"}, ns
    )
    ref = SimpleNamespace(device=SimpleNamespace(type="npu"))
    assert ns["resolve_core_count"](ref) == quota


def test_rejected_input_keeps_detailed_atomic_errors(helpers):
    tensor = torch.zeros(2, 3)
    config = dict(
        case_id="atomic-diagnostic",
        expected="REJECT_ATOMIC",
        cores=28,
        mutation=None,
        exception_types=["ValueError"],
        match_all=["Invalid input"],
    )
    records = []

    def operator(**kwargs):
        kwargs["conv_state"][0, 0] = 1
        raise ValueError("Invalid input")

    fixtures = SimpleNamespace(
        to_npu=lambda a: a,
        mutate=lambda *args: None,
        manifest=lambda a: {},
        load_operator=lambda: SimpleNamespace(mega_recurrent_kda=operator),
    )
    ns = dict(
        helpers,
        json=json,
        re=re,
        traceback=traceback,
        fixtures=fixtures,
        _assert_environment=lambda _: None,
        _case_configuration=lambda *args: config,
        _available_core_quota=lambda: 32,
        prepare=lambda *args: ({"conv_state": tensor}, config),
        save=lambda kind, case_id, value: records.append((kind, value)),
        _snapshot=lambda a: {"conv_state": tensor.clone()},
        _pool_storage=lambda t: t,
        _call_with_quota=lambda sample, *args: sample(),
    )
    tree = ast.parse((ROOT / "tests/kda_ttk_ops.py").read_text())
    reject = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "reject"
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
