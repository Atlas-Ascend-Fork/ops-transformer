# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regressions for the FlashAttn experimental performance CLI."""

import ast
import importlib.util
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
CASES = {"s32": {"S1": 32}, "s8": {"S1": 8}, "s64": {"S1": 64}, "missing": {}}


def load_runner():
    spec = importlib.util.spec_from_file_location(
        "perf_runner_under_test", ROOT / "utils/perf_runner.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_batch(script, hot, cold):
    tree = ast.parse(script)
    compile(tree, "<generated batch>", "exec")
    assignments = {
        node.targets[0].id: node.value
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    for mode, expected in (("hot", hot), ("cold", cold)):
        data_var = f"_{mode}_cases"
        names_var = f"_{mode}_names"
        assert ast.literal_eval(assignments[names_var]) == expected
        assert ast.literal_eval(assignments[data_var]) == [
            CASES[name] for name in expected
        ]
        used_indices = [
            ast.literal_eval(node.value.slice)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Subscript)
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id == data_var
        ]
        assert used_indices == list(range(len(expected)))


@pytest.mark.parametrize(
    "threshold, hot, cold",
    [
        (0, ["s32", "s8", "s64", "missing"], []),
        (16, ["s32", "s64", "missing"], ["s8"]),
        (32, ["s64", "missing"], ["s32", "s8"]),
        (10000, [], ["s32", "s8", "s64", "missing"]),
    ],
)
def test_batch_grouping(threshold, hot, cold):
    runner = load_runner()
    script = runner.build_batch_script(
        list(CASES.values()), 2, threshold, case_names=list(CASES)
    )
    verify_batch(script, hot, cold)


def test_single_case_default_threshold_and_device():
    script = load_runner().build_case_script({"S1": 16}, 2, "default")
    assert "CASE default  cold  runs=2" in script
    assert "torch.npu.set_device(0)" in script
    assert "torch.device('npu:0')" in script


@pytest.mark.parametrize("one_by_one", [False, True])
def test_cli_forwards_options_to_generated_script(monkeypatch, tmp_path, one_by_one):
    runner = load_runner()

    def provide(name, **attributes):
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    # Run argparse and both real script generators without loading the accuracy backend.
    provide("torch", manual_seed=lambda _: None)
    provide("numpy", random=SimpleNamespace(seed=lambda _: None))
    provide("core.data", flash_attn_inputs=None)
    provide(
        "core.case_loader",
        load_case_modules=lambda _: CASES,
        resolve_case_ids=lambda _selector, data: list(data),
        normalize_params=lambda case: case,
    )
    provide("core.orchestrator", run_case=None, run_case_load=None)
    provide("core.reporter", Reporter=None)
    provide("utils.perf_parser", parse_op_summary=None, compute_stats=None)
    monkeypatch.setitem(sys.modules, "utils.perf_runner", runner)

    class ReachedProfiler(Exception):
        pass

    def capture(script):
        raise ReachedProfiler(script)

    if one_by_one:

        def child_run(command, **_kwargs):
            capture(Path(command[-1]).read_text(encoding="utf-8"))

        monkeypatch.setattr(runner, "subprocess", SimpleNamespace(run=child_run))
    else:
        monkeypatch.setattr(
            runner, "run_batch_msprof", lambda script, _out: capture(script)
        )

    args = [
        str(ROOT / "test_flash_attn.py"),
        "--perf_mode",
        "--case_files=fixture",
        "--perf_cold_thr=32",
        "--device_id=7",
        "--perf_output",
        str(tmp_path),
    ]
    if one_by_one:
        args.append("--one_by_one")
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(ReachedProfiler) as result:
        runpy.run_path(args[0], run_name="__main__")
    (script,) = result.value.args
    compile(script, "<generated CLI script>", "exec")
    assert "torch.npu.set_device(7)" in script
    assert "torch.device('npu:7')" in script
    if one_by_one:
        assert "CASE s32  cold" in script
        assert "torch.npu.empty_cache()" in script
    else:
        verify_batch(script, ["s64", "missing"], ["s32", "s8"])
