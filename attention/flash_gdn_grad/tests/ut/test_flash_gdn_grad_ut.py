#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""GDNG Host UT 与行、函数覆盖率；Torch UT 仍在 test_torch_extension.py。

运行Host测试：python -m pytest attention/flash_gdn_grad/tests/ut/test_flash_gdn_grad_ut.py -q
统计Host覆盖率：python attention/flash_gdn_grad/tests/ut/test_flash_gdn_grad_ut.py
保存日志：在统计命令末尾追加 > /tmp/gdng_host_coverage.log 2>&1
只测Torch基线：上述命令追加 --min-line 0 --min-function 0 -- attention/flash_gdn_grad/tests/ut/test_torch_extension.py -q -k 'not installed_package_end_to_end and not npugraph_ex_backward'
只跑真机 7 项：python -m pytest attention/flash_gdn_grad/tests/ut/test_torch_extension.py -q -k 'installed_package_end_to_end or npugraph_ex_backward'

异常数据只读取现有CSV；Fake张量及编译/事件/Native边界模拟不代表真实NPU执行。
统计范围在本文件中固定声明，默认行和函数覆盖率门限均为80%。结果直接打印到日志，不生成报告文件。
"""

import argparse
import ast
import csv
import hashlib
import importlib
import inspect
import json
import os
import re
import sys
import threading
from collections import OrderedDict
from contextlib import nullcontext
from importlib.machinery import ModuleSpec
from itertools import product
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

# 只有直接运行本文件统计覆盖率时才依赖 coverage。
if __name__ == "__main__":
    import coverage


HOST_COVERAGE_SCOPE = {
    "description": "GDNG Python "
    "Host：校验、Torch适配、metadata调度、布局与workspace准备、Native启动/缓存及导出。设备DSL与编译期资源构造不计入Host分母。",
    "files": {
        "op_dsl/flash_gdn_grad_check.py": {},
        "op_dsl/flash_gdn_grad_metadata.py": {},
        "torch_extension/flash_gdn_grad.py": {},
        "op_dsl/flash_gdn_grad.py": {
            "exclude": {
                "_begin_cube_vector_handoff": "设备流水同步原语",
                "_finish_cube_vector_handoff": "设备流水同步原语",
                "_sync_cube_vector_handoff": "设备流水同步原语",
                "_SharedCubeScope": "DSL编译期Cube资源构造",
                "_FixedScratchSlot": "DSL编译期buffer槽位",
                "_StageOneScratchScope": "DSL编译期buffer资源构造",
                "_stage_one_scratch": "DSL编译期buffer资源构造",
                "_cube_scratch_view": "DSL编译期Cube资源视图",
                "_cube_buffer": "DSL编译期Cube资源构造",
                "_cube_ring": "DSL编译期Cube资源构造",
                "_MatrixSlotView": "DSL编译期矩阵槽位视图",
            }
        },
    },
    "device_decorators": ["jit", "vf", "kernel", "aicpu_kernel"],
}

ROOT = Path(__file__).resolve().parents[2]


def namespace(name, path):
    if name not in sys.modules:
        spec = ModuleSpec(name, loader=None, is_package=True)
        spec.submodule_search_locations = [str(path)]
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module


@pytest.fixture(scope="session")
def operator():
    pytest.importorskip("cannbotdsl")
    pytest.importorskip("torch_npu")
    namespace("_gdng_checkout", ROOT)
    return importlib.import_module("_gdng_checkout.op_dsl.flash_gdn_grad")


@pytest.fixture(scope="session")
def check(operator):
    return operator._check


@pytest.fixture(scope="session")
def metadata(operator):
    return operator._metadata


def _load_source_extension():
    """加载当前源码的Torch适配层，不依赖已安装的算子包。"""
    if "GDN_TORCH_PACKAGE" in os.environ:
        return
    importlib.import_module("torch_npu")
    importlib.import_module("cannbotdsl")
    repository = ROOT.parents[1]
    namespace(
        "cann_ops_transformer", repository / "torch_extension/cann_ops_transformer"
    )
    namespace("_gdng_checkout", ROOT)
    package = importlib.import_module("_gdng_checkout.torch_extension")
    os.environ["GDN_TORCH_PACKAGE"] = package.__name__


@pytest.fixture(scope="session", autouse=True)
def source_extension_package():
    previous = os.environ.get("GDN_TORCH_PACKAGE")
    _load_source_extension()
    yield
    if previous is None:
        os.environ.pop("GDN_TORCH_PACKAGE", None)


@pytest.fixture(scope="session")
def adapter(source_extension_package):
    return importlib.import_module("_gdng_checkout.torch_extension.flash_gdn_grad")


@pytest.fixture(scope="session")
def reference():
    path = ROOT / "tests/assets/impl/flash_gdn_grad_ttk_golden.py"
    spec = importlib.util.spec_from_file_location("gdng_bsn_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fake_mode():
    return FakeTensorMode()


@pytest.fixture
def fake_tensor(fake_mode):
    def make(shape, dtype=torch.bfloat16):
        return FakeTensor(
            fake_mode,
            torch.empty(shape, dtype=dtype, device="meta"),
            torch.device("npu:0"),
        )

    return make


@pytest.fixture
def public_inputs(fake_tensor):
    def make(layout="TND", saved=False, state_dtype=torch.float32, dim=128):
        qshape = {
            "TND": (65, 1, dim),
            "BSND": (2, 65, 1, dim),
            "BNSD": (2, 1, 65, dim),
        }[layout]
        vshape = {
            "TND": (65, 2, dim),
            "BSND": (2, 65, 2, dim),
            "BNSD": (2, 2, 65, dim),
        }[layout]
        batch = 1 if layout == "TND" else 2
        prefix = (2, 65) if layout == "TND" else (batch, 2, 65)
        data = dict(
            q=fake_tensor(qshape),
            k=fake_tensor(qshape),
            v=fake_tensor(vshape),
            do=fake_tensor(vshape if layout == "TND" else (batch, 65, 2, dim)),
            g=fake_tensor(
                (65, 2) if layout == "TND" else (batch, 65, 2), torch.float32
            ),
            beta=fake_tensor(
                (65, 2) if layout == "TND" else (batch, 65, 2), torch.float32
            ),
            Akk=fake_tensor(prefix + (64,)),
            metadata=fake_tensor((1760,), torch.int32),
            dht=fake_tensor((batch, 2, dim, dim), state_dtype),
            initial_state=fake_tensor((batch, 2, dim, dim), state_dtype),
            layout=layout,
            disable_recompute=saved,
        )
        if saved:
            data.update(
                Aqk=fake_tensor(prefix + (64,)),
                g_cumsum=fake_tensor(prefix, torch.float32),
                chunk_states=fake_tensor(
                    ((3, 2) if layout == "TND" else (batch, 2, 2)) + (dim, dim)
                ),
            )
            for name in ("w", "u", "v_new"):
                data[name] = fake_tensor(prefix + (dim,))
        return data

    return make


CSV = Path(__file__).resolve().parents[1] / "assets/cases/flash_gdn_grad_exception.csv"

with CSV.open(encoding="utf-8", newline="") as stream:
    ROWS = list(csv.DictReader(stream))

NAMES = (
    "q",
    "k",
    "v",
    "g",
    "beta",
    "do",
    "Akk",
    "metadata",
    "dht",
    "Aqk",
    "initial_state",
    "chunk_states",
    "w",
    "u",
    "v_new",
    "g_cumsum",
    "q_rstd",
    "k_rstd",
    "beta_sigmoid",
    "A_log",
    "dt_bias",
    "cu_seqlens",
    "seqused",
)


def row_inputs(shapes, dtypes, attrs, make):
    data = {
        name: None if shape is None else make(shape, getattr(torch, dtype))
        for name, shape, dtype in zip(NAMES, shapes, dtypes)
    }
    data.update(attrs)
    data.pop("strategy", None)
    return data


@pytest.mark.parametrize("saved", [True, False])
def test_cpu_peer_uses_public_caches(operator, monkeypatch, saved):
    """默认三方必须复用公共逆矩阵，只有保存模式读取三个块缓存。"""
    namespace("_gdng_test_impl", ROOT / "tests/assets/impl")
    ttk = importlib.import_module("_gdng_test_impl.flash_gdn_grad_ttk")
    adapter = importlib.import_module("_gdng_test_impl.flash_gdn_grad_ttk_fla")
    cpu = adapter._CpuBackend
    monkeypatch.setattr(ttk, "_load_operator", lambda: (operator, None))
    monkeypatch.delenv("GDN_GRAD_CROSS_CHECK_BACKEND", raising=False)
    monkeypatch.setattr(ttk, "_saved_device", lambda tensor: tensor.device)
    monkeypatch.setattr(
        adapter, "fla_entry", Mock(side_effect=AssertionError("不应加载设备后端"))
    )
    backward = Mock(wraps=cpu.chunk_gated_delta_rule_bwd)
    monkeypatch.setattr(cpu, "chunk_gated_delta_rule_bwd", backward)
    with CSV.with_name("flash_gdn_grad_stc.csv").open(encoding="utf-8") as stream:
        row = next(
            r
            for r in csv.DictReader(stream)
            if ast.literal_eval(r["attributes"])["disable_recompute"] == saved
            and any(json.loads(r["remark"])["test_fixture"]["sequence_lengths"])
        )
    data = row_inputs(
        ast.literal_eval(row["tensor_view_shapes"]),
        ast.literal_eval(row["tensor_dtypes"]),
        ast.literal_eval(row["attributes"]),
        lambda shape, dtype: torch.zeros(shape, dtype=dtype),
    )
    ttk._prepare_inputs(**data, testcase_name=row["testcase_name"])
    outputs = adapter.third_party(**data)
    assert len(outputs) == 8
    assert all(torch.isfinite(x).all() for x in outputs if x is not None)
    backward.assert_called_once()
    arguments = backward.call_args.kwargs
    assert arguments["A"] is not None
    for key in ("w", "v_new", "h"):
        assert (arguments[key] is not None) == saved
    with pytest.raises(ValueError, match="Akk"):
        adapter.third_party(**dict(data, Akk=None))
    if saved:
        with pytest.raises(ValueError, match="v_new"):
            adapter.third_party(**dict(data, v_new=None))


@pytest.mark.parametrize("device_type", ["cpu", "npu"])
def test_saved_fixture_matches_backward_inputs(operator, monkeypatch, device_type):
    """用保存模式的真实夹具检查张量顺序，确保门控前缀及后续输入没有错位。"""
    namespace("_gdng_test_impl", ROOT / "tests/assets/impl")
    ttk = importlib.import_module("_gdng_test_impl.flash_gdn_grad_ttk")
    monkeypatch.setattr(ttk, "_load_operator", lambda: (operator, None))
    if device_type == "cpu":
        monkeypatch.setattr(ttk, "_saved_device", lambda tensor: tensor.device)
    elif not torch.npu.is_available():
        pytest.skip("需要 NPU 验证设备侧前向缓存")
    assert ttk._TENSOR_NAMES == NAMES
    parameters = tuple(inspect.signature(ttk.npu).parameters)
    tensors = parameters[: parameters.index("scale")]
    assert tuple(name for name in tensors if name != "cu_seqlens_cpu") == NAMES
    with CSV.with_name("flash_gdn_grad_stc.csv").open(encoding="utf-8") as stream:
        row = next(
            r
            for r in csv.DictReader(stream)
            if r["testcase_name"] == "gdn_stc_005_b100_saved_bsnd_boundary4"
        )
    shapes = ast.literal_eval(row["tensor_view_shapes"])
    dtypes = ast.literal_eval(row["tensor_dtypes"])
    assert len(shapes) == len(dtypes) == len(NAMES)
    data = row_inputs(
        shapes,
        dtypes,
        ast.literal_eval(row["attributes"]),
        lambda shape, dtype: torch.zeros(shape, dtype=dtype),
    )
    ttk._prepare_inputs(**data, testcase_name=row["testcase_name"])
    assert data["disable_recompute"]
    for name in operator._check.RECOMPUTABLE_CACHES:
        assert data[name] is not None and torch.isfinite(data[name]).all()
    assert torch.count_nonzero(data["g_cumsum"])
    assert torch.count_nonzero(data["v_new"])
    # 每块首个有效位置的前缀就是单步门控值，不受后续累加顺序影响。
    lengths = json.loads(row["remark"])["test_fixture"]["sequence_lengths"]
    first = slice(0, min(lengths), ttk.reference.CHUNK_SIZE)
    # 在造数设备上独立计算期望值，避免主机与设备的指数末位差异。
    shifted = data["g"][:, first].to(device_type).float() + data["dt_bias"].to(
        device_type
    )
    softplus = shifted.clamp_min(0) + torch.log(1.0 + torch.exp(-shifted.abs()))
    step = -data["A_log"].to(device_type).exp() * softplus
    assert torch.equal(data["g_cumsum"][:, :, first], step.transpose(1, 2).cpu())
    meta_inputs = {
        name: value.to("meta") if torch.is_tensor(value) else value
        for name, value in data.items()
    }
    operator._check.validate_public_backward_inputs(**meta_inputs, _is_meta=True)


@pytest.mark.parametrize("saved", [True, False])
@pytest.mark.parametrize("query_heads, normalize", [(16, False), (8, False), (8, True)])
def test_fused_gate_split_batch_outputs(operator, saved, query_heads, normalize):
    """跨调度比较完整块和尾块，覆盖 GQA 按行快路径及归一化后的 Q/K 舍入。"""
    if not torch.npu.is_available():
        pytest.skip("需要 NPU 比较两种调度的六项独立梯度")
    namespace("_gdng_test_impl", ROOT / "tests/assets/impl")
    ttk = importlib.import_module("_gdng_test_impl.flash_gdn_grad_ttk")
    length, heads, dim = 129, 16, 128
    generator = torch.Generator().manual_seed(456)

    def rand(*shape):
        return (torch.randn(5, *shape, generator=generator) * 0.08).bfloat16()

    batch = {name: rand(length, query_heads, dim) for name in ("q", "k")}
    batch.update(v=rand(length, heads, dim), do=rand(length, heads, dim))
    batch.update(
        g=rand(length, heads).float() - 2,
        beta=torch.rand(5, length, heads, generator=generator),
        initial_state=rand(heads, dim, dim),
        dht=rand(heads, dim, dim),
    )
    options = dict(
        layout="BSND",
        use_gate_in_kernel=True,
        A_log=torch.randn(heads, generator=generator) * 0.2,
        dt_bias=torch.randn(heads, generator=generator) * 0.1,
    )
    if normalize:
        q, k, qr, kr = ttk.reference.prepare_normalized_qk_fixture(
            batch["q"], batch["k"], "BSND"
        )
        batch.update(q=q, k=k, q_rstd=qr, k_rstd=kr)
        options["use_qk_l2norm_in_kernel"] = True
    meta = ttk._metadata_fixture(
        operator._metadata, batch["q"], batch["v"], "BSND", None, None
    )
    batch["Akk"] = ttk.prepare_forward_akk(
        batch["q"],
        batch["k"],
        batch["v"],
        batch["g"],
        batch["beta"],
        None,
        options["A_log"],
        options["dt_bias"],
        meta,
        "BSND",
        None,
        False,
        False,
    )
    if saved:
        batch.update(
            ttk._synth_saved_caches(
                operator,
                {**batch, **options},
                meta,
                batch["Akk"],
                batch["beta"],
                dim**-0.5,
            )
        )

    def run(start, count, strategy):
        inputs = {
            key: value[start : start + count].contiguous()
            for key, value in batch.items()
        }
        inputs.update(options)
        inputs = {k: v.npu() if torch.is_tensor(v) else v for k, v in inputs.items()}
        metadata = operator._metadata.flash_gdn_grad_metadata(
            count,
            query_heads,
            heads,
            length,
            layout="BSND",
        )
        # 保留真实分核计划，仅在测试内切换模板，公开接口仍由调度器自动选择。
        select = operator._select_backward_plan

        def select_template(inputs, core_num):
            _, schedule = select(inputs, core_num)
            return operator._BACKWARD_PLANS[strategy], schedule

        with patch.object(operator, "_select_backward_plan", select_template):
            out = operator.flash_gdn_grad_npu(
                **inputs,
                metadata=metadata,
                disable_recompute=saved,
            )
        return tuple(v.cpu() for v in out)

    whole = run(0, 5, "persistent")
    staged = run(0, 5, "staged")
    parts = (run(0, 2, "persistent"), run(2, 1, "staged"), run(3, 2, "persistent"))
    assert len(whole) == 8
    for index, actual in enumerate(whole[:6]):
        joined = torch.cat([part[index] for part in parts])
        assert actual.shape == joined.shape and actual.dtype == joined.dtype
        assert torch.isfinite(actual).all()
        expected = actual.contiguous().view(torch.uint8)
        assert torch.equal(expected, staged[index].contiguous().view(torch.uint8)), (
            index
        )
        assert torch.equal(expected, joined.contiguous().view(torch.uint8)), index


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row["testcase_name"])
def test_exception_csv_host_contract(
    operator, fake_tensor, public_inputs, monkeypatch, row
):
    record = json.loads(row["remark"])
    # is_enabled 控制TTK批跑；直接Python调用的类型异常仍由Host UT验证。
    if (
        row["is_enabled"] != "True"
        and record.get("execution_kind") != "direct_public_call"
    ):
        pytest.skip("未启用且未声明直接调用的异常用例")
    attrs = ast.literal_eval(row["attributes"])
    baseline = record.get("test_fixture", {}).get("baseline_inputs")
    good = (
        row_inputs(
            baseline["shapes"], baseline["dtypes"], baseline["attributes"], fake_tensor
        )
        if baseline
        else public_inputs(attrs["layout"], attrs["disable_recompute"])
    )
    # 合法对照必须通过同一个生产校验器，防止基线本身就是错误输入。
    operator._check.validate_public_backward_inputs(**good)
    data = row_inputs(
        ast.literal_eval(row["tensor_view_shapes"]),
        ast.literal_eval(row["tensor_dtypes"]),
        attrs,
        fake_tensor,
    )
    guards = []
    for name in (
        "_resolve_backward_metadata",
        "_prepare_backward_inputs",
        "_run_backward",
    ):
        guard = Mock(
            side_effect=AssertionError("非法输入进入metadata/分配/计算准备: " + name)
        )
        monkeypatch.setattr(operator, name, guard)
        guards.append(guard)
    types = record["expected_exception"]
    if isinstance(types, str):
        types = [types]
    allowed = {"ValueError": ValueError, "TypeError": TypeError}
    with pytest.raises(tuple(allowed[t] for t in types)) as caught:
        operator.flash_gdn_grad_npu(**data)
    message = str(caught.value)
    assert message[:1].isupper(), message
    expected = record.get("expected_message_contains", [])
    for text in expected:
        assert text in message
    if not expected:
        # 未写固定文案的 CSV 用例也要定位到出错参数。单字母参数按完整单词匹配。
        name = record["input_field"]
        assert re.search(rf"\b{re.escape(name)}\b", message, re.IGNORECASE), message
        category = record["contract_category"]
        if category.startswith("shape_axis_") or category in (
            "dtype",
            "rank",
            "tensor_python_type",
            "scalar_gate_or_beta",
            "tnd_head_major_cache",
        ):
            assert "got " in message, message
    assert all(g.call_count == 0 for g in guards)


@pytest.mark.parametrize("layout", ["TND", "BSND", "BNSD"])
@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "present", [(False, False), (False, True), (True, False), (True, True)]
)
def test_valid_state_contract(check, public_inputs, layout, saved, dtype, present):
    data = public_inputs(layout, saved, dtype)
    for name, supplied in zip(("dht", "initial_state"), present):
        if not supplied:
            data[name] = None
    shape, scale = check.validate_public_backward_inputs(**data)
    assert shape == check.BackwardShape(1 if layout == "TND" else 2, 2, 1, 65)
    assert scale == 128**-0.5


@pytest.mark.parametrize("layout", ["TND", "BSND", "BNSD"])
@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("width", [0, 1, 32, 127, 129])
@pytest.mark.parametrize("axis", ["Dk", "Dv"])
def test_reject_non_128_before_metadata(
    operator, public_inputs, fake_tensor, monkeypatch, layout, saved, width, axis
):
    data = public_inputs(layout, saved)
    for name in ("q", "k") if axis == "Dk" else ("v", "do"):
        data[name] = fake_tensor((*data[name].shape[:-1], width))
    resolve = Mock(side_effect=AssertionError("非法 D 不应进入 metadata 准备"))
    monkeypatch.setattr(operator, "_resolve_backward_metadata", resolve)
    with pytest.raises(ValueError, match=f"{axis} must be 128"):
        operator.flash_gdn_grad_npu(**data)
    resolve.assert_not_called()


@pytest.mark.parametrize("name", ["headdim_qk", "headdim_v"])
@pytest.mark.parametrize("width", [1, 64, 127, 129])
def test_metadata_reject_non_128(check, name, width):
    args = dict(
        cu_seqlens=None,
        seqused=None,
        batch_size=1,
        n_heads_qk=1,
        n_heads_v=2,
        seqlens=65,
        headdim_qk=128,
        headdim_v=128,
        layout="BNSD",
    )
    args[name] = width
    with pytest.raises(ValueError, match=f"{name} must be 128, got {width}"):
        check.validate_metadata_inputs(**args)


@pytest.mark.parametrize("bad", [True, 0, -1, 2**31, 1.5])
@pytest.mark.parametrize(
    "name", ["batch_size", "n_heads_qk", "n_heads_v", "headdim_qk", "headdim_v"]
)
def test_metadata_dimensions_reject_before_allocation(check, name, bad):
    data = dict(
        cu_seqlens=None,
        seqused=None,
        batch_size=1,
        n_heads_qk=1,
        n_heads_v=2,
        seqlens=65,
        headdim_qk=128,
        headdim_v=128,
        layout="BNSD",
    )
    data[name] = bad
    if isinstance(bad, (bool, float)):
        reason = "be an integer"
    elif name in ("headdim_qk", "headdim_v"):
        reason = "be 128"
    else:
        reason = "be at least 1" if bad < 1 else "not exceed 2147483647"
    with pytest.raises(ValueError, match=f"{name} must {reason}, got"):
        check.validate_metadata_inputs(**data)


@pytest.mark.parametrize("value", [None, 0.125, "0.125"])
def test_scale_converts_finite_values(check, value):
    assert check.validate_scale(value) == (128**-0.5 if value is None else 0.125)


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf"), "bad", object()]
)
def test_scale_rejects_nonfinite_values(check, value):
    with pytest.raises(ValueError, match="finite"):
        check.validate_scale(value)


@pytest.mark.parametrize(
    "layout,cu,used,reason",
    [
        ("TND", True, True, "mutually exclusive"),
        ("TND", False, True, "seqused is only supported for BNSD/BSND"),
        ("BSND", True, False, "cu_seqlens is only supported for TND"),
        ("TND", False, False, "requires batch_size=1, got 2"),
    ],
)
def test_metadata_length_policy(check, fake_tensor, layout, cu, used, reason):
    lengths = fake_tensor((2,), torch.int32)
    with pytest.raises(ValueError, match=reason):
        check.validate_metadata_inputs(
            lengths if cu else None,
            lengths if used else None,
            2,
            1,
            2,
            65,
            128,
            128,
            layout,
        )


def test_binary_manifest_and_checksum(check):
    good = dict(
        schema=1,
        name="metadata",
        metadata_abi=check.ABI_VERSION,
        launch_mode="interface",
        target="dav-3510",
        source_sha256="source",
        binary="metadata.so",
        binary_sha256="binary",
    )
    assert (
        check.validate_metadata_manifest(good, "metadata", "source", "dav-3510")
        == "metadata.so"
    )
    check.validate_metadata_checksum("binary", good)
    for key, value in [
        ("schema", 2),
        ("name", "bad"),
        ("metadata_abi", -1),
        ("launch_mode", "bad"),
        ("target", "bad"),
        ("source_sha256", "bad"),
        ("binary", "../metadata.so"),
    ]:
        with pytest.raises(RuntimeError, match=key):
            check.validate_metadata_manifest(
                dict(good, **{key: value}), "metadata", "source", None
            )
    with pytest.raises(RuntimeError, match="target mismatch"):
        check.validate_metadata_manifest(good, "metadata", "source", "dav-2201")
    with pytest.raises(RuntimeError, match="checksum"):
        check.validate_metadata_checksum("bad", good)
    for mode in ("prefer", "require", "off"):
        check.validate_native_binary_mode(mode)
    with pytest.raises(ValueError):
        check.validate_native_binary_mode("bad")


def test_export_and_scratch_contracts(check):
    assert check.validate_export_shard("0/1", 32) == (0, 1)
    assert check.validate_export_shard("31/32", 32) == (31, 32)
    for value in ("bad", "1/1", "-1/2", "0/33", "0/0"):
        with pytest.raises(ValueError):
            check.validate_export_shard(value, 32)
    for kind in ("backward", "recompute"):
        check.validate_export_kind(kind)
    with pytest.raises(ValueError):
        check.validate_export_kind("bad")
    for staged in (False, True):
        check.validate_backward_variant(False, False, staged, True)
        for cube, full, masked in (
            (True, False, True),
            (False, True, True),
            (True, True, False),
            (False, False, False),
        ):
            with pytest.raises(ValueError, match="general masked chunk"):
                check.validate_backward_variant(cube, full, staged, masked)
    check.validate_cube_scratch((128, 64), True, True, 1)
    check.validate_cube_scratch((1, 128), True, False, 0)
    with pytest.raises(ValueError, match="rank 2"):
        check.validate_cube_scratch((64,), True, True, 0)
    for values in [
        ((0, 1), True, True, 0),
        ((1, 1), False, False, 0),
        ((1, 1), True, True, 2),
        ((1, 1), True, False, 1),
    ]:
        with pytest.raises(ValueError):
            check.validate_cube_scratch(*values)
    check.validate_scratch_depth(1)
    with pytest.raises(ValueError):
        check.validate_scratch_depth(2)


@pytest.mark.parametrize(
    "hq,hv,reason",
    [
        (0, 2, "Q/K must have at least one head"),
        (1, 0, "V must have at least one head"),
        (2, 3, "Value heads must be divisible by QK heads"),
    ],
)
def test_backward_head_errors(check, public_inputs, fake_tensor, hq, hv, reason):
    data = public_inputs("TND")
    data["q"] = data["k"] = fake_tensor((65, hq, 128))
    data["v"] = fake_tensor((65, hv, 128))
    with pytest.raises(ValueError, match=reason):
        check.validate_public_backward_inputs(**data)


@pytest.mark.parametrize("layout", ["BNSD", "BSND"])
def test_backward_batch_error(check, public_inputs, fake_tensor, layout):
    data = public_inputs(layout)
    data["v"] = fake_tensor((3, *data["v"].shape[1:]))
    with pytest.raises(ValueError, match="Q/K and V batch sizes must match"):
        check.validate_public_backward_inputs(**data)


@pytest.mark.parametrize("name", ["q", "k", "v", "do"])
def test_main_dtype_names_only_invalid_input(check, public_inputs, name):
    data = public_inputs()
    data[name] = data[name].float()
    with pytest.raises(ValueError) as error:
        check.validate_public_backward_inputs(**data)
    assert str(error.value) == f"Input {name} must be BF16, got torch.float32"


@pytest.mark.parametrize("name", ["q", "k"])
def test_qk_dim_error_precedes_shape_comparison(
    check, public_inputs, fake_tensor, name
):
    data = public_inputs()
    data[name] = fake_tensor((65, 1, 129))
    with pytest.raises(ValueError, match=f"Input {name} Dk must be 128, got 129"):
        check.validate_public_backward_inputs(**data)


@pytest.mark.parametrize("missing", [("q_rstd",), ("k_rstd",), ("q_rstd", "k_rstd")])
def test_norm_reports_only_missing_inputs(check, public_inputs, fake_tensor, missing):
    data = public_inputs()
    for name in ("q_rstd", "k_rstd"):
        if name not in missing:
            data[name] = fake_tensor((1, 65), torch.float32)
    with pytest.raises(ValueError) as error:
        check.validate_public_backward_inputs(**data, use_qk_l2norm_in_kernel=True)
    assert str(
        error.value
    ) == "Missing inputs for use_qk_l2norm_in_kernel=True: " + ", ".join(missing)


def test_missing_beta_sigmoid(check, public_inputs):
    with pytest.raises(
        ValueError,
        match="beta_sigmoid is required when use_beta_sigmoid_in_kernel=True",
    ):
        check.validate_public_backward_inputs(
            **public_inputs("TND"), use_beta_sigmoid_in_kernel=True
        )


@pytest.mark.parametrize(
    "name", ["do", "dht", "A_log", "dt_bias", "w", "u", "q_rstd", "k_rstd"]
)
def test_backward_device_error(check, public_inputs, fake_tensor, fake_mode, name):
    data = public_inputs("TND", saved=True)
    data.update(
        use_gate_in_kernel=True,
        A_log=fake_tensor((2,), torch.float32),
        dt_bias=fake_tensor((2,), torch.float32),
        use_qk_l2norm_in_kernel=True,
        q_rstd=fake_tensor((1, 65), torch.float32),
        k_rstd=fake_tensor((1, 65), torch.float32),
    )
    tensor = data[name]
    storage = torch.empty(tensor.shape, dtype=tensor.dtype, device="meta")
    data[name] = FakeTensor(fake_mode, storage, torch.device("npu:1"))
    with pytest.raises(ValueError, match=f"Input {name} must be on npu:0, got npu:1"):
        check.validate_public_backward_inputs(**data)


@pytest.mark.parametrize("layout", ["TND", "BSND", "BNSD"])
def test_chunk_state_shape_error(check, public_inputs, fake_tensor, layout):
    data = public_inputs(layout, saved=True)
    expected = tuple(data["chunk_states"].shape)
    actual = (*expected[:-1], 64)
    data["chunk_states"] = fake_tensor(actual)
    with pytest.raises(ValueError) as error:
        check.validate_public_backward_inputs(**data)
    assert (
        str(error.value)
        == f"Input chunk_states must have shape {expected}, got {actual}"
    )


def test_backward_metadata_flag_error(check, metadata):
    info = backward_host_info(metadata, "TND")
    header = list(info.header)
    header[check.HEADER_FLAGS] = 2
    invalid = metadata.MetadataHostInfo(tuple(header))
    with pytest.raises(ValueError, match="Invalid backward metadata flags"):
        check.validate_backward_metadata(invalid, (1, 2, 1, 65), "TND")
    with pytest.raises(ValueError, match="Invalid backward metadata flags"):
        check.validate_metadata_words(
            header + [0] * (check.METADATA_WORDS - check.HEADER_WORDS)
        )


@pytest.mark.parametrize(
    "name,layout,batch", [("cu_seqlens", "TND", 1), ("seqused", "BSND", 2)]
)
def test_length_errors_identify_failed_constraint(
    check, fake_tensor, name, layout, batch
):
    args = dict(
        cu_seqlens=None,
        seqused=None,
        batch_size=batch,
        n_heads_qk=1,
        n_heads_v=2,
        seqlens=65,
        headdim_qk=128,
        headdim_v=128,
        layout=layout,
    )
    for value, reason in (
        ([0, 65], "must be a Tensor, got list"),
        (fake_tensor((2,), torch.int64), "must be int32, got torch.int64"),
        (fake_tensor((1, 2), torch.int32), "must have rank 1, got 2"),
        (fake_tensor((3,), torch.int32), "must have shape (2,), got (3,)"),
        (fake_tensor((4,), torch.int32)[::2], "must be contiguous, got stride (2,)"),
        (torch.empty(2, dtype=torch.int32), "must be on NPU, got cpu"),
    ):
        args[name] = value
        with pytest.raises(ValueError) as error:
            check.validate_metadata_inputs(**args)
        assert str(error.value) == f"Input {name} {reason}"


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("HEADER_BATCH", 2, "batch must be 1, got 2"),
        ("HEADER_VALUE_HEADS", 4, "value_heads must be 2, got 4"),
        ("HEADER_STORAGE_LENGTH", 64, "storage_length must be 65, got 64"),
        ("HEADER_FLAGS", 1, "layout TND requires flags 3, got 1"),
        ("HEADER_CHUNK_COUNT", 3, "chunk_count must be in [0, 2], got 3"),
    ],
)
def test_metadata_mismatch_identifies_field(check, metadata, field, value, reason):
    info = backward_host_info(metadata, "TND")
    header = list(info.header)
    header[getattr(check, field)] = value
    invalid = metadata.MetadataHostInfo(tuple(header))
    with pytest.raises(ValueError) as error:
        check.validate_backward_metadata(invalid, (1, 2, 1, 65), "TND")
    assert reason in str(error.value)


@pytest.mark.parametrize(
    "status,flags,reason",
    [
        ("STATUS_BAD_CU_START", 3, "cu_seqlens[0] must be 0"),
        ("STATUS_BAD_LENGTH", 3, "cu_seqlens must be nondecreasing"),
        ("STATUS_BAD_LENGTH", 1, "seqused entries must be nonnegative"),
        ("STATUS_BAD_PADDED_LENGTH", 1, "seqused exceeds storage length 65"),
        ("STATUS_BAD_PACKED_END", 3, "cu_seqlens[-1] must equal total tokens 65"),
        ("STATUS_BAD_METADATA_CAPACITY", 1, "capacity"),
    ],
)
def test_metadata_status_explains_failure(check, metadata, status, flags, reason):
    header = list(backward_host_info(metadata, "TND").header)
    code = getattr(check, status)
    header[check.HEADER_STATUS] = code
    header[check.HEADER_FLAGS] = flags
    with pytest.raises(ValueError) as error:
        check.validate_metadata_words(header)
    assert f"Backward metadata status {code}" in str(error.value)
    assert reason in str(error.value)


@pytest.mark.parametrize(
    "heads,value_heads,cores,reason",
    [
        (0, 2, 32, "Parameter heads must be positive"),
        (2, 0, 32, "Parameter value_heads must be positive"),
        (2, 3, 32, "value_heads must be divisible by heads"),
        (2, True, 32, "value_heads must be an integer"),
        (2, 2, 37, "core_num must not exceed 36"),
    ],
)
def test_schedule_parameter_errors(check, heads, value_heads, cores, reason):
    with pytest.raises(ValueError, match=reason):
        check.validate_schedule_inputs(heads, value_heads, cores)


def backward_host_info(metadata, layout, core_num=4):
    batch = 1 if layout == "TND" else 2
    cu = [0, 65] if layout == "TND" else None
    words = metadata.build_cpu_metadata_words(
        batch, 1, 2, 65, cu_seqlens=cu, seqused=None, layout=layout, core_num=core_num
    )
    return metadata.MetadataHostInfo(tuple(words[: metadata.HEADER_WORDS].tolist()))


@pytest.mark.parametrize("layout", ["TND", "BSND", "BNSD"])
@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "balanced,expected_staged",
    [
        (True, False),
        (False, True),
    ],
)
@pytest.mark.parametrize("has_dht", [False, True])
@pytest.mark.parametrize("gate_dtype", [None, torch.bfloat16, torch.float32])
def test_public_host_prepares_workspace_and_native_abi(
    operator,
    metadata,
    public_inputs,
    fake_mode,
    fake_tensor,
    monkeypatch,
    layout,
    saved,
    dtype,
    balanced,
    expected_staged,
    has_dht,
    gate_dtype,
):
    data = public_inputs(layout, saved, dtype)
    if not has_dht:
        data["dht"] = None
    has_bias = not expected_staged
    if gate_dtype is not None:
        data.update(
            g=fake_tensor(data["g"].shape, gate_dtype),
            use_gate_in_kernel=True,
            A_log=fake_tensor((2,), torch.float32),
            dt_bias=fake_tensor((2,), torch.float32) if has_bias else None,
        )
    batch = 1 if layout == "TND" else 2
    # 每条序列有一个 Q/K head。均衡时每核一个任务，显式策略应覆盖自动选择。
    cores = batch if balanced else 4
    info = backward_host_info(metadata, layout, core_num=cores)
    if layout == "TND":
        data["cu_seqlens"] = fake_tensor((batch + 1,), torch.int32)
    else:
        data["seqused"] = fake_tensor((batch,), torch.int32)
    resolve = Mock(wraps=operator._resolve_backward_metadata)
    monkeypatch.setattr(operator, "_resolve_backward_metadata", resolve)
    monkeypatch.setattr(metadata, "is_graph_capturing", lambda device: False)
    build = Mock(side_effect=AssertionError("反向重复生成 metadata"))
    monkeypatch.setattr(metadata, "flash_gdn_grad_metadata", build)
    monkeypatch.setattr(metadata, "metadata_host_info", lambda tensor: info)
    wait = Mock()
    monkeypatch.setattr(operator, "wait_metadata_ready", wait)
    monkeypatch.setattr(
        operator, "_device_block_num", lambda ref=None, stream=None: cores
    )
    monkeypatch.setattr(operator, "_reap_backward_workspaces", lambda: None)
    monkeypatch.setattr(
        operator._BACKWARD_SCRATCH, "acquire", lambda *a: nullcontext(None)
    )
    backward = Mock()
    recompute = Mock()
    monkeypatch.setattr(operator, "_launch_backward_program", backward)
    monkeypatch.setattr(operator, "_launch_recompute_program", recompute)
    # 编译入口已被替换，准备实参时不应为每个张量重复创建编译规格。
    with fake_mode, monkeypatch.context() as patch:
        patch.setattr(
            operator.cannbotdsl,
            "TensorSpec",
            Mock(side_effect=AssertionError("重复构造 TensorSpec")),
        )
        outputs = operator.flash_gdn_grad_npu(**data)
    assert len(outputs) == 8
    for actual, name in zip(outputs[:3], ("q", "k", "v")):
        assert actual.shape == data[name].shape and actual.dtype == torch.bfloat16
    assert (
        outputs[3].shape == data["initial_state"].shape
        and outputs[3].dtype == torch.float32
    )
    assert outputs[4].shape == data["g"].shape and outputs[4].dtype == data["g"].dtype
    assert (
        outputs[5].shape == data["beta"].shape
        and outputs[5].dtype == data["beta"].dtype
    )
    assert (outputs[6] is not None) == (gate_dtype is not None)
    assert (outputs[7] is not None) == (gate_dtype is not None and has_bias)
    for grad in outputs[6:]:
        if grad is not None:
            assert grad.shape == (2,) and grad.is_contiguous()
    selected = backward if saved else recompute
    other = recompute if saved else backward
    assert selected.call_count == 1 and other.call_count == 0
    call = selected.call_args
    assert call.kwargs["state_bf16"] == (dtype == torch.bfloat16)
    config = call.args[2]
    assert config[13] == operator._AUTO_METADATA_DISPATCH
    args = call.args[1]
    resolve.assert_called_once()
    build.assert_not_called()
    wait.assert_called_once_with(data["metadata"])
    assert args[7] is data["metadata"]
    # 组内有两个 value head。只有四个 Q/K 归约面随组大小扩展，局部暂存按核分配。
    assert args[9].shape == (cores, 64 * (3 * 128 + 64))
    assert args[13].shape == (cores * 64, 64 + 18 * 128)
    scratch = operator._BACKWARD_STAGE_ONE_INDEX + 17
    assert args[scratch].shape[0] == (cores if saved else cores * 64)
    group = args[scratch + (1 if saved else 6)]
    assert group.shape == (4, cores * 2 * 64, 128)
    if not saved:
        dv = args[operator._BACKWARD_STAGE_ONE_INDEX + 5]
        assert not torch._C._is_alias_of(args[1], dv)
        assert torch._C._is_alias_of(args[8], args[-1])
        assert not torch._C._is_alias_of(dv, args[-1])
        assert not torch._C._is_alias_of(args[1], args[-1])
    history = args[12]
    max_chunks = (2 + batch) if layout == "TND" else (batch * 2)
    slots = max((max_chunks + batch) * 2, operator.PERSISTENT_WINDOW * cores)
    assert args[8].shape == (1, 1, slots * 64, 128)
    assert args[8].dtype == torch.bfloat16
    assert history.shape == (slots * 128, 128)
    assert history.dtype == torch.bfloat16
    aqk = args[0]
    assert aqk.shape == (batch, 2, 65, 64) and aqk.dtype == torch.bfloat16
    matrix = aqk._base if layout == "TND" else aqk
    if saved:
        assert matrix is data["Aqk"]
    else:
        assert matrix is not data["Akk"]
    dht = args[6]
    assert dht.shape == (batch, 2, 128, 128) and dht.dtype == torch.float32
    if saved:
        dht_source = args[-1]
        assert args[4].dtype == torch.bfloat16
        assert torch._C._is_alias_of(args[4], data["chunk_states"])
        specs, _ = operator.backward_dynamic_compile_request(
            staged=expected_staged, state_bf16=dtype == torch.bfloat16
        )
        assert len(args) == len(specs)
    else:
        dht_source, initial_source, initial_target, _ = args[-4:]
        assert initial_source is data["initial_state"]
        assert initial_target.dtype == torch.float32
        assert (initial_target is initial_source) == (dtype == torch.float32)
    assert dht_source.dtype == dtype
    if has_dht:
        assert dht_source is data["dht"]
        assert (dht_source is dht) == (dtype == torch.float32)
    else:
        assert dht_source.shape == (0, 2, 128, 128)


def mock_backward_launch(operator, metadata, monkeypatch, layout, saved):
    """模拟 NPU 环境，保留从公开入口到设备下发前的完整 Host 路径。"""
    info = backward_host_info(metadata, layout)
    monkeypatch.setattr(metadata, "is_graph_capturing", lambda device: False)
    monkeypatch.setattr(metadata, "metadata_host_info", lambda tensor: info)
    wait = Mock()
    monkeypatch.setattr(operator, "wait_metadata_ready", wait)
    monkeypatch.setattr(operator, "_device_block_num", lambda *args: 4)
    monkeypatch.setattr(operator, "_reap_backward_workspaces", lambda: None)
    monkeypatch.setattr(
        operator._BACKWARD_SCRATCH, "acquire", lambda *args: nullcontext(None)
    )
    launch = Mock()
    monkeypatch.setattr(
        operator,
        "_launch_backward_program" if saved else "_launch_recompute_program",
        launch,
    )
    return launch, wait


@pytest.mark.parametrize("layout", ["TND", "BSND", "BNSD"])
@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("gate,beta,norm", [(True, True, True), (False, False, False)])
def test_public_forwarding_preserves_fusion_inputs_and_optional_state(
    operator,
    metadata,
    public_inputs,
    fake_mode,
    fake_tensor,
    monkeypatch,
    layout,
    saved,
    gate,
    beta,
    norm,
):
    data = public_inputs(layout, saved)
    data.update(
        use_gate_in_kernel=gate,
        use_beta_sigmoid_in_kernel=beta,
        use_qk_l2norm_in_kernel=norm,
        dht=None,
        initial_state=None,
    )
    if gate:
        data.update(
            g=fake_tensor(data["g"].shape),
            A_log=fake_tensor((2,), torch.float32),
            dt_bias=fake_tensor((2,), torch.float32),
        )
    prefix = (2, 65) if layout == "TND" else (2, 2, 65)
    if beta:
        data["beta_sigmoid"] = fake_tensor(prefix, torch.float32)
    if norm:
        for name in ("q_rstd", "k_rstd"):
            data[name] = fake_tensor(
                (1, 65) if layout == "TND" else (2, 1, 65), torch.float32
            )
    launch, _ = mock_backward_launch(operator, metadata, monkeypatch, layout, saved)
    data["scale"] = 0.125
    with fake_mode:
        outputs = operator.flash_gdn_grad_npu(**data)

    launch.assert_called_once()
    args = launch.call_args.args[1]
    config = launch.call_args.args[2]
    assert (config[1], config[4], config[6]) == (beta, gate, norm)
    assert config[0] == launch.call_args.args[3] == 0.125
    # 按 Host 签名定位第一阶段，设备模板收到的是展开后的独立暂存。
    launcher = operator.FlashGDNGrad if saved else operator._RecomputeBackward
    parameters = tuple(inspect.signature(launcher.run.fn).parameters)[1:]
    assert (
        parameters.index("stage_one_gm_effective_query")
        == operator._BACKWARD_STAGE_ONE_INDEX
    )
    stage_one = args[parameters.index("stage_one_gm_effective_query") :]
    # 两阶段共用的缓存和中间梯度只传一次；定长 ABI v2 中 metadata 兼作 owner_schedule。
    for pos in (3, 8, 9, 10, 11, 12, 13):
        assert sum(value is args[pos] for value in args) == 1
    assert all(args[pos].ndim == 4 for pos in (8, 10, 11))
    assert all(args[pos].ndim == 2 for pos in (9, 12, 13))
    batch = 1 if layout == "TND" else 2
    assert args[5].shape == (batch, 2, 65, 128)
    do = data["do"].unsqueeze(0) if layout == "TND" else data["do"]
    assert args[5].stride() == do.transpose(1, 2).stride()
    assert (
        args[3].shape == stage_one[3].shape == stage_one[7].shape == (batch, 2, 65, 1)
    )
    assert stage_one[10].shape == stage_one[11].shape == (batch, 1, 65, 1)
    if saved:
        for view, name in zip(args[:4], ("Aqk", "w", "v_new", "g_cumsum")):
            assert torch._C._is_alias_of(view, data[name])
        for view, name in zip(args[1:3], ("w", "v_new")):
            assert view.shape == (batch, 2, 65, 128)
            assert view.stride()[1:] == data[name].stride()[-3:]
            if layout != "TND":
                assert view is data[name]
    else:
        assert launch.call_args.args[5] is False  # 未提供初态
    if beta:
        assert torch._C._is_alias_of(stage_one[3], data["beta_sigmoid"])
    if norm:
        for view, name in zip(stage_one[10:12], ("q_rstd", "k_rstd")):
            assert torch._C._is_alias_of(view, data[name])
    if gate:
        assert stage_one[8] is data["A_log"]
        assert stage_one[9].shape == (2, 1)
        assert torch._C._is_alias_of(stage_one[9], data["dt_bias"])
    assert outputs[3] is None
    assert outputs[4].shape == data["g"].shape
    assert (outputs[6] is not None) == (outputs[7] is not None) == gate


@pytest.mark.parametrize("layout", ["TND", "BSND", "BNSD"])
@pytest.mark.parametrize("width", [1, 128, 2])
def test_gate_cache_checked_before_views(
    operator, public_inputs, fake_tensor, fake_mode, monkeypatch, layout, width
):
    data = public_inputs(layout, True)
    # 使用非连续切片，确认提供给设备的标量通道步长仍为 1。
    cache = fake_tensor((*data["g_cumsum"].shape, width * 2), torch.float32)
    data["g_cumsum"] = cache.as_strided(
        (*cache.shape[:-1], width), (*cache.stride()[:-1], 2)
    )
    validate_metadata = Mock()
    run = Mock(
        side_effect=lambda inputs, shape, *_: operator._prepare_backward_inputs(
            inputs, shape
        )
    )
    monkeypatch.setattr(operator, "_validate_backward_metadata", validate_metadata)
    monkeypatch.setattr(operator, "_run_backward", run)
    monkeypatch.setattr(
        operator, "_public_backward_outputs", lambda outputs, *args: outputs
    )
    if width == 2:
        with pytest.raises(ValueError, match="g_cumsum"):
            operator.flash_gdn_grad_npu(**data)
        validate_metadata.assert_not_called()
        run.assert_not_called()
        return
    with fake_mode:
        views = operator.flash_gdn_grad_npu(**data)
    view = views.caches.g_cumsum
    assert view.shape == (1 if layout == "TND" else 2, 2, 65, 1)
    assert view.stride()[2:] == (width * 2, 1)
    assert torch._C._is_alias_of(view, data["g_cumsum"])


@pytest.mark.parametrize("cores,expected", [(1, 1), (16, 16), (64, 32)])
def test_device_core_limit(operator, fake_tensor, monkeypatch, cores, expected):
    monkeypatch.setattr(
        operator.torch,
        "npu",
        SimpleNamespace(current_device=lambda: 0, current_stream=lambda d: object()),
    )
    monkeypatch.setattr(
        operator, "get_platform_info", lambda **kw: SimpleNamespace(cube_core_num=cores)
    )
    assert operator._device_block_num(fake_tensor((1,))) == expected


def test_no_grad_restores_context_and_preserves_signature(operator):
    def fn(x, *, fail=False):
        assert not torch.is_grad_enabled()
        if fail:
            raise RuntimeError("Failure")
        return x * 2

    wrapped = operator._disable_grad_at_call(fn)
    assert inspect.signature(wrapped) == inspect.signature(fn)
    with torch.enable_grad():
        assert wrapped(torch.ones(1)).item() == 2
        with pytest.raises(RuntimeError):
            wrapped(torch.ones(1), fail=True)
        assert torch.is_grad_enabled()


def task_table(module, lengths, heads=2, storage=None, query_heads=1, core_num=4):
    storage = max(lengths, default=0) if storage is None else storage
    return module.build_cpu_metadata_words(
        len(lengths),
        query_heads,
        heads,
        storage,
        seqused=list(lengths),
        layout="BSND",
        core_num=core_num,
    )


def test_metadata_table_size_errors(check, metadata):
    words = task_table(metadata, [65]).tolist()
    with pytest.raises(
        ValueError, match=f"header requires {check.HEADER_WORDS} words, got 7"
    ):
        check.validate_metadata_words(words[:7])
    with pytest.raises(
        ValueError,
        match=f"requires {check.METADATA_WORDS} words, got {check.METADATA_WORDS - 1}",
    ):
        check.validate_metadata_words(words[:-1])
    for batch, heads, reason in (
        (0, 2, "batch"),
        (1, 0, "value_heads"),
        (check.INT32_MAX + 1, 1, "batch"),
    ):
        with pytest.raises(ValueError, match=reason):
            check.metadata_capacity(batch, heads)


def test_metadata_snapshot_diagnostics(check, metadata):
    expected = backward_host_info(metadata, "BSND")
    header = expected.header
    # 满长 padded 表允许 flags 为 0 或 1，TND 和 padded 不能混用。
    flags_zero = list(header)
    flags_zero[check.HEADER_FLAGS] = 0
    check.validate_metadata_match(
        metadata.MetadataHostInfo(tuple(flags_zero)), expected
    )
    bad_storage = list(header)
    bad_storage[check.HEADER_STORAGE_LENGTH] = 64
    bad_flags = list(header)
    bad_flags[check.HEADER_FLAGS] = 3
    bad_hash = list(header)
    bad_hash[check.HEADER_LENGTHS_HASH] ^= 1
    for actual_header, reason in (
        (tuple(bad_storage), "storage_length must be 65, got 64"),
        (tuple(bad_flags), "expected BNSD/BSND, got flags 3"),
        (tuple(bad_hash), "lengths_hash must be"),
    ):
        with pytest.raises(ValueError, match=reason):
            check.validate_metadata_match(
                metadata.MetadataHostInfo(actual_header), expected
            )


def test_metadata_snapshot_cache_and_mutation(metadata):
    table = task_table(metadata, [0, 64, 65])
    info = metadata.metadata_host_info(table)
    assert info.header[metadata.HEADER_BATCH] == 3
    assert info.header[metadata.HEADER_CHUNK_COUNT] == 3
    assert metadata.metadata_host_info(table) is info
    table[metadata.HEADER_CHUNK_COUNT] = 4
    assert metadata.metadata_host_info(table).header[metadata.HEADER_CHUNK_COUNT] == 4
    assert metadata.metadata_host_info(table) is not info
    for index, value in (
        (metadata.HEADER_MAGIC, 0),
        (metadata.HEADER_ABI_VERSION, -1),
        (metadata.HEADER_STATUS, 1),
    ):
        invalid = task_table(metadata, [65])
        invalid[index] = value
        with pytest.raises(ValueError):
            metadata.metadata_host_info(invalid)
    with torch.inference_mode():
        uncached = task_table(metadata, [1])
        assert metadata.tensor_version(uncached) is None
        assert metadata.metadata_host_info(uncached) is not metadata.metadata_host_info(
            uncached
        )


def test_tensor_cache_invalidation_and_limits(metadata):
    cache = metadata.MetadataTensorCache(limit=1, byte_limit=64)
    source = torch.tensor([1], dtype=torch.int32)
    make = Mock(side_effect=lambda: torch.zeros(4, dtype=torch.int32))
    first = cache.get_or_create(("a",), source, make)
    assert cache.get_or_create(("a",), source, make) is first and make.call_count == 1
    first.add_(1)
    assert cache.get_or_create(("a",), source, make) is not first
    source.add_(1)
    cache.get_or_create(("a",), source, make)
    assert make.call_count == 3
    cache.get_or_create(("b",), None, make)
    assert len(cache.entries) == 1
    cache.byte_limit = 1
    cache.get_or_create(("c",), None, make)
    assert all(
        entry[0].numel() * entry[0].element_size() <= 64
        for entry in cache.entries.values()
    )
    with torch.inference_mode():
        inference = torch.zeros(1)
    cache.get_or_create(("d",), inference, make)
    cache.clear()
    assert not cache.entries


@pytest.mark.parametrize(
    "lengths,heads,cores",
    [
        ([64, 128, 192], 1, 4),
        ([512, 64, 64, 64, 64, 64, 64, 64], 3, 4),
        ([576, 64], 4, 4),
        ([64] * 10, 2, 3),
    ],
)
def test_owner_plan_matches_independent_load_accounting(
    metadata, lengths, heads, cores
):
    table = task_table(
        metadata, lengths, heads=heads, query_heads=heads, core_num=cores
    )
    plan = metadata.backward_schedule(table, heads, heads, cores)
    assert plan.strategy in ("persistent", "staged")
    assert plan.total_weight > 0 and plan.max_load > 0
    # 验证三套计划的每核区间连续覆盖全部工作单元，无遗漏、无重叠。
    for plan_id in range(metadata.PLAN_COUNT):
        summary = metadata.HEADER_PLAN_SUMMARIES + plan_id * metadata.PLAN_SUMMARY_WORDS
        total_units = int(table[summary + metadata.PLAN_UNITS])
        cursor = 0
        for core in range(cores):
            rec = (
                metadata.HEADER_WORDS
                + (plan_id * metadata.MAX_AIC_CORES + core) * metadata.CORE_WORDS
            )
            begin = int(table[rec + metadata.CORE_WORK_BEGIN])
            end = int(table[rec + metadata.CORE_WORK_END])
            assert begin == cursor and begin <= end
            cursor = end
        assert cursor == total_units


@pytest.mark.parametrize("lengths", [[64, 128], [0, 65], [1, 1, 1, 1, 1, 1, 1, 512]])
def test_schedule_paths_slots_and_version(metadata, lengths):
    table = task_table(metadata, lengths, heads=2, query_heads=1, core_num=4)
    plan = metadata.backward_schedule(table, 1, 2, 4)
    assert metadata.backward_schedule(table, 1, 2, 4) is plan
    table.add_(0)  # 版本变化仍必须重新读取快照，不能仅按地址复用。
    metadata.backward_schedule(table, 1, 2, 4)
    assert metadata.backward_gradient_slots(table, 2, 4, False) == 4
    expected = sum((length + 63) // 64 + 1 for length in lengths) * 2
    assert metadata.backward_gradient_slots(table, 2, 4, True) == expected
    assert metadata.backward_chunk_paths(table, 1, 2, 64) == (False, True)
    assert metadata.backward_chunk_paths(table, 2, 2, 64) == (
        True,
        any(n == 0 or n % 64 for n in lengths),
    )
    assert metadata.backward_chunk_paths(table, 2, 2, 64, True) == (False, True)
    assert metadata.owner_schedule_for_launch(table, 1, 2, 4, True) is table
    schedule = metadata.owner_schedule_for_launch(table, 1, 2, 4, False)
    assert schedule is table and schedule.dtype == torch.int32
    with pytest.raises(ValueError):
        metadata.backward_schedule(table, 1, 3, 4)
    for values in ((1, 2, 0), (1, 2, True), (2, 3, 4)):
        with pytest.raises(ValueError):
            metadata.backward_schedule(table, *values)
    metadata.clear_schedule_caches()


@pytest.mark.parametrize("layout", ["TND", "BNSD", "BSND"])
def test_metadata_public_entry_uses_lengths_and_reuses_snapshot(
    metadata, fake_tensor, fake_mode, monkeypatch, layout
):
    metadata._TENSOR_CACHE.clear()
    lengths = fake_tensor((2,) if layout == "TND" else (1,), torch.int32)
    output = fake_tensor((metadata.METADATA_WORDS,), torch.int32)
    launch = Mock(return_value=output)
    wait = Mock()
    # 只验证 Eager 下的缓存复用，查询真实流会触发 NPU 初始化。
    monkeypatch.setattr(metadata, "is_graph_capturing", lambda device: False)
    monkeypatch.setattr(metadata, "_metadata_core_num", lambda device: 24)
    monkeypatch.setattr(metadata, "_launch_metadata", launch)
    monkeypatch.setattr(metadata, "wait_metadata_ready", wait)
    attrs = {"cu_seqlens": lengths} if layout == "TND" else {"seqused": lengths}
    for _ in range(2):
        assert (
            metadata.flash_gdn_grad_metadata(1, 1, 2, 65, layout=layout, **attrs)
            is output
        )
    assert launch.call_count == 1 and wait.call_count == 2
    assert launch.call_args.args[2] == metadata.METADATA_WORDS
    lengths.add_(0)
    metadata.flash_gdn_grad_metadata(1, 1, 2, 65, layout=layout, **attrs)
    assert launch.call_count == 2
    metadata._TENSOR_CACHE.clear()


@pytest.mark.parametrize("layout", ["TND", "BSND", "BNSD"])
@pytest.mark.parametrize("explicit", [False, True])
def test_eager_metadata_uses_caller_snapshot(
    operator, metadata, public_inputs, fake_tensor, monkeypatch, layout, explicit
):
    data = public_inputs(layout)
    lengths = fake_tensor((2,), torch.int32) if explicit else None
    cu, used = (lengths, None) if layout == "TND" else (None, lengths)
    monkeypatch.setattr(metadata, "is_graph_capturing", lambda device: False)
    build = Mock(side_effect=AssertionError("反向重复生成 metadata"))
    read = Mock(side_effect=AssertionError("解析阶段不应为比对序列边界而回读快照"))
    monkeypatch.setattr(metadata, "flash_gdn_grad_metadata", build)
    monkeypatch.setattr(metadata, "metadata_host_info", read)
    result = operator._resolve_backward_metadata(
        data["q"], data["v"], layout, data["metadata"], cu, used
    )
    assert result is data["metadata"]
    build.assert_not_called()
    read.assert_not_called()


def test_backward_still_rejects_invalid_metadata_status(
    operator, metadata, public_inputs, fake_tensor, fake_mode, monkeypatch
):
    data = public_inputs("TND")
    data["cu_seqlens"] = fake_tensor((2,), torch.int32)
    header = list(backward_host_info(metadata, "TND").header)
    header[metadata.HEADER_STATUS] = metadata.STATUS_BAD_PACKED_END
    info = metadata.MetadataHostInfo(tuple(header))
    monkeypatch.setattr(metadata, "is_graph_capturing", lambda device: False)
    monkeypatch.setattr(metadata, "metadata_host_info", lambda tensor: info)
    monkeypatch.setattr(operator, "wait_metadata_ready", lambda tensor: None)
    prepare = Mock(side_effect=AssertionError("非法 metadata 不应进入布局转换或分配"))
    monkeypatch.setattr(operator, "_prepare_backward_inputs", prepare)
    with fake_mode, pytest.raises(ValueError, match="Backward metadata status"):
        operator.flash_gdn_grad_npu(**data)
    prepare.assert_not_called()


@pytest.mark.parametrize("mode", ["prefer", "require", "off"])
def test_native_metadata_policy_and_compiled_cache(
    metadata, monkeypatch, tmp_path, mode
):
    assert len(metadata._metadata_source_sha256()) == 64
    monkeypatch.setenv("CANNBOTDSL_NATIVE_BINARY_MODE", mode)
    monkeypatch.setattr(metadata, "__file__", str(tmp_path / "metadata.py"))
    monkeypatch.setattr(metadata, "_COMPILED", None)
    monkeypatch.setattr(metadata.tempfile, "mkdtemp", lambda **kwargs: str(tmp_path))
    compiled = SimpleNamespace(close=Mock())
    compile_fn = Mock(return_value=compiled)
    monkeypatch.setattr(metadata, "compile_aicpu_kernel", compile_fn)
    assert metadata._get_compiled_kernel() is compiled
    assert metadata._get_compiled_kernel() is compiled
    compile_fn.assert_called_once()
    metadata.clear_metadata_caches()
    compiled.close.assert_called_once()
    assert metadata._COMPILED is None


def test_packaged_metadata_manifest_roundtrip_and_corruption(
    metadata, monkeypatch, tmp_path
):
    # 只替换编译器边界；打包、清理、清单校验和二进制校验执行生产代码。
    output = tmp_path / "_aicpu/flash_gdn_grad_metadata"
    output.mkdir(parents=True)
    name = metadata.flash_gdn_grad_metadata_kernel.fn.__name__
    binary = output / (name + ".so")
    binary.write_bytes(b"fixture-binary")
    (output / "temporary.o").write_bytes(b"intermediate")
    monkeypatch.setattr(
        metadata,
        "compile_aicpu_kernel",
        Mock(return_value=SimpleNamespace(so_path=str(binary))),
    )
    metadata.build_packaged_aicpu(output, "dav-3510")
    assert not (output / "temporary.o").exists()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["binary_sha256"] == hashlib.sha256(binary.read_bytes()).hexdigest()
    monkeypatch.setattr(metadata, "__file__", str(tmp_path / "metadata.py"))
    monkeypatch.setattr(
        metadata, "_metadata_source_sha256", lambda: manifest["source_sha256"]
    )
    monkeypatch.setenv("CANNBOTDSL_NATIVE_BINARY_MODE", "require")
    loader = Mock(return_value=object())
    monkeypatch.setattr(metadata, "CompiledAicpuKernel", loader)
    assert metadata._load_packaged_kernel() is loader.return_value
    binary.write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="checksum"):
        metadata._load_packaged_kernel()


def test_metadata_launch_wait_and_failure_cleanup(
    metadata, fake_tensor, fake_mode, monkeypatch
):
    stream = SimpleNamespace(wait_event=Mock(), synchronize=Mock())
    event = SimpleNamespace(record=Mock(), query=lambda: False, synchronize=Mock())
    monkeypatch.setattr(metadata.torch.npu, "device", lambda device: nullcontext())
    monkeypatch.setattr(metadata.torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(
        metadata.torch.npu, "is_current_stream_capturing", lambda: False
    )
    monkeypatch.setattr(
        metadata.torch.npu, "current_stream", lambda device=None: stream
    )
    monkeypatch.setattr(metadata.torch.npu, "Event", lambda: event)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
    # FakeTensor没有真实地址；指针获取也属于Native边界，不读取其虚拟存储。
    monkeypatch.setattr(FakeTensor, "data_ptr", lambda self: 123)
    monkeypatch.setattr(metadata, "current_raw_stream", lambda device: 7)
    kernel = SimpleNamespace(launch=Mock())
    monkeypatch.setattr(metadata, "_get_compiled_kernel", lambda: kernel)
    monkeypatch.setattr(metadata, "_PENDING_EVENTS", [])
    lengths = fake_tensor((2,), torch.int32)
    with fake_mode:
        table = metadata._launch_metadata(
            "npu:0",
            lengths,
            metadata.METADATA_WORDS,
            1,
            2,
            65,
            True,
            n_heads_qk=1,
            core_num=4,
        )
    assert kernel.launch.call_count == 1 and event.record.call_count == 1
    assert kernel.launch.call_args.kwargs["has_cu"] == 1
    assert kernel.launch.call_args.kwargs["metadata"] == 123
    assert kernel.launch.call_args.kwargs["is_packed"] == 1
    metadata.wait_metadata_ready(table)
    assert stream.wait_event.call_count == 1
    kernel.launch.side_effect = RuntimeError("Launch failed")
    with fake_mode, pytest.raises(RuntimeError, match="Launch failed"):
        metadata._launch_metadata(
            "npu:0",
            None,
            metadata.METADATA_WORDS,
            1,
            2,
            65,
            False,
            seqused=fake_tensor((1,), torch.int32),
            n_heads_qk=1,
            core_num=4,
        )
    assert stream.synchronize.call_count == 1
    metadata.clear_metadata_caches()


class Event:
    def __init__(self):
        self.done = False
        self.waits = 0
        self.records = 0
        self.fail = False

    def record(self, stream):
        self.records += 1

    def query(self):
        return self.done

    def synchronize(self):
        self.waits += 1
        if self.fail:
            raise RuntimeError("Event wait failed")
        self.done = True


@pytest.fixture
def runtime(operator, monkeypatch):
    stream = SimpleNamespace(npu_stream=7, wait_event=Mock(), synchronize=Mock())
    events = []

    def event():
        result = Event()
        events.append(result)
        return result

    for name, value in dict(
        device=lambda d: nullcontext(),
        current_device=lambda: 0,
        is_current_stream_capturing=lambda: False,
        current_stream=lambda d=None: stream,
        Event=event,
        set_device=Mock(),
    ).items():
        monkeypatch.setattr(operator.torch.npu, name, value)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
    monkeypatch.setattr(operator, "_BACKWARD_WORKSPACE_LEASES", {})
    monkeypatch.setattr(operator, "_BACKWARD_PROGRAMS", OrderedDict())
    monkeypatch.setattr(operator, "_RECOMPUTE_PROGRAMS", OrderedDict())
    monkeypatch.setattr(operator, "_BACKWARD_RETIREMENT_QUEUE", None)
    monkeypatch.setattr(operator, "_BACKWARD_RETIREMENT_THREAD", None)
    return SimpleNamespace(stream=stream, events=events)


def test_saved_bindings_refresh_storage_and_outputs(operator, monkeypatch):
    """同规格换地址、偏移与 scale 后，重建输入视图和独立输出，保留尾部对齐。"""
    names = operator._check.BackwardInputs._fields
    source = torch.arange(6.0).view(2, 3)
    data = operator._check.BackwardInputs(**dict.fromkeys(names))._replace(q=source)
    scratch = torch.empty(7)
    workspace = SimpleNamespace(entry=SimpleNamespace(tensors={0: scratch}))
    out = torch.empty(2, 3)
    padded = torch.empty(2, 4)[:, :3]
    args = (source, source.T, scratch, out.T, padded, out)
    plan = operator._SavedBindings(
        object(), data, args, (out, padded.T, None), (1.0, True), workspace
    )
    assert plan.valid
    assert all(x is None or x is scratch for x in plan.template)
    launch = Mock()
    monkeypatch.setattr(operator, "_launch_backward_program", launch)
    first = plan.launch(data, 1.0, 4, workspace)
    other = torch.arange(12.0)[6:].view(2, 3)
    second = plan.launch(data._replace(q=other), 0.25, 4, workspace)
    bound = launch.call_args.args[1]
    assert bound[0] is other and bound[1].storage_offset() == 6
    assert torch.equal(bound[1], other.T) and bound[2] is scratch
    assert launch.call_args.args[2] == (0.25, True)
    assert second[0]._base is None and second[2] is None
    assert torch._C._is_alias_of(second[0], bound[3]) and torch._C._is_alias_of(
        second[0], bound[5]
    )
    assert bound[3].stride() == out.T.stride() and bound[5].stride() == out.stride()
    assert second[1].untyped_storage().nbytes() == padded.untyped_storage().nbytes()
    assert not torch._C._is_alias_of(first[0], second[0])
    ambiguous = data._replace(k=source.view_as(source))
    assert not operator._SavedBindings(
        object(), ambiguous, args, (out,), (1.0,), workspace
    ).valid


def test_retirement_prefetch_keeps_next_lease(operator, runtime):
    """空闲等待中收到下一笔或停止标记，都必须先等当前事件，再处理已取出的消息。"""
    inputs = operator._check.BackwardInputs(
        **dict.fromkeys(operator._check.BackwardInputs._fields)
    )
    leases = [
        operator._BackwardWorkspaceLease(Event(), "npu:0", inputs, runtime.stream)
        for _ in range(2)
    ]
    queue = SimpleQueue()
    for item in (*leases, None):
        queue.put(item)
    operator._backward_workspace_retirement_worker(queue)
    assert all(x.arguments is None and x.event.waits == 1 for x in leases)
    assert queue.empty()


def test_workspace_pool_reuses_storage_in_stream_order(
    operator, runtime, fake_tensor, fake_mode
):
    pool = operator.WorkspacePool(byte_limit=64, item_limit=32, limit=1)
    ref = fake_tensor((1,))
    with fake_mode:
        with pool.acquire(ref, ("key",)) as workspace:
            first = workspace.empty((4,), torch.float32)
            assert workspace.empty((64,), torch.float32).numel() == 64
        with pool.acquire(ref, ("key",)) as workspace:
            assert workspace.empty((4,), torch.float32) is first
        runtime.stream.wait_event.assert_not_called()
        assert len(pool.pending_events) == 1
        with pool.acquire(ref, ("new-key",)) as workspace:
            assert workspace.empty((4,), torch.float32) is not first
        assert len(pool.entries) == 1
        with pytest.raises(RuntimeError, match="Launch failed"):
            with pool.acquire(ref, ("failure",)):
                raise RuntimeError("Launch failed")
    assert runtime.stream.synchronize.call_count == 1
    pool.clear()
    assert not pool.entries and not pool.pending_events


@pytest.mark.parametrize("backend", ["native", "other", None])
@pytest.mark.parametrize("saved", [True, False])
def test_eager_lease_and_workspace_share_completion(
    operator, runtime, fake_tensor, monkeypatch, backend, saved
):
    """普通分配器仅保留调用方输入。无法确认分配器时，仍持有完整实参。"""
    queued = []
    program = Mock()
    monkeypatch.setattr(operator, "ProviderCallable", type(program))
    monkeypatch.setattr(operator, "_queue_backward_workspace_retirement", queued.append)
    memory = (
        SimpleNamespace()
        if backend is None
        else SimpleNamespace(get_allocator_backend=lambda: backend)
    )
    monkeypatch.setattr(torch.npu, "memory", memory)
    ref = fake_tensor((1,))
    pool = operator.WorkspacePool()
    inputs = operator._check.BackwardInputs(
        **{name: ref for name in operator._check.BackwardInputs._fields},
    )._replace(disable_recompute=saved)
    entry = operator._BackwardProgramEntry(None, program, [])
    args = (ref, object())
    with pool.acquire(ref, ("test",)) as workspace:
        operator._submit_eager_backward(entry, args, (), ref.device, workspace, inputs)
    (lease,) = queued
    assert len(runtime.events) == 1 and lease.event.records == 1
    assert (
        lease.event is entry.pending_events[0] is pool.pending_events[(ref.device, 7)]
    )
    if backend == "native":
        assert lease.arguments.q is ref and lease.arguments.metadata is ref
        assert lease.arguments.u is (None if saved else ref)
        assert lease.arguments.initial_state is (None if saved else ref)
    else:
        assert lease.arguments is args
    operator._retire_backward_workspace_lease(lease)
    assert lease.arguments is None and not operator._BACKWARD_WORKSPACE_LEASES
    pool.clear()


def test_workspace_clear_waits_for_each_stream_after_eviction(
    operator, runtime, fake_tensor, fake_mode
):
    pool = operator.WorkspacePool(limit=1)
    ref = fake_tensor((1,))
    other = SimpleNamespace(npu_stream=8, wait_event=Mock())
    with fake_mode:
        with pool.acquire(ref, ("same",), runtime.stream) as first:
            a = first.empty((16,), torch.float32)
        with pool.acquire(ref, ("same",), other) as second:
            assert second.empty((16,), torch.float32) is not a
    assert len(pool.entries) == 1 and len(pool.pending_events) == 2
    pool.clear()
    assert [event.waits for event in runtime.events] == [1, 1]


def test_recompute_waits_only_for_older_same_stream_event(
    operator, runtime, monkeypatch
):
    check = operator._check.BackwardInputs
    inputs = check(**dict.fromkeys(check._fields))._replace(disable_recompute=False)
    device = "npu:0"

    def submit(stream, args=inputs, target=device):
        lease = operator._BackwardWorkspaceLease(Event(), target, args, stream)
        operator._BACKWARD_WORKSPACE_LEASES[id(lease)] = lease
        return lease.event

    first = submit(runtime.stream)
    unrelated = [
        submit(SimpleNamespace(npu_stream=8)),
        submit(runtime.stream, target="npu:1"),
        submit(runtime.stream, inputs._replace(disable_recompute=True)),
        submit(runtime.stream, (object(),)),
    ]
    operator._limit_pending_recomputes(device, runtime.stream)
    assert first.waits == 0
    second = submit(runtime.stream)
    with monkeypatch.context() as ctx:
        ctx.setattr(operator._metadata, "is_graph_capturing", lambda device: True)
        operator._limit_pending_recomputes(device, runtime.stream)
        assert first.waits == 0
    operator._limit_pending_recomputes(device, runtime.stream)
    operator._limit_pending_recomputes(device, runtime.stream)
    assert first.waits == 1 and second.waits == 0
    assert all(event.waits == 0 for event in unrelated)
    third = submit(runtime.stream)
    operator._limit_pending_recomputes(device, runtime.stream)
    assert second.waits == 1 and third.waits == 0
    runtime.stream.synchronize.assert_not_called()


def test_retirement_keeps_pending_and_failed_owners(operator, runtime):
    event = Event()
    owners = (object(),)
    lease = operator._BackwardWorkspaceLease(
        event, "npu:0", owners, runtime.stream, event_recorded=True
    )
    operator._BACKWARD_WORKSPACE_LEASES[id(lease)] = lease
    operator._reap_backward_workspaces()
    assert lease.arguments is owners
    event.fail = True
    operator._retire_backward_workspace_lease(lease)
    assert isinstance(lease.error, RuntimeError) and lease.arguments is owners
    with pytest.raises(RuntimeError, match="retirement failed"):
        operator._reap_backward_workspaces()
    event.fail = False
    operator._retire_backward_workspace_lease(lease)
    assert lease.arguments is None and lease.error is None
    assert not operator._BACKWARD_WORKSPACE_LEASES
    other = operator._BackwardWorkspaceLease(
        Event(), "npu:0", owners, runtime.stream, event_recorded=False
    )
    operator._synchronize_backward_workspace_lease(other)
    assert runtime.stream.synchronize.call_count == 1
    other.event.done = True
    other.event_recorded = True
    operator._BACKWARD_WORKSPACE_LEASES[id(other)] = other
    operator._reap_backward_workspaces()
    assert other.arguments is None


def test_retirement_worker_and_queue_shutdown(operator, runtime, monkeypatch):
    lease = operator._BackwardWorkspaceLease(
        Event(), "npu:0", (object(),), runtime.stream, event_recorded=True
    )
    operator._BACKWARD_WORKSPACE_LEASES[id(lease)] = lease
    queue = SimpleQueue()
    queue.put(lease)
    queue.put(None)
    operator._backward_workspace_retirement_worker(queue)
    assert queue.empty() and lease.arguments is None
    assert operator.torch.npu.set_device.call_count == 1
    worker = SimpleNamespace(start=Mock(), is_alive=lambda: True, join=Mock())
    monkeypatch.setattr(operator.threading, "Thread", lambda **kwargs: worker)
    operator._queue_backward_workspace_retirement(lease)
    assert worker.start.call_count == 1
    operator._stop_backward_workspace_retirement()
    assert worker.join.call_count == 1 and operator._BACKWARD_RETIREMENT_THREAD is None


@pytest.mark.parametrize("recompute", [False, True])
def test_native_cache_reuses_program_and_separates_state_dtype(
    operator, runtime, fake_tensor, monkeypatch, recompute
):
    programs = []

    def compile_program(*args):
        program = Mock()
        program.close = Mock()
        programs.append(program)
        return program

    monkeypatch.setattr(operator.cannbotdsl, "compile", compile_program)
    queued = []
    monkeypatch.setattr(operator, "_queue_backward_workspace_retirement", queued.append)
    config = [0] * 15
    config[9] = True
    config[12] = True
    config[13] = True
    tensors = [fake_tensor((1,)) for _ in range(62)]
    tensors[operator._BACKWARD_BETA_GRAD_INDEX] = fake_tensor((1,), torch.float32)
    # gate 和状态的源 dtype 都影响原生签名，必须分别缓存且同配置可复用。
    for gate_fp32 in (False, True):
        tensors[operator._BACKWARD_RAW_GATE_INDEX] = fake_tensor(
            (1,), torch.float32 if gate_fp32 else torch.bfloat16
        )
        for state_bf16 in (False, False, True):
            if recompute:
                operator._launch_recompute_program(
                    "npu:0", tensors, config, 0.125, 4, True, state_bf16
                )
            else:
                operator._launch_backward_program(
                    "npu:0", tensors, config, 0.125, 4, state_bf16
                )
    assert len(programs) == 4
    assert [program.call_count for program in programs] == [2, 1, 2, 1]
    assert len(queued) == 6 and all(lease.event_recorded for lease in queued)
    for lease in queued:
        operator._retire_backward_workspace_lease(lease)
    if recompute:
        operator._clear_recompute_program_cache()
    else:
        operator._clear_backward_program_cache()
    assert all(program.close.call_count == 1 for program in programs)


@pytest.mark.parametrize("recompute", [False, True])
def test_native_launch_failure_synchronizes_before_releasing(
    operator, runtime, fake_tensor, monkeypatch, recompute
):
    # 非 DSL 下发程序不代管流登记，启动失败前仍需逐一登记实参。
    record_stream = Mock()
    monkeypatch.setattr(torch.Tensor, "record_stream", record_stream)
    program = Mock(side_effect=RuntimeError("Native rejected"))
    monkeypatch.setattr(operator.cannbotdsl, "compile", lambda *a: program)
    config = [0] * 15
    config[9] = True
    config[12] = True
    config[13] = True
    tensors = [fake_tensor((1,)) for _ in range(62)]
    with pytest.raises(RuntimeError, match="Native rejected"):
        if recompute:
            operator._launch_recompute_program(
                "npu:0", tensors, config, 0.125, 4, False
            )
        else:
            operator._launch_backward_program("npu:0", tensors, config, 0.125, 4)
    assert record_stream.call_count == len(tensors)
    assert runtime.stream.synchronize.call_count == 1
    assert not operator._BACKWARD_WORKSPACE_LEASES
    if recompute:
        operator._clear_recompute_program_cache()
    else:
        operator._clear_backward_program_cache()


@pytest.mark.parametrize("recompute", [False, True])
def test_host_launcher_forwards_bound_arguments(operator, monkeypatch, recompute):
    calls = []

    class Kernel:
        def __getitem__(self, cores):
            return lambda *args: calls.append((cores, args))

    name = "_RecomputeBackwardKernel" if recompute else "flash_gdn_grad_kernel"
    monkeypatch.setattr(operator, name, Kernel)
    launcher = operator._RecomputeBackward() if recompute else operator.FlashGDNGrad()
    function = type(launcher).run.fn
    args = {
        name: object()
        for name in inspect.signature(function).parameters
        if name != "self"
    }
    request = (
        operator._recompute_dynamic_compile_request
        if recompute
        else operator.backward_dynamic_compile_request
    )
    specs, scalars = request(beta_fp32=True, staged=True)
    assert len(specs) == (46 if recompute else 38)
    assert len(specs) + len(scalars) == len(args)
    args["core_num"] = 4
    function(launcher, **args)
    assert len(calls) == 1 and calls[0][0] == 4
    assert calls[0][1][0] is args["stage_two_gm_Aqk"]
    assert calls[0][1][4] is args["stage_two_gm_chunk_states"]
    assert calls[0][1][-1] is args["stage_one_lower_bound"]


def test_native_scalar_cache_revalidates_types_and_values(operator, monkeypatch):
    # 用已知布局模拟 SDK。张量换地址不影响标量校验，数值、类型改变以及校验失败必须重新检查。
    checks = Mock()

    class Plan:
        __slots__ = (
            "contract",
            "validation",
            "layout",
            "_host_ctypes",
            "_runtime_parameters",
            "_abi_arguments",
            "_value_checks",
            "_provider_entries",
            "_flat_provider_contracts",
        )
        slot_count = 3

        def __init__(self, contract):
            self.contract = contract
            self.layout = SimpleNamespace(
                provider_slot_indices=(0,), positional_identity=True
            )
            self._value_checks = ((1,), (2,))

        def _validate_values(self, args):
            checks(*args[1:])
            if type(args[2]) is not int:
                raise TypeError("expected int")

    monkeypatch.setattr(operator, "ParameterLoweringPlan", Plan)
    program = SimpleNamespace()
    operator._cache_backward_scalars(program, Plan(None))
    validate = program._parameter_lowering._validate_values
    validate((object(), 0.125, 1))
    validate((object(), 0.125, 1))
    assert checks.call_count == 1
    validate((object(), 0.25, 1))
    for invalid in (True, 1.0, 1.0):
        with pytest.raises(TypeError, match="expected int"):
            validate((object(), 0.25, invalid))
    assert checks.call_count == 5
    validate((object(), 0.25, 1))
    assert checks.call_count == 5


def test_public_spec_includes_strides_types_and_flags(check):
    tensor = torch.empty(3, 3)
    flags = (True, True, False, False, False)
    signature = check._backward_spec((tensor, None), "TND", flags)
    assert signature == check._backward_spec((tensor.clone(), None), "TND", flags)
    for other in (tensor.T, tensor[:1], tensor.bfloat16(), None):
        assert signature != check._backward_spec((other, None), "TND", flags)
    assert signature != check._backward_spec((tensor, None), "TND", flags[::-1])
    assert signature != check._backward_spec((tensor, None), "BSND", flags)
    assert check._backward_spec((object(),), "TND", flags) is None
    assert check._backward_spec((torch.nn.Parameter(tensor),), "TND", flags) is None


@pytest.mark.parametrize("chunks", [1, 3, 32, 64])
def test_native_scratch_partition(operator, monkeypatch, chunks):
    """在 CPU 重演 DSL 分片，检查单位为字节的偏移、对齐、边界和片间独占。"""
    monkeypatch.setattr(operator, "make_layout", tuple)
    monkeypatch.setattr(operator, "_stage_two_views", lambda *args: args)
    monkeypatch.setattr(operator, "_stage_one_views", lambda *args: args)
    f32, bf16 = operator.dtypes.float32, operator.dtypes.bfloat16
    rows = chunks * 64

    def check(views, capacity):
        end = 0
        for offset, shape, dtype in sorted(views):
            assert offset == end and offset % 32 == 0
            assert dtype in (bf16, f32)
            size = 4 if dtype == f32 else 2
            for length in shape:
                size *= length
            end += size
        assert end == capacity

    local = SimpleNamespace(shape=(chunks, 64 * operator._LOCAL_WIDTH))
    masked = SimpleNamespace(shape=(rows, operator._MASK_WIDTH))
    saved = SimpleNamespace(shape=(chunks, 64 * operator._SAVED_WIDTH))

    def view(source, dtype=None, layout=None, offset=0):
        return (
            offset,
            layout,
            dtype if dtype is not None else (f32 if source is local else bf16),
        )

    monkeypatch.setattr(operator, "from_tensor", view)
    grads = operator._local_gradient_views(local)
    assert [v[1] for v in grads] == [(1, 1, rows, 128)] * 3 + [(chunks, 1, 64, 64)]
    check(grads, rows * operator._LOCAL_WIDTH * 4)
    masks = operator._masked_scratch_views(masked)
    assert [v[2] for v in masks] == [bf16, bf16, f32, bf16]
    check(masks, rows * operator._MASK_WIDTH * 2)
    # persistent 保存模式复用 state_gradients 和 masked 的尾部。dH 不能覆盖尾块补齐区。
    state = SimpleNamespace(shape=(chunks * 2 * 128, 128))
    dr, dh = operator._persistent_window_views(state, masked, chunks)
    slots = chunks * operator.PERSISTENT_WINDOW
    assert dr == (0, (1, 1, slots * 64, 128), bf16)
    assert slots * 64 * 128 * 2 <= chunks * 2 * 128 * 128 * 4
    assert dh == (masks[2][0], (slots * 128, 128), bf16)
    assert dh[0] + slots * 128 * 128 * 2 <= rows * operator._MASK_WIDTH * 2
    groups, beta = object(), object()
    planes = operator._saved_scratch_views(saved, groups, beta)
    assert planes[-2:] == (groups, beta)
    assert [v[2] for v in planes[:-2]] == [bf16, bf16, f32, f32, f32, f32]
    check(planes[:-2], rows * operator._SAVED_WIDTH * 2)


def test_grouped_scratch_uses_disjoint_planes(operator, monkeypatch):
    """每片暂存只传给一个模板形参，防止修改分组时重复使用或遗漏。"""
    monkeypatch.setattr(operator, "_scratch_plane", lambda group, index: group[index])
    for expand, sizes in (
        (operator._stage_two_views, (1, 4, 5, 2)),
        (operator._stage_one_views, (1, 8, 8, 3, 2, 1, 4, 1)),
    ):
        groups = [[object() for _ in range(count)] for count in sizes]
        views = expand(*(group[0] if len(group) == 1 else group for group in groups))
        assert len(views) == sum(sizes)
        assert set(views) == {plane for group in groups for plane in group}


def test_aot_variants_match_public_launches(
    operator, metadata, public_inputs, fake_mode, fake_tensor, monkeypatch
):
    """从公开入口收集真实下发规格，确认 AOT 既没有缺项也没有多编。"""
    monkeypatch.delenv("CANNBOTDSL_FLASH_GDN_GRAD_EXPORT_SHARD", raising=False)
    dtypes = (torch.bfloat16, torch.float32)
    requested = set()
    for saved in (True, False):
        launch, _ = mock_backward_launch(operator, metadata, monkeypatch, "TND", saved)
        for cores, gate, beta, state in product((1, 4), dtypes, dtypes, dtypes):
            monkeypatch.setattr(operator, "_device_block_num", lambda *args, c=cores: c)
            info = backward_host_info(metadata, "TND", core_num=cores)
            monkeypatch.setattr(
                metadata, "metadata_host_info", lambda tensor, info=info: info
            )
            data = public_inputs("TND", saved, state)
            data.update(
                g=fake_tensor((65, 2), gate),
                beta=fake_tensor((65, 2), beta),
                use_gate_in_kernel=True,
                A_log=fake_tensor((2,), torch.float32),
                use_beta_sigmoid_in_kernel=True,
                beta_sigmoid=fake_tensor((2, 65), torch.float32),
            )
            launch.reset_mock()
            with fake_mode:
                operator.flash_gdn_grad_npu(**data)
            launch.assert_called_once()
            call = launch.call_args
            tensors = call.args[1]
            config = call.args[2]
            requested.add(
                (
                    "backward" if saved else "recompute",
                    config[9],
                    config[11],
                    config[12],
                    tensors[operator._BACKWARD_RAW_GATE_INDEX].dtype == torch.float32,
                    config[13],
                    tensors[operator._BACKWARD_BETA_GRAD_INDEX].dtype == torch.float32,
                    config[14],
                    call.kwargs["state_bf16"],
                )
            )
    exported = [args for args, _ in operator._export_variant_calls()]
    assert set(exported) == requested
    assert len(exported) == len(requested) == 16
    for kind in ("backward", "recompute"):
        assert (
            sum(
                args[0] == kind and args[5] == operator._AUTO_METADATA_DISPATCH
                for args in exported
            )
            == 8
        )


@pytest.mark.parametrize("saved", [True, False])
@pytest.mark.parametrize("selected", ["persistent", "staged"])
def test_auto_plan_balances_saved_and_recomputed_inputs(
    operator, metadata, public_inputs, monkeypatch, saved, selected
):
    data = public_inputs("BSND", saved)
    schedule = Mock(return_value=SimpleNamespace(strategy=selected))
    monkeypatch.setattr(metadata, "backward_schedule", schedule)
    plan, selected_schedule = operator._select_backward_plan(SimpleNamespace(**data), 4)
    assert selected_schedule is None
    assert plan.template == "auto"
    assert plan.staged == operator._AUTO_METADATA_DISPATCH
    assert (plan.use_full_chunks, plan.needs_masked_chunks, plan.cube_causal) == (
        False,
        True,
        False,
    )
    schedule.assert_not_called()


def test_aot_variants_shards_and_program_cleanup(operator, monkeypatch):
    env = "CANNBOTDSL_FLASH_GDN_GRAD_EXPORT_SHARD"
    monkeypatch.delenv(env, raising=False)
    calls = list(operator._export_variant_calls())
    # 分片可以跨过保存和重算的分界，不能丢失、重叠或产生空分片。
    for count in (1, 5, 12, len(calls)):
        for index in range(count):
            monkeypatch.setenv(env, f"{index}/{count}")
            shard = list(operator._export_variant_calls())
            assert shard and shard == calls[index::count]
    monkeypatch.setenv(env, f"0/{len(calls) + 1}")
    with pytest.raises(ValueError, match="Backward export shard"):
        list(operator._export_variant_calls())

    compiled = []

    def compile_program(*args):
        result = Mock()
        compiled.append(result)
        return result

    monkeypatch.setattr(operator.cannbotdsl, "compile", compile_program)
    monkeypatch.setenv(env, "1/3")
    submit = Mock(wraps=operator._compile_export_variant)
    monkeypatch.setattr(operator, "_compile_export_variant", submit)
    operator.export_flash_gdn_grad()
    assert [call.args for call in submit.call_args_list] == [
        args for args, _ in calls[1::3]
    ]
    assert len(compiled) == len(calls[1::3])
    for program in compiled:
        program.close.assert_called_once_with()


@pytest.mark.parametrize("staged", [False, True])
def test_template_selection_returns_corresponding_device_entry(operator, staged):
    module = operator._staged if staged else operator._persistent
    name = "run_chunked_flash_gdn_grad" if staged else "run_persistent_flash_gdn_grad"
    assert operator._backward_template(staged) is getattr(module, name)
    assert (
        operator._backward_template(staged, saved=True)
        is operator._staged.run_chunked_flash_gdn_grad
    )
    recompute = operator._recompute
    assert operator._recompute_implementation(staged) is getattr(
        recompute, "recompute_staged_tracks" if staged else "recompute_tracks"
    )


def test_only_persistent_receives_owner_schedule(operator):
    # 两个模板按位置接收公共参数，只有 persistent 在末尾追加调度参数。
    owner = ("gm_owner_schedule",)
    for select, extra in (
        (operator._backward_template, owner),
        (operator._recompute_implementation, owner),
    ):
        staged = tuple(inspect.signature(select(True).fn).parameters)
        persistent = tuple(inspect.signature(select(False).fn).parameters)
        if select is operator._recompute_implementation:
            assert set(extra).isdisjoint(staged)
            # 逐头重算复用同一实现，Staged 包装层在内部显式开启 BF16 历史。
            assert persistent == staged + extra + ("staged",)
            assert (
                inspect.signature(select(False).fn).parameters["staged"].default
                is False
            )
        else:
            # 分块入口共用签名。staged 不传调度表，persistent 传入本核的任务归属表。
            assert persistent == staged
            assert staged[-1:] == extra
            assert (
                inspect.signature(select(True).fn)
                .parameters["gm_owner_schedule"]
                .default
                is None
            )
        assert operator._persistent_args(True, *extra) == ()
        assert operator._persistent_args(False, *extra) == extra


@pytest.mark.parametrize("layout", ["TND", "BSND", "BNSD"])
@pytest.mark.parametrize("saved", [False, True])
def test_public_backward_cache_contract(
    operator,
    metadata,
    public_inputs,
    fake_tensor,
    fake_mode,
    monkeypatch,
    layout,
    saved,
):
    data = public_inputs(layout, saved)
    norm_shape = (1, 65) if layout == "TND" else (2, 1, 65)
    data.update(
        use_qk_l2norm_in_kernel=True,
        q_rstd=fake_tensor(norm_shape, torch.float32),
        k_rstd=fake_tensor(norm_shape, torch.float32),
    )
    launch, wait = mock_backward_launch(operator, metadata, monkeypatch, layout, saved)

    # 公开入口只接收 BF16 的前向状态。重算模式禁止传入前向状态。
    state_shape = (3, 2, 128, 128) if layout == "TND" else (2, 2, 2, 128, 128)
    invalid = fake_tensor(state_shape, torch.float32 if saved else torch.bfloat16)
    error = "chunk_states must be BF16" if saved else "Recompute mode.*chunk_states"
    with pytest.raises(ValueError, match=error):
        operator.flash_gdn_grad_npu(**dict(data, chunk_states=invalid))
    wait.assert_not_called()
    launch.assert_not_called()

    with fake_mode:
        outputs = operator.flash_gdn_grad_npu(**data)
    wait.assert_called_once_with(data["metadata"])
    launch.assert_called_once()
    args = launch.call_args.args[1]
    assert launch.call_args.args[3] == 128**-0.5
    assert outputs[3].shape == data["initial_state"].shape
    assert outputs[3].dtype == torch.float32
    if saved:
        # 只调整视图，保存模式不能分配整份 FP32 状态副本。
        states = data["chunk_states"]
        expected = (states.unsqueeze(0) if layout == "TND" else states).transpose(1, 2)
        assert args[4].shape == expected.shape
        assert args[4].stride() == expected.stride()
        assert args[4].dtype == torch.bfloat16
        assert torch._C._is_alias_of(args[4], states)
        assert torch._C._is_alias_of(args[1], data["w"])
    else:
        assert args[4].dtype == torch.bfloat16
        assert args[-3] is data["initial_state"]
        assert not torch._C._is_alias_of(args[4], data["initial_state"])
        assert not torch._C._is_alias_of(args[1], data["v"])
    assert operator._gdng_token_major(data["v"], layout).shape[-2:] == (2, 128)


def test_torch_npu_callbacks_forward_public_arguments(
    adapter, operator, metadata, public_inputs, monkeypatch
):
    assert adapter.FlashGdnGradOpBuilder().sources() == []
    native = Mock(return_value=object())
    data = public_inputs()
    producer = Mock(return_value=data["metadata"])
    monkeypatch.setattr(operator, "flash_gdn_grad_npu", native)
    monkeypatch.setattr(metadata, "flash_gdn_grad_metadata", producer)
    assert adapter._flash_gdn_grad(**data) is native.return_value
    assert native.call_args.kwargs["Akk"] is data["Akk"]
    assert native.call_args.kwargs["initial_state"] is data["initial_state"]
    assert adapter.flash_gdn_grad_metadata(1, 1, 2, 65) is producer.return_value
    assert producer.call_args.kwargs["n_heads_v"] == 2


@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("name", ["g", "beta"])
def test_bnsd_rejects_head_major_scalar_inputs(check, public_inputs, name, saved):
    data = public_inputs("BNSD", saved)
    data[name] = data[name].transpose(1, 2)
    with pytest.raises(ValueError) as error:
        check.validate_public_backward_inputs(**data)
    assert (
        str(error.value)
        == f"Input {name} must have shape (2, 65, 2) for BNSD, got (2, 2, 65)"
    )


def test_peer_recurrent_rounding_matches_saved(reference):
    """固定跨块样本，关闭门控融合，单独检查加权 K 与状态递推的舍入顺序。"""
    generator = torch.Generator().manual_seed(39)
    dim = 128
    shape = (1, reference.CHUNK_SIZE + 1, 1, dim)
    q, k, v, do = [
        (torch.randn(shape, generator=generator) * 0.08).bfloat16() for _ in range(4)
    ]
    g = -torch.rand(shape[:-1], generator=generator) * 0.05
    beta = torch.rand(shape[:-1], generator=generator)
    h0 = torch.randn((1, 1, dim, dim), generator=generator) * 0.02
    options = dict(
        h0=h0,
        layout="BSND",
        use_qk_l2norm_in_kernel=False,
        use_gate_in_kernel=False,
        use_beta_sigmoid_in_kernel=False,
        inputs_normalized=True,
    )
    saved = reference.bf16_peer(q, k, v, g, beta, do, disable_recompute=True, **options)
    recomputed = reference.bf16_peer(
        q, k, v, g, beta, do, disable_recompute=False, **options
    )
    for actual, expected in zip(recomputed, saved, strict=True):
        if expected is None:
            assert actual is None
        else:
            assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_peer_softplus_rounding(reference, dtype):
    """检查负数尾部、零和大正数，确保 BF16 输入也先升至 FP32。"""
    x = torch.tensor([-17.0, -16.0, 0.0, 16.0, 100.0], dtype=dtype)
    actual = reference.softplus_fp32(x)
    stable = torch.nn.functional.softplus(x.float())
    assert actual.dtype == torch.float32
    assert actual[0] == 0 and stable[0] > 0
    assert actual[1] == torch.log1p(torch.tensor(torch.finfo(torch.float32).eps))
    assert actual[1] != stable[1]
    torch.testing.assert_close(actual[2:], stable[2:])


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("reference_name", ["golden", "bf16_peer"])
def test_scalar_reference_layouts_are_equivalent(reference, fused, reference_name):
    generator = torch.Generator().manual_seed(7)
    q = torch.randn(2, 7, 1, 8, generator=generator).bfloat16() * 0.05
    k = torch.randn(q.shape, generator=generator).bfloat16() * 0.05
    v = torch.randn(2, 7, 2, 8, generator=generator).bfloat16() * 0.1
    do = torch.randn(v.shape, generator=generator).bfloat16() * 0.1
    g = -torch.rand(2, 7, 2, generator=generator) * 0.05
    beta = torch.rand(2, 7, 2, generator=generator)
    options = dict(
        use_qk_l2norm_in_kernel=False,
        use_gate_in_kernel=fused,
        use_beta_sigmoid_in_kernel=fused,
        inputs_normalized=True,
        a_log=torch.zeros(2) if fused else None,
    )
    if fused:
        g = g.bfloat16()
    fn = getattr(reference, reference_name)
    expected = fn(q, k, v, g, beta, do, layout="BSND", **options)
    actual = fn(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        g,
        beta,
        do,
        layout="BNSD",
        **options,
    )
    for index, (a, b) in enumerate(zip(actual, expected)):
        if b is None:
            assert a is None
        else:
            if index in (0, 1, 2):
                a = a.transpose(1, 2)
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def inventory(path, settings, device_decorators):
    """在运行 UT 前确定 Host 覆盖率的统计范围。

    用 ast.parse() 将源码解析为抽象语法树（AST），递归查找 def 和 async def。
    类方法和嵌套函数分别计数，类本身不计数。记录每个函数的完整名称、起始行
    和函数体行号。main() 再用实际调用记录判断哪些函数被测到，未调用的函数仍计入分母。

    跳过带 @jit、@vf、@kernel 或 @aicpu_kernel 的设备 DSL 函数和类，
    以及文件配置中按名称排除的设备同步、编译期资源构造等代码。
    排除整个类时，其方法也一并跳过。排除范围由源码和配置决定。

    @host 函数负责在 Host 侧传递参数、启动设备 kernel。UT 可以模拟 kernel，
    直接验证 FlashGDNGrad.run 等启动函数的行为，因此保留在统计范围内。
    """
    source = path.read_text(encoding="utf-8")
    functions, exclusions, lines = [], [], set()
    declared = settings.get("exclude", {})
    used = set()

    def walk(nodes, parents=()):
        for node in nodes:
            if not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            name = ".".join((*parents, node.name))
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            decorators = []
            for dec in node.decorator_list:
                dec = dec.func if isinstance(dec, ast.Call) else dec
                decorators.append(ast.unparse(dec).split(".")[-1])
            reason = declared.get(name)
            if reason:
                used.add(name)
            elif set(decorators) & set(device_decorators):
                reason = "设备DSL装饰器: " + ", ".join(decorators)
            if reason:
                exclusions.append(
                    dict(name=name, first=first, last=node.end_lineno, reason=reason)
                )
                continue
            if not isinstance(node, ast.ClassDef):
                functions.append(
                    dict(
                        name=name,
                        first=first,
                        definition=node.lineno,
                        last=node.end_lineno,
                    )
                )
                lines.update(range(node.body[0].lineno, node.end_lineno + 1))
            walk(node.body, (*parents, node.name))

    walk(ast.parse(source).body)
    if set(declared) != used:
        raise ValueError(f"Stale exclusions in {path}: {set(declared) - used}")
    for entry in exclusions:
        lines.difference_update(range(entry["first"], entry["last"] + 1))
    return functions, exclusions, lines


def ratio(hit, total):
    return round(100 * hit / total, 2) if total else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-line", type=float, default=80)
    parser.add_argument("--min-function", type=float, default=80)
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    entries = {}
    for relative, settings in HOST_COVERAGE_SCOPE["files"].items():
        path = (ROOT / relative).resolve()
        entries[str(path)] = (
            relative,
            *inventory(path, settings, HOST_COVERAGE_SCOPE["device_decorators"]),
        )
    called = set()

    def profiler(frame, event, arg):
        if event == "call" and frame.f_code.co_filename in entries:
            code = frame.f_code
            # AST 已记录带装饰器的函数首行。按文件和首行匹配，兼容 Python 3.10。
            called.add((code.co_filename, code.co_firstlineno))

    # 只在内存中采集，不写.coverage、JSON或HTML文件。
    cov = coverage.Coverage(data_file=None, include=list(entries), config_file=False)
    old_profile, old_thread_profile = sys.getprofile(), threading.getprofile()
    cov.start()
    sys.setprofile(profiler)
    threading.setprofile(profiler)
    pytest_args = args.pytest_args
    if pytest_args[:1] == ["--"]:
        pytest_args = pytest_args[1:]
    if not pytest_args:
        # Host 覆盖率只统计 CPU 可执行的测试，端到端和图重放单独在 NPU 上跑。
        pytest_args = [
            str(Path(__file__).parent),
            "-q",
            "-k",
            "not installed_package_end_to_end and not npugraph_ex_backward",
        ]
    try:
        _load_source_extension()
        test_code = int(pytest.main(pytest_args))
    finally:
        sys.setprofile(old_profile)
        threading.setprofile(old_thread_profile)
        cov.stop()

    totals = [0, 0, 0, 0]
    print("\n[Host覆盖率] " + HOST_COVERAGE_SCOPE["description"])
    for path, (relative, functions, exclusions, scope_lines) in entries.items():
        _, statements, _, missing, _ = cov.analysis2(path)
        statements = set(statements) & scope_lines
        missing = set(missing) & statements
        line_hit = len(statements) - len(missing)
        uncalled = [
            function["name"]
            for function in functions
            if (path, function["first"]) not in called
        ]
        function_hit = len(functions) - len(uncalled)
        print(
            f"[Host覆盖率] {relative}: "
            f"行 {line_hit}/{len(statements)} ({ratio(line_hit, len(statements))}%), "
            f"函数 {function_hit}/{len(functions)} ({ratio(function_hit, len(functions))}%)"
        )
        if missing:
            print(f"[未覆盖行] {relative}: " + ", ".join(map(str, sorted(missing))))
        if uncalled:
            print(f"[未调用函数] {relative}: " + ", ".join(uncalled))
        for index, value in enumerate(
            (line_hit, len(statements), function_hit, len(functions))
        ):
            totals[index] += value
    line_percent = ratio(totals[0], totals[1])
    function_percent = ratio(totals[2], totals[3])
    passed = (
        test_code == 0
        and line_percent >= args.min_line
        and function_percent >= args.min_function
    )
    print(
        f"[Host覆盖率汇总] 行 {totals[0]}/{totals[1]} ({line_percent}%), "
        f"函数 {totals[2]}/{totals[3]} ({function_percent}%)"
    )
    print(
        f"[Host覆盖率结果] {'PASS' if passed else 'FAIL'}; "
        f"行门限 {args.min_line}%, 函数门限 {args.min_function}%"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())


@pytest.fixture
def graph_metadata(metadata, public_inputs, fake_tensor):
    data = public_inputs("TND")
    data["cu_seqlens"] = fake_tensor((2,), torch.int32)
    table = data["metadata"]
    info = metadata.metadata_host_info(task_table(metadata, [65], heads=2, storage=65))
    lengths = (data["cu_seqlens"], None)
    table._gdn_graph_metadata = dict(
        owner=id(table),
        spec=("npu:0", "TND", 1, 1, 2, 65),
        lengths=lengths,
        versions=(
            metadata.tensor_version(table),
            metadata.tensor_version(lengths[0]),
            None,
        ),
        info=info,
    )
    return data


def test_capture_metadata_uses_only_warmed_host_snapshot(
    operator, metadata, graph_metadata, monkeypatch
):
    data = graph_metadata
    monkeypatch.setattr(metadata, "is_graph_capturing", lambda device: True)
    build = Mock(side_effect=AssertionError("Capture regenerated metadata"))
    monkeypatch.setattr(metadata, "flash_gdn_grad_metadata", build)
    monkeypatch.setattr(
        torch.Tensor,
        "cpu",
        lambda self: (_ for _ in ()).throw(AssertionError("Capture D2H")),
    )
    assert (
        operator._resolve_backward_metadata(
            data["q"], data["v"], "TND", data["metadata"], data["cu_seqlens"], None
        )
        is data["metadata"]
    )
    assert (
        metadata.metadata_host_info(data["metadata"])
        is data["metadata"]._gdn_graph_metadata["info"]
    )
    metadata.wait_metadata_ready(data["metadata"])
    assert build.call_count == 0


@pytest.mark.parametrize(
    "violation",
    ["copy", "cold", "metadata_version", "length_version", "shape", "length_identity"],
)
def test_capture_metadata_rejects_stale_or_unwarmed_schedule(
    metadata, graph_metadata, fake_tensor, fake_mode, monkeypatch, violation
):
    data = graph_metadata
    table = data["metadata"]
    monkeypatch.setattr(metadata, "is_graph_capturing", lambda device: True)
    if violation == "copy":
        table = fake_tensor(table.shape, torch.int32)
    elif violation == "cold":
        table._gdn_graph_metadata["info"] = None
    elif violation == "metadata_version":
        with fake_mode:
            table.add_(1)
    elif violation == "length_version":
        with fake_mode:
            data["cu_seqlens"].add_(1)
    elif violation == "shape":
        data["q"] = fake_tensor((66, 1, 128))
    else:
        data["cu_seqlens"] = fake_tensor((2,), torch.int32)
    reasons = {
        "copy": "original flash_gdn_grad_metadata",
        "cold": "Warm up GDNG",
        "metadata_version": "metadata changed",
        "length_version": "cu_seqlens changed",
        "shape": "seqlens=65, got 66",
        "length_identity": "original cu_seqlens tensor",
    }
    with pytest.raises(RuntimeError, match=reasons[violation]):
        metadata.capture_metadata(
            data["q"], data["v"], "TND", table, data["cu_seqlens"], None
        )


def test_capture_metadata_generation_is_rejected(
    metadata, runtime, fake_tensor, monkeypatch
):
    monkeypatch.setattr(metadata, "is_graph_capturing", lambda device: True)
    with pytest.raises(RuntimeError, match="outside NPU Graph capture"):
        metadata.flash_gdn_grad_metadata(
            1, 1, 2, 65, cu_seqlens=fake_tensor((2,), torch.int32)
        )


def test_capture_scratch_does_not_reuse_eager_pool(
    operator, runtime, fake_tensor, fake_mode, monkeypatch
):
    monkeypatch.setattr(operator._metadata, "is_graph_capturing", lambda device: True)
    pool = operator.WorkspacePool()
    with fake_mode:
        with pool.acquire(fake_tensor((1,)), ("graph",)) as lease:
            first = lease.empty((4,), torch.float32)
        with pool.acquire(fake_tensor((1,)), ("graph",)) as lease:
            assert lease.empty((4,), torch.float32) is not first
    assert not pool.entries and not pool.pending_events and not runtime.events
    operator._reap_backward_workspaces()


@pytest.mark.parametrize("recompute", [False, True])
def test_capture_program_owns_resources_until_last_graph_reset(
    operator, runtime, fake_tensor, monkeypatch, recompute
):
    class Graph:
        def reset(self):
            pass

        def capture_begin(self):
            assert not self._gdn_backward_resources.calls

    monkeypatch.setattr(torch.npu, "synchronize", runtime.stream.synchronize)
    graphs = [Graph(), Graph()]
    current = [graphs[0]]
    capturing = [False]
    monkeypatch.setattr(
        operator._metadata, "is_graph_capturing", lambda device: capturing[0]
    )
    monkeypatch.setattr(
        torch.npu.NPUGraph,
        "get_currently_capturing_graph",
        staticmethod(lambda: current[0]),
        raising=False,
    )
    program = Mock()
    compile_program = Mock(return_value=program)
    monkeypatch.setattr(operator.cannbotdsl, "compile", compile_program)
    monkeypatch.setattr(
        operator, "_queue_backward_workspace_retirement", lambda lease: None
    )
    args = [fake_tensor((1,)) for _ in range(62)]
    config = [0] * 15
    config[9] = config[12] = config[13] = True

    def launch():
        if recompute:
            operator._launch_recompute_program("npu:0", args, config, 0.125, 4, True)
        else:
            operator._launch_backward_program("npu:0", args, config, 0.125, 4)

    launch()
    count = len(runtime.events)
    capturing[0] = True
    for graph in graphs:
        current[0] = graph
        launch()
        launch()
        assert len(graph._gdn_backward_resources.calls) == 2
    assert len(runtime.events) == count and compile_program.call_count == 1
    assert runtime.stream.synchronize.call_count == 0
    cache = operator._RECOMPUTE_PROGRAMS if recompute else operator._BACKWARD_PROGRAMS
    entry = next(iter(cache.values()))
    capturing[0] = False
    operator._close_backward_program(entry)
    assert program.close.call_count == 0
    graphs[0].reset()
    assert program.close.call_count == 0
    graphs[1].capture_begin()
    assert program.close.call_count == 1
    assert not graphs[1]._gdn_backward_resources.calls
    graphs[1].reset()
    capturing[0] = True
    cache.clear()
    with pytest.raises(RuntimeError, match="Warm up GDNG"):
        launch()
    assert compile_program.call_count == 1


def test_capture_owner_schedule_reuses_fixed_metadata_without_upload(
    metadata, graph_metadata, runtime, monkeypatch
):
    table = graph_metadata["metadata"]
    monkeypatch.setattr(metadata, "is_graph_capturing", lambda device: True)
    monkeypatch.setattr(
        metadata, "backward_schedule", lambda *args: SimpleNamespace(words=())
    )
    assert metadata.owner_schedule_for_launch(table, 1, 2, 4, False) is table
    assert runtime.stream.wait_event.call_count == 0 and not runtime.events


def test_capture_without_current_graph_owner_is_rejected(operator, monkeypatch):
    monkeypatch.setattr(
        torch.npu.NPUGraph,
        "get_currently_capturing_graph",
        staticmethod(lambda: None),
        raising=False,
    )
    with pytest.raises(RuntimeError, match="current graph ownership support"):
        operator._graph_resources()


def test_capture_launch_failure_keeps_resources_until_reset(
    operator, runtime, fake_tensor, monkeypatch
):
    class Graph:
        def reset(self):
            pass

        def capture_begin(self):
            pass

    graph = Graph()
    monkeypatch.setattr(torch.npu, "synchronize", runtime.stream.synchronize)
    monkeypatch.setattr(
        torch.npu.NPUGraph,
        "get_currently_capturing_graph",
        staticmethod(lambda: graph),
        raising=False,
    )
    program = Mock(side_effect=RuntimeError("Capture launch failed"))
    entry = operator._BackwardProgramEntry(None, program, [], retired=True)
    with pytest.raises(RuntimeError, match="Capture launch failed"):
        operator._launch_captured_program(entry, (fake_tensor((1,)),), (), "npu:0")
    assert len(graph._gdn_backward_resources.calls) == 1
    assert runtime.stream.synchronize.call_count == 0 and not runtime.events
    graph.reset()
    assert program.close.call_count == 1 and not graph._gdn_backward_resources.calls
