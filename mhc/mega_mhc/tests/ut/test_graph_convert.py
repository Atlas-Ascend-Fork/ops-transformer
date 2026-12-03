# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check FX capture and real TorchAir GE lowering without executing an NPU kernel."""

import builtins
import importlib.util
import inspect
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
pytest.importorskip("torchair")

from torchair.ge._ge_graph import Data, GeGraph, Tensor, torch_type_to_ge_type
from torchair._ge_concrete_graph import compat_ir
from torchair._ge_concrete_graph.fx2ge_converter import set_ge_outputs


@pytest.fixture(scope="module")
def extension():
    """Load the repository adapter, independent of an installed extension wheel."""
    op_dir = Path(__file__).resolve().parents[2]
    repo_dir = op_dir.parents[1]
    prefix = "_mega_mhc_graph_test"
    saved = {
        name: module
        for name, module in sys.modules.items()
        if name == "cann_ops_transformer" or name.startswith("cann_ops_transformer.")
    }
    for name in saved:
        del sys.modules[name]
    package = types.ModuleType("cann_ops_transformer")
    package.__path__ = [str(repo_dir / "torch_extension" / "cann_ops_transformer")]
    sys.modules["cann_ops_transformer"] = package
    spec = importlib.util.spec_from_file_location(
        prefix,
        op_dir / "torch_extension" / "__init__.py",
        submodule_search_locations=[str(op_dir / "torch_extension")],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[prefix] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        for name in list(sys.modules):
            if (
                name == "cann_ops_transformer"
                or name.startswith("cann_ops_transformer.")
                or name == prefix
                or name.startswith(prefix + ".")
            ):
                del sys.modules[name]
        sys.modules.update(saved)


def make_inputs(dtype, weight_dtype, leading, optional):
    """Use distinct shapes to catch swapped inputs, including BS and T layouts."""
    d = 80

    def empty(shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device="meta")

    args = (
        empty((*leading, d), dtype),
        empty((*leading, 4, d), dtype),
        empty((*leading, 4, 1)),
        empty((24, 4 * d)),
        empty((3,)),
        empty((24,)),
        empty((d,), weight_dtype),
    )
    kwargs = {
        "comb_res_mix": empty((*leading, 4, 4)),
        "shifted_prev_mix": empty((*leading, 4, 1)) if optional[0] else None,
        "rms_norm_0_weight": empty((d,), weight_dtype) if optional[1] else None,
        "rms_norm_mid_weight": empty((4 * d,), weight_dtype) if optional[2] else None,
    }
    return args, kwargs


def test_converter_registration_and_schema(extension):
    assert "convert_mega_mhc" in extension.__all__
    op = torch.ops.cann_ops_transformer.mega_mhc.default
    converter = op._ge_converter
    signature = inspect.signature(converter)
    assert list(signature.parameters) == [arg.name for arg in op._schema.arguments] + [
        "meta_outputs"
    ]
    for arg in op._schema.arguments:
        parameter = signature.parameters[arg.name]
        assert (parameter.kind == inspect.Parameter.KEYWORD_ONLY) == arg.kwarg_only
        if arg.has_default_value():
            assert parameter.default == arg.default_value


@pytest.mark.parametrize(
    "dtype,weight_dtype",
    [
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("leading", [(3,), (2, 3)])
@pytest.mark.parametrize(
    "optional",
    [
        (False, False, False),
        (True, True, False),
        (False, False, True),
        (True, True, True),
    ],
)
@pytest.mark.parametrize("output_mode", [0, 1])
@pytest.mark.parametrize("iters", [0, 20])
def test_ge_lowering(
    extension, monkeypatch, dtype, weight_dtype, leading, optional, output_mode, iters
):
    args, kwargs = make_inputs(dtype, weight_dtype, leading, optional)
    kwargs.update(
        rms_norm_eps=1e-5,
        hc_norm_eps=2e-5,
        hc_pre_eps=3e-5,
        inner_precise=1,
        hc_mult=4,
        hc_post_scale=1.5,
        sinkhorn_eps=4e-5,
        num_sinkhorn_iters=iters,
        rms_norm_scale=1.0,
        output_mode=output_mode,
    )
    meta_outputs = extension.mega_mhc(*args, **kwargs)
    checks = []

    def check_compat(op_type, runtime_optional_inputs, runtime_optional_attrs):
        checks.append((op_type, runtime_optional_inputs, runtime_optional_attrs))
        return ""

    # Operator installation is independent of converter lowering; only bypass
    # the CANN compatibility query. GE tensors, attributes and protobufs are real.
    monkeypatch.setattr(compat_ir, "is_cann_compat", check_compat)
    with GeGraph() as graph:
        tensors = {}
        schema = torch.ops.cann_ops_transformer.mega_mhc.default._schema
        input_values = dict(zip((arg.name for arg in schema.arguments), args))
        input_values.update(
            {
                key: value
                for key, value in kwargs.items()
                if isinstance(value, torch.Tensor) or value is None
            }
        )
        for index, (name, value) in enumerate(input_values.items()):
            tensors[name] = (
                None
                if value is None
                else Data(
                    index=index,
                    dtype=torch_type_to_ge_type(value.dtype),
                    shape=list(value.shape),
                    placement="NPU",
                    node_name=name,
                )
            )
        attrs = {key: value for key, value in kwargs.items() if key not in tensors}
        outputs = torch.ops.cann_ops_transformer.mega_mhc.default._ge_converter(
            **tensors,
            **attrs,
            meta_outputs=meta_outputs,
        )
        # The FX interpreter applies Meta information after converter dispatch.
        set_ge_outputs(outputs, meta_outputs)

    nodes = [op for op in graph.op if op.type == "MegaMhc"]
    assert len(nodes) == 1
    node = nodes[0]
    assert [desc.name for desc in node.input_desc] == [
        name for name, value in input_values.items() if value is not None
    ]
    assert list(node.input) == [
        value.tensor for value in tensors.values() if value is not None
    ]
    assert checks[0][0] == "MegaMhc"
    assert set(checks[0][1]) == {
        name for name in kwargs if name in tensors and tensors[name] is not None
    }
    assert "inner_precise" not in node.attr
    assert node.attr["_force_unknown_shape"].b
    assert node.attr["op_impl_mode"].i == 1
    for name in (
        "rms_norm_eps",
        "hc_norm_eps",
        "hc_pre_eps",
        "hc_post_scale",
        "sinkhorn_eps",
    ):
        assert node.attr[name].f == pytest.approx(kwargs[name])
    # Default attributes may be omitted by TorchAir's compatibility layer.
    assert node.attr["num_sinkhorn_iters"].i == iters
    assert node.attr["output_mode"].i == output_mode
    assert [desc.name for desc in node.output_desc] == [
        "new_residual",
        "new_post_mix",
        "new_comb_res_mix",
        "new_prev_mix",
        "y",
        "y_quant",
        "y_scale",
    ]
    assert len(outputs) == 7
    for index, (output, meta) in enumerate(zip(outputs, meta_outputs)):
        if meta is None:
            assert output is None
        else:
            assert isinstance(output, Tensor)
            assert output.tensor == f"{node.name}:{index}"
            assert output.dtype == torch_type_to_ge_type(meta.dtype)
            assert tuple(output.symsize) == tuple(meta.shape)


@pytest.mark.parametrize("output_mode", [0, 1])
def test_fullgraph_fx_capture(extension, output_mode):
    args, kwargs = make_inputs(
        torch.bfloat16, torch.bfloat16, (2, 3), (True, False, True)
    )
    kwargs.update(num_sinkhorn_iters=20, output_mode=output_mode)
    captured = []

    def backend(graph_module, example_inputs):
        captured.append(graph_module)
        return graph_module.forward

    compiled = torch.compile(extension.mega_mhc, backend=backend, fullgraph=True)
    outputs = compiled(*args, **kwargs)
    assert len(captured) == 1
    assert any(
        node.target
        in (
            torch.ops.cann_ops_transformer.mega_mhc,
            torch.ops.cann_ops_transformer.mega_mhc.default,
        )
        for node in captured[0].graph.nodes
    )
    assert [value is None for value in outputs] == [
        False,
        False,
        False,
        False,
        output_mode != 0,
        output_mode != 1,
        output_mode != 1,
    ]


def test_import_without_torchair(extension, monkeypatch):
    original_import = builtins.__import__

    def import_without_torchair(name, *args, **kwargs):
        if name == "torchair" or name.startswith("torchair."):
            raise ImportError("TorchAir is an optional dependency")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_torchair)
    spec = importlib.util.spec_from_file_location(
        "_mega_mhc_converter_without_torchair",
        Path(extension.__file__).with_name("graph_convert_mega_mhc.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert not module._TORCHAIR_AVAILABLE
    assert not hasattr(module, "convert_mega_mhc")
