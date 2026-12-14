# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU tests for the Python schema, Meta contract and extension forwarding."""

import importlib.util
from pathlib import Path
import sys
import types

import pytest
import torch


@pytest.fixture(scope="module")
def modules():
    # Register the production schemas and Meta kernels without importing torch_npu
    # or compiling the device extension. These tests require only CPU PyTorch.
    lib = torch.library.Library("cann_ops_transformer", "FRAGMENT")
    builder_module = types.ModuleType("cann_ops_transformer.op_builder")

    class OpBuilder:
        def __init__(self, name, category):
            self.name = name

        def _ensure_initialized(self):
            lib.define(self.schema())
            self.register_meta()

    builder_module.OpBuilder = OpBuilder
    builder_module.get_as_library = lambda: lib
    previous = sys.modules.get(builder_module.__name__)
    sys.modules[builder_module.__name__] = builder_module
    # Master shares layout helpers through a relative import from V1 to V2.
    package_name = "quant_contract_extension"
    package = types.ModuleType(package_name)
    package.__path__ = [str(Path(__file__).parents[2] / "torch_extension")]
    sys.modules[package_name] = package
    loaded = {}
    try:
        for name in ("msa_index_score_v2", "msa_index_score"):
            path = Path(__file__).parents[2] / "torch_extension" / f"{name}.py"
            spec = importlib.util.spec_from_file_location(
                f"{package_name}.{name}", path
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            loaded[name] = module
        yield loaded
    finally:
        for name in ("msa_index_score", "msa_index_score_v2"):
            sys.modules.pop(f"{package_name}.{name}", None)
        sys.modules.pop(package_name, None)
        if previous is None:
            del sys.modules[builder_module.__name__]
        else:
            sys.modules[builder_module.__name__] = previous


def inputs(total_q=3, dtype=torch.int8):
    return dict(
        query=torch.empty((total_q, 2, 128), dtype=dtype, device="meta"),
        key=torch.empty((2, 128, 1, 128), dtype=dtype, device="meta"),
        # Token position 129 is in logical block 1 when the block size is 128.
        start_loc=torch.tensor([1], dtype=torch.int32),
        block_table=torch.empty((1, 2), dtype=torch.int32, device="meta"),
        key_scale=torch.ones((2, 1, 128), device="meta")
        if dtype == torch.int8
        else None,
        atten_mask=None,
        actual_seq_qlen=torch.tensor([0, total_q], dtype=torch.int32),
        actual_seq_klen=torch.tensor([256], dtype=torch.int32),
        sparse_mode=0,
        query_scale=torch.ones((total_q, 2), device="meta")
        if dtype == torch.int8
        else None,
    )


@pytest.mark.parametrize("name", ["msa_index_score", "msa_index_score_v2"])
def test_pa_meta_a8c8_and_existing_bf16(modules, name):
    api = getattr(modules[name], name)
    dtypes = (
        (torch.int8, torch.float16, torch.bfloat16)
        if name == "msa_index_score_v2"
        else (torch.float16, torch.bfloat16)
    )
    for dtype in dtypes:
        output = api(**inputs(dtype=dtype))
        assert output.shape == (2, 3, 16)
        assert output.dtype == torch.float32


@pytest.mark.parametrize("name", ["msa_index_score_v2"])
def test_empty_tnd_scales_are_present(modules, name):
    args = inputs(total_q=0)
    args.update(
        key=torch.empty((0, 1, 128), dtype=torch.int8, device="meta"),
        block_table=None,
        key_scale=torch.empty((0,), device="meta"),
        actual_seq_klen=torch.tensor([0, 0], dtype=torch.int32),
        layout_key="TND",
    )
    output = getattr(modules[name], name)(**args)
    assert output.shape == (2, 0, 16)


def test_v2_requires_explicit_key_scale_parameter(modules):
    api = modules["msa_index_score_v2"].msa_index_score_v2
    args = inputs()
    assert api(**args).shape == (2, 3, 16)
    with pytest.raises(TypeError, match="unexpected keyword argument 'scale'"):
        api(**args, scale=args["key_scale"])


@pytest.mark.parametrize("name", ["msa_index_score_v2"])
def test_extension_receives_query_scale(modules, name):
    module = modules[name]
    previous = module._op_module
    module._op_module = types.SimpleNamespace(
        **{name: lambda *args: (args, None, None, None)}
    )
    try:
        args = inputs()
        forwarded = getattr(module, f"_{name}")(**args)
        assert forwarded[4] is args["query_scale"]
        assert forwarded[5] is args["key_scale"]
        assert forwarded[0] is args["query"]
        assert forwarded[2] is args["start_loc"]
        assert forwarded[2].item() == 1
        assert forwarded[-1] == 1
        args["query_scale"] = None
        args["key_scale"] = torch.ones((2, 1, 127), dtype=torch.float16, device="meta")
        forwarded = getattr(module, f"_{name}")(**args)
        assert forwarded[4] is None
        assert forwarded[5] is args["key_scale"]
    finally:
        module._op_module = previous


@pytest.mark.parametrize("name", ["msa_index_score", "msa_index_score_v2"])
def test_torch_schema_preserves_master_positional_order(modules, name):
    operation = getattr(torch.ops.cann_ops_transformer, f"_{name}")
    args = inputs(dtype=torch.int8 if name == "msa_index_score_v2" else torch.bfloat16)
    output = operation(
        *(
            args[key]
            for key in (
                "query",
                "key",
                "start_loc",
                "block_table",
                "query_scale",
                "key_scale",
                "atten_mask",
                "actual_seq_qlen",
                "actual_seq_klen",
            )
        ),
        sparse_mode=0,
    )
    assert output.shape == (2, 3, 16)


def test_sparse_public_api_preserves_master_topk_arguments(modules):
    module = modules["msa_index_score"]
    previous = module._op_module
    captured = []

    def sparse_outputs(*args):
        captured.append(args)
        if args[-3] == 1:
            return "indices", "count"
        return "indices", "values", "count"

    module._op_module = types.SimpleNamespace(msa_index_score_sparse=sparse_outputs)
    try:
        args = inputs(dtype=torch.bfloat16)
        assert module.msa_index_score(**args, return_choice=1, topk=32) == (
            "indices",
            "count",
        )
        assert module.msa_index_score(**args, return_choice=2, topk=32) == (
            "indices",
            "values",
            "count",
        )
        assert captured[-1][2] is args["start_loc"]
        assert captured[-1][-3:] == (2, 32, 1)
    finally:
        module._op_module = previous


def test_v1_rejects_a8c8_at_public_and_registered_entries(modules):
    module = modules["msa_index_score"]
    for api in (
        module.msa_index_score,
        module._msa_index_score,
        torch.ops.cann_ops_transformer._msa_index_score,
    ):
        with pytest.raises(RuntimeError, match="requires msa_index_score_v2"):
            api(**inputs())
    with pytest.raises(RuntimeError, match="requires msa_index_score_v2"):
        module.msa_index_score(**inputs(), return_choice=1)


@pytest.mark.parametrize("name", ["msa_index_score_v2"])
@pytest.mark.parametrize("layout", ["TND", "BBND", "BNBD"])
def test_a8c8_key_layout_scales(modules, name, layout):
    args = inputs()
    args["layout_key"] = layout
    if layout == "TND":
        args.update(
            key=torch.empty((256, 1, 128), dtype=torch.int8, device="meta"),
            key_scale=torch.empty((256, 1), device="meta"),
            block_table=None,
            actual_seq_klen=torch.tensor([0, 256], dtype=torch.int32),
        )
    elif layout == "BNBD":
        args["key"] = args["key"].transpose(1, 2)
    assert getattr(modules[name], name)(**args).shape == (2, 3, 16)


@pytest.mark.parametrize(
    "layout,page",
    [("TND", 16), ("BBND", 16), ("BBND", 128), ("BNBD", 16), ("BNBD", 128)],
)
def test_a8c8_block16_meta_pool_and_head_dimensions(modules, layout, page):
    args = inputs()
    args.update(layout_key=layout, pool_block_size=16)
    if layout == "TND":
        args.update(
            key=torch.empty((257, 1, 128), dtype=torch.int8, device="meta"),
            key_scale=torch.ones((257,), device="meta"),
            block_table=None,
            actual_seq_klen=torch.tensor([0, 257], dtype=torch.int32),
        )
    else:
        args.update(
            key=torch.empty((17, page, 1, 128), dtype=torch.int8, device="meta"),
            key_scale=torch.ones((17, 1, page), device="meta"),
            block_table=torch.empty((1, 17), dtype=torch.int32, device="meta"),
        )
        if layout == "BNBD":
            args["key"] = args["key"].transpose(1, 2)
    output = modules["msa_index_score_v2"].msa_index_score_v2(**args)
    expected_stride = 144 if layout != "TND" and page == 128 else 32
    assert output.shape == (1, 3, expected_stride)
    assert output.dtype == torch.float32


@pytest.mark.parametrize("return_choice", [1, 2])
def test_a8c8_block16_compressed_topk_meta(modules, return_choice):
    args = inputs()
    args.update(
        pool_block_size=16,
        return_choice=return_choice,
        compress_factor=4,
        topk=128,
    )
    output = torch.ops.cann_ops_transformer._msa_index_score_v2(**args)
    assert output.shape == (1, 3, 128)
    assert output.dtype == (torch.int32 if return_choice == 1 else torch.float32)


@pytest.mark.parametrize("layout", ["BBND", "BNBD"])
def test_a8c8_block16_c4_model_score_shape(modules, layout):
    args = inputs(total_q=128)
    args.update(
        query=torch.empty((128, 16, 128), dtype=torch.int8, device="meta"),
        query_scale=torch.ones((128, 16), device="meta"),
        key=torch.empty((16400, 32, 1, 128), dtype=torch.int8, device="meta"),
        key_scale=torch.ones((16400, 1, 32), device="meta"),
        start_loc=torch.full((16,), 8192, dtype=torch.int32),
        block_table=torch.empty((16, 1025), dtype=torch.int32, device="meta"),
        actual_seq_qlen=torch.arange(0, 129, 8, dtype=torch.int32),
        actual_seq_klen=torch.full((16,), 131080, dtype=torch.int32),
        layout_key=layout,
        pool_block_size=16,
        compress_factor=4,
        return_choice=0,
    )
    if layout == "BNBD":
        args["key"] = args["key"].transpose(1, 2)
    score = modules["msa_index_score_v2"].msa_index_score_v2(**args)
    assert score.shape == (1, 128, 8208)
    assert score.dtype == torch.float32


def test_a8c8_block16_c4_tnd_uses_original_token_lengths(modules):
    args = inputs()
    args.update(
        key=torch.empty((65, 1, 128), dtype=torch.int8, device="meta"),
        key_scale=torch.ones((65,), device="meta"),
        block_table=None,
        actual_seq_klen=torch.tensor([0, 257], dtype=torch.int32),
        layout_key="TND",
        pool_block_size=16,
        compress_factor=4,
    )
    score = modules["msa_index_score_v2"].msa_index_score_v2(**args)
    assert score.shape == (1, 3, 32)
    assert score.dtype == torch.float32


@pytest.mark.parametrize("compress_factor", [1, 2, 4, 8, 16])
def test_a8c8_block16_compressed_pages(modules, compress_factor):
    args = inputs()
    page = 128 // compress_factor
    args.update(
        key=torch.empty((2, page, 1, 128), dtype=torch.int8, device="meta"),
        key_scale=torch.ones((2, 1, page), device="meta"),
    )
    op = torch.ops.cann_ops_transformer._msa_index_score_v2
    for k in range(1, 129):
        output = op(
            **args,
            pool_block_size=16,
            compress_factor=compress_factor,
            return_choice=1,
            topk=k,
        )
        assert output.shape == (1, 3, k)
    assert (
        op(**args, pool_block_size=16, compress_factor=compress_factor).dtype
        == torch.float32
    )


@pytest.mark.parametrize("layout", ["TND", "BBND", "BNBD"])
@pytest.mark.parametrize("return_choice", [1, 2])
@pytest.mark.parametrize("compress_factor", [1, 2, 4, 8, 16])
def test_a8c8_block16_topk_preserves_count_and_value_outputs(
    modules, layout, return_choice, compress_factor
):
    module = modules["msa_index_score_v2"]
    args = inputs()
    args.update(
        layout_key=layout,
        pool_block_size=16,
        return_choice=return_choice,
        topk=128,
        compress_factor=compress_factor,
    )
    if layout == "TND":
        args.update(
            key=torch.empty((257, 1, 128), dtype=torch.int8, device="meta"),
            key_scale=torch.ones((257,), device="meta"),
            block_table=None,
            actual_seq_klen=torch.tensor([0, 257], dtype=torch.int32),
        )
    elif layout == "BNBD":
        args["key"] = args["key"].transpose(1, 2)
    indices = torch.empty((1, 3, 128), dtype=torch.int32, device="meta")
    values = torch.empty((1, 3, 128), dtype=torch.float32, device="meta")
    count = torch.empty((1, 3), dtype=torch.int32, device="meta")
    previous = module._op_module
    captured = []

    def topk_outputs(*forwarded):
        captured.append(forwarded)
        return None, indices, values, count

    module._op_module = types.SimpleNamespace(msa_index_score_v2=topk_outputs)
    try:
        output = module.msa_index_score_v2(**args)
        assert output[0] is indices
        assert output[-1] is count
        assert len(output) == return_choice + 1
        if return_choice == 2:
            assert output[1] is values
        assert captured[-1][-4:] == (16, return_choice, 128, compress_factor)
        assert captured[-1][4] is args["query_scale"]
        assert captured[-1][5] is args["key_scale"]
    finally:
        module._op_module = previous


@pytest.mark.parametrize("topk", [0, 129])
def test_a8c8_block16_meta_topk_range(modules, topk):
    args = inputs()
    with pytest.raises(RuntimeError, match="Invalid topk"):
        torch.ops.cann_ops_transformer._msa_index_score_v2(
            **args, pool_block_size=16, return_choice=1, topk=topk
        )


@pytest.mark.parametrize("name", ["msa_index_score", "msa_index_score_v2"])
def test_graph_converter_preserves_master_ir_and_native_scales(
    modules, monkeypatch, name
):
    captured = {}

    class IrDef:
        def __init__(self, name):
            self.name = name

        def __getattr__(self, name):
            def record(*args):
                captured.setdefault("ir_entries", []).append((name, args))
                return self

            return record

    def ge_op(**kwargs):
        captured.update(kwargs)
        return list(kwargs["outputs"])

    def get_default_ge_graph():
        return None

    def ge_dtype_to_ge_proto_dtype(dtype):
        return dtype

    stubs = {
        key: types.ModuleType(key)
        for key in (
            "torch_npu",
            "torchair",
            "torchair.ge",
            "torchair.ge._ge_graph",
            "torchair._ge_concrete_graph",
            "torchair._ge_concrete_graph.compat_ir",
            "torchair._ge_concrete_graph.fx2ge_converter",
        )
    }
    stubs["torchair.ge"].attr = types.SimpleNamespace(
        Str=lambda value: value, Int=lambda value: value
    )
    graph = stubs["torchair.ge._ge_graph"]
    graph.Tensor = object
    graph.TensorSpec = object
    graph.DataType = types.SimpleNamespace(DT_INT8=2, DT_UINT8=4)
    graph.auto_convert_to_tensor = lambda *flags: lambda function: function
    graph.get_default_ge_graph = get_default_ge_graph
    graph._ge_dtype_to_ge_proto_dtype = ge_dtype_to_ge_proto_dtype
    stubs["torchair._ge_concrete_graph"].ge_apis = types.SimpleNamespace()
    ir = stubs["torchair._ge_concrete_graph.compat_ir"]
    ir.ge_op, ir.IrDef = ge_op, IrDef
    stubs[
        "torchair._ge_concrete_graph.fx2ge_converter"
    ].register_fx_node_ge_converter = lambda operation: lambda function: function
    for key, value in stubs.items():
        monkeypatch.setitem(sys.modules, key, value)
    extension = Path(__file__).parents[2] / "torch_extension"
    package = modules[name].__package__
    for converter_name in ("msa_index_score", "msa_index_score_v2"):
        filename = f"graph_convert_{converter_name}"
        spec = importlib.util.spec_from_file_location(
            f"{package}.{filename}", extension / f"{filename}.py"
        )
        converter = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, converter)
        spec.loader.exec_module(converter)
        if converter_name == name:
            break
    args = inputs(dtype=torch.int8 if name == "msa_index_score_v2" else torch.bfloat16)
    convert = getattr(converter, f"convert_{name}")
    if name == "msa_index_score":
        with pytest.raises(ValueError, match="requires msa_index_score_v2"):
            convert(**inputs())
    convert(**args)
    assert captured["inputs"]["query_scale"] is args["query_scale"]
    assert captured["inputs"]["key_scale"] is args["key_scale"]
    assert captured["inputs"]["start_loc"] is args["start_loc"]
    assert "scale" not in captured["inputs"]
    assert captured["attrs"]["compress_factor"] == 1
    assert [
        entry[1][0] for entry in captured["ir_entries"] if entry[0] == "input"
    ].count("start_loc") == 1
    assert any(
        entry[0] == "input"
        and entry[1][0] == "query"
        and "DT_FLOAT4_E2M1" in entry[1][1]
        for entry in captured["ir_entries"]
    )
    (query_types,) = [
        entry[1][1]
        for entry in captured["ir_entries"]
        if entry[0] == "input" and entry[1][0] == "query"
    ]
    assert ("DT_INT8" in query_types) == (name == "msa_index_score_v2")
    assert ("optional_input", ("query_scale", "DT_FLOAT, DT_FLOAT8_E8M0")) in captured[
        "ir_entries"
    ]
    if name == "msa_index_score_v2":
        convert(**args, pool_block_size=16)
        assert captured["attrs"]["pool_block_size"] == 16
        assert ("output", ("score", "DT_FLOAT16, DT_FLOAT")) in captured["ir_entries"]
        assert convert(**args, pool_block_size=16, return_choice=1, topk=128) == (
            "sparse_indices",
            "sparse_count",
        )
        assert captured["outputs"] == ["sparse_indices", "sparse_count"]
        assert convert(**args, pool_block_size=16, return_choice=2, topk=128) == (
            "sparse_indices",
            "sparse_values",
            "sparse_count",
        )
        assert ("output", ("sparse_count", "DT_INT32")) in captured["ir_entries"]
        convert(**args, compress_factor=4)
        assert captured["attrs"]["compress_factor"] == 4
    else:
        with pytest.raises(ValueError, match="compress_factor only supports 1"):
            convert(**args, compress_factor=4)
