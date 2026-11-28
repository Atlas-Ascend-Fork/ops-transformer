# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Converter contract tests that do not require a device or a generated GE wrapper."""

import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch


CONVERTER = (
    Path(__file__).resolve().parents[2]
    / "torch_extension"
    / "graph_convert_und_gen_qkv_rms_norm_rope_cache.py"
)
INPUT_NAMES = (
    "und_qkv",
    "und_weights_q",
    "und_weights_k",
    "cos_sin_cache",
    "k_cache",
    "v_cache",
    "slot_mapping",
    "positions",
    "gen_qkv",
    "gen_weights_q",
    "gen_weights_k",
    "cat_indices",
)


def load_converter(path, modules):
    spec = importlib.util.spec_from_file_location("undgen_converter_test", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


class TestGraphConverter(unittest.TestCase):
    def setUp(self):
        self.inputs = [object() for _ in INPUT_NAMES]
        self.outputs = tuple(object() for _ in range(3))
        self.ge_op = Mock(return_value=self.outputs)
        # Intentionally expose Assign only: the generated custom wrapper is absent.
        self.ge = types.ModuleType("torchair._ge_concrete_graph.ge_apis")
        self.ge.Assign = Mock()
        self.ge.Add = Mock()
        self.ge.Mul = Mock()
        self.ge.Reshape = Mock()
        attrs = types.ModuleType("torchair.ge.attr")
        for name in ("Int", "Float", "ListInt"):
            setattr(attrs, name, lambda value, kind=name: (kind, value))
        ir = Mock()
        for name in ("input", "optional_input", "required_attr", "attr", "output"):
            getattr(ir, name).return_value = ir
        # Pin the handwritten IrDef contract: record every input/optional_input/output
        # call so tests can assert the (name, dtype) sequence matches the def.cpp IR.
        self.ir_def_calls = {"input": [], "optional_input": [], "output": []}
        original_ir = ir
        for method in ("input", "optional_input", "output"):

            def _rec(*args, _m=method, _orig=getattr(ir, method)):
                self.ir_def_calls[_m].append(args)
                return _orig(*args)

            setattr(ir, method, _rec)
        self.ir = original_ir
        torch = types.ModuleType("torch")
        torch.ops = types.SimpleNamespace(
            cann_ops_transformer=types.SimpleNamespace(
                und_gen_qkv_rms_norm_rope_cache=types.SimpleNamespace(default=object())
            )
        )
        torchair = types.ModuleType("torchair")
        ge_package = types.ModuleType("torchair.ge")
        ge_package.attr = attrs
        concrete = types.ModuleType("torchair._ge_concrete_graph")
        concrete.ge_apis = self.ge
        graph = types.ModuleType("torchair.ge._ge_graph")
        graph.Tensor = object
        graph.TensorSpec = object
        compat = types.ModuleType("torchair._ge_concrete_graph.compat_ir")
        compat.ge_op = self.ge_op
        compat.IrDef = Mock(return_value=ir)
        registry = types.ModuleType("torchair._ge_concrete_graph.fx2ge_converter")
        registry.register_fx_node_ge_converter = lambda target: lambda fn: fn
        self.modules = {
            "torch": torch,
            "torch_npu": types.ModuleType("torch_npu"),
            "torchair": torchair,
            "torchair.ge": ge_package,
            "torchair.ge.attr": attrs,
            "torchair.ge._ge_graph": graph,
            "torchair._ge_concrete_graph": concrete,
            "torchair._ge_concrete_graph.ge_apis": self.ge,
            "torchair._ge_concrete_graph.compat_ir": compat,
            "torchair._ge_concrete_graph.fx2ge_converter": registry,
        }
        self.converter = load_converter(CONVERTER, self.modules)

    def test_irdef_pins_dtype_contract(self):
        """IrDef input/optional_input/output 序列与 def.cpp 逐项一致(防写错全绿)."""
        self.converter.convert_und_gen_qkv_rms_norm_rope_cache(*self.inputs)
        expected_inputs = [
            ("und_qkv", "DT_BF16"),
            ("und_weights_q", "DT_BF16"),
            ("und_weights_k", "DT_BF16"),
            ("cos_sin_cache", "DT_FLOAT"),
            ("k_cache", "DT_BF16"),
            ("v_cache", "DT_BF16"),
            ("slot_mapping", "DT_INT64"),
            ("positions", "DT_INT64"),
        ]
        self.assertEqual(self.ir_def_calls["input"], expected_inputs)
        self.assertEqual(
            self.ir_def_calls["optional_input"],
            [
                ("gen_qkv", "DT_BF16"),
                ("gen_weights_q", "DT_BF16"),
                ("gen_weights_k", "DT_BF16"),
                ("cat_indices", "DT_INT64"),
            ],
        )
        self.assertEqual(
            self.ir_def_calls["output"],
            [("q", "DT_BF16"), ("k_cache", "DT_BF16"), ("v_cache", "DT_BF16")],
        )

    def test_missing_generated_wrapper_returns_only_q_and_updates_both_caches(self):
        result = self.converter.convert_und_gen_qkv_rms_norm_rope_cache(*self.inputs)
        self.assertIs(result, self.outputs[0])
        self.assertEqual(self.ge.Assign.call_count, 2)
        self.ge.Assign.assert_any_call(self.inputs[4], self.outputs[1])
        self.ge.Assign.assert_any_call(self.inputs[5], self.outputs[2])
        # NOTE(C23/P1): these mock-level assertions verify call wiring only;
        # shape semantics and Assign side-effect retention under DCE require a
        # real TorchAir graph run (not covered here).
        node = self.ge_op.call_args.kwargs
        self.assertEqual(node["op_type"], "UndGenQkvRmsNormRopeCache")
        self.assertEqual(node["outputs"], ["q", "k_cache", "v_cache"])
        self.assertEqual(list(node["inputs"]), list(INPUT_NAMES))
        for name, value in zip(INPUT_NAMES, self.inputs):
            self.assertIs(node["inputs"][name], value)

    def test_default_attributes_match_torch_schema(self):
        self.converter.convert_und_gen_qkv_rms_norm_rope_cache(*self.inputs)
        self.assertEqual(
            self.ge_op.call_args.kwargs["attrs"],
            {
                "num_heads_q": ("Int", 8),
                "num_heads_k": ("Int", 1),
                "num_heads_v": ("Int", 1),
                "norm_eps": ("Float", 1e-6),
                "mrope_section": ("ListInt", []),
            },
        )

    def test_explicit_attributes_are_preserved(self):
        self.converter.convert_und_gen_qkv_rms_norm_rope_cache(
            *self.inputs,
            num_heads_q=16,
            num_heads_k=2,
            num_heads_v=2,
            norm_eps=1e-5,
            mrope_section=(16, 16, 16),
        )
        self.assertEqual(
            self.ge_op.call_args.kwargs["attrs"],
            {
                "num_heads_q": ("Int", 16),
                "num_heads_k": ("Int", 2),
                "num_heads_v": ("Int", 2),
                "norm_eps": ("Float", 1e-5),
                "mrope_section": ("ListInt", [16, 16, 16]),
            },
        )

    def test_optional_inputs_remain_optional_in_ir(self):
        # Serialization contract only; Tiling still decides executable combinations.
        self.converter.convert_und_gen_qkv_rms_norm_rope_cache(*self.inputs[:8])
        node = self.ge_op.call_args.kwargs
        for name in INPUT_NAMES[8:]:
            self.assertIsNone(node["inputs"][name])
        self.assertEqual(len(self.ir_def_calls["optional_input"]), 4)
        self.assertIn(("cat_indices", "DT_INT64"), self.ir_def_calls["optional_input"])
        self.assertEqual(self.ir.required_attr.call_count, 3)

    def test_missing_torchair_keeps_clear_error(self):
        modules = dict(self.modules)
        modules["torchair"] = None
        converter = load_converter(CONVERTER, modules)
        with self.assertRaisesRegex(RuntimeError, "requires torchair"):
            converter.convert_und_gen_qkv_rms_norm_rope_cache(*self.inputs)


if __name__ == "__main__":
    unittest.main()
