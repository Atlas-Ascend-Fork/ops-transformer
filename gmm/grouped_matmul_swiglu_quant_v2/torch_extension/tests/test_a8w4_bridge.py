# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU bridge contracts, without torch_npu/CANN. Run with unittest discover."""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch


EXTENSION = Path(__file__).resolve().parents[1]
ROOT = EXTENSION.parents[2]
FP4_ATTR = 296
FP4_E1M2_ATTR = 297
E8M0_ATTR = 293


def load_bridge():
    registered = {}

    class Builder:
        def __init__(self, name, **kwargs):
            self.name = name

        def _ensure_initialized(self):
            pass

    builder_module = types.ModuleType("cann_ops_transformer.op_builder")
    builder_module.OpBuilder = Builder
    builder_module.get_as_library = lambda: None
    npu = types.ModuleType("torch_npu")
    npu.float4_e2m1fn_x2 = FP4_ATTR
    npu.float4_e1m2fn_x2 = FP4_E1M2_ATTR
    npu.float8_e8m0fnu = E8M0_ATTR

    def register(lib, name, dispatch):
        def decorate(function):
            registered[dispatch] = function
            return function

        return decorate

    spec = importlib.util.spec_from_file_location(
        "gmmsq_bridge_cpu", EXTENSION / "grouped_matmul_swiglu_quant.py"
    )
    module = importlib.util.module_from_spec(spec)
    with (
        mock.patch.dict(
            sys.modules,
            {"torch_npu": npu, "cann_ops_transformer.op_builder": builder_module},
        ),
        mock.patch("torch.library.impl", register),
    ):
        spec.loader.exec_module(module)
        module._op_builder.register_meta()
    return module, registered["Meta"]


class TestA8W4Bridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bridge, meta = load_bridge()
        cls.meta = staticmethod(meta)

    def inputs(self, n=128, nk=False, view=True, native=False):
        scale_shape = (4, n, 2, 2) if nk else (4, 2, n, 2)
        scale = torch.empty(scale_shape, dtype=torch.uint8)
        if view:
            scale = scale.transpose(1, 2).contiguous().transpose(1, 2)
        weight = torch.empty(
            (4, n, 128 // 2),
            dtype=torch.float4_e2m1fn_x2 if native else torch.uint8,
        ).transpose(-1, -2)
        return (
            torch.empty((17, 128), dtype=torch.float8_e4m3fn),
            [weight],
            [scale],
            torch.empty((17, 2, 2), dtype=torch.uint8),
            torch.empty(4, dtype=torch.int64),
        )

    def test_a4w4_meta_quantized_output_with_scale(self):
        for transpose in (False, True):
            for storage in (torch.uint8, torch.int8, torch.float4_e2m1fn_x2):
                x = torch.empty((17, 64), dtype=storage)
                weight = torch.empty(
                    (4, 384, 64) if transpose else (4, 128, 192), dtype=storage
                )
                ws = torch.empty(
                    (4, 384, 2, 2) if transpose else (4, 2, 384, 2), dtype=torch.uint8
                )
                if transpose:
                    weight, ws = weight.transpose(-1, -2), ws.transpose(-3, -2)
                args = (
                    x,
                    [weight],
                    [ws],
                    torch.empty((17, 2, 2), dtype=torch.uint8),
                    torch.empty(4, dtype=torch.int64),
                )
                for quant_dtype in (None, torch.float8_e4m3fn, 296, 297):
                    with self.subTest(
                        transpose=transpose, storage=storage, quant_dtype=quant_dtype
                    ):
                        y, scale = self.meta(
                            *args,
                            swiglu_mode=2,
                            x_dtype=FP4_ATTR,
                            weight_dtype=FP4_ATTR,
                            quant_dtype=quant_dtype,
                            clamp_limit=3.0,
                            glu_alpha=0.5,
                            glu_bias=-1.0,
                        )
                        fp4 = quant_dtype in (296, 297)
                        self.assertEqual(
                            y.dtype, torch.uint8 if fp4 else torch.float8_e4m3fn
                        )
                        self.assertEqual(tuple(y.shape), (17, 96 if fp4 else 192))
                        self.assertEqual(tuple(scale.shape), (17, 3, 2))
                for quant_dtype in (torch.bfloat16, 15, 27, torch.float32):
                    with self.assertRaises(TypeError):
                        self.meta(
                            *args,
                            swiglu_mode=2,
                            x_dtype=FP4_ATTR,
                            weight_dtype=FP4_ATTR,
                            quant_dtype=quant_dtype,
                        )

    def test_per_expert_transposed_scale_uses_logical_view(self):
        for transposed in (False, True):
            x = torch.empty((17, 64), dtype=torch.uint8)
            weights, scales = [], []
            for _ in range(4):
                w = torch.empty(
                    (384, 64) if transposed else (128, 192), dtype=torch.uint8
                )
                scale = torch.empty(
                    (384, 2, 2) if transposed else (2, 384, 2), dtype=torch.uint8
                )
                if transposed:
                    w, scale = w.transpose(-1, -2), scale.transpose(-3, -2)
                weights.append(w)
                scales.append(scale)
            y, scale = self.meta(
                x,
                weights,
                scales,
                torch.empty((17, 2, 2), dtype=torch.uint8),
                torch.empty(4, dtype=torch.int64),
                swiglu_mode=2,
                x_dtype=FP4_ATTR,
                weight_dtype=FP4_ATTR,
                quant_dtype=296,
            )
            self.assertEqual(tuple(y.shape), (17, 96))
            self.assertEqual(tuple(scale.shape), (17, 3, 2))

    def test_dtype_normalization(self):
        bridge = self.bridge
        for dtype in (torch.float4_e2m1fn_x2, FP4_ATTR):
            self.assertEqual(bridge._normalize_wrapper_dtype(dtype), FP4_ATTR)
        self.assertEqual(bridge._normalize_wrapper_dtype(FP4_E1M2_ATTR), FP4_E1M2_ATTR)
        self.assertEqual(bridge._normalize_wrapper_dtype(E8M0_ATTR), E8M0_ATTR)
        if hasattr(torch, "float8_e8m0fnu"):
            self.assertEqual(
                bridge._normalize_wrapper_dtype(torch.float8_e8m0fnu), E8M0_ATTR
            )
        for dtype in (6, torch.float32, None):
            self.assertEqual(
                bridge._normalize_dtype(dtype),
                6 if dtype == 6 else (0 if dtype is torch.float32 else None),
            )

    def test_meta_transposed_scale_and_smooth(self):
        for n in (128, 256, 384):
            for nk in (False,):
                for view in (True,):
                    for native in (False, True):
                        for smooth in (None, torch.ones((4, n // 2))):
                            with self.subTest(n=n, nk=nk, view=view, native=native):
                                y, scale = self.meta(
                                    *self.inputs(n, nk, view, native),
                                    swiglu_mode=2,
                                    weight_dtype=None if native else FP4_ATTR,
                                    smooth_scale=smooth,
                                )
                                self.assertEqual(tuple(y.shape), (17, n // 2))
                                self.assertEqual(
                                    tuple(scale.shape), (17, (n + 127) // 128, 2)
                                )
                                self.assertEqual(y.dtype, torch.float8_e4m3fn)

    def test_meta_delegates_a8w4_scenario_checks_to_aclnn(self):
        # Transpose layout and smooth_scale validation belong to ACLNN; Meta only infers output shape/dtype.
        x, weight, scales, xs, groups = self.inputs()
        y, scale = self.meta(
            x,
            [weight[0].contiguous()],
            [scales[0].contiguous()],
            xs,
            groups,
            swiglu_mode=2,
            weight_dtype=FP4_ATTR,
            smooth_scale=torch.ones((4, 64)),
        )
        self.assertEqual(tuple(y.shape), (17, 64))
        self.assertEqual(tuple(scale.shape), (17, 1, 2))

    def test_missing_k_axis_is_rejected(self):
        x, weight, _, xs, groups = self.inputs()
        with self.assertRaisesRegex(RuntimeError, "ceil"):
            self.meta(
                x,
                weight,
                [torch.empty((4, 3, 128, 2))],
                xs,
                groups,
                swiglu_mode=2,
                weight_dtype=FP4_ATTR,
            )

    def test_fake_tensor_a8w4(self):
        from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

        with FakeTensorMode():
            for n in (128, 384):
                for nk in (False,):
                    for view in (True,):
                        y, scale = self.meta(
                            *self.inputs(n, nk, view),
                            swiglu_mode=2,
                            weight_dtype=FP4_ATTR,
                            smooth_scale=torch.ones((4, n // 2)),
                        )
                        self.assertIsInstance(y, FakeTensor)
                        self.assertIsInstance(scale, FakeTensor)
                        self.assertEqual(tuple(y.shape), (17, n // 2))

    def test_old_meta_and_defaults_are_unchanged(self):
        x, _, scales, xs, groups = self.inputs()
        weight = [torch.empty((4, 128, 128), dtype=torch.float8_e4m3fn)]
        # A placeholder smooth was not checked by old Meta; do not tighten it.
        y, scale = self.meta(
            x, weight, scales, xs, groups, swiglu_mode=2, smooth_scale=torch.empty(0)
        )
        self.assertEqual(tuple(y.shape), (17, 64))
        self.assertEqual(tuple(scale.shape), (17, 1, 2))
        with self.assertRaisesRegex(ValueError, "requires swiglu_mode=2"):
            self.meta(x, weight, scales, xs, groups)
        schema = torch._C.parse_schema(self.bridge._op_builder.schema())
        defaults = {arg.name: arg.default_value for arg in schema.arguments}
        self.assertIsNone(defaults["swiglu_mode"])
        self.assertEqual(defaults["dequant_mode"], 2)
        self.assertEqual(defaults["dequant_dtype"], 6)
        self.assertEqual(defaults["quant_mode"], 2)

    def test_public_call_forwards_device_inputs_and_attrs(self):
        inputs = self.inputs()
        smooth = torch.ones((4, 64))
        operation = mock.Mock(return_value=("y", "scale"))
        with mock.patch.object(
            torch.ops.cann_ops_transformer,
            "grouped_matmul_swiglu_quant",
            operation,
            create=True,
        ):
            result = self.bridge.grouped_matmul_swiglu_quant(
                *inputs,
                swiglu_mode=2,
                weight_dtype=FP4_ATTR,
                smooth_scale=smooth,
                clamp_limit=3.0,
                glu_alpha=0.5,
                glu_bias=-1.0,
            )
        self.assertEqual(result, ("y", "scale"))
        args, kwargs = operation.call_args
        self.assertIs(args[4], inputs[4])
        self.assertIs(kwargs["smooth_scale"], smooth)
        self.assertEqual(kwargs["weight_dtype"], FP4_ATTR)
        self.assertEqual(kwargs["dequant_dtype"], 6)
        self.assertEqual(kwargs["clamp_limit"], 3.0)
        self.assertEqual(kwargs["glu_alpha"], 0.5)
        self.assertEqual(kwargs["glu_bias"], -1.0)

    def test_compiled_cpp_route(self):
        text = (EXTENSION / "csrc/grouped_matmul_swiglu_quant.cpp").read_text(
            encoding="utf-8"
        )
        source = text[text.index("namespace op_api {") : text.index("PYBIND11_MODULE(")]
        mock_header = Path(__file__).with_name("a8w4_bridge_mock.h")
        main = (
            Path(__file__).with_name("a8w4_bridge_main.cpp").read_text(encoding="utf-8")
        )
        self.compile_and_run(
            f'#include "{mock_header.as_posix()}"\n' + source + "}\n" + main
        )

    def test_compiled_cpp_without_native_fp4_enum(self):
        text = (EXTENSION / "csrc/grouped_matmul_swiglu_quant.cpp").read_text(
            encoding="utf-8"
        )
        source = text[text.index("namespace op_api {") : text.index("PYBIND11_MODULE(")]
        header = (
            Path(__file__).with_name("a8w4_bridge_mock.h").read_text(encoding="utf-8")
        )
        # Remove the native enum spelling from the mock headers as in Torch 2.7.
        header = header.replace("Float4_e2m1fn_x2", "UnavailableNativeFp4")
        main = r"""
int main()
{
    using Type = at::ScalarType;
    for (Type storage : {Type::Byte, Type::Char}) {
        const at::Tensor x({1, 64}, storage);
        require(!op_api::IsNativeFp4Type(storage));
        require(!op_api::IsFp4Input(x, std::nullopt));
        for (int64_t dtype : {296L, 297L}) {
            require(op_api::IsFp4Input(x, dtype));
            require(op_api::GetFp4AclDtype(x, "x", dtype) ==
                    (dtype == 296 ? ACL_FLOAT4_E2M1 : ACL_FLOAT4_E1M2));
        }
    }
    require(!op_api::IsNativeFp4Type(Type::Float8_e4m3fn));
    require(!op_api::IsFp4Input(at::Tensor({1, 128}, Type::Float8_e4m3fn), std::nullopt));
}
"""
        self.compile_and_run(header + source + "}\n" + main)

    def test_real_packed_shape_converter(self):
        header = (
            ROOT / "torch_extension/cann_ops_transformer/common/aclnn_common.h"
        ).read_text(encoding="utf-8")
        start = header.index("inline void CollectB4ShapeInfo(")
        helper = header[start : header.index("enum QuantMode", start)]
        mock_header = Path(__file__).with_name("a8w4_bridge_mock.h")
        source = f'#include "{mock_header.as_posix()}"\n' + helper + "\nint main() {\n"
        for n in (128, 384):
            for dtype in (torch.uint8, torch.float4_e2m1fn_x2):
                for shape in ((4, 128, n), (4, n, 128)):
                    packed = torch.empty((*shape[:-1], shape[-1] // 2), dtype=dtype)
                    logical = torch.empty(shape, device="meta")
                    self.assertEqual(packed.element_size(), 1)
                    self.assertEqual(
                        packed.untyped_storage().nbytes() * 2, logical.numel()
                    )
                    for value, expected in (
                        (packed, logical),
                        (packed.transpose(1, 2), logical.transpose(1, 2)),
                    ):
                        dims = ",".join(map(str, value.shape))
                        strides = ",".join(map(str, value.stride()))
                        expected_dims = ",".join(map(str, expected.shape))
                        expected_strides = ",".join(map(str, expected.stride()))
                        source += (
                            "{ at::Tensor tensor({"
                            + dims
                            + "}, at::ScalarType::Byte);\n"
                            "c10::SmallVector<int64_t, MAX_DIM_NUM> dims{"
                            + dims
                            + "}, strides{"
                            + strides
                            + "};\n"
                            "CollectB4ShapeInfo(tensor, strides, dims);\n"
                            "require(dims == std::vector<int64_t>{"
                            + expected_dims
                            + "});\n"
                            "require(strides == std::vector<int64_t>{"
                            + expected_strides
                            + "}); }\n"
                        )
        self.compile_and_run(source + "}\n")

    def compile_and_run(self, source):
        compiler = (
            os.environ.get("GMMSQ_TEST_CXX")
            or shutil.which("c++")
            or shutil.which("g++")
        )
        if not compiler:
            self.skipTest("Set GMMSQ_TEST_CXX to a C++17 compiler")
        with tempfile.TemporaryDirectory(prefix="gmmsq-extension-") as directory:
            path = Path(directory)
            (path / "test.cpp").write_text(source, encoding="utf-8")
            command = [compiler]
            result = subprocess.run(
                command
                + ["-std=c++17", str(path / "test.cpp"), "-o", str(path / "test.exe")],
                capture_output=True,
                text=True,
                errors="replace",
            )
            self.assertEqual(result.returncode, 0, result.stderr[-12000:])
            subprocess.run([str(path / "test.exe")], check=True)


class TestHif4Bridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bridge, meta = load_bridge()
        cls.meta = staticmethod(meta)

    def inputs(self, dual=False, q=2):
        k, n, m, e = q * 64, 384, 7, 2
        w = torch.empty((e, n, k // 2), dtype=torch.uint8).transpose(1, 2)
        ws = torch.empty((e, n, q, 1), dtype=torch.int32).transpose(1, 2)
        x = torch.empty(
            (m, k // 2 if dual else k),
            dtype=torch.uint8 if dual else torch.float8_e4m3fn,
        )
        xs = torch.empty(
            (m, q, 1 if dual else 2), dtype=torch.int32 if dual else torch.uint8
        )
        return (x, [w], [ws], xs, torch.empty(e, dtype=torch.int64))

    def attrs(self, dual=False):
        return dict(
            swiglu_mode=2,
            quant_mode=3 if dual else 2,
            x_dtype=298 if dual else None,
            weight_dtype=298,
        )

    def test_output_storage_and_q1_transpose(self):
        for dual in (False, True):
            for q in (1, 2):
                y, scale = self.meta(*self.inputs(dual, q), **self.attrs(dual))
                self.assertEqual(y.shape, (7, 96 if dual else 192))
                self.assertEqual(y.dtype, torch.uint8 if dual else torch.float8_e4m3fn)
                self.assertEqual(scale.shape, (7, 3, 1 if dual else 2))
                self.assertEqual(scale.element_size(), 4 if dual else 1)

    def test_explicit_ids_and_output(self):
        for offset in (0, 256):
            attrs = self.attrs(True)
            attrs.update(
                x_dtype=42 + offset,
                weight_dtype=42 + offset,
                x_scale_dtype=43 + offset,
                weight_scale_dtype=43 + offset,
                quant_dtype=42 + offset,
            )
            self.meta(*self.inputs(True), **attrs)

    def test_wrong_output_dtype_rejected_and_scenario_attrs_delegated(self):
        for dual in (False, True):
            attrs = self.attrs(dual)
            attrs["quant_dtype"] = 36 if dual else 42
            with (
                self.subTest(dual=dual, key="quant_dtype"),
                self.assertRaises(TypeError),
            ):
                self.meta(*self.inputs(dual), **attrs)
            # quant_mode and scale_alg constraints are owned by ACLNN.
            attrs = self.attrs(dual)
            attrs.update(quant_mode=2 if dual else 3, scale_alg=1)
            y, scale = self.meta(*self.inputs(dual), **attrs)
            self.assertEqual(y.shape, (7, 96 if dual else 192))
            self.assertEqual(scale.shape, (7, 3, 1 if dual else 2))

    def test_reject_invalid_storage_dtypes(self):
        args = list(self.inputs(True))
        args[2] = [args[2][0].to(torch.uint8)]
        with self.assertRaises(TypeError):
            self.meta(*args, **self.attrs(True))
        args = list(self.inputs(True))
        args[1] = [args[1][0].to(torch.int8)]
        with self.assertRaises(TypeError):
            self.meta(*args, **self.attrs(True))
        args = list(self.inputs(True))
        args[3] = args[3].to(torch.uint8)
        with self.assertRaises(TypeError):
            self.meta(*args, **self.attrs(True))

    def test_public_scale_defaults_preserve_payload(self):
        for dual in (False, True):
            args = self.inputs(dual)
            operation = mock.Mock(return_value=("y", "s"))
            with mock.patch.object(
                torch.ops.cann_ops_transformer,
                "grouped_matmul_swiglu_quant",
                operation,
                create=True,
            ):
                self.bridge.grouped_matmul_swiglu_quant(*args, **self.attrs(dual))
            positional, attrs = operation.call_args
            self.assertIs(positional[2][0], args[2][0])
            self.assertIs(positional[3], args[3])
            self.assertEqual(attrs["weight_scale_dtype"], 299)
            self.assertEqual(attrs["x_scale_dtype"], 299 if dual else 293)

    def test_missing_optional_sdk_dtype_import(self):
        # Import stays usable when this optional output dtype is unavailable.
        args = self.inputs(False)
        with mock.patch.object(torch, "float8_e4m3fn", create=True):
            del torch.float8_e4m3fn
            bridge, meta = load_bridge()
            # Mixed HIF4 outputs float8_e4m3fn and needs the SDK dtype.
            with self.assertRaisesRegex(RuntimeError, "SDK"):
                meta(*args, **self.attrs(False))

    def test_invalid_n_for_packed_output_allocation(self):
        for dual in (False, True):
            args = list(self.inputs(dual))
            args[2] = [torch.empty((2, 130, 2, 1), dtype=torch.int32).transpose(1, 2)]
            if dual:
                with self.assertRaisesRegex(ValueError, "logical N"):
                    self.meta(*args, **self.attrs(dual))
            else:
                y, scale = self.meta(*args, **self.attrs(dual))
                self.assertEqual(y.shape, (7, 65))
                self.assertEqual(scale.shape, (7, 2, 2))

    def test_minimum_k_and_clamp_forwarding(self):
        for dual, k in ((False, 32), (True, 4)):
            args = list(self.inputs(dual, q=1))
            args[0] = torch.empty(
                (7, k // 2 if dual else k),
                dtype=torch.uint8 if dual else torch.float8_e4m3fn,
            )
            args[1] = [torch.empty((2, 384, k // 2), dtype=torch.uint8).transpose(1, 2)]
            self.meta(
                *args, **self.attrs(dual), clamp_limit=3.0, glu_alpha=0.5, glu_bias=-1.0
            )
            operation = mock.Mock(return_value=("y", "s"))
            with mock.patch.object(
                torch.ops.cann_ops_transformer,
                "grouped_matmul_swiglu_quant",
                operation,
                create=True,
            ):
                self.bridge.grouped_matmul_swiglu_quant(
                    *args,
                    **self.attrs(dual),
                    clamp_limit=3.0,
                    glu_alpha=0.5,
                    glu_bias=-1.0,
                )
            attrs = operation.call_args.kwargs
            self.assertEqual(
                (
                    attrs["swiglu_mode"],
                    attrs["clamp_limit"],
                    attrs["glu_alpha"],
                    attrs["glu_bias"],
                ),
                (2, 3.0, 0.5, -1.0),
            )


if __name__ == "__main__":
    unittest.main()
