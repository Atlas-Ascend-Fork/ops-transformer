# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""TTK L2 regressions. Device tests require QUANT_MLA_PROLOG_ARCH92_DEVICE."""

import ast
import csv
import importlib.util
import operator
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch


ASSETS = Path(__file__).with_name("assets")
PUBLIC = "torch.ops.cann_ops_transformer.quant_mla_prolog"
MODES = ((1, 0), (2, 0), (1, 1), (1, 2), (2, 3))


def _load():
    definition = importlib.util.spec_from_file_location(
        "quant_mla_test_hooks", ASSETS / "spec.py"
    )
    module = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    return module


def _tensors(weight, mode, tokens=4):
    generator = torch.Generator().manual_seed(42)

    def random(*shape):
        return torch.randn(*shape, generator=generator)

    sizes = ((tokens, 1024), (640, 1024), (384, 640), (576, 1024))
    if weight == 1:
        front = [random(*shape).to(torch.float8_e4m3fn) for shape in sizes]
        scales = [
            torch.full((tokens, 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        ]
        for rows, k in sizes[1:]:
            codes = torch.randint(
                120, 129, (rows, k // 64, 2), generator=generator, dtype=torch.uint8
            )
            scales.append(codes.view(torch.float8_e8m0fnu))
    elif weight == 3:
        front = [
            torch.randint(256, (rows, k // 2), generator=generator, dtype=torch.uint8)
            for rows, k in sizes
        ]
        # Each FP32 carrier holds one scale word per 64 logical elements.
        shapes = [(tokens, 16)] + [(rows, k // 128, 2) for rows, k in sizes[1:]]
        scales = [
            torch.full(shape, 192, dtype=torch.int32).view(torch.float32)
            for shape in shapes
        ]
    else:
        front = [
            torch.randint(8, 48, shape, generator=generator, dtype=torch.uint8)
            for shape in sizes
        ]
        scales = [torch.tensor([0.5])] + [random(1, rows) for rows, _ in sizes[1:]]
    width = 656 if mode == 1 else 576
    dtype = (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e4m3fn, torch.uint8)[
        mode
    ]
    cache = torch.zeros((2, 16, 1, width), dtype=dtype)
    index = torch.tensor([31, -1, 1, 17], dtype=torch.int64)[:tokens]
    args = [
        *front,
        random(2, 128, 512).bfloat16(),
        *scales,
        random(640),
        random(512),
        cache,
        index,
    ]
    kwargs = dict(
        w_qr_quant_mode=weight,
        qkv_quant_mode=mode,
        return_qr=True,
        cache_mode=0 if mode == 1 else 1,
        rope_mode=1,
        norm_eps=1.0e-5,
        rope_sin=random(tokens, 64).bfloat16(),
        rope_cos=random(tokens, 64).bfloat16(),
        quant_scale_kv=torch.tensor([-0.125]) if mode >= 2 else None,
    )
    return args, kwargs


def _range_case(mode, tokens):
    # One nonzero product per dot makes both projection and RMS exact.
    # QA and KV are 2**100, so a direct FP32 sum of squares overflows.
    matrices = [
        torch.zeros(t, k)
        for t, k in ((tokens, 1024), (640, 1024), (256, 640), (512, 1024))
    ]
    wkb = torch.zeros(1, 256, 512, dtype=torch.bfloat16)
    gamma = torch.ones(640)
    if mode == 2:
        for matrix in matrices:
            matrix[:, 0] = 1.0
        front = [matrix.to(torch.float8_e4m3fn) for matrix in matrices]
        scales = [torch.full((tokens, 32), 227, dtype=torch.uint8)]
        scales += [
            torch.full((t, k // 64, 2), 127, dtype=torch.uint8)
            for t, k in (w.shape for w in front[1:])
        ]
        scales = [s.view(torch.float8_e8m0fnu) for s in scales]
        wkb[0, 0, :2] = torch.tensor([2.0**-119, 2.0**-122])
    else:
        front = [matrix.byte() for matrix in matrices]
        for matrix in front:
            matrix[:, 0] = 0x08  # HiF8 1.0
        scales = [torch.tensor([2.0**100])] + [torch.ones(1, len(w)) for w in front[1:]]
        gamma.fill_(2.0**-119)
        wkb[0, 0, 0] = 1.0
    cache = torch.zeros(1, 16, 1, 512, dtype=front[0].dtype)
    return [*front, wkb, *scales, gamma, torch.ones(512), cache, torch.arange(tokens)]


def _tiny_rope_case():
    args, kw = _tensors(2, 3)
    for matrix in args[:4]:
        matrix.zero_()
        matrix[:, 0] = 0x08
    args[4].zero_()
    for value in args[5:11]:
        value.fill_(1.0)
    kw["norm_eps"] = 1.0e-8
    kw["rope_sin"].zero_()
    kw["rope_cos"].zero_()
    # With a normal scale of 2**-126 the second, subnormal numerator
    # still encodes 0.5. Flushing it before Div loses a nonzero code.
    kw["rope_cos"][:, :2] = torch.tensor([2.0**-111, 2.0**-127])
    return args, kw


class QuantL2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plugin = _load()
        cls.spec = cls.plugin.QuantMlaPrologTorchSpec
        import quant_l2_reference
        import quant_l2_views

        cls.ref = quant_l2_reference
        cls.views = quant_l2_views
        cls.legacy = cls.ref.adapter._transport().reference()

    def assert_slots(self, actual, expected):
        self.assertEqual(len(actual), 7)
        self.assertEqual(len(expected), 7)
        for a, b in zip(actual, expected):
            left, right = getattr(a, "codes", a), getattr(b, "codes", b)
            # Reordering a BLAS reduction can change the last FP64 bits.
            eps = 1.0e-10 if left.dtype == torch.float64 else 0.0
            torch.testing.assert_close(left, right, rtol=eps, atol=eps, equal_nan=True)

    def test_public_contract(self):
        self.assertEqual(self.plugin.__spec__, {PUBLIC: "QuantMlaPrologTargetSpec"})
        self.assertTrue(issubclass(self.plugin.QuantMlaPrologTargetSpec, self.spec))
        self.assertFalse(hasattr(self.spec, "compare"))
        for dtype in ("bfloat16", "float32"):
            self.assertEqual(
                self.spec.tolerance[dtype], {"standard": "cross_check", "level": "L2"}
            )
        self._check_suites(ASSETS, (("", 82), ("_redline", 25)))

    def test_arch92_case_contract(self):
        # Extended L2 suites can be supplied separately from the plugin.
        directory = os.environ.get("QUANT_MLA_PROLOG_ARCH92_CASE_DIR")
        if not directory and not any(ASSETS.glob("quant_mla_prolog_arch92_*.csv")):
            self.skipTest(
                "set QUANT_MLA_PROLOG_ARCH92_CASE_DIR to check the three external suites"
            )
        self._check_suites(
            Path(directory) if directory else ASSETS,
            (
                ("_arch92_cases", 307),
                ("_arch92_stride", 293),
                ("_arch92_features", 370),
            ),
        )

    def _check_suites(self, root, suites):
        unique = set()
        for suffix, count in suites:
            with (root / f"quant_mla_prolog{suffix}.csv").open(
                encoding="utf-8-sig"
            ) as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), count)
            hif4_modes = []
            for row in rows:
                self.assertEqual(row["api_name"], PUBLIC)
                self.assertEqual(row["inplace_input_indexes"], "(11,)")
                self.assertFalse(row["golden_api"])
                shapes, formats, types, attrs = (
                    ast.literal_eval(row[k])
                    for k in (
                        "tensor_view_shapes",
                        "tensor_formats",
                        "tensor_dtypes",
                        "attributes",
                    )
                )
                weight, mode = attrs["w_qr_quant_mode"], attrs["qkv_quant_mode"]
                self.assertEqual(len(shapes), 16)
                self.assertEqual(formats[11], "ND")
                if weight == 3:
                    self.assertEqual(suffix, "_redline")
                    self.assertEqual(row["is_enabled"], "TRUE")
                    hif4_modes.append(mode)
                    self._check_hif4_redline(shapes, formats, types, attrs)
                else:
                    self.assertNotIn("weight_format", attrs)
                    self.assertIn((weight, mode), MODES)
                    self.assertEqual(
                        types[0], "hifloat8" if weight == 2 else "float8_e4m3fn"
                    )
                self.assertEqual(shapes[13], (1,) if mode >= 2 else None)
                if mode >= 2:
                    self.assertEqual(types[13], "float32")
                if suffix == "_arch92_stride":
                    stride = ast.literal_eval(row["tensor_view_strides"])[11]
                    self.assertGreater(stride[0], shapes[11][1] * shapes[11][3])
                unique.add(row["testcase_name"])
            if suffix == "_redline":
                self.assertCountEqual(hif4_modes, [0, 0, 2, 2, 2, 2])
        self.assertEqual(len(unique), sum(count for _, count in suites))

    def _check_hif4_redline(self, shapes, formats, types, attrs):
        mode = attrs["qkv_quant_mode"]
        self.assertIn(mode, (0, 2))
        self.assertEqual(types[:4], ("hifloat4",) * 4)
        self.assertEqual(types[5:9], ("hifloat4_scale",) * 4)
        self.assertEqual(types[11], "bfloat16" if mode == 0 else "float8_e4m3fn")
        tokens, dim = shapes[0]
        self.assertEqual(shapes[5], (tokens, dim // 64))
        self.assertEqual(shapes[12], (tokens,))
        blocks, block_size, _, width = shapes[11]
        self.assertGreaterEqual(blocks * block_size, tokens)
        layout = formats[1]
        self.assertIn(layout, ("ND", "FRACTAL_NZ"))
        nd = layout == "ND"
        rank = shapes[9][0]
        heads, dn, kv = shapes[4]
        dr = width - kv
        weights = ((rank, dim), (heads * (dn + dr), rank), (width, dim))
        for slot, (out, k) in enumerate(weights, 1):
            self.assertEqual(formats[slot], layout)
            self.assertEqual(formats[slot + 5], layout)
            self.assertEqual(shapes[slot], (out, k) if nd else (k, out))
            scale = (out, k // 128, 2) if nd else (k // 128, out, 2)
            self.assertEqual(shapes[slot + 5], scale)
        rope = (tokens, dr) if attrs["rope_mode"] else None
        self.assertEqual(shapes[14:], (rope, rope))

    def test_e8m0_decode_without_left_shift(self):
        # Cover all exponent bytes, including the subnormal zero code and NaN.
        codes = torch.arange(256, dtype=torch.uint8).reshape(8, 32)
        scales = codes.view(torch.float8_e8m0fnu)
        qr = torch.ones(8, 1024).to(torch.float8_e4m3fn)
        empty = torch.empty(0)
        with patch.object(
            torch.Tensor,
            "__lshift__",
            side_effect=AssertionError("unsupported LeftShifts"),
        ):
            _, _, decoded, actual = self.views.numeric_query(
                empty, empty, qr, scales, 0, 1, None
            )
        expected = scales.float()
        # PyTorch can choose a different NaN payload. Keep the plugin's original quiet NaN.
        expected.view(torch.int32)[-1, -1] = 0x7FC00000
        self.assertTrue(
            torch.equal(actual.view(torch.int32), expected.view(torch.int32))
        )
        torch.testing.assert_close(
            decoded,
            expected.repeat_interleave(32, dim=-1),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )

    def test_reference_and_projections(self):
        # The original CPU model supplies physical outputs and updates the cache.
        # Eager and graph must recover them without using the L2 reference.
        for weight, mode in (*MODES, (3, 0), (3, 2)):
            with self.subTest(weight=weight, mode=mode):
                args, kw = _tensors(weight, mode)
                peer = self.spec.third_party["torch"](*args, **kw)
                original = args[11].clone()
                result = self.legacy.quant_mla_prolog_golden(*args, **kw)
                actual = self.spec.eager_outputs(
                    result, [*args, weight, mode], kw, [*args[:11], original], {}
                )
                self.assert_slots(actual, peer)
                rows = self.legacy.cache_to_logical(args[11], kw["cache_mode"])
                rows = rows.view(torch.uint8).flatten(0, 1)
                valid = args[12] >= 0
                written = args[12][valid]
                if weight == 2:
                    self.assertTrue(torch.equal(actual[2].codes, result[2]))
                if mode == 3:
                    self.assertTrue(torch.equal(actual[0].codes, result[0]))
                    codes = torch.cat((actual[4].codes, actual[5].codes), dim=-1)
                    self.assertTrue(torch.equal(codes[valid], rows[written, 0]))
                for cache in actual[4:6]:
                    self.assertFalse(getattr(cache, "codes", cache)[~valid].any())
                # Check untouched rows without adding an L2 output.
                rows[written] = 0
                self.assertFalse(rows.any())
                args[11] = original
                graph = self.views.run_views(
                    self.legacy.quant_mla_prolog_golden,
                    *args,
                    storage_size=original.untyped_storage().nbytes(),
                    offset=0,
                    table=self.views.qr_decode_table(weight, "cpu", kw["return_qr"]),
                    **kw,
                )
                self.assert_slots(graph, actual)
                self.assertFalse(original.view(torch.uint8).any())

    @unittest.skipUnless(importlib.util.find_spec("ttk"), "requires ops-test-kit")
    def test_stock_ttk_eager_collection(self):
        from ttk.core_modules.common.backend.cpu_torch_backend import CpuTorchBackend
        from ttk.core_modules.common.plugin import SpecResolver
        from ttk.core_modules.common.profiler.base import DisabledProfiler
        from ttk.core_modules.framework_api.torch import TorchAdapter

        paths = [str(ASSETS.resolve())]
        preprocess = SpecResolver(PUBLIC, "e2e", paths).resolve_npu_preprocess()
        switches = SimpleNamespace(plugin_path=paths, eager_enabled=False)
        adapter, backend = TorchAdapter(), CpuTorchBackend()
        args, opts = _tensors(2, 0)
        args.extend([opts.pop("w_qr_quant_mode"), opts.pop("qkv_quant_mode")])
        return_qr = importlib.util.find_spec("en_dtypes") is not None
        opts.update(cache_mode=0, return_qr=return_qr)
        storage = torch.zeros(35 * 576, dtype=torch.bfloat16)
        original = storage.as_strided((2, 16, 1, 576), (17 * 576, 576, 576, 1), 576)
        args[11] = original
        with (
            patch(
                "ttk.core_modules.framework_api.adapter.get_adapter",
                return_value=adapter,
            ),
            patch("ttk.core_modules.framework_api.torch.api_loader.ensure_registered"),
            patch("ttk.switches.get_global_storage", return_value=switches),
            patch.dict(sys.modules, {"torch_npu": SimpleNamespace()}),
        ):
            preprocess(*args, weight_format="ND", **opts)
            self.assertIs(adapter.eager_rounds.__func__, TorchAdapter.eager_rounds)
            switches.eager_enabled = True
            preprocess(*args, weight_format="ND", **opts)
            installed = adapter.eager_rounds
            preprocess(*args, weight_format="ND", **opts)
            self.assertEqual(adapter.eager_rounds, installed)

        def execute(*values, **kwargs):
            cache = values[11]
            self.assertFalse(cache.any())
            self.assertEqual(cache.storage_offset(), original.storage_offset())
            self.assertEqual(cache.stride(), original.stride())
            cache[0, 1].fill_(next(payload))
            return (
                torch.ones(4, 2, 576, dtype=torch.bfloat16),
                torch.empty(0),
                torch.zeros((4, 640) if return_qr else (0,), dtype=torch.uint8),
                torch.ones(1) if return_qr else torch.empty(0),
            )

        ctx = SimpleNamespace(
            resolved=execute,
            switches=switches,
            backend=backend,
            deterministic_level=0,
            warmup_count=0,
            run_count=2,
            dev_id=0,
            is_tensor_method=False,
        )
        for level, declared, inferred in (
            (0, (11,), ()),
            (1, (11,), ()),
            (0, (), ()),
            (1, (), (11,)),
        ):
            args[11] = original
            ctx.deterministic_level = level
            payload = iter((1.0, 2.0))
            with (
                patch.object(backend, "to_numpy", wraps=backend.to_numpy) as convert,
                patch.object(adapter, "mutable_slots", return_value=(inferred, ())),
            ):
                views, host, hashes = adapter.eager_rounds(
                    ctx,
                    api_name=PUBLIC,
                    args=args,
                    kwargs=opts,
                    inplace_input_indexes=declared,
                    mutable_loader=backend.prepare_mutable_rounds(
                        args, opts, set(declared or inferred), 2
                    ),
                    profiler=DisabledProfiler(),
                    backward_mode=False,
                )
            self.assertEqual(len(views), 7)
            self.assertEqual(len(host), 7)
            if return_qr:
                self.assertEqual(host[2].dtype.name, "hifloat8")
            self.assertTrue((host[4][2] == 2.0).all())
            self.assertFalse(storage.any())
            if level:
                # Only the raw Cache differs across rounds. It must participate in MD5.
                self.assertEqual(len(hashes), 2)
                self.assertNotEqual(hashes[0], hashes[1])
            else:
                self.assertFalse(hashes)
                self.assertFalse(
                    any(c.args[0] is args[11] for c in convert.call_args_list)
                )

    def test_blockwise_global_scales(self):
        for weight, mode in MODES:
            args, kw = _tensors(weight, mode)
            # Exact powers of two isolate scale propagation from CPU GEMM
            # reduction order when a different token count selects another BLAS kernel.
            if weight == 1:
                for k in range(4):
                    args[k] = args[k].float().sign().to(torch.float8_e4m3fn)
                args[4] = args[4].sign()
                for k in range(5, 9):
                    args[k].view(torch.uint8).fill_(127)
            for hook in (self.spec.golden, self.spec.third_party["torch"]):
                with self.subTest(weight=weight, mode=mode, hook=hook.__name__):
                    expected = hook(*args, **kw)
                    with patch.object(self.ref, "_CHUNK_ELEMENTS", 2304):
                        actual = hook(*args, **kw)
                    self.assert_slots(actual, expected)

    def test_nz_and_empty(self):
        for weight, mode in MODES:
            for tokens in (0, 4):
                args, kw = _tensors(weight, mode, tokens)
                kw["return_qr"] = tokens == 0
                nz = list(args)
                for slot in (1, 2, 3):
                    nz[slot] = nz[slot].T.contiguous()
                    if weight == 1:
                        nz[slot + 5] = nz[slot + 5].transpose(0, 1).contiguous()
                for hook in (self.spec.golden, self.spec.third_party["torch"]):
                    self.assert_slots(hook(*nz, **kw), hook(*args, **kw))

    def test_hif4_packed_weights_and_cache(self):
        for mode in (0, 2):
            for tokens in (0, 4):
                with self.subTest(mode=mode, tokens=tokens):
                    args, kw = _tensors(3, mode, tokens)
                    kw.update(cache_mode=0, return_qr=tokens == 0)
                    self.spec.customize_inputs(*args, **kw)
                    nz = list(args)
                    for slot in (1, 2, 3):
                        nz[slot] = self.legacy.hif4_ko_bytes(args[slot])
                        nz[slot + 5] = args[slot + 5].transpose(0, 1).contiguous()
                    for hook in (self.spec.golden, self.spec.third_party["torch"]):
                        expected = hook(*args, **kw, weight_format="ND")
                        self.assert_slots(
                            hook(*nz, **kw, weight_format="FRACTAL_NZ"), expected
                        )

    def test_hif4_graph_with_gapped_fp8_cache(self):
        args, kw = _tensors(3, 2)
        expected = self.spec.third_party["torch"](*args, **kw)
        # The CPU model writes packed PA_NZ pages into a contiguous shadow.
        result = self.legacy.quant_mla_prolog_golden(*args, **kw)
        backing = args[11].new_zeros((5, *args[11].shape[1:]))
        cache = backing[1::2]

        def op(*values, **options):
            target = values[11]
            self.assertEqual(target.stride(), cache.stride())
            self.assertEqual(target.storage_offset(), cache.storage_offset())
            target.view(torch.uint8).copy_(args[11].view(torch.uint8))
            return result

        with patch.dict(
            sys.modules,
            {"cann_ops_transformer.ops": SimpleNamespace(quant_mla_prolog=op)},
        ):
            graph = self.spec.torch_graph(
                *args[1:5],
                *args[6:11],
                kv_cache=cache,
                weight_format="ND",
                w_qr_quant_mode=3,
                qkv_quant_mode=2,
                cache_mode=1,
                return_qr=True,
            )
        self.assertIsNotNone(graph.qr_table)
        self.assertEqual(graph.cache_storage.data_ptr(), backing.data_ptr())
        actual = graph(
            args[0],
            args[5],
            cache,
            args[12],
            kw["quant_scale_kv"],
            kw["rope_sin"],
            kw["rope_cos"],
        )
        self.assert_slots(actual, expected)
        self.assertFalse(backing.view(torch.uint8).any())

    def test_hif4_qr_scale_is_a_bit_pattern(self):
        # Signalling NaNs are valid packed scale words. Never cast them as FP32 numbers.
        data = torch.arange(256, dtype=torch.uint8).view(1, -1)
        scales = torch.full((1, 8), 0x7F8000C0, dtype=torch.int32).view(torch.float32)
        expected = self.legacy.dequantize_hif4_cpu(data, scales)
        masks = self.views.qr_decode_table(3, "cpu", True)
        actual = self.views._decode_hif4_qr(data, scales, masks)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_hif4_front_parts_no_candidate(self):
        parts = self.legacy._hif4_front_parts
        self.assertEqual(parts(4, 1024, 65, False), 1)
        self.assertEqual(parts(4, 1025, 576, True, kva=True), 1)

    def test_hif4_mix64_dispatch(self):
        ref = sys.modules[self.legacy.quant_mla_prolog_golden.__module__]
        mix = self.plugin.QuantMlaPrologArch92Mix64Spec
        args, kw = _tensors(3, 0)
        kw["weight_format"] = "ND"
        with patch.object(ref, "_hif4_projection", wraps=ref._hif4_projection) as dot:
            mix.third_party["torch"](*args, **kw)
            # Arch92 MIX64: QA, KVA and QB split counts and panel widths.
            self.assertEqual(
                [c.args[2:] for c in dot.call_args_list], [(16, 256), (8, 64), (1, 128)]
            )

    @unittest.skipUnless(importlib.util.find_spec("ttk"), "requires ops-test-kit")
    def test_mx_qb_xpu_dispatch(self):
        config = SimpleNamespace(
            short_soc_version="Ascend960", dev_plat="Ascend960DT", core_limit=None
        )
        info = dict(cube_core_cnt=64, vector_core_cnt=128)
        with (
            patch.object(torch, "npu", create=True) as npu,
            patch("ttk.switches.get_global_storage", return_value=config),
            patch("ttk.core_modules.common.device.get_npu_hw_info", return_value=info),
        ):
            npu.is_initialized.return_value = False
            target = self.plugin._target_spec()
            self.assertIs(target, self.plugin.QuantMlaPrologArch92Mix64Spec)
            with patch.object(self.plugin, "_reference") as call:
                target.golden()
                call.assert_called_once_with((), {"_mx_qb_cores": 64}, high=True)
            npu.is_initialized.return_value = True
            npu.get_device_properties.return_value = SimpleNamespace(
                cube_core_num=64, vector_core_num=128
            )
            npu.get_stream_limit.return_value = dict(
                cube_core_num=64, vector_core_num=48
            )
            self.assertIs(self.plugin._target_spec(), self.spec)
            npu.get_stream_limit.return_value["vector_core_num"] = 128
            self.assertIs(self.plugin._target_spec(), target)
            config.core_limit = (48, None)
            self.assertIs(self.plugin._target_spec(), self.spec)
            config.core_limit = None
            config.short_soc_version = "Ascend950"
            self.assertIs(self.plugin._target_spec(), self.spec)

    def test_offline_arch92_target(self):
        config = SimpleNamespace(
            short_soc_version="cpu", dev_plat="Ascend960DT", core_limit=None
        )
        mix = self.plugin.QuantMlaPrologArch92Mix64Spec
        with (
            patch("ttk.switches.get_global_storage", return_value=config),
            patch("ttk.core_modules.common.device.get_npu_hw_info") as info,
        ):
            info.return_value = dict(cube_core_cnt=64, vector_core_cnt=128)
            self.assertIs(self.plugin._target_spec(), mix)
            config.core_limit = (32, 64)
            self.assertIs(self.plugin._target_spec(), self.spec)
            info.side_effect = FileNotFoundError
            config.core_limit = None
            self.assertIs(self.plugin._target_spec(), self.spec)
            config.core_limit = (64, 64)
            self.assertIs(self.plugin._target_spec(), mix)
            config.dev_plat = "AUTO"
            self.assertIs(self.plugin._target_spec(), self.spec)

        args, kw = _tensors(2, 3)
        args[5].fill_(torch.finfo(torch.float32).tiny)
        args[6].fill_(1.0e-6)
        online = mix.golden(*args, **kw, short_soc_version="dav-9201")
        self.assert_slots(mix.golden(*args, **kw, short_soc_version="cpu"), online)
        self.assert_slots(mix.golden(*args, **kw), online)

    def test_mx_nd_kv_split(self):
        parts = self.ref._mx_kv_parts
        self.assertEqual(parts(128, 4, (7168, 1536, 128, 64), nz=False), 7)
        self.assertEqual(parts(128, 16, (6144, 2048, 192, 64), nz=False), 3)
        self.assertEqual(parts(1024, 4, (7168, 1536, 128, 64), nz=False), 0)
        self.assertEqual(parts(128, 4, (4096, 640, 128, 64), nz=False), 0)
        for tokens, a, b in ((4, 7, 6), (64, 7, 6), (256, 7, 3), (512, 4, 4)):
            self.assertEqual(parts(tokens, 128, (7168, 1536, 128, 64), nz=False), a)
            self.assertEqual(parts(tokens, 128, (6144, 2048, 192, 64), nz=False), b)
        self.assertEqual(parts(512, 16, (6144, 2048, 192, 64), nz=False), 3)

    def test_mx_prefill_kv_split(self):
        parts = self.ref._mx_kv_parts
        self.assertEqual(parts(1024, 128, (7168, 1536, 128, 64)), 2)
        self.assertEqual(parts(2048, 128, (6144, 2048, 192, 64)), 1)
        self.assertEqual(parts(2048, 32, (6144, 2048, 192, 64)), 2)
        self.assertEqual(parts(128, 128, (7168, 1536, 128, 64)), 0)
        # Four MX32 dots: 2**25, 1, -2**25, 1. One FP32 accumulator gives 1.
        # With two accumulators both units round away before the halves cancel.
        x = torch.ones(1, 128).to(torch.float8_e4m3fn)
        w = torch.zeros(576, 128)
        w[:, ::32] = torch.tensor([1.0, 1.0, -1.0, 1.0])
        w = w.to(torch.float8_e4m3fn)
        sx = torch.tensor([[152, 127, 152, 127]], dtype=torch.uint8)
        sw = torch.full((576, 2, 2), 127, dtype=torch.uint8)
        args = (x, w, sx, sw, 1, False, None)
        base = self.ref._project(*args, preserve_overflow=True)
        for count, expected in ((1, 1.0), (2, 0.0)):
            out = self.ref._project(*args, preserve_overflow=True, kv_parts=count)
            self.assertTrue(torch.all(out[:, :512] == expected))
            self.assertTrue(torch.equal(out[:, 512:], base[:, 512:]))

    def test_hif8_kv_alignment(self):
        # Two opposite 2**30 products cancel. The adjacent 8192 is below
        # the four-product step, while a separate group contributes 64.
        left = torch.ones(2, 32)
        left[0, [0, 4]] = 32768
        left[1].zero_()
        right = torch.zeros(1, 32)
        right[0, [0, 1, 4, 8, 12]] = torch.tensor(
            [32768.0, 8192.0, -32768.0, 64.0, 16.0]
        )
        # The K32 alignment step is 32, so the separate 16 is also discarded.
        actual = self.ref._hif8_kv_dot(left, right, 1)
        torch.testing.assert_close(actual, torch.tensor([[64.0], [0.0]]))
        right[0, 1], right[0, 16] = 0.0, 8192.0
        self.assertEqual(self.ref._hif8_kv_dot(left, right, 1)[0, 0].item(), 8256.0)

    def test_hif8_kv_schedule(self):
        parts = self.ref._hif8_kv_parts
        for shape, decode, prefill in (
            ((6144, 2048, 192, 64), 6, 3),
            ((7168, 1536, 128, 64), 7, 7),
        ):
            self.assertEqual(parts(2, 128, shape), decode)
            self.assertEqual(parts(1024, 128, shape), prefill)
            self.assertEqual(parts(1024, 8, shape), 2)
            self.assertEqual(parts(0, 128, shape), 0)
        self.assertEqual(parts(2, 128, (4096, 640, 128, 64)), 0)

    def test_mix64_hif8_cache_projection(self):
        parts = self.ref._hif8_cache_parts
        for t, heads, dim, dn, expected in (
            (384, 74, 2304, 128, 3),
            (1155, 32, 4608, 192, 2),
            (8, 8, 2816, 256, 4),
            (3840, 64, 3584, 256, 8),
            (25300, 98, 7168, 256, 8),
            (229376, 16, 6656, 256, 1),
        ):
            self.assertEqual(parts(t, heads, dim, dn), expected)
        args, kw = _tensors(2, 0)
        for i in (1, 2, 3):
            args[i] = args[i].T.contiguous()
        mix = self.plugin.QuantMlaPrologArch92Mix64Spec
        with patch.object(self.ref, "_hif8_kv_dot", wraps=self.ref._hif8_kv_dot) as dot:
            base = self.spec.third_party["torch"](
                *args, short_soc_version="Ascend950", **kw
            )
            self.assert_slots(mix.golden(*args, **kw), self.spec.golden(*args, **kw))
            dot.assert_not_called()
            actual = mix.third_party["torch"](*args, **kw)
            dot.assert_called_once()
            self.assertEqual(len(dot.call_args.args[1]), 512)
            self.assert_slots((*actual[:4], base[4], *actual[5:]), base)

    def test_mix64_hif8_div_flushes_only_subnormal_kv(self):
        args, kw = _tensors(2, 3)
        one = self.legacy._hif8_encode_raw(torch.ones(1)).item()
        for i in (0, 3):
            args[i].zero_()
            args[i][:, 0] = one
        args[5].fill_(1.0)
        args[8].fill_(torch.finfo(torch.float32).tiny)
        args[8][0, 0] *= 0.5
        args[10].fill_(float("inf"))
        mix = self.plugin.QuantMlaPrologArch92Mix64Spec
        a5 = self.spec.third_party["torch"](*args, short_soc_version="Ascend950", **kw)
        peer = mix.third_party["torch"](*args, **kw)
        self.assertTrue(a5[4].codes[0, :2].ne(0).all())
        self.assertEqual(peer[4].codes[0, 0].item(), 0)
        self.assertEqual(peer[4].codes[0, 1], a5[4].codes[0, 1])
        self.assertTrue(torch.equal(mix.golden(*args, **kw)[4].codes, peer[4].codes))

    def test_hif8_qa_schedule(self):
        parts = self.ref._hif8_qa_parts
        a = (7168, 1536, 128, 64)
        b = (6144, 2048, 192, 64)
        for tokens, heads, shape, groups in (
            (32, 128, a, 4),
            (256, 128, a, 2),
            (4, 128, b, 2),
            (256, 128, b, 1),
            (128, 1, b, 1),
            (128, 4, b, 1),
            (1024, 1, a, 1),
            (1024, 128, a, 2),
            (1025, 1, a, 0),
            (0, 1, b, 0),
            (32, 128, (4096, 640, 128, 64), 0),
        ):
            self.assertEqual(parts(tokens, heads, shape), groups)

    def test_hif8_qa_only_on_ordinary_mix64_pass(self):
        args, kw = _tensors(2, 3)
        for idx in (1, 2, 3):
            args[idx] = args[idx].T.contiguous()
        kw.update(cache_mode=0, return_qr=False, short_soc_version="Ascend960")
        mix = self.plugin.QuantMlaPrologArch92Mix64Spec
        base = self.spec.golden(*args, **kw)
        with (
            patch.object(self.ref, "_CHUNK_ELEMENTS", 2304),
            patch.object(self.ref, "_hif8_qa_parts", return_value=2),
            patch.object(self.ref, "_project", wraps=self.ref._project) as project,
        ):
            for entry, expected in (
                (mix.golden, 1),
                (mix.third_party["torch"], 1),
                (self.spec.golden, 0),
                (self.spec.third_party["torch"], 0),
            ):
                project.reset_mock()
                result = entry(*args, **kw)
                uses = [c for c in project.call_args_list if c.kwargs.get("kv_parts")]
                self.assertEqual(len(uses), expected)
                for call in uses:
                    self.assertFalse(call.args[5])
                    self.assertEqual(call.args[1].shape, (640, 1024))
                    self.assertEqual(call.kwargs["kv_parts"], 2)
                if entry is mix.golden:
                    self.assert_slots((base[0], *result[1:]), base)

    def test_mx_qb_split_overflow(self):
        parts = self.ref._mx_qb_parts(4, 768, 1536, 64)
        self.assertEqual(parts, 3)
        self.assertEqual(self.ref._mx_qb_parts(17, 768, 1536, 64), 1)
        # The first two segments overflow with opposite signs only in column 0.
        x = torch.ones(1, 1536).to(torch.float8_e4m3fn)
        w = torch.zeros(3, 1536)
        w[:, 0] = torch.tensor([4.0, 4.0, 1.0])
        w[:2, 512] = torch.tensor([-4.0, 4.0])
        w = w.to(torch.float8_e4m3fn)
        sx = torch.full((1, 48), 127, dtype=torch.uint8)
        sw = torch.full((3, 24, 2), 127, dtype=torch.uint8)
        sw[:2].fill_(254)
        original = self.ref._project(
            x, w, sx, sw, 1, False, None, preserve_overflow=True
        )
        self.assertTrue(torch.isposinf(original[0, 0]))
        actual = self.ref._mx_qb_overflow(x, w, sx, sw, original, parts)
        torch.testing.assert_close(
            actual, torch.tensor([[torch.nan, torch.inf, 1.0]]), equal_nan=True
        )

    def test_arch92_only_changes_requant_target(self):
        args, kw = _tensors(2, 3)
        args[5].fill_(torch.finfo(torch.float32).tiny)
        args[6].fill_(1.0e-6)
        host = self.spec.golden(*args, **kw)
        self.assert_slots(
            self.spec.golden(*args, short_soc_version="Ascend950", **kw), host
        )
        arch = self.spec.golden(*args, short_soc_version="dav-9201", **kw)
        self.assertTrue(arch[0].codes.eq(0).all())
        self.assertTrue(host[0].codes.ne(0).any())
        self.assertTrue(arch[2].codes.eq(0).all())
        self.assertTrue(host[2].codes.ne(0).any())
        for slot in (1, 3, 4, 5, 6):
            a, b = host[slot], arch[slot]
            torch.testing.assert_close(
                getattr(a, "codes", a), getattr(b, "codes", b), rtol=0.0, atol=0.0
            )

    def test_hif8_qr_underflow_keeps_l2_descale(self):
        args, kw = _tensors(2, 0)
        args[9].fill_(2.0**-142)
        high = self.spec.golden(*args, short_soc_version="Ascend960", **kw)
        self.assertGreater(high[3].item(), 0)
        self.assertEqual(high[3].float().item(), 0)
        self.assertTrue(high[2].codes.eq(0).all())

    def test_large_finite_rms(self):
        for width in (512, 640, 1024, 1536, 2048):
            values = torch.tensor([0.0, 1.0, 2.0**59, 2.0**100, 2.0**127])[
                :, None
            ].expand(-1, width)
            result = self.ref._normalize(values, torch.ones(width), 1.0, -2.0)
            expected = (
                -2.0
                * values.double()
                / (values.double().square().mean(-1, keepdim=True) + 1.0).sqrt()
            )
            torch.testing.assert_close(result, expected.float())

    def test_large_projection_and_tiny_scales(self):
        for mode in (2, 3):
            args = _range_case(mode, 4)
            kw = dict(
                norm_eps=1.0, return_qr=True, rope_mode=0, quant_scale_kv=torch.ones(1)
            )
            peer = self.spec.third_party["torch"](*args, mode - 1, mode, **kw)
            high = self.spec.golden(
                *args, mode - 1, mode, short_soc_version="dav-9201", **kw
            )
            for actual in (peer, high):
                if mode == 3:
                    self.assertTrue(actual[4].codes.eq(0x08).all())
                else:
                    self.assertTrue(actual[4].eq(1.0).all())
                expected = 2.0**-119 / (448.0 if mode == 2 else 32768.0)
                self.assertTrue(actual[1].eq(expected).all())
                if mode == 3:
                    self.assertTrue(actual[0].codes[..., 0].eq(0x6E).all())
                    self.assertTrue(actual[3].eq(2.0**-134).all())

    def test_tiny_rope_normal_scale(self):
        args, kw = _tiny_rope_case()
        for hook in (self.spec.golden, self.spec.third_party["torch"]):
            q, ds, *_ = hook(*args, short_soc_version="dav-9201", **kw)
            self.assertTrue(ds.float().eq(2.0**-126).all())
            self.assertTrue(q.codes[..., 512:514].eq(torch.tensor([0x6E, 0x18])).all())

    def test_arch92_tiny_wkb(self):
        # Each partial is half the smallest normal. A single FP32 dot
        # would carry both halves, whereas the K16 updates each flush.
        tiny = torch.finfo(torch.float32).tiny
        left = torch.ones((1, 1, 32))
        right = torch.full((1, 32, 2), tiny / 32)
        right[:, :, 1] = 1.0
        result = torch.bmm(left, right)
        self.assertEqual(result[0, 0, 0], tiny)
        repaired = self.ref._arch92_wkb(left, right, result)
        torch.testing.assert_close(
            repaired, torch.tensor([[[0.0, 32.0]]]), rtol=0.0, atol=0.0
        )

    def test_numpy_strided_carrier(self):
        storage = np.arange(400, dtype=np.uint8)
        view = np.lib.stride_tricks.as_strided(
            storage[8:], (2, 3, 1, 32), (136, 32, 32, 1)
        )
        transport = self.ref.adapter._transport()
        transport.remember_cache(view, "strided")
        host = transport._HOST_CACHE.pop("strided")[0]
        self.assertEqual(host.storage_offset(), 8)
        self.assertEqual(host.stride(), view.strides)
        self.assertEqual(host.untyped_storage().nbytes(), storage.nbytes)
        self.assertTrue(np.array_equal(host.numpy(), view))

    @unittest.skipUnless(importlib.util.find_spec("ttk"), "requires ops-test-kit")
    def test_external_cache_eager_graph_and_manual_replay(self):
        from ttk.core_modules.common.backend.npu_torch_backend import NpuTorchBackend

        transport = self.ref.adapter._transport()
        self.addCleanup(transport._HOST_CACHE.clear)
        storage = torch.arange(400, dtype=torch.int32).byte()
        view = storage.as_strided((2, 3, 1, 32), (136, 32, 32, 1), 8)
        # A CPU-to-CPU .to() aliases the input. Request a real storage clone.
        clone = NpuTorchBackend()._clone_full_storage
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "external.csv"
            config = SimpleNamespace(
                input_files=[str(path)], eager_enabled=True, aclgraph_enabled=True
            )
            with (
                patch("ttk.switches.get_global_storage", return_value=config),
                patch.object(
                    NpuTorchBackend,
                    "_clone_full_storage",
                    side_effect=lambda x, device: clone(x),
                ),
            ):
                transport.remember_cache(view, "external")
                for _ in range(2):
                    dest = torch.empty_like(view)
                    transport.prepare_device_cache(dest, "external", "hifloat8")
                    self.assertEqual(dest.stride(), view.stride())
                    self.assertEqual(dest.storage_offset(), 8)
                    full = dest.as_strided((400,), (1,), 0)
                    self.assertTrue(torch.equal(full, storage))
                    dest.zero_()
                self.assertFalse(transport._HOST_CACHE)
                row = {"testcase_name": "external"}
                for field, item in (
                    ("tensor_view_shapes", tuple(view.shape)),
                    ("tensor_storage_shapes", (400,)),
                    ("tensor_view_strides", view.stride()),
                    ("tensor_view_offsets", 8),
                ):
                    row[field] = (None,) * 11 + (item,)
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=row)
                    writer.writeheader()
                    writer.writerow(row)
                host = transport.loaded_cache_host(view.contiguous(), "external")
                self.assertTrue(torch.equal(host, view))
                self.assertEqual(host.stride(), view.stride())
                self.assertEqual(host.storage_offset(), 8)

    def test_graph_binds_whole_cache_storage(self):
        args, _ = _tensors(1, 0)
        base = torch.zeros(50 * 576, dtype=torch.bfloat16)
        cache = base.as_strided((2, 16, 1, 576), (32 * 576, 576, 576, 1), 576)

        def op(*values, **kw):
            target = values[11]
            assert target.stride() == (32 * 576, 576, 576, 1)
            target[1, 15, 0].add_(1)
            return (
                target.new_zeros((4, 2, 576)),
                torch.empty(0),
                torch.empty(0, dtype=torch.float8_e4m3fn),
                torch.empty(0, dtype=torch.float8_e8m0fnu),
            )

        def check_inputs(gm, inputs):
            # A backend copying inputs by numel must see every byte of the Cache.
            tensors = [x for x in inputs if torch.is_tensor(x)]
            self.assertTrue(any(x.data_ptr() == base.data_ptr() for x in tensors))
            for tensor in tensors:
                self.assertEqual(
                    tensor.numel() * tensor.element_size(),
                    tensor.untyped_storage().nbytes(),
                )
            return gm.forward

        with patch.dict(
            sys.modules,
            {"cann_ops_transformer.ops": SimpleNamespace(quant_mla_prolog=op)},
        ):
            graph = self.spec.torch_graph(
                *args[1:5], *args[6:11], kv_cache=cache, weight_format="ND"
            )
        self.assertFalse(graph.cache_storage._is_view())
        self.assertEqual(graph.cache_storage.data_ptr(), base.data_ptr())
        compiled = torch.compile(
            graph, backend=check_inputs, fullgraph=True, dynamic=False
        )
        for value in (2.0, 5.0):
            cache[1, 15].fill_(value)
            before = base.clone()
            outputs = compiled(args[0], args[5], cache, args[12])
            self.assertTrue(outputs[4][0].eq(value + 1.0).all())
            self.assertEqual(len(outputs), 7)
            self.assertTrue(torch.equal(base, before))
        # A direct call with another allocation must read its own contents.
        other = torch.ones_like(base).as_strided(
            cache.shape, cache.stride(), cache.storage_offset()
        )
        outputs = graph(args[0], args[5], other, args[12])
        self.assertTrue(outputs[4][0].eq(2.0).all())

    def test_single_token_nz_cache_offsets(self):
        # CPU broadcasting succeeds even when ACLGraph cannot reuse an add operand.
        class CheckAdd(torch.fx.Interpreter):
            def call_function(self, target, args, kwargs):
                result = super().call_function(target, args, kwargs)
                if target is operator.add:
                    for arg in args:
                        if (
                            torch.is_tensor(arg)
                            and arg.numel() == result.numel()
                            and arg.shape != result.shape
                        ):
                            raise AssertionError(
                                f"Unsafe in-place add: {arg.shape} -> {result.shape}"
                            )
                return result

        offsets = torch.compile(
            self.views.cache_offsets,
            backend=lambda gm, _: CheckAdd(gm).run,
            fullgraph=True,
            dynamic=False,
        )
        for width, block in ((1152, 352), (1024, 32)):
            with self.subTest(width=width, block=block):
                stride = 2 * block * width
                # Read the second row of the second page, after a full page gap.
                actual = offsets(
                    torch.tensor([block + 1]), width, block, stride, 0, True
                )
                page = torch.arange(block * width).view(-1, block, 32)
                expected = stride + page[:, 1].reshape(1, width)
                self.assertTrue(torch.equal(actual, expected))

    @unittest.skipUnless(importlib.util.find_spec("ttk"), "requires ops-test-kit")
    def test_l2_output_standards(self):
        from ttk.core_modules.common.backend.cpu_torch_backend import CpuTorchBackend
        from ttk.core_modules.common.comparison.resolve import resolve_tolerance

        for weight, mode in (*MODES, (3, 0), (3, 2)):
            with self.subTest(weight=weight, mode=mode):
                args, kw = _tensors(weight, mode)
                outputs = self.spec.third_party["torch"](*args, **kw)
                if importlib.util.find_spec("en_dtypes"):
                    host = CpuTorchBackend().result_to_numpy(outputs)
                    dtypes = [value.dtype.name for value in host]
                else:
                    dtypes = [
                        "hifloat8"
                        if isinstance(value, self.views.HiF8Output)
                        else str(value.dtype).removeprefix("torch.")
                        for value in outputs
                    ]
                standards = resolve_tolerance(
                    self.spec.tolerance, None, None, dtypes, None
                )
                self.assertEqual(len(standards), 7)
                for slot, standard in enumerate(standards):
                    if (mode == 3 and slot in (0, 4, 5)) or (
                        weight in (2, 3) and slot == 2
                    ):
                        self.assertEqual(standard.token, "requant")
                    else:
                        self.assertEqual(standard.token, "cross_check")
                        self.assertEqual(standard.params["level"], "L2")

    def test_nonfinite_scale_rejected_at_each_entry(self):
        hooks = (
            self.spec.customize_inputs,
            self.spec.golden,
            self.spec.third_party["torch"],
            self.plugin.QuantMlaPrologRawSpec.golden,
            self.plugin.QuantMlaPrologRawSpec.npu_preprocess,
        )
        for weight, mode in ((1, 2), (2, 3)):
            args, kw = _tensors(weight, mode)
            for value in (np.nan, np.inf, -np.inf):
                kw["quant_scale_kv"] = np.array([value], dtype=np.float32)
                for hook in hooks:
                    with self.subTest(mode=mode, value=value, hook=hook.__qualname__):
                        with self.assertRaisesRegex(
                            ValueError, "quant_scale_kv must be finite"
                        ):
                            hook(*args, **kw)
                with self.assertRaisesRegex(
                    ValueError, "quant_scale_kv must be finite"
                ):
                    self.plugin.QuantMlaPrologRawSpec.npu_preprocess(
                        *args, dfx_skip_format_validation=True, **kw
                    )
                with self.assertRaisesRegex(
                    ValueError, "quant_scale_kv must be finite"
                ):
                    self.views.numeric_cache(
                        args[11].view(torch.uint8),
                        args[12],
                        mode,
                        64,
                        kw["quant_scale_kv"],
                    )

    def test_scale_mode_contract(self):
        check = self.ref.adapter.validate_cache_scale
        for mode in (0, 1):
            check(None, mode)
            with self.assertRaisesRegex(ValueError, "must be None"):
                check(torch.ones(1), mode)
        for mode in (2, 3):
            for scale in (0.0, -0.0, -1.0, torch.finfo(torch.float32).max):
                check(torch.tensor([scale]), mode)
            for invalid in (None, torch.ones(2), torch.ones(1, dtype=torch.float16)):
                with self.assertRaisesRegex(ValueError, "quant_scale_kv"):
                    check(invalid, mode)

    def test_scale_promotion_only_on_golden(self):
        for weight, mode in ((1, 2), (2, 3)):
            args, kw = _tensors(weight, mode)
            expected = self.spec.golden(*args, **kw)
            kw["quant_scale_kv"] = kw["quant_scale_kv"].double()
            self.assert_slots(self.spec.golden(*args, **kw), expected)
            for hook in (
                self.spec.customize_inputs,
                self.spec.third_party["torch"],
                self.plugin.QuantMlaPrologRawSpec.npu_preprocess,
            ):
                with self.assertRaisesRegex(ValueError, "quant_scale_kv must be FP32"):
                    hook(*args, **kw)
            kw["quant_scale_kv"].fill_(1.0e39)
            with self.assertRaisesRegex(ValueError, "quant_scale_kv must be finite"):
                self.spec.golden(*args, **kw)

    def test_invalid_cache_index_cannot_broadcast(self):
        args, kw = _tensors(1, 2)
        index = args[12]
        for invalid in (index[:1], index[:, None], index.int(), None):
            args[12] = invalid
            for hook in (
                self.spec.golden,
                self.spec.third_party["torch"],
                self.plugin.QuantMlaPrologRawSpec.npu_preprocess,
            ):
                with self.assertRaisesRegex(ValueError, "cache_index must be int64"):
                    hook(*args, **kw)

    def test_hif8_pytest_numpy_inputs(self):
        args, kw = _tensors(2, 3)
        for i in (0, 1, 2, 3, 5, 6, 7, 8, 11, 12):
            args[i] = args[i].numpy()
        args[5].fill(0.0)
        self.spec.customize_inputs(*args, hif8_input_style="pytest", **kw)
        np.testing.assert_array_equal(args[5], [0.5])
        for scale in args[6:9]:
            expected = torch.linspace(0.5, 1.5, scale.shape[-1]).reshape(1, -1)
            np.testing.assert_array_equal(scale, expected.numpy())
        self.assertTrue((args[11] == 0x35).all())

    def test_legacy_hif8_ranges(self):
        args, kw = _tensors(2, 3)
        args[:4] = [torch.zeros(3, 64, dtype=torch.uint8) for _ in range(4)]
        args[1] = args[1].numpy()
        kw.update(
            tensor_formats=["ND"] * 11 + ["PA_NZ"],
            tensor_dtypes=["uint8"] * 4,
            input_ranges=[
                (0.001, 0.01),
                (-0.5, 0.5),
                (-32768.0, -32768.0),
                (32768.0, 32768.0),
            ],
        )
        self.spec.customize_inputs(*args, **kw)
        saved = [torch.as_tensor(v).clone() for v in args[:4]]
        for codes, pair in zip(saved, kw["input_ranges"]):
            self.assertTrue(
                torch.equal(
                    codes[0, :2], self.legacy._hif8_encode_raw(torch.tensor(pair))
                )
            )
        self.assertTrue(args[1].any())
        self.assertFalse(args[11].any())
        self.spec.customize_inputs(*args, **kw)
        self.assertTrue(
            all(torch.equal(torch.as_tensor(v), s) for v, s in zip(args, saved))
        )
        kw["input_ranges"] = [(0, 255)] * 4
        self.spec.customize_inputs(*args, **kw)
        self.assertTrue(
            all(torch.equal(torch.as_tensor(v), s) for v, s in zip(args, saved))
        )

    def test_scale_ranges_and_index(self):
        check = self.ref.adapter.validate_cache_scale
        for bad in (float("nan"), float("inf"), -float("inf"), 1.0e39):
            with self.assertRaises(ValueError):
                check(torch.tensor([bad], dtype=torch.float64), 3, promoted=True)
        args, kw = _tensors(1, 2)
        self.spec.customize_inputs(
            *args, **kw, input_ranges=[None] * 5 + [(0, 0), (254, 254)] * 2
        )
        for slot, code in enumerate((0, 254, 0, 254), 5):
            self.assertTrue((args[slot].view(torch.uint8) == code).all())
        bounds = [(3.4028235e38,) * 2, (5.877472e-39,) * 2, (255, 255), (127, 127)]
        self.spec.customize_inputs(*args, **kw, input_ranges=[None] * 5 + bounds)
        for slot, code in enumerate((254, 0, 255, 127), 5):
            self.assertTrue((args[slot].view(torch.uint8) == code).all())
        for invalid in ((-1, 2), (0.5, 1.0), (0, 256), (float("inf"),) * 2):
            with self.assertRaisesRegex(ValueError, "E8M0 byte range"):
                self.spec.customize_inputs(
                    *args, **kw, input_ranges=[None] * 5 + [invalid]
                )
        for bad in ([0, 1, 2, 1], [-1, 32, -1, -1]):
            args[12] = torch.tensor(bad)
            with self.assertRaises(ValueError):
                self.spec.golden(*args, **kw)


@unittest.skipUnless(
    "QUANT_MLA_PROLOG_ARCH92_DEVICE" in os.environ, "requires an arch92 NPU"
)
class Arch92DeviceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch_npu  # noqa: F401
        import cann_ops_transformer  # noqa: F401

        cls.device = "npu:" + os.environ["QUANT_MLA_PROLOG_ARCH92_DEVICE"]
        torch.npu.set_device(cls.device)

    def test_tiny_rope_normal_scale(self):
        args, kw = _tiny_rope_case()
        args = [v.to(self.device) for v in args]
        kw = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in kw.items()}
        q, ds, *_ = torch.ops.cann_ops_transformer.quant_mla_prolog(*args, **kw)
        self.assertTrue(ds.cpu().eq(2.0**-126).all())
        self.assertTrue(q.cpu()[..., 512:514].eq(torch.tensor([0x6E, 0x18])).all())

    def test_large_projection_and_tiny_scales(self):
        for mode in (2, 3):
            for tokens in (1, 16):
                with self.subTest(mode=mode, tokens=tokens):
                    args = [x.to(self.device) for x in _range_case(mode, tokens)]
                    outputs = torch.ops.cann_ops_transformer.quant_mla_prolog(
                        *args,
                        mode - 1,
                        mode,
                        norm_eps=1.0,
                        rope_mode=0,
                        return_qr=True,
                        quant_scale_kv=torch.ones(1, device=self.device),
                    )
                    q, ds, qr, ds_qr = (x.cpu() for x in outputs)
                    rows = args[11].cpu()[0, :tokens]
                    if mode == 2:
                        self.assertTrue(rows.float().eq(1.0).all())
                        self.assertTrue(qr.float().eq(256.0).all())
                        self.assertTrue(ds_qr.view(torch.uint8).eq(119).all())
                        self.assertTrue(
                            q.float()[..., :2].eq(torch.tensor([448.0, 56.0])).all()
                        )
                        expected = torch.full_like(ds, 2.0**-119 / 448.0)
                    else:
                        self.assertTrue(rows.eq(0x08).all())
                        self.assertTrue(qr.eq(0x6E).all())
                        self.assertTrue(q[..., 0].eq(0x6E).all())
                        expected = torch.full_like(ds, 2.0**-134)
                        self.assertTrue(
                            torch.equal(
                                ds_qr.view(torch.int32), expected.view(torch.int32)
                            )
                        )
                    self.assertTrue(
                        torch.equal(ds.view(torch.int32), expected.view(torch.int32))
                    )


if __name__ == "__main__":
    unittest.main()
