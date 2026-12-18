# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU regressions for the TTK hooks. Run with python -m unittest discover -s tests."""

import importlib.util
import operator
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


def _load_hooks():
    path = Path(__file__).with_name("assets") / "spec.py"
    spec = importlib.util.spec_from_file_location("mla_v4_test_spec", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class L2ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = _load_hooks()
        cls.golden = cls.spec._load_impl_module("golden")
        cls.peer = cls.spec._load_impl_module("xpu_reference")
        cls.views = cls.spec._load_impl_module("l2_views")
        cls.inputs = cls.spec._load_impl_module("inputs")
        cls.ref = cls.peer.adapter._transport().reference()

    def test_scale_contract(self):
        validate = self.peer.adapter.validate_cache_scale
        for mode in (0, 1):
            validate(None, mode)
            with self.assertRaises(ValueError):
                validate(torch.zeros(1), mode)
        for mode in (2, 3):
            for value in (0.0, -0.0, -3.0, 1.0, torch.finfo(torch.float32).max):
                validate(torch.tensor([value]), mode)
            for value in (float("nan"), float("inf"), float("-inf")):
                scale = torch.tensor([value], dtype=torch.float32)
                with self.assertRaisesRegex(ValueError, f"finite in FP32, got {value}"):
                    validate(scale, mode)
                with self.assertRaisesRegex(ValueError, "finite"):
                    self.views.numeric_cache(
                        torch.zeros(1, 512, dtype=torch.uint8),
                        torch.tensor([0]),
                        mode,
                        0,
                        scale,
                    )
            for bad in (
                None,
                torch.ones(2),
                torch.ones(()),
                torch.tensor([True]),
                torch.ones(1).half(),
                torch.ones(1).double(),
                torch.tensor([1j]),
            ):
                with self.assertRaises(ValueError):
                    validate(bad, mode)

    def test_golden_scale_promotion(self):
        x = torch.ones(1, 1024, dtype=torch.bfloat16)
        weights = (
            x.new_zeros(640, 1024),
            x.new_zeros(256, 640),
            x.new_zeros(512, 1024),
            x.new_zeros(1, 256, 512),
        )
        weights[2][:, 0] = 1.0
        for mode, dtype in ((2, torch.float8_e4m3fn), (3, torch.uint8)):
            cache = torch.zeros(1, 16, 1, 512, dtype=dtype)
            args = (
                x,
                *weights,
                torch.ones(640),
                torch.ones(512),
                cache,
                torch.tensor([0]),
            )
            opts = dict(
                qkv_quant_mode=mode, weight_format="ND", rope_mode=0, numeric_views=True
            )
            golden = self.golden.mla_prolog_v4_golden
            for value in (0.0, -2.0):
                scale = torch.tensor([value], dtype=torch.float64)
                outputs = golden(*args, quant_scale_kv=scale, **opts)
                self.assertEqual(len(outputs), 6)
                ckv = outputs[3]
                if mode == 3:
                    self.assertTrue((ckv.codes == (0 if value == 0 else 0x90)).all())
                    self.assertEqual(outputs[4].codes.shape, (1, 0))
                else:
                    self.assertTrue((ckv == 0).all() if value == 0 else (ckv > 0).all())
            with self.assertRaisesRegex(ValueError, "finite in FP32, got inf"):
                golden(
                    *args,
                    quant_scale_kv=torch.tensor([1.0e39], dtype=torch.float64),
                    **opts,
                )
            for bad in (torch.tensor([1j]), torch.tensor([True]), torch.ones(1).half()):
                with self.assertRaisesRegex(ValueError, "quant_scale_kv must be FP32"):
                    golden(*args, quant_scale_kv=bad, **opts)

    @unittest.skipUnless(importlib.util.find_spec("ttk"), "requires ops-test-kit")
    def test_hif8_cache_requant(self):
        from ttk.core_modules.common.backend.cpu_torch_backend import CpuTorchBackend
        from ttk.core_modules.common.comparison.resolve import resolve_tolerance

        spec = self.spec.MlaPrologV2TorchSpec
        x = torch.ones(3, 1024, dtype=torch.bfloat16)
        wkva = x.new_zeros(576, 1024)
        wkva[:512, 0], wkva[512:, 0] = 1.0, 0.5
        args = [
            x,
            x.new_zeros(640, 1024),
            x.new_zeros(192, 640),
            wkva,
            x.new_zeros(1, 128, 512),
            torch.ones(640),
            torch.ones(512),
            torch.zeros(1, 16, 1, 576, dtype=torch.uint8),
            torch.tensor([15, -1, 0]),
        ]
        for layout in ("PA_BSND", "PA_NZ"):
            opts = dict(
                qkv_quant_mode=3,
                weight_format="ND",
                cache_mode=layout,
                quant_scale_kv=torch.tensor([-2.0]),
                rope_sin=x.new_zeros(3, 64),
                rope_cos=x.new_ones(3, 64),
                return_qr=True,
            )
            raw = self.spec.MlaPrologV2RawSpec.third_party["torch"](*args, **opts)
            actual = spec.eager_outputs(
                raw[:3], [*args[:7], raw[3], args[8]], opts, args, opts
            )
            golden = spec.golden(*args, **opts)
            peer = spec.third_party["torch"](*args, **opts)
            for outputs in (actual, golden, peer):
                self.assertEqual(len(outputs), 6)
                for slot in (0, 3, 4):
                    self.assertIsInstance(outputs[slot], self.views.HiF8Output)
                    self.assertEqual(outputs[slot].codes.dtype, torch.uint8)
                # -2 and -1 in HiF8. The skipped row must not reuse slot zero.
                for slot, code in ((3, 0x90), (4, 0x88)):
                    codes = outputs[slot].codes
                    self.assertTrue((codes[[0, 2]] == code).all())
                    self.assertFalse(codes[1].any())
            if importlib.util.find_spec("en_dtypes"):
                host = CpuTorchBackend().result_to_numpy(actual)
                dtypes = [v.dtype.name for v in host]
            else:
                dtypes = [
                    "hifloat8"
                    if isinstance(v, self.views.HiF8Output)
                    else str(v.dtype).removeprefix("torch.")
                    for v in actual
                ]
            standards = resolve_tolerance(spec.tolerance, None, None, dtypes, None)
            for slot, standard in enumerate(standards):
                if slot in (0, 3, 4):
                    self.assertEqual(standard.token, "requant")
                else:
                    self.assertEqual(standard.token, "cross_check")
                    self.assertEqual(standard.params["level"], "L2")

    def test_hif8_kr_split_overflow(self):
        # K=16 groups overflow with opposite signs in two different partitions.
        x = torch.zeros(1, 1024, dtype=torch.bfloat16)
        x[0, 0] = x[0, 512] = torch.finfo(torch.bfloat16).max
        wkva = torch.zeros(576, 1024)
        wkva[512, 0], wkva[512, 512] = 2.0, -2.0
        options = dict(norm_eps=1e-5, kvr_scale=1.0, rope_mode=0)
        args = self.ref, x, wkva, torch.ones(512), torch.ones(1), None, None, options
        kernel = SimpleNamespace(PREFILL_ROWS=128)
        with (
            patch.object(self.golden, "_arch92_front", return_value=(kernel, 64)),
            patch.object(
                kernel, "_select_front_kn", create=True, return_value=(64, 2)
            ) as plan,
        ):
            a5 = self.golden._hif8_cache(*args, arch92=False, tokens=512)
            arch92 = self.golden._hif8_cache(*args, arch92=True, tokens=512)
        plan.assert_called_once_with(576, 1024, 128, 2, False, 64)
        self.assertEqual(a5[0, 512].item(), 110)  # Positive saturation.
        self.assertEqual(arch92[0, 512].item(), 0)  # Inf + (-Inf) maps to zero.

    def test_cache_slot_contract(self):
        cache = torch.zeros(1, 16, 1, 512)
        validate = self.peer.adapter.validate_cache_index
        for count in (0, 1, 15, 16):
            index = torch.empty(count, dtype=torch.int64)
            self.inputs._rewrite_cache_index(index, cache, "last")
            validate(index, cache)
            if count:
                self.assertEqual(index[0].item(), 15)
        validate(torch.tensor([-2, -2, 0, 15]), cache)
        for bad in ([0, 0], [16], [1, -1, 1]):
            with self.assertRaises(ValueError):
                validate(torch.tensor(bad), cache)
        for rule in ("last", "unique"):
            with self.assertRaises(ValueError):
                self.inputs._rewrite_cache_index(
                    torch.zeros(17, dtype=torch.int64), cache, rule
                )

    def test_large_finite_rms_and_nonfinite_rows(self):
        for width in (512, 640, 1536, 2048):
            rows = torch.tensor(
                [0.0, 1.0, 2.0**60, 2.0**110, float("inf"), float("nan")]
            )
            rows = rows[:, None].expand(-1, width)
            actual = self.peer.rms_norm(rows, torch.ones(width), 1.0)
            expected = (
                rows.double()
                / (rows.double().square().mean(-1, keepdim=True) + 1).sqrt()
            )
            torch.testing.assert_close(actual, expected.float(), equal_nan=True)

    def test_bf16_cache_comparison_headroom(self):
        x = torch.zeros(1, 1024, dtype=torch.bfloat16)
        x[0, 0] = 1
        wkva = x.new_zeros(576, 1024)
        cache = x.new_zeros(1, 16, 1, 576)
        args = (
            x,
            x.new_zeros(640, 1024),
            x.new_zeros(192, 640),
            wkva,
            x.new_zeros(1, 128, 512),
            torch.ones(640),
            torch.ones(512),
            cache,
            torch.tensor([2]),
        )
        limit = torch.finfo(torch.bfloat16).max
        for soc, value, expected in (
            ("Ascend960DT", 1.0, torch.float32),
            ("Ascend960DT", limit, torch.float64),
            ("Ascend950", limit, torch.float32),
        ):
            wkva[512, 0] = value
            for layout in ("PA_BSND", "PA_NZ"):
                high = self.golden.mla_prolog_v4_golden(
                    *args,
                    qkv_quant_mode=0,
                    rope_mode=0,
                    weight_format="ND",
                    cache_mode=layout,
                    short_soc_version=soc,
                )[3]
                self.assertEqual(high.dtype, expected)
                self.assertEqual(high.max().item(), value)
                if expected == torch.float64:
                    self.assertTrue(torch.isfinite(high.max() - (-limit)))
        self.assertFalse(cache.any())

    def test_reference_keeps_finite_q_across_chunks(self):
        x = torch.zeros(2, 1024, dtype=torch.bfloat16)
        x[:, 0] = 1
        wqa = x.new_zeros(640, 1024)
        wqa[0, 0] = 1
        wqb = x.new_zeros(192, 640)
        wqb[128, 0] = 2
        cos = x.new_ones(2, 64)
        cos[1, 0] = torch.finfo(x.dtype).max
        args = (
            x,
            wqa,
            wqb,
            x.new_zeros(576, 1024),
            x.new_zeros(1, 128, 512),
            torch.ones(640),
            torch.ones(512),
            x.new_zeros(1, 16, 1, 576),
            torch.arange(2),
        )
        opts = dict(
            qkv_quant_mode=0,
            norm_eps=1.0,
            rope_cos=cos,
            rope_sin=torch.zeros_like(cos),
            weight_format="ND",
            short_soc_version="arch92",
        )
        with patch.object(self.golden, "_MATH_CHUNK_BYTES", 8192):
            q, _, _, cache = self.golden.mla_prolog_v4_golden(*args, **opts)
        self.assertTrue(q.isfinite().all())
        self.assertEqual(q.dtype, torch.float64)
        self.assertAlmostEqual(q[0, 0, 512].item(), 2 / (1 + 1 / 640) ** 0.5, places=6)
        self.assertGreater(q[1, 0, 512].item(), torch.finfo(torch.float32).max)
        self.assertEqual(cache.dtype, torch.float32)

    def test_fp8_subnormal_descale(self):
        value = torch.tensor([[[2.0**-119, 2.0**-122], [0.0, 0.0]]])
        q, scale = self.peer.quantize_q(value, 2, self.ref)
        self.assertEqual(q.float().tolist(), [[[448.0, 56.0], [0.0, 0.0]]])
        self.assertTrue(
            torch.equal(scale, (value.double().amax(-1, keepdim=True) / 448.0).float())
        )

    def test_arch92_hif8_decode_partition_scope(self):
        def select(*args, max_partial_k):
            return (128, 4) if max_partial_k == 512 else (64, 2)

        kernel = SimpleNamespace(
            PREFILL_ROWS=128, QR_MAX_PARTIAL_K=512, _select_front_kn=select
        )
        info = SimpleNamespace(available=True, cube_core_num=64, vector_core_num=64)
        modules = {
            "cannbotdsl": SimpleNamespace(get_platform_info=lambda **kwargs: info),
            "mla_prolog_v4_ttk_ops": SimpleNamespace(_load_under_test=lambda: kernel),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(
                torch, "npu", SimpleNamespace(current_stream=lambda: None), create=True
            ),
        ):
            opts = dict(weight_format="NZ", return_qr=False)
            parts = self.golden._qa_partitions
            self.assertEqual(parts(2, 1536, 2048, opts, 128), 4)
            self.assertEqual(parts(2, 1536, 2048, opts, 1), 2)
            self.assertEqual(parts(9, 1536, 2048, opts, 128), 2)
            self.assertEqual(
                parts(2, 1536, 2048, dict(opts, weight_format="ND"), 128), 2
            )
            info.vector_core_num = 32
            self.assertEqual(parts(2, 1536, 2048, opts, 128), 2)

    def test_arch92_hif8_qa_rounding(self):
        # Each trailing segment adds half an FP32 ULP at 1.0.
        qa = torch.zeros(1, 640)
        qa[0, 0] = 1.0
        qa[0, 64::64] = 2.0**-12
        gamma = torch.ones(640)
        eps = 1.0e-5
        expected = qa / (torch.tensor(1.0 / 640) + eps).sqrt()
        actual = self.golden._arch92_qa_norm(qa, gamma, eps)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        # Two K partitions lose the final unit before cancellation.
        # A single accumulator cancels the large products first.
        x = torch.ones(1, 1024, dtype=torch.bfloat16)
        wa = torch.zeros(640, 1024)
        wa[0, 0], wa[0, 512], wa[0, 528] = 2.0**30, -(2.0**30), 1.0
        wb, wk = torch.zeros(256, 640), torch.zeros(1, 256, 512)
        wb[0, 0] = wk[0, 0, 0] = 1.0
        opts = dict(norm_eps=eps, qr_scale=1.0, rope_mode=0, weight_format="ND")
        args = self.ref, x, (wa, wb, wk), gamma, None, None, opts
        with patch.object(self.golden, "_qa_partitions", side_effect=[2, 1]) as plan:
            split = self.golden._ordinary_query(*args, arch92=True, tokens=1)
            single = self.golden._ordinary_query(*args, arch92=True, tokens=1)
            self.golden._ordinary_query(*args, arch92=False, tokens=1)
            self.golden._ordinary_query(*args, arch92=True, tokens=129)
        self.assertEqual(plan.call_count, 2)
        self.assertFalse(split.any())
        self.assertGreater(single[0, 0, 0].item(), 0)

    def test_hif8_unrelated_token_across_chunks(self):
        x = torch.zeros(1025, 1024, dtype=torch.bfloat16)
        qa, qb, kb = (
            x.new_zeros(640, 1024),
            x.new_zeros(256, 640),
            x.new_zeros(1, 256, 512),
        )
        qa[0, 0] = qa[0, 16] = 2.0**-64
        x[:8, 0] = x[:8, 16] = 2.0**-63
        qb[0, 0] = kb[0, 0, :] = 1.0
        opts = dict(
            weight_format="ND", return_qr=False, norm_eps=1.0, qr_scale=1.0, rope_mode=0
        )
        with patch.object(self.golden, "_qa_partitions", return_value=8):
            for pos in (8, 1024):
                x[:, 1] = 0.0
                x[pos, 1] = 1.0
                codes = self.golden._hif8_query(
                    self.ref,
                    x,
                    qa,
                    qb,
                    kb,
                    torch.ones(640),
                    None,
                    None,
                    opts,
                    arch92=True,
                )
                self.assertFalse(codes.any())

    def test_cache_physical_guard_and_zero_scale(self):
        # One token per chunk. The negative row must never exempt slot 0.
        index = torch.tensor([-1, 17, 15])
        for mode, dtype in enumerate(
            (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e4m3fn, torch.uint8)
        ):
            width = 656 if mode == 1 else 576
            stride = 16 * width + 3
            before = torch.zeros(2 * stride + 9, dtype=dtype)
            after = before.clone()
            cache = after.as_strided((2, 16, 1, width), (stride, width, width, 1), 5)
            scale = torch.zeros(1) if mode > 1 else None
            for layout in (0,) if mode == 1 else (0, 1):

                def read():
                    with patch.object(self.views, "_POSITION_LIMIT", 1):
                        return self.views._read_cache(
                            before,
                            after,
                            cache,
                            index,
                            layout,
                            mode,
                            64,
                            scale,
                            5,
                        )

                raw = after.view(torch.uint8)
                raw.zero_()
                size = cache.element_size()
                # First byte of token 1 in page 1. NZ uses 32-byte lanes.
                first = (5 + stride) * size + (32 if layout else width * size)
                raw[first] = 8 if mode == 3 else 56
                result = read()
                if mode:
                    self.assertEqual(len(result), 3)
                    self.assertFalse(result[0][0].any())
                    if mode == 3:
                        self.assertEqual(result[0].dtype, torch.uint8)
                        self.assertEqual(result[0][1, 0].item(), 8)
                    elif mode == 2:
                        self.assertEqual(result[0][1, 0].item(), 1.0)
                    continue
                self.assertTrue(result[0].item())
                for position in (0, 5 * size, (5 + width * 16) * size, -1):
                    raw[position] = 1
                    self.assertFalse(read()[0].item())
                    raw[position] = 0

    def test_single_token_nz_cache_offsets(self):
        # ACLGraph may reuse an equal-sized add operand as the result buffer.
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
        for width in (576, 1152):
            block = 64
            stride = 2 * block * width
            actual = offsets(torch.tensor([block + 1]), width, block, stride, 32, True)
            page = torch.arange(block * width).view(-1, block, 32)
            self.assertTrue(
                torch.equal(actual, 32 + stride + page[:, 1].reshape(1, width))
            )

    def test_graph_binds_whole_cache_storage(self):
        for mode, layout, width, gap in (
            (1, "PA_BSND", 656, 1024),
            (2, "PA_NZ", 576, 128),
            (3, "PA_NZ", 576, 128),
        ):
            with self.subTest(mode=mode):
                self._check_graph_storage(mode, layout, width, gap)

    def _check_graph_storage(self, mode, layout, width, gap):
        dtype = torch.uint8 if mode == 3 else torch.float8_e4m3fn
        stride = (16 * width + gap, width, width, 1)
        offset = 32
        base = torch.zeros(offset + stride[0] + 16 * width + 32, dtype=torch.uint8)
        cache = base.view(dtype).as_strided((2, 16, 1, width), stride, offset)
        first = offset + stride[0] + 15 * (width if mode == 1 else 32)
        one = 8 if mode == 3 else 56  # HiF8 / FP8 encoding of +1.
        scale = None if mode == 1 else torch.ones(1)
        x, index = torch.zeros(1, 1024, dtype=torch.bfloat16), torch.tensor([31])

        def op(*args, **kwargs):
            target = args[7]
            assert target.stride() == stride and target.dtype == dtype
            raw = target.view(torch.uint8)
            if mode == 1:
                raw[1, 15, 0, 0].bitwise_xor_(one)
                raw[1, 15, 0, -16:].view(torch.float32).fill_(1.0)
            else:
                raw[1].view(-1, 16, 32)[0, 15, 0].bitwise_xor_(one)
                if mode == 3:
                    raw[1].view(-1, 16, 32)[16, 15, 0].fill_(0x88)
            return (
                torch.ones(1, 1, 576).to(torch.bfloat16 if mode == 1 else dtype),
                torch.full((1, 1, 1), 3.0)
                if mode == 2
                else torch.ones(0 if mode == 1 else 1),
                torch.empty(0, dtype=torch.bfloat16),
            )

        def backend(gm, inputs):
            # Simulate a backend that copies only the logical input elements.
            tensors = [t for t in inputs if torch.is_tensor(t)]
            self.assertTrue(any(t.data_ptr() == base.data_ptr() for t in tensors))
            for t in tensors:
                self.assertEqual(
                    t.numel() * t.element_size(), t.untyped_storage().nbytes()
                )
            return lambda *args: gm(
                *(t.contiguous().clone() if torch.is_tensor(t) else t for t in args)
            )

        with patch.dict(
            sys.modules, {"cann_ops_transformer.ops": SimpleNamespace(mla_prolog_v2=op)}
        ):
            graph = self.spec.MlaPrologV2TorchSpec.torch_graph(
                None,
                None,
                None,
                torch.empty(1, 128, 512),
                torch.ones(2048),
                torch.ones(512),
                kv_cache=cache,
                qkv_quant_mode=mode,
                cache_mode=layout,
                weight_format="ND",
            )
        self.assertFalse(graph.cache_storage._is_view())
        self.assertEqual(graph.cache_storage.data_ptr(), base.data_ptr())
        compiled = torch.compile(graph, backend=backend, fullgraph=True, dynamic=False)
        # Match NPU preprocessing. The CPU reference's extra .item() is outside the captured path.
        self.views.adapter.validate_cache_scale(scale, mode)
        with patch.object(self.views.adapter, "validate_cache_scale", lambda *_: None):
            for code, expected in ((0, 1.0), (one, 0.0)):
                base[first] = code
                before = base.clone()
                outputs = compiled(x, cache, index, scale)
                self.assertEqual(len(outputs), 6)
                if mode == 3:
                    for slot in (0, 3, 4):
                        self.assertIsInstance(outputs[slot], self.views.HiF8Output)
                    self.assertEqual(outputs[3].codes[0, 0].item(), code ^ one)
                    self.assertEqual(outputs[4].codes[0, 0].item(), 0x88)
                else:
                    self.assertEqual(outputs[3][0, 0].item(), expected)
                self.assertEqual(outputs[5].numel(), 4 if mode == 1 else 0)
                if mode == 2:
                    self.assertTrue((outputs[0] == 3.0).all())
                    for slot in (0, 1, 3, 4):
                        self.assertEqual(outputs[slot].dtype, torch.float32)
                self.assertTrue(torch.equal(base, before))
        # A replacement allocation can have the same page stride without any prefix or suffix.
        other = torch.zeros(stride[0] + 16 * width, dtype=dtype).as_strided(
            cache.shape, stride, 0
        )
        ckv = graph(x, other, index, scale)[3]
        if mode == 3:
            self.assertEqual(ckv.codes[0, 0].item(), one)
        else:
            self.assertEqual(ckv[0, 0].item(), 1.0)

    def test_grouped_underflow_and_split(self):
        tiny = torch.finfo(torch.float32).tiny
        x = torch.zeros(1, 32)
        x[0, ::16] = tiny
        w = torch.ones(32, 1)
        w[16] = 0.5
        self.assertEqual(self.golden._cube_ftz(x, w).item(), 1.5 * tiny)
        self.assertEqual(self.golden._cube_ftz(x, w, 2).item(), tiny)
        w[0] = 0.5
        self.assertEqual(self.golden._cube_ftz(x, w).item(), 0.0)

    def test_public_eager_views_use_actual_outputs(self):
        original = torch.zeros(1, 16, 1, 512, dtype=torch.float8_e4m3fn)
        cache = original.clone()
        cache.view(torch.uint8)[0, 3] = 56  # E4M3FN +1.
        args = [
            torch.empty(1, 1024),
            None,
            None,
            None,
            torch.empty(1, 256, 512),
            torch.ones(640),
            None,
            cache,
            torch.tensor([3]),
            2,
        ]
        opts = dict(cache_mode="PA_BSND", quant_scale_kv=torch.tensor([-2.0]))
        result = (
            torch.ones(1, 1, 512).to(torch.float8_e4m3fn),
            torch.full((1, 1, 1), 3.0),
            torch.empty(0, dtype=torch.bfloat16),
        )
        project = self.spec.MlaPrologV2TorchSpec.eager_outputs
        before = tuple(args[:7] + [original] + args[8:])
        with self.assertRaisesRegex(ValueError, "clone"):
            project(result, args, opts, args, opts)
        views = project(result, args, opts, before, opts)
        self.assertEqual(len(views), 6)
        self.assertTrue((views[0] == 3.0).all())
        self.assertTrue((views[3] == -0.5).all())
        self.assertEqual(views[5].numel(), 0)
        cache.view(torch.uint8)[0, 4, 0, 0] = 1
        torch.testing.assert_close(project(result, args, opts, before, opts), views)

    @unittest.skipUnless(importlib.util.find_spec("ttk"), "requires ops-test-kit")
    def test_ttk_eager_output_collection(self):
        from ttk.core_modules.common.backend.cpu_torch_backend import CpuTorchBackend
        from ttk.core_modules.common.comparison.resolve import resolve_tolerance
        from ttk.core_modules.common.plugin import SpecResolver
        from ttk.core_modules.common.profiler.base import DisabledProfiler
        from ttk.core_modules.framework_api.torch import TorchAdapter

        api = "torch.ops.cann_ops_transformer.mla_prolog_v2"
        paths = [str(Path(__file__).resolve().with_name("assets"))]
        resolver = SpecResolver(api, "e2e", paths)
        preprocess = resolver.resolve_npu_preprocess()
        switches = SimpleNamespace(plugin_path=paths, eager_enabled=False)
        adapter, backend = TorchAdapter(), CpuTorchBackend()
        original = torch.zeros(1, 16, 1, 512, dtype=torch.float8_e4m3fn)
        args = [
            torch.empty(1, 1024),
            None,
            None,
            None,
            torch.empty(1, 256, 512),
            torch.ones(640),
            None,
            original,
            torch.tensor([3]),
            2,
        ]
        opts = dict(cache_mode="PA_BSND", quant_scale_kv=torch.tensor([-2.0]))

        with (
            patch(
                "ttk.core_modules.framework_api.adapter.get_adapter",
                return_value=adapter,
            ),
            patch("ttk.core_modules.framework_api.torch.api_loader.ensure_registered"),
            patch("ttk.switches.get_global_storage", return_value=switches),
        ):
            preprocess(*args, **opts)
            self.assertIs(adapter.eager_rounds.__func__, TorchAdapter.eager_rounds)
            switches.eager_enabled = True
            preprocess(*args, **opts)
            installed = adapter.eager_rounds
            preprocess(*args, **opts)
            self.assertEqual(adapter.eager_rounds, installed)

        def execute(*values, **kwargs):
            cache = values[7].view(torch.uint8)
            self.assertFalse(cache.any())
            cache[0, 3] = 56  # E4M3FN +1.
            return (
                torch.ones(1, 1, 512).to(torch.float8_e4m3fn),
                torch.full((1, 1, 1), 3.0),
                torch.empty(0, dtype=torch.bfloat16),
            )

        ctx = SimpleNamespace(
            resolved=execute,
            switches=switches,
            backend=backend,
            deterministic_level=1,
            warmup_count=0,
            run_count=2,
            dev_id=0,
            is_tensor_method=False,
        )
        with patch.object(backend, "device_scope", side_effect=lambda _: nullcontext()):
            _, host, hashes = adapter.eager_rounds(
                ctx,
                api_name=api,
                args=args,
                kwargs=opts,
                inplace_input_indexes=(7,),
                mutable_loader=backend.prepare_mutable_rounds(args, opts, {7}, 2),
                profiler=DisabledProfiler(),
                backward_mode=False,
            )
        self.assertEqual(len(hashes), 2)
        self.assertEqual(hashes[0], hashes[1])
        self.assertFalse(original.view(torch.uint8).any())
        self.assertEqual(len(host), 6)
        self.assertTrue((host[0] == 3.0).all())
        self.assertTrue((host[3] == -0.5).all())
        tolerance = resolver.resolve_tolerance()
        self.assertNotIn("float8_e4m3fn", tolerance)
        dtypes = tuple(str(v.dtype) for v in host)
        standards = resolve_tolerance(tolerance, None, None, dtypes, None)
        for standard in standards:
            self.assertEqual(standard.token, "cross_check")
            self.assertEqual(standard.params["level"], "L2")

        def run_legacy(indexes):
            values = list(args)
            values[7] = original
            return adapter.eager_rounds(
                ctx,
                api_name=api,
                args=values,
                kwargs=opts,
                inplace_input_indexes=indexes,
                mutable_loader=backend.prepare_mutable_rounds(values, opts, {7}, 2),
                profiler=DisabledProfiler(),
                backward_mode=False,
            )

        with (
            patch.object(backend, "device_scope", side_effect=lambda _: nullcontext()),
            patch.object(adapter, "mutable_slots", return_value=({7}, {"kv_cache"})),
        ):
            _, legacy, checksums = run_legacy(())
            self.assertEqual(hashes, checksums)
            self.assertEqual(len(legacy), len(host))
            for actual, expected in zip(legacy, host):
                self.assertTrue((actual == expected).all())
            self.assertFalse(original.view(torch.uint8).any())
            with self.assertRaisesRegex(ValueError, "inplace_input_indexes"):
                run_legacy((8,))
        with patch.object(adapter, "mutable_slots", return_value=(set(), set())):
            with self.assertRaisesRegex(ValueError, "inplace_input_indexes"):
                run_legacy(None)

    def test_hif8_small_nonzero_peak(self):
        # Peak / 32768 is subnormal. Its smaller neighbour must not saturate.
        q = torch.zeros(1, 1, 512)
        q[0, 0, :2] = torch.tensor([2.0**-117, -(2.0**-120)])
        with patch.object(self.golden, "_ordinary_query", return_value=q):
            codes = self.golden._hif8_query(
                self.ref,
                torch.zeros(1, 32),
                torch.zeros(32, 32),
                torch.zeros(256, 32),
                torch.zeros(1, 256, 512),
                None,
                None,
                None,
                {},
                arch92=True,
            )
        decoded = self.ref.decode_hif8(codes)
        self.assertEqual(decoded[0, 0, :3].tolist(), [32768.0, -4096.0, 0.0])

    def test_xpu_wqb_and_wkb_overflow(self):
        limit = torch.finfo(torch.bfloat16).max
        x = torch.ones(1, 32)
        wqa = torch.eye(32)
        wqb = torch.zeros(256, 32)
        wkb = torch.zeros(1, 256, 512)
        wqb[:, :16] = limit
        wqb[:, 16:] = -limit
        wkb.fill_(1.0)
        args = (self.ref, x, (wqa, wqb, wkb), torch.ones(32), 1e-5, 1.0, None, None, 0)
        q, _ = self.peer._query(*args)
        self.assertTrue(q.isposinf().all())
        wqb.fill_(1.0)
        wkb[:, :16] = -limit
        wkb[:, 16:] = limit
        q, _ = self.peer._query(*args)
        self.assertTrue(q.isneginf().all())

    def test_ttk_xpu_target_isolation(self):
        from ttk.core_modules.common.plugin.spec_loader import SpecLoader
        from ttk.remote.client import build_spec
        from ttk.remote.server.executor import _resolve_callable

        api = "torch.ops.cann_ops_transformer.mla_prolog_v2"
        paths = [Path(__file__).with_name("assets")]
        # Independent clients share one server module, including when A5 runs first.
        for soc, a5 in (
            ("Ascend950", True),
            ("Ascend960DT", False),
            ("dav-3510", True),
            ("dav-9201", False),
            ("Ascend950PR_9599", True),
            ("arch92", False),
            ("unknown", False),
            (None, False),
        ):
            with self.subTest(soc=soc):
                with patch(
                    "ttk.switches.get_global_storage",
                    return_value=SimpleNamespace(short_soc_version=soc),
                ):
                    cls = SpecLoader(paths).load(api)
                request = build_spec(
                    "torch", cls.third_party, cls.__ttk_spec_file__, cls.__name__
                )
                with patch.dict(sys.modules, {"spec": self.spec}):
                    fn, _ = _resolve_callable(
                        request.type,
                        request.provider,
                        request.api,
                        api,
                        None,
                        request.spec_module,
                        request.spec_class,
                    )
                self.assertIs(
                    fn, self.spec._a5_xpu_views if a5 else self.spec._xpu_views
                )

    def test_a5_cpu_front_and_hif8_qr_reuse(self):
        rng = torch.Generator().manual_seed(42)

        def bf16(*shape):
            return torch.randn(*shape, generator=rng).bfloat16()

        args = (
            bf16(3, 1024),
            bf16(640, 1024),
            bf16(256, 640),
            bf16(512, 1024),
            bf16(1, 256, 512),
            torch.ones(640),
            torch.ones(512),
            torch.zeros(1, 16, 1, 512, dtype=torch.uint8),
            torch.arange(3),
        )
        opts = dict(qkv_quant_mode=3, rope_mode=0, quant_scale_kv=torch.ones(1))
        regular = self.spec.MlaPrologV2TorchSpec.third_party["torch"]
        a5 = self.spec.MlaPrologV2A5TorchSpec.third_party["torch"]
        with (
            patch.object(self.peer, "_CHUNK_ELEMENTS", 2048),
            patch.object(self.golden, "_cube_ftz", wraps=self.golden._cube_ftz) as cube,
        ):
            before = regular(*args, return_qr=True, **opts)
            cube.assert_not_called()
            cached = a5(*args, return_qr=True, **opts)
            # Two chunks, one Wqa and one Wkva per chunk, even with a global HiF8 peak.
            self.assertEqual(
                [call.args[1].shape[1] for call in cube.call_args_list],
                [640, 640, 512, 512],
            )
            cube.reset_mock()
            recomputed = a5(*args, return_qr=False, **opts)
            self.assertEqual(cube.call_count, 6)
            cube.reset_mock()
            after = regular(*args, return_qr=True, **opts)
            cube.assert_not_called()
        for index, (x, y) in enumerate(zip(cached, recomputed)):
            if index != 2:
                torch.testing.assert_close(
                    getattr(x, "codes", x), getattr(y, "codes", y), rtol=0, atol=0
                )
        for x, y in zip(before, after):
            torch.testing.assert_close(
                getattr(x, "codes", x), getattr(y, "codes", y), rtol=0, atol=0
            )

    def test_token_chunks(self):
        # Use exactly representable sparse products so changing GEMM batch
        # size cannot alter these checks of indexing, scales and storage.
        x = torch.zeros(5, 1024, dtype=torch.bfloat16)
        x[:, 0] = torch.arange(5)
        wqa = x.new_zeros(640, 1024)
        wqb = x.new_zeros(256, 640)
        wkva = x.new_zeros(512, 1024)
        wkb = x.new_zeros(1, 256, 512)
        wqa[0, 0] = wqb[0, 0] = wkva[0, 0] = wkb[0, 0, 0] = 1.0
        index = torch.tensor([15, 4, -1, 7, 0])
        for mode in range(4):
            with self.subTest(mode=mode):
                dtype = (
                    torch.bfloat16,
                    torch.float8_e4m3fn,
                    torch.float8_e4m3fn,
                    torch.uint8,
                )[mode]
                cache = torch.zeros(1, 16, 1, 528 if mode == 1 else 512, dtype=dtype)
                args = (
                    x,
                    wqa,
                    wqb,
                    wkva,
                    wkb,
                    torch.ones(640),
                    torch.ones(512),
                    cache,
                    index,
                )
                opts = dict(
                    qkv_quant_mode=mode,
                    return_qr=True,
                    rope_mode=0,
                    norm_eps=1.0,
                    cache_mode="PA_BSND" if mode == 1 else "PA_NZ",
                    quant_scale_kv=torch.ones(1) if mode >= 2 else None,
                    numeric_views=mode > 0,
                )
                full = self.peer.xpu_reference(*args, **opts)
                with patch.object(self.peer, "_CHUNK_ELEMENTS", 2048):
                    chunked = self.peer.xpu_reference(*args, **opts)
                self.assertEqual(len(chunked), 6 if mode else 4)
                for lhs, rhs in zip(chunked, full):
                    torch.testing.assert_close(
                        getattr(lhs, "codes", lhs),
                        getattr(rhs, "codes", rhs),
                        atol=0.0,
                        rtol=0.0,
                        equal_nan=True,
                    )
                self.assertFalse(cache.view(torch.uint8).any())
                if mode:
                    self.assertFalse(getattr(chunked[3], "codes", chunked[3])[2].any())
                if mode == 2:
                    self.assertEqual(chunked[0].dtype, torch.float32)
                    self.assertEqual(chunked[3].dtype, torch.float32)
                if mode == 3:
                    self.assertEqual(chunked[1].shape, (1,))
                    self.assertLess(
                        self.ref.decode_hif8(chunked[0].codes)[1, 0, 0].item(), 32768.0
                    )


@unittest.skipUnless("MLA_PROLOG_ARCH92_DEVICE" in os.environ, "requires an arch92 NPU")
class Arch92DeviceTests(unittest.TestCase):
    """Check mathematical invariants independently of the three-way error ratio."""

    @classmethod
    def setUpClass(cls):
        import torch_npu  # noqa: F401
        import cann_ops_transformer  # noqa: F401

        cls.device = "npu:" + os.environ["MLA_PROLOG_ARCH92_DEVICE"]
        torch.npu.set_device(cls.device)

    def run_projection(self, mode, power, tokens=16):
        x = torch.zeros(tokens, 1024, dtype=torch.bfloat16)
        x[:, 0] = 2.0**power
        qa, qb = x.new_zeros(640, 1024), x.new_zeros(256, 640)
        kva, kb = x.new_zeros(512, 1024), x.new_zeros(1, 256, 512)
        qa[:, 0] = qb[:, 0] = kva[:, 0] = kb[0, 0, :] = 1.0
        if mode == 2:
            kb.zero_()
            kb[0, 0, :2] = torch.tensor([2.0**-119, 2.0**-122])
        cache = torch.zeros(
            1, 16, 1, 512, dtype=torch.float8_e4m3fn if mode else torch.bfloat16
        )
        tensors = (
            x,
            qa,
            qb,
            kva,
            kb,
            torch.ones(640),
            torch.ones(512),
            cache,
            torch.arange(tokens),
        )
        args = [t.to(self.device) for t in tensors]
        outputs = torch.ops.cann_ops_transformer.mla_prolog_v2(
            *args,
            mode,
            quant_scale_kv=torch.ones(1, device=self.device) if mode else None,
            norm_eps=1.0e-5 if mode else 1.0,
            rope_mode=0,
            return_qr=True,
        )
        return tuple(t.cpu() for t in (*outputs, args[7]))

    def test_large_finite_projection(self):
        for power in (59, 60):
            q, _, qr, cache = self.run_projection(0, power)
            for value in (q, qr, cache):
                self.assertTrue(value.numel() and (value == 1.0).all())

    def test_subnormal_fp8_descale(self):
        for tokens in (1, 16):
            with self.subTest(tokens=tokens):
                q, scale, _, _ = self.run_projection(2, 0, tokens)
                self.assertTrue(
                    (q.float()[..., :2] == torch.tensor([448.0, 56.0])).all()
                )
                expected = torch.full_like(scale, 2.0**-119 / 448.0)
                self.assertTrue(
                    torch.equal(scale.view(torch.int32), expected.view(torch.int32))
                )

    def test_fp8_m128_projection_dispatch(self):
        import torch_npu

        def nz(k, n):
            weight = torch.zeros(k, n, dtype=torch.bfloat16)
            weight[0] = 1.0
            return torch_npu.npu_format_cast(weight.to(self.device), 29)

        # Exercise the four NZ FP8 compile keys, including a short second window.
        for tokens, heads, dn, rank, rotate in (
            (100, 123, 256, 1024, 0),
            (128, 8, 192, 1024, 2),
            (120, 128, 192, 640, 2),
            (129, 128, 128, 1536, 1),
        ):
            with self.subTest(tokens=tokens, heads=heads, dn=dn, rank=rank):
                dr = 64 if rotate else 0
                x = torch.ones(tokens, 1024, dtype=torch.bfloat16)
                kb = x.new_zeros(heads, dn, 512)
                kb[:, 0, 0] = 448.0
                cache = torch.zeros(2, 128, 1, 512 + dr, dtype=torch.float8_e4m3fn)
                sin = x.new_ones(tokens, dr)
                sin[
                    -1
                ] = -1.0  # Detect stale RoPE rows when the window workspace is reused.
                q, scale, _ = torch.ops.cann_ops_transformer.mla_prolog_v2(
                    x.to(self.device),
                    nz(1024, rank),
                    nz(rank, heads * (dn + dr)),
                    nz(1024, 512 + dr),
                    kb.to(self.device),
                    torch.ones(rank, device=self.device),
                    torch.ones(512, device=self.device),
                    cache.to(self.device),
                    torch.arange(tokens).to(self.device),
                    2,
                    quant_scale_kv=torch.ones(1, device=self.device),
                    rope_mode=rotate,
                    rope_sin=sin.to(self.device) if dr else None,
                    rope_cos=torch.zeros_like(sin, device=self.device) if dr else None,
                    return_qr=tokens <= 128,
                )
                self.assertEqual(scale.shape, (tokens, heads, 1))
                self.assertTrue((scale.cpu() == 1.0).all())
                q = q.cpu().float()
                self.assertTrue((q[..., 0] == 448.0).all())
                if dr:
                    self.assertTrue((q[..., 512:544] == -sin[:, None, :32]).all())
                    self.assertTrue((q[..., 544:] == sin[:, None, 32:]).all())


if __name__ == "__main__":
    unittest.main()
