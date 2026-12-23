# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run against the GBSA Torch extension built from this checkout."""

import unittest
from types import SimpleNamespace
from unittest.mock import call, patch

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from cann_ops_transformer.ops.attention.generic_block_sparse_attention.generic_block_sparse_attention import (
    _get_schedule_arch,
    _npu_schedule_arch,
    _ScheduleArch,
    generic_block_sparse_attention,
    generic_block_sparse_attention_metadata,
)


def _union(device, dim=128):
    idx = torch.empty((8, 256, 64), dtype=torch.int32, device=device)
    return generic_block_sparse_attention_metadata(
        idx,
        idx.new_empty((8, 256)),
        8,
        8,
        dim,
        [8, 16],
        seqused_q=idx.new_empty((8,)),
        max_seqlen_q=256,
        max_seqlen_kv=65536,
        layout_q="BSND",
        mask_mode=3,
        softmax_precision=0,
    )


def _regular(device, quant_mode, dim=128, block_y=16):
    idx = torch.empty((1, 4, 16), dtype=torch.int32, device=device)
    return generic_block_sparse_attention_metadata(
        idx,
        idx.new_empty((1, 4)),
        16,
        1,
        dim,
        [1, block_y],
        cu_seqlens_q=idx.new_empty((5,), dtype=torch.int64),
        max_seqlen_q=1,
        quant_mode=quant_mode,
        softmax_precision=0,
    )


class TestGbsaTorchMetadata(unittest.TestCase):
    def setUp(self):
        _npu_schedule_arch.cache_clear()
        self.addCleanup(_npu_schedule_arch.cache_clear)
        props = patch.object(torch.npu, "get_device_properties")
        self.properties = props.start()
        self.addCleanup(props.stop)

    def test_supported_device_names(self):
        names = {
            _ScheduleArch.ARCH35: (
                "Ascend950DT_9582",
                "ascend950pr",
                "Ascend350",
                "Ascend910_95",
            ),
            _ScheduleArch.ARCH22: ("Ascend910B1", "Ascend910_9362"),
            _ScheduleArch.LEGACY: ("Ascend960DT", "Ascend960PR"),
        }
        for arch, models in names.items():
            for name in models:
                with self.subTest(name=name):
                    _npu_schedule_arch.cache_clear()
                    self.properties.return_value.name = name
                    self.assertEqual(_npu_schedule_arch(0), arch)

    def test_input_device_and_per_device_cache(self):
        names = ["Ascend910B", "Ascend950DT_9582", "Ascend960PR"]
        self.properties.side_effect = lambda i: SimpleNamespace(name=names[i])
        with (
            patch.object(torch.npu, "current_device", return_value=0),
            patch.object(torch.npu, "is_available", return_value=True),
            FakeTensorMode(),
        ):
            for index, size in ((1, 14864), (0, 14096), (2, 1024), (1, 14864)):
                out = _union(f"npu:{index}")
                self.assertEqual(out.shape, (size,))
                self.assertEqual(out.device.index, index)
                self.assertEqual(out.dtype, torch.int32)
        self.assertEqual(self.properties.call_args_list, [call(1), call(0), call(2)])

    def test_q_stripe_capacity_from_shape(self):
        # Fixed fine-grained capacity expectations for TND. The fake implementation must infer them from shape alone.
        names = ("Ascend950DT_9582", "Ascend910B")
        self.properties.side_effect = lambda i: SimpleNamespace(name=names[i])

        def check(idx, batch, group, block, expected, *, max_q=-1, mask=1):
            with self.subTest(device=idx.device, group=group, block=block):
                out = generic_block_sparse_attention_metadata(
                    idx,
                    idx.new_empty(idx.shape[:2]),
                    idx.shape[0] * group,
                    idx.shape[0],
                    256,
                    block,
                    cu_seqlens_q=idx.new_empty((batch + 1,), dtype=torch.int64),
                    max_seqlen_q=max_q,
                    mask_mode=mask,
                    quant_mode=0,
                    softmax_precision=0,
                )
                self.assertEqual(out.shape, (expected,))

        with (
            patch.object(torch.npu, "is_available", return_value=True),
            FakeTensorMode(),
        ):
            regular = torch.empty((1, 2 * 131072, 1), dtype=torch.int32, device="npu:0")
            check(regular, 2, 128, [1, 32], 49968, max_q=131072)
            check(regular, 2, 16, [1, 32], 49216, max_q=131072)

            union = regular.new_empty((1, 2048, 1))
            check(union, 1, 16, [8, 8], 1840, mask=3)
            check(union, 1, 16, [8, 16], 1024, mask=3)

            # Arch22, one long request and 15 short requests. Total Q limits the stripe count.
            mixed = torch.empty(
                (4, 32768 + 15 * 64, 1), dtype=torch.int32, device="npu:1"
            )
            check(mixed, 16, 128, [1, 64], 69456)

    def test_arch35_nonquant_head_dim_bounds(self):
        self.properties.return_value.name = "Ascend950DT_9582"
        with (
            patch.object(torch.npu, "is_available", return_value=True),
            FakeTensorMode(),
        ):
            for dim in (1, 17, 127, 128, 129, 192, 255, 256):
                with self.subTest(dim=dim):
                    self.assertEqual(_regular("npu:0", 0, dim).shape, (1840,))
                    self.assertEqual(_union("npu:0", dim).shape, (14864,))
            for dim in (0, 257, 384, 512, 513):
                with self.subTest(dim=dim):
                    with self.assertRaisesRegex(RuntimeError, "head_dim"):
                        _regular("npu:0", 0, dim)
                    with self.assertRaisesRegex(RuntimeError, "head_dim"):
                        _union("npu:0", dim)

    def test_arch22_int8_metadata_shape(self):
        for dim in (128, 256):
            for y in (4, 8, 16, 32, 64, 128):
                with self.subTest(dim=dim, y=y):
                    self.assertEqual(_regular("meta", 7, dim, y).shape, (1196,))

        idx = torch.empty((2, 4, 16), dtype=torch.int32, device="meta")
        for heads, dim, block, mask, error in (
            (32, 192, [1, 16], 1, "head_dim"),
            (32, 128, [1, 1], 0, "block_shape"),
            (32, 256, [1, 2], 1, "block_shape"),
            (32, 128, [1, 12], 1, "block_shape"),
            (32, 256, [2, 16], 0, "block_shape"),
            (34, 128, [1, 16], 1, "group size"),
            (31, 128, [1, 16], 1, "divisible"),
            (32, 256, [1, 16], 3, "mask_mode"),
        ):
            with self.subTest(heads=heads, dim=dim, block=block, mask=mask):
                with self.assertRaisesRegex(RuntimeError, error):
                    generic_block_sparse_attention_metadata(
                        idx,
                        idx.new_empty((2, 4)),
                        heads,
                        2,
                        dim,
                        block,
                        cu_seqlens_q=idx.new_empty((5,), dtype=torch.int64),
                        quant_mode=7,
                        mask_mode=mask,
                        softmax_precision=0,
                    )
        self.properties.assert_not_called()

    def test_arch22_int8_attention_meta_head_axes(self):
        idx = torch.empty((2, 4, 16), dtype=torch.int32, device="meta")
        for layout_q, layout_kv, q_shape, kv_shape, head_axis in (
            ("TND", "PA_BBND", (4, 32, 128), (5, 128, 2, 128), 1),
            ("BSND", "PA_BNBD", (1, 4, 32, 128), (5, 2, 128, 128), 2),
            ("BNSD", "BNSD", (1, 32, 4, 128), (1, 2, 256, 128), 1),
        ):
            with self.subTest(layout_q=layout_q, layout_kv=layout_kv):
                q = idx.new_empty(q_shape, dtype=torch.int8)
                k = idx.new_empty(kv_shape, dtype=torch.int8)
                args = dict(
                    layout_q=layout_q,
                    layout_kv=layout_kv,
                    quant_mode=7,
                    softmax_precision=0,
                    attention_out_dtype=torch.float16,
                )
                out, _ = generic_block_sparse_attention(
                    q, k, k, idx, idx.new_empty((2, 4)), [1, 4], **args
                )
                self.assertEqual(out.shape, q_shape)
                with self.assertRaisesRegex(RuntimeError, "block_shape"):
                    generic_block_sparse_attention(
                        q, k, k, idx, idx.new_empty((2, 4)), [1, 2], **args
                    )
                for heads, error in ((34, "group size"), (31, "divisible")):
                    with (
                        self.subTest(heads=heads),
                        self.assertRaisesRegex(RuntimeError, error),
                    ):
                        shape = list(q_shape)
                        shape[head_axis] = heads
                        generic_block_sparse_attention(
                            q.new_empty(shape),
                            k,
                            k,
                            idx,
                            idx.new_empty((2, 4)),
                            [1, 4],
                            **args,
                        )

    def test_unindexed_device_uses_current_index(self):
        self.properties.return_value.name = "Ascend950PR"
        idx = SimpleNamespace(device=torch.device("npu"))
        with patch.object(torch.npu, "current_device", return_value=3):
            self.assertEqual(_get_schedule_arch(idx, 0), _ScheduleArch.ARCH35)
        self.properties.assert_called_once_with(3)

    def test_query_failures_are_not_legacy_or_cached(self):
        idx = SimpleNamespace(device=torch.device("npu:1"))
        self.properties.side_effect = [
            RuntimeError("device query failed"),
            SimpleNamespace(name="Unknown"),
            SimpleNamespace(name="Ascend950DT"),
        ]
        with self.assertRaisesRegex(RuntimeError, "device query failed"):
            _get_schedule_arch(idx, 0)
        with self.assertRaisesRegex(ValueError, "Unsupported GBSA device"):
            _get_schedule_arch(idx, 5)
        self.assertEqual(_get_schedule_arch(idx, 0), _ScheduleArch.ARCH35)

    def test_offline_inference(self):
        for quant, dim, block_y, size in (
            (4, 256, 8, 1840),
            (6, 256, 16, 1840),
            (8, 128, 128, 1244),
            (7, 128, 16, 1196),
        ):
            with self.subTest(quant=quant):
                self.assertEqual(_regular("meta", quant, dim, block_y).shape, (size,))
        for quant in (0, 5):
            with self.assertRaisesRegex(RuntimeError, "requires a target NPU"):
                _regular("meta", quant)
        with (
            patch.object(torch.npu, "is_available", return_value=False),
            FakeTensorMode(),
        ):
            self.assertEqual(_regular("npu:0", 6, 256).shape, (1840,))
            with self.assertRaisesRegex(RuntimeError, "requires a target NPU"):
                _union("npu:0")
        self.properties.assert_not_called()


if __name__ == "__main__":
    unittest.main()
