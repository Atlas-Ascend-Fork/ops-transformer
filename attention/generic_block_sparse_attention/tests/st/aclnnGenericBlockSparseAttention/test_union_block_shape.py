# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Union input packing and Arch35 reference checks. Set GBSA_DEVICE and
GBSA_OPAPI_LIB to also exercise the native Metadata and Attention operators.
"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import executor_aclnnGenericBlockSparseAttention as gbsa
from test_metadata_v11 import unified


UNION_SIZES = range(2, 17, 2)
DTYPES = (torch.float16, torch.bfloat16, torch.float8_e4m3fn)


def union_case(x, dtype=torch.float16, group=1, dim=128, q_lengths=None, kv_heads=1):
    # Zero logits make the exact output the mean of the visible V rows.
    lengths = q_lengths if q_lengths is not None else [x + 1]
    batch, sq, skv, y = len(lengths), max(lengths), 32, 4
    groups = batch * ((sq + x - 1) // x)
    cap = skv // y
    q = torch.zeros(batch * sq, group * kv_heads, dim)
    k = torch.zeros(batch * skv, kv_heads, dim)
    v = (torch.arange(batch * skv) % 8).float()[:, None, None].expand_as(k).contiguous()
    kw = dict(
        query=q,
        key=k,
        value=v,
        attentionOut=q.to(torch.float16 if dtype == torch.float16 else torch.bfloat16),
        sparseBlockIdx=torch.arange(cap, dtype=torch.int32).repeat(kv_heads, groups, 1),
        layoutQ="TND",
        layoutKv="TND",
        maskType=3,
        blockShape=[x, y],
        quantType=5 if dtype == torch.float8_e4m3fn else 0,
        softmaxPrecision=0,
        residualBlockMode=0,
        returnSoftmaxlse=1,
        scaleValue=dim**-0.5,
        dstTypeMax=0.0,
        sequsedQOptional=torch.tensor(lengths, dtype=torch.int32),
        sequsedKvOptional=torch.full((batch,), skv, dtype=torch.int32),
    )
    strategy = dict(seqused_mode="variable" if q_lengths is not None else "full")
    return SimpleNamespace(kwargs=kw), SimpleNamespace(
        case_config=SimpleNamespace(strategy=strategy)
    )


class UnionBlockShapeTest(unittest.TestCase):
    def test_exact_mask_and_tail(self):
        for x in UNION_SIZES:
            with self.subTest(x=x):
                data, task = union_case(x)
                fixture = gbsa.prepare_union_inputs(data, task)
                self.assertEqual(fixture["s"]["block_x"], x)
                self.assertEqual(fixture["union"][0], [(0, 0), (0, x)])
                native = fixture["native"]
                self.assertEqual(native["count"].tolist(), [[8, 8]])
                # The first group sees through column 30. Only slot zero exists in the tail.
                expected = [
                    sum(1 << i for i in range(x) if col < 32 - x + i)
                    for col in range(32)
                ]
                self.assertEqual(native["mask"].tolist(), [[expected, [1] * 32]])

    def test_variable_lengths_keep_storage_offsets(self):
        for x in UNION_SIZES:
            with self.subTest(x=x):
                lengths = [x - 1, 0, 2 * x + 1, x + 1, x]
                data, task = union_case(x, q_lengths=lengths, kv_heads=2)
                # One block per token, chosen from a distinct padded source row.
                task.case_config.strategy["sparsity_ratio"] = 0.99
                raw = data.kwargs["sparseBlockIdx"]
                raw.copy_(torch.arange(30).view(2, 15, 1))
                fixture = gbsa.prepare_union_inputs(data, task)
                groups, selected, *_ = fixture["union"]
                self.assertEqual(
                    groups, [(0, 0), (2, 0), (2, x), (2, 2 * x), (3, 0), (3, x), (4, 0)]
                )
                self.assertEqual(fixture["native"]["idx"].shape, (2, 7, 8))
                # Batch 3 starts at stored row 9 but logical group 4.
                for head in (0, 1):
                    self.assertEqual(selected[3, head, x], [(head * 15 + 10) % 8])
                    self.assertEqual(fixture["native"]["count"][head, 5].item(), 1)
                    self.assertEqual(
                        fixture["native"]["mask"][head, 5].tolist(), [1] * 4 + [0] * 28
                    )

    def test_paged_variable_batch_reference(self):
        for layout_q, layout_kv in (("BSND", "PA_BBND"), ("BNSD", "PA_BNBD")):
            with self.subTest(layout_q=layout_q, layout_kv=layout_kv):
                data, task = union_case(
                    6, group=4, dim=256, q_lengths=[7, 0, 5], kv_heads=2
                )
                kw = data.kwargs
                kw.update(layoutQ=layout_q, layoutKv=layout_kv)
                q = kw["query"].view(3, 7, 8, 256)
                kw["query"] = q if layout_q == "BSND" else q.transpose(1, 2)
                # Each physical page and KV head has a distinct constant V.
                v = torch.arange(6).view(3, 1, 2, 1).expand(3, 128, 2, 256)
                kw["value"] = (
                    v if layout_kv == "PA_BBND" else v.transpose(1, 2)
                ).contiguous()
                kw["key"] = torch.zeros_like(kw["value"])
                kw["blockTableOptional"] = torch.tensor(
                    [[2], [1], [0]], dtype=torch.int32
                )
                fixture = gbsa.prepare_union_inputs(data, task)
                out, lse = gbsa._nq__union_reference(data, fixture, True)
                if layout_q == "BNSD":
                    out = out.transpose(1, 2)
                expected = torch.zeros_like(q)
                expected[0, :, :4] = 4
                expected[0, :, 4:] = 5
                expected[2, :5, 4:] = 1
                torch.testing.assert_close(out, expected)
                self.assertTrue((lse[1] == gbsa.EMPTY_LSE).all())
                self.assertTrue((lse[2, :, 5:] == gbsa.EMPTY_LSE).all())

    def test_tile_boundaries(self):
        # G=8 crosses both the 32-row and 64-row boundaries.
        for x, narrow, wide, fp8 in (
            (2, 512, 256, 128),
            (4, 512, 256, 128),
            (6, 256, 256, 128),
            (8, 256, 256, 128),
            (10, 128, 128, 256),
            (16, 128, 128, 256),
        ):
            with self.subTest(x=x):
                self.assertEqual(gbsa._union_kv_tile(8, x, 128, 0), narrow)
                self.assertEqual(gbsa._union_kv_tile(8, x, 256, 0), wide)
                self.assertEqual(gbsa._union_kv_tile(8, x, 128, 5), fp8)

    def test_invalid_group_size(self):
        for x in (0, 1, 3, 15, 17, 18):
            data, task = union_case(8)
            data.kwargs["blockShape"][0] = x
            with self.subTest(x=x), self.assertRaisesRegex(ValueError, "blockShapeX"):
                gbsa.prepare_union_inputs(data, task)
        with self.assertRaisesRegex(ValueError, "groupSize"):
            gbsa.prepare_union_inputs(*union_case(16, group=9))

    @patch.object(gbsa, "union_cube", lambda a, b: a.float() @ b.float())
    def test_golden_and_split_replay(self):
        # Split the first of two groups at block 4, then leave the tail whole.
        words = unified(2, [2, 0, 2, 2, 1, 0, 4, 0, 0, 0, 2], 2, 1, 2)
        for x in UNION_SIZES:
            lengths = torch.arange(32 - x, 33)
            expected = (torch.arange(32) % 8).float().cumsum(0)[lengths - 1] / lengths
            for dtype in DTYPES:
                with self.subTest(x=x, dtype=dtype):
                    data, task = union_case(x, dtype)
                    fixture = gbsa.prepare_union_inputs(data, task)
                    ref = (
                        gbsa._fp8__union_reference
                        if data.kwargs["quantType"]
                        else gbsa._nq__union_reference
                    )
                    gt, gt_lse = ref(data, fixture, True)
                    bm, bm_lse = ref(data, fixture, False, words)
                    torch.testing.assert_close(
                        gt, expected[:, None, None].expand_as(gt)
                    )
                    torch.testing.assert_close(gt_lse.flatten(), lengths.float().log())
                    torch.testing.assert_close(
                        bm, gt.to(data.kwargs["attentionOut"].dtype).float()
                    )
                    torch.testing.assert_close(bm_lse, gt_lse)

    @unittest.skipUnless(
        os.getenv("GBSA_DEVICE") and os.getenv("GBSA_OPAPI_LIB"),
        "requires an Ascend 950 package",
    )
    def test_native_union(self):
        for x in UNION_SIZES:
            for dtype in DTYPES:
                with self.subTest(x=x, dtype=dtype):
                    data, task = union_case(x, dtype, group=8)
                    fixture = gbsa.prepare_union_inputs(data, task)
                    op = gbsa.Native(fixture)
                    try:
                        op()
                        out, lse = op.result()
                        ref = (
                            gbsa._fp8__union_reference
                            if data.kwargs["quantType"]
                            else gbsa._nq__union_reference
                        )
                        expected, expected_lse = ref(data, fixture, False, op.metadata)
                        torch.testing.assert_close(
                            out, expected, rtol=0.005, atol=0.001
                        )
                        torch.testing.assert_close(
                            lse, expected_lse, rtol=1e-5, atol=1e-5
                        )
                    finally:
                        op.close()


if __name__ == "__main__":
    unittest.main()
