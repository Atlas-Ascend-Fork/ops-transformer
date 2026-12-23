# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""CPU checks for the GBSA ATK reference using the v11 INT32 wire format."""

import unittest
from unittest.mock import patch

import torch

import executor_aclnnGenericBlockSparseAttention as gbsa


def unified(tasks, sections, cores, combines, partials, capacity=1024):
    # Use a nonzero tail to catch decoding past metadataUsedSize.
    words = torch.full((capacity,), -1, dtype=torch.int32)
    words[:336] = 0
    flags = 6 | (64 if sections else 0) | int(partials > 0)
    words[:11] = torch.tensor(
        [
            0x5341534D,
            11,
            336 + len(sections),
            min(tasks, cores),
            tasks,
            cores,
            int(partials > 0),
            combines,
            flags,
            0,
            partials,
        ]
    )
    words[336 : 336 + len(sections)] = torch.tensor(sections, dtype=torch.int32)
    return words


class MetadataV11Test(unittest.TestCase):
    def test_legacy_table(self):
        words = torch.zeros(1024, dtype=torch.int32)
        words[:11] = torch.tensor([0x5341534D, 11, 336, 1, 1, 2, 3, 1, 3, 6, 2])
        words[16:24] = torch.tensor([0, 1, 0, 3, 0, 1, 3, 6])
        words[176:180] = torch.tensor([0, 0, 0, 2])
        plan = gbsa._metadata_splits(words, [1], 1)
        self.assertEqual(list(plan[0].intervals(range(6))), [(0, 3), (3, 6)])

    def test_empty_and_whole_rows(self):
        empty = unified(0, [], 0, 0, 0)
        self.assertEqual(gbsa._metadata_splits(empty, [0, 0], 2), {})
        words = unified(4, [2, 0, 4, 3, 0, 1, 3], 3, 0, 0)
        self.assertEqual(gbsa._metadata_splits(words, [2], 2), {})

    def test_one_row_sixteen_cores(self):
        cuts = [v for i in range(1, 16) for v in (0, i * 32)]
        words = unified(1, [2, 0, 1, 16, 1, *cuts, 0, 0, 0, 16], 16, 1, 16)
        self.assertEqual(int(words[2]), 375)
        split = gbsa._metadata_splits(words, [1], 1)[0]
        self.assertEqual(
            list(split.intervals(range(512))), [(i, i + 32) for i in range(0, 512, 32)]
        )

    def test_mixed_sections_reset_partial_slots(self):
        # Q units per batch are 0, 3, 2. Section rows 4 and 9 map to tasks 3 and 9.
        sections = [
            [2, 0, 2, 2, 0, 1],
            [2, 2, 6, 3, 1, 3, 0, 4, 2, 3, 1, 0, 2],
            [1, 6, 8, 2, 0, 4, 0, 3, 2, 0, 7],
            [1, 6, 8, 1, 4, 8, 1, 3, 2, 0],
            [1, 6, 8, 2, 8, 12, 2, 3, 2, 0, 7],
            [2, 8, 10, 2, 1, 9, 1, 9, 0, 0, 2],
        ]
        words = unified(10, sum(sections, []), 3, 1, 2, capacity=2048)
        for x in range(2, 17, 2):
            with self.subTest(block_x=x):
                plan = gbsa._metadata_splits(words, [0, 2 * x + 1, x + 1], 2, q_unit=x)
                self.assertEqual(set(plan), {3, 6, 8, 9})
                self.assertEqual(plan[3].cuts, (2,))
                self.assertEqual(plan[9].cuts, (1,))
                self.assertTrue(plan[6].l1)
                # The middle KV chunk is empty. The implicit tail belongs to the last chunk.
                self.assertEqual(
                    list(plan[6].intervals([0, 1, 3, 10])), [(0, 3), (3, 4)]
                )
                self.assertEqual(
                    list(plan[8].intervals(torch.tensor([4, 7]))), [(0, 2)]
                )

    def test_l1_online_merge_with_empty_rows(self):
        split = gbsa._RowSplit((4, 8), l1=True)
        parts = [torch.tensor([[x], [0.0]]) for x in (1.0, 3.0, 7.0)]
        logs = [torch.tensor([x, gbsa.EMPTY_LSE]) for x in (0.0, gbsa.EMPTY_LSE, 0.0)]
        out, lse = gbsa._merge_partials(parts, logs, split)
        torch.testing.assert_close(out, torch.tensor([[4.0], [0.0]]))
        torch.testing.assert_close(lse, torch.tensor([0.69314718, gbsa.EMPTY_LSE]))

    @patch.dict("os.environ", GBSA_BM_NUMERICS="cpu")
    def test_regular_bm_replays_both_levels(self):
        # The two heads share slot 0. QK is zero so each row is a simple mean.
        words = unified(
            2,
            [
                *[1, 0, 1, 1, 0, 4, 0, 2, 0, 0],
                *[1, 0, 1, 1, 4, 12, 1, 2, 0, 0],
                *[2, 1, 2, 2, 1, 1, 2, 1, 0, 0, 2],
            ],
            2,
            1,
            2,
        )
        q = torch.zeros(1, 2, 128, dtype=torch.float16)
        k = torch.zeros(12, 2, 128, dtype=q.dtype)
        v = torch.arange(12, dtype=q.dtype)[:, None, None].expand_as(k).contiguous()
        idx = torch.tensor([[[1, 2, 7, 9]], [[0, 3, 9, 10]]], dtype=torch.int32)
        counts = torch.full((2, 1), 4, dtype=torch.int32)
        out, _, lse, _ = gbsa._nq__TestGenericBlockSparseAttentionTorch().calc_data(
            q,
            k,
            v,
            idx,
            counts,
            None,
            [1, 1],
            [1],
            [12],
            1.0,
            0,
            is_benchmark=False,
            layout_kv="TND",
            mask_mode=0,
            metadata=words,
        )
        expected = torch.tensor([4.75, 5.5])[None, :, None].expand_as(out)
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(lse, torch.full_like(lse, 4.0).log())

    def test_reject_invalid_protocol_and_cuts(self):
        words = unified(1, [2, 0, 1, 2, 1, 0, 2, 0, 0, 0, 2], 2, 1, 2)
        for index, value in ((1, 8), (2, 346), (2, 1025), (336, 3), (343, 1), (345, 1)):
            with self.subTest(index=index, value=value):
                bad = words.clone()
                bad[index] = value
                with self.assertRaises(ValueError):
                    gbsa._metadata_splits(bad, [1], 1)


if __name__ == "__main__":
    unittest.main()
