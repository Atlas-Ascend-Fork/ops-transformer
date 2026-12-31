#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate the public engram_fetch_train schema on Meta and NPU dispatch."""

import unittest
from collections import namedtuple
from dataclasses import fields
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from cann_ops_transformer.ops.mc2.common.elastic_buffer import (
    _ENGRAM_DTYPE_TO_INT,
    _ENGRAM_SF_DTYPES,
    ElasticBuffer,
    EngramFetchCtx,
    engram_fetch_train,
)


OP = torch.ops.cann_ops_transformer.engram_fetch_train
SLOT_WORDS = 8  # 32 bytes per int32 counter slot
MIN_CAPACITY_PER_RANK = 128


def expected_run_words(tokens, ranks):
    # Count occupied slots independently of the production offset calculation.
    token_slots = -(-tokens // SLOT_WORDS)
    recv_slots = -(-ranks // SLOT_WORDS)
    metadata_slots = token_slots + token_slots + ranks + recv_slots + 1
    capacity = max(MIN_CAPACITY_PER_RANK, tokens) * ranks
    return metadata_slots * SLOT_WORDS + capacity


TrainArgs = namedtuple(
    "TrainArgs",
    "context indices hidden_size num_entries dtype local_storage_addr sf_dtype sf_packs "
    "sf_table_addr num_max_tokens_per_rank comm_buffer_size rank_size",
)


def call_args(
    sf_dtype,
    sf_packs,
    device,
    num_tokens=128,
    *,
    hidden_size=128,
    dtype=torch.bfloat16,
    rank_size=4,
    ranks_per_supernode=None,
):
    args = TrainArgs(
        torch.empty(4100, dtype=torch.int32, device=device),
        torch.empty(num_tokens, dtype=torch.int32, device=device),
        hidden_size,
        16384,
        _ENGRAM_DTYPE_TO_INT[dtype],
        torch.empty(1, dtype=torch.int64, device=device),
        sf_dtype,
        sf_packs,
        torch.empty(1, dtype=torch.int64, device=device),
        max(MIN_CAPACITY_PER_RANK, num_tokens),
        419430400,
        rank_size,
    )
    if ranks_per_supernode is not None:
        args += (ranks_per_supernode,)
    return args


class EngramFetchTrainSchemaTest(unittest.TestCase):
    def assert_invalid(self, sf_dtype, sf_packs, message):
        with FakeTensorMode():
            args = call_args(sf_dtype, sf_packs, device="cpu")
            with self.assertRaises(RuntimeError) as context:
                OP(*args)
        self.assertIn(message, str(context.exception))

        if not torch.npu.is_available():
            self.skipTest("The real dispatch path requires an NPU device")
        torch.npu.set_device(0)
        args = call_args(sf_dtype, sf_packs, device="npu")
        with self.assertRaises(RuntimeError) as context:
            OP(*args)
        self.assertIn(message, str(context.exception))

    def test_training_meta_uses_1d_perm(self):
        with FakeTensorMode():
            for dtype, hidden, packs in (
                (torch.float32, 256, 0),
                (torch.bfloat16, 256, 0),
                (torch.float16, 128, 0),
                (torch.float8_e4m3fn, 256, 8),
                (torch.float8_e5m2, 576, 18),
                (torch.float32, 256, 1),
                (torch.float32, 100, 0),
                (torch.bfloat16, 6144, 0),
            ):
                for rank_size, rps in ((4, None), (129, None), (8, 4), (256, 256)):
                    with self.subTest(
                        dtype=dtype,
                        hidden=hidden,
                        packs=packs,
                        rank_size=rank_size,
                        rps=rps,
                    ):
                        args = call_args(
                            torch.float32,
                            packs,
                            device="cpu",
                            hidden_size=hidden,
                            dtype=dtype,
                            rank_size=rank_size,
                            ranks_per_supernode=rps,
                        )
                        fetched, fetched_sf, perm, *counts = OP(*args)
                        self.assertEqual(fetched.shape, (128, hidden))
                        self.assertEqual(perm.shape, (128,))
                        self.assertEqual(perm.dtype, torch.int32)
                        self.assertEqual(
                            [count.shape for count in counts],
                            [
                                (rank_size * SLOT_WORDS,),
                                (rank_size,),
                                (128 * rank_size,),
                                (1,),
                            ],
                        )

    def test_buffer_keeps_run_metadata_per_fetch(self):
        self.assertEqual(len(fields(EngramFetchCtx)), 5)
        with FakeTensorMode():
            args = call_args(
                torch.float32, 0, "cpu", dtype=torch.float32, hidden_size=256
            )
            buf = SimpleNamespace(
                _with_grad=True,
                _engram_context_tensor=args.context,
                _engram_hidden_size=args.hidden_size,
                _engram_num_entries=args.num_entries,
                _engram_dtype=torch.float32,
                _local_storage_addr=args.local_storage_addr,
                _engram_sf=None,
                _engram_sf_dtype=args.sf_dtype,
                _engram_sf_packs=0,
                _num_max_tokens_per_rank=args.num_max_tokens_per_rank,
                _comm_buffer_size=args.comm_buffer_size,
                _rank_size=args.rank_size,
                _get_ranks_per_supernode_attr=lambda: 0,
                _check_engram_fetch_ready=lambda ids: None,
                _check_engram_fetch_grad=lambda grad, ctx: None,
            )
            capacity = args.num_max_tokens_per_rank * args.rank_size
            contexts = []
            for n in (0, 17, 128):
                ids = torch.empty(n, dtype=torch.int32)
                fetched, ctx = ElasticBuffer.engram_fetch(buf, ids)()
                self.assertEqual(ctx.perm.shape, (n,))
                self.assertEqual(
                    ctx._runs.shape, (expected_run_words(n, buf._rank_size),)
                )
                self.assertEqual(ctx.recv_local_entry.shape, (capacity,))
                contexts.append((fetched, ctx))
            buf._get_ranks_per_supernode_attr = lambda: 2
            _, rail = ElasticBuffer.engram_fetch(buf, args.indices)()
            self.assertIsNone(rail._runs)
            buf._get_ranks_per_supernode_attr = lambda: 0
        # Out-of-order backward must recover the right fetch. Rebuilding a
        # legacy context from the public tensors should still dispatch perm[N].
        with patch.object(
            torch.ops.cann_ops_transformer, "engram_fetch_grad"
        ) as grad_op:
            grad_op.return_value = (
                torch.empty(capacity, args.hidden_size),
                torch.empty(capacity),
                torch.tensor([1]),
            )
            for grad, ctx in reversed(contexts):
                ElasticBuffer.engram_fetch_grad(buf, grad, ctx)
                self.assertIs(grad_op.call_args.args[2], ctx._runs)
                legacy = EngramFetchCtx(*(getattr(ctx, f.name) for f in fields(ctx)))
                ElasticBuffer.engram_fetch_grad(buf, grad, legacy)
                self.assertIs(grad_op.call_args.args[2], ctx.perm)

    def test_training_meta_permutation_limit(self):
        limit = torch.iinfo(torch.int32).max
        with FakeTensorMode():
            args = call_args(torch.float32, 0, "cpu", num_tokens=limit, rank_size=1)
            self.assertEqual(OP(*args)[2].shape, (limit,))
            with self.assertRaisesRegex(
                RuntimeError, "num_tokens must not exceed INT32_MAX"
            ):
                OP(
                    *call_args(
                        torch.float32, 0, "cpu", num_tokens=limit + 1, rank_size=1
                    )
                )

    def test_direct_training_receive_capacity(self):
        limit = torch.iinfo(torch.int32).max
        args = call_args(torch.float32, 0, "meta", rank_size=1)._replace(
            num_max_tokens_per_rank=limit
        )
        self.assertEqual(OP(*args)[5].shape, (limit,))
        args = args._replace(num_max_tokens_per_rank=limit + 1)
        with self.assertRaisesRegex(RuntimeError, "training receive capacity"):
            OP(*args)

    def test_rail_training_receive_capacity(self):
        ranks = 256
        limit = torch.iinfo(torch.int32).max // ranks
        args = call_args(torch.float32, 0, "meta", rank_size=ranks)
        for topology in (0, 128):
            with self.subTest(ranks_per_supernode=topology):
                valid = args._replace(num_max_tokens_per_rank=limit)
                self.assertEqual(OP(*valid, topology)[5].shape, (limit * ranks,))
                with self.assertRaisesRegex(RuntimeError, "training receive capacity"):
                    OP(*args._replace(num_max_tokens_per_rank=limit + 1), topology)

    def test_private_run_words(self):
        op = torch.ops.cann_ops_transformer._engram_fetch_train_with_runs
        for n in (0, 6, 128):
            args = call_args(torch.float32, 0, "meta", num_tokens=n, rank_size=2)
            words = expected_run_words(n, 2)
            self.assertEqual(op(words, *args)[2].shape, (words,))
            for invalid in (0, words - 1, words + 1, 1 << 50):
                with self.assertRaisesRegex(
                    RuntimeError, "invalid private Engram context size"
                ):
                    op(invalid, *args)

        # Cross both the token and receive-count alignment boundaries.
        for ranks in (SLOT_WORDS - 1, SLOT_WORDS, SLOT_WORDS + 1):
            for n in (SLOT_WORDS - 1, SLOT_WORDS, SLOT_WORDS + 1):
                args = call_args(
                    torch.float32,
                    0,
                    "meta",
                    num_tokens=n,
                    rank_size=ranks,
                    ranks_per_supernode=ranks,
                )
                words = expected_run_words(n, ranks)
                self.assertEqual(op(words, *args)[2].shape, (words,))

        rail = call_args(torch.float32, 0, "meta", rank_size=4, ranks_per_supernode=2)
        with self.assertRaisesRegex(RuntimeError, "requires the direct path"):
            op(expected_run_words(MIN_CAPACITY_PER_RANK, 4), *rail)

    def test_training_cpp_bounds_before_allocation(self):
        if not torch.npu.is_available():
            self.skipTest("The C++ extension requires an NPU environment")
        # Call the binding directly to bypass Meta dispatch. The tensors only
        # describe shapes, so the check never needs a multi-GiB allocation.
        limit = torch.iinfo(torch.int32).max
        args = call_args(torch.float32, 0, "meta", rank_size=2)
        words = expected_run_words(args.indices.size(0), 2)
        for invalid in (-1, words - 1, words + 1, 1 << 50):
            with self.assertRaisesRegex(
                RuntimeError, "invalid private Engram context size"
            ):
                engram_fetch_train(*args, perm_words=invalid)
        args = call_args(torch.float32, 0, "meta", num_tokens=limit + 1, rank_size=1)
        with self.assertRaisesRegex(
            RuntimeError, "num_tokens must not exceed INT32_MAX"
        ):
            engram_fetch_train(*args)
        args = call_args(torch.float32, 0, "meta", rank_size=2)._replace(
            num_max_tokens_per_rank=limit // 2 + 1
        )
        with self.assertRaisesRegex(RuntimeError, "training receive capacity"):
            engram_fetch_train(*args)

    def test_legacy_graph_passes_context_directly_to_grad(self):
        # The original graph calls the raw op with five context tensors and
        # narrows the two full-capacity outputs outside the captured graph.
        with FakeTensorMode():
            for n in (0, 1, 97, 128):
                args = call_args(
                    torch.float32, 0, "cpu", num_tokens=n, dtype=torch.float32
                )
                fetched, _, perm, send, recv, entries, count = OP(*args)
                self.assertEqual(perm.shape, (n,))
                self.assertEqual(perm.dtype, torch.int32)
                grad, unique, k = torch.ops.cann_ops_transformer.engram_fetch_grad(
                    args.context,
                    torch.empty_like(fetched),
                    perm,
                    send,
                    recv,
                    entries,
                    count,
                    args.num_entries,
                    args.comm_buffer_size,
                    args.num_max_tokens_per_rank,
                    args.rank_size,
                )
                capacity = args.num_max_tokens_per_rank * args.rank_size
                self.assertEqual(grad.shape, (capacity, fetched.size(1)))
                self.assertEqual(unique.shape, (capacity,))
                self.assertEqual(k.shape, (1,))

    def test_backward_wrapper_validates_context_shapes(self):
        buffer = SimpleNamespace(
            _with_grad=True,
            _engram_fetch_in_progress=False,
            _engram_context_tensor=object(),
            _engram_dtype=torch.float32,
            _engram_sf=None,
            _engram_hidden_size=256,
            _rank_size=2,
            _num_max_tokens_per_rank=128,
        )
        grad = torch.empty(128, 256, dtype=torch.float32)
        ctx = EngramFetchCtx(
            *(torch.empty(n, dtype=torch.int32) for n in (128, 16, 2, 256, 1))
        )
        # Exercise the Python checks before dispatch without requiring an NPU or a process group.
        with patch("torch.device", return_value=grad.device):
            ElasticBuffer._check_engram_fetch_grad(buffer, grad, ctx)
            ctx._runs = torch.empty(2 * 128 + 16 + 8 + 8 + 256, dtype=torch.int32)
            ElasticBuffer._check_engram_fetch_grad(buffer, grad, ctx)
            ctx._runs = ctx._runs[:-1]
            with self.assertRaisesRegex(RuntimeError, "private Engram run context"):
                ElasticBuffer._check_engram_fetch_grad(buffer, grad, ctx)
            ctx._runs = None
            with self.assertRaisesRegex(RuntimeError, "row count"):
                ElasticBuffer._check_engram_fetch_grad(buffer, grad[:-1], ctx)
            ctx.recv_counts = ctx.recv_counts.view(1, 2)
            with self.assertRaisesRegex(RuntimeError, "recv_counts must be 1D"):
                ElasticBuffer._check_engram_fetch_grad(buffer, grad, ctx)
            ctx.recv_counts = ctx.recv_counts.view(2)
            ctx.perm = torch.empty(2, 129, dtype=torch.int32)
            with self.assertRaisesRegex(RuntimeError, "perm must be 1D"):
                ElasticBuffer._check_engram_fetch_grad(buffer, grad, ctx)

    def test_meta_and_real_reject_negative_sf_packs(self):
        self.assert_invalid(
            torch.float32,
            -1,
            "sf_packs must be non-negative, got -1",
        )

    def test_meta_and_real_reject_invalid_sf_dtype(self):
        for sf_dtype in (torch.float16, torch.bfloat16):
            with self.subTest(sf_dtype=sf_dtype):
                self.assert_invalid(
                    sf_dtype,
                    0,
                    "sf_dtype must be float32 or float8_e8m0fnu",
                )

    def test_meta_accept_supported_sf_dtypes(self):
        # Zero-row real dispatch now enters the cross-rank exchange and requires a live
        # communication domain (covered by the void case in test_engram_train_dedup.py);
        # a dummy context can no longer short-circuit the launch.
        for sf_dtype in _ENGRAM_SF_DTYPES:
            with self.subTest(sf_dtype=sf_dtype), FakeTensorMode():
                result = OP(*call_args(sf_dtype, 40, device="cpu", num_tokens=0))
                self.assertEqual(result[1].shape, (0, 40))
                self.assertEqual(result[1].dtype, sf_dtype)

    def test_meta_accept_zero_sf_packs(self):
        # Same as above: zero-row real dispatch needs a live communication domain.
        with FakeTensorMode():
            result = OP(*call_args(torch.float32, 0, device="cpu", num_tokens=0))
            self.assertEqual(result[1].shape, (0,))
            self.assertEqual(result[1].dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
