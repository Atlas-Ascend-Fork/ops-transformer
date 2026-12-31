# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU tests for A5 low-latency routing and shared-window sizing."""

import ast
from pathlib import Path
from types import SimpleNamespace
from threading import Lock
import unittest
from weakref import WeakKeyDictionary


class Group:
    def __init__(self, name):
        self.name = name

    def get_hccl_comm_name(self, *args, **kwargs):
        return self.name


class Context:
    def __init__(self, name):
        self.name = name

    def clone(self):
        return Context(self.name)

    def copy_(self, other):
        self.name = other.name


def check(value, message):
    if not value:
        raise ValueError(message())


class LowLatencyBufferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = (
            Path(__file__).resolve().parents[2]
            / "torch_extension/moe_distribute_buffer.py"
        )
        tree = ast.parse(path.read_text(encoding="utf-8"))
        tree.body = [
            item
            for item in tree.body
            if isinstance(item, (ast.FunctionDef, ast.ClassDef))
        ]
        cls.props = SimpleNamespace(vector_core_num=64)
        npu = SimpleNamespace(
            get_device_name=lambda: "Ascend950",
            current_device=lambda: 0,
            synchronize=lambda: None,
            get_device_properties=lambda _: cls.props,
        )
        dist = SimpleNamespace(get_rank=lambda _: 0, get_world_size=lambda _: 8)
        torch = SimpleNamespace(npu=npu, _check=check, distributed=dist)

        def manager(name, world_size, **kwargs):
            def create_context(**_):
                if name == "invalid":
                    raise RuntimeError("registration failed")
                return Context(name)

            return SimpleNamespace(
                create_context=create_context,
                urma_context=Context(name),
                ccl_buffer_size=kwargs["customCclBufferSize"] or 80 * 1024 * 1024,
            )

        ns = {
            "torch": torch,
            "torch_npu": torch,
            "CommContextManager": manager,
            "Lock": Lock,
            "WeakKeyDictionary": WeakKeyDictionary,
        }
        exec(compile(tree, str(path), "exec"), ns)
        cls.buffer = ns["MoeDistributeBuffer"]

    def test_large_window(self):
        # (world size, maxBS, H, experts, K, AIV, expected HCCL MB).
        for ep, bs, hidden, experts, k, cores, expected in (
            (2, 513, 1024, 2, 1, 1, 2),
            (8, 513, 8192, 2048, 32, 64, 151),
            (16, 1024, 3584, 896, 16, 1, 77),
            (32, 2048, 1025, 256, 8, 64, 30),
            (64, 1025, 8192, 128, 6, 1, 240),
            (1024, 513, 1024, 1024, 1, 64, 397),
            # Exactly 24 MiB with 7 KiB reserved. The 8th KiB requires another HCCL MB.
            (8, 2215, 1024, 8, 4, 64, 13),
            # Exactly 32 MiB before adding the 16 KiB default rank offset.
            (16, 515, 2048, 16, 4, 64, 17),
        ):
            with self.subTest(ep=ep, bs=bs, cores=cores):
                self.props.vector_core_num = cores
                self.assertEqual(
                    self.buffer.get_low_latency_ccl_buffer_size(
                        ep, bs, hidden, experts, k
                    ),
                    expected,
                )

    def test_large_window_shared_expert(self):
        self.assertEqual(
            self.buffer.get_low_latency_ccl_buffer_size(8, 513, 8192, 1792, 32, 1, 1),
            155,
        )

    def test_hierarchy_is_not_a_low_latency_mode(self):
        buf = self.buffer.__new__(self.buffer)
        buf._is_a5 = True
        for bs in (512, 513):
            with self.subTest(bs=bs), self.assertRaises(ValueError):
                buf._resolve_context("hierarchy", bs)
            with self.subTest(bs=bs), self.assertRaises(ValueError):
                self.buffer.get_low_latency_ccl_buffer_size(
                    8, bs, 2048, 8, 4, comm_alg="hierarchy"
                )

    def test_custom_window_ownership_and_group_change(self):
        first, second = Group("first"), Group("second")
        buf = self.buffer(first, 40)
        owner = buf._ctx_manager
        del buf
        buf = self.buffer(first, 40)
        other = self.buffer(first, 40)
        self.assertIs(buf._ctx_manager, owner)
        with self.assertRaises(ValueError):
            self.buffer(first, 80)
        mte, urma = buf.context, buf._urma_context
        with self.assertRaisesRegex(RuntimeError, "registration failed"):
            buf.update_ctx(Group("invalid"))
        self.assertIs(buf.group, first)
        self.assertEqual((mte.name, urma.name), ("first", "first"))
        buf.update_ctx(second)
        self.assertIsNot(buf._ctx_manager, owner)
        self.assertIs(buf.context, mte)
        self.assertIs(buf._urma_context, urma)
        self.assertEqual((mte.name, urma.name), ("second", "second"))
        self.assertEqual(other.context.name, "first")
        self.assertEqual(other._urma_context.name, "first")
        buf.update_ctx(first)
        self.assertIs(buf._ctx_manager, owner)
        self.assertEqual((mte.name, urma.name), ("first", "first"))

    def test_window_reuse(self):
        group = Group("ep")
        for size, offset in ((40, 0), (0, 8 * 1024)):
            buf = self.buffer(group, ccl_buffer_size=size)
            self.assertEqual(
                buf._resolve_context("", 512), (buf.context, buf.ccl_buffer_size)
            )
            self.assertEqual(
                buf._resolve_context("", 513),
                (buf._urma_context, buf.ccl_buffer_size - offset),
            )
            self.assertEqual(
                buf._resolve_context("", 512), (buf.context, buf.ccl_buffer_size)
            )
        buf.ccl_buffer_size = buf._urma_offset
        with self.assertRaises(ValueError):
            buf._resolve_context("", 513)


if __name__ == "__main__":
    unittest.main()
