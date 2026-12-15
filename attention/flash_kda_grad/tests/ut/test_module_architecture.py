# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Architecture and mocked DSL integration checks; no Torch/CANN installation needed."""

import ast
import subprocess
import sys
import unittest
from pathlib import Path


_OPERATOR = Path(__file__).resolve().parents[2]
_MODULES = {
    "flash_kda_grad",
    "flash_kda_grad_metadata",
    "flash_kda_grad_persistent",
    "flash_kda_grad_staged",
    "flash_kda_grad_state",
    "flash_kda_grad_chunk",
    "flash_kda_grad_causal",
    "flash_kda_grad_outputs",
    "flash_kda_grad_recompute",
    "flash_kda_grad_buffer",
    "flash_kda_grad_check",
    "flash_kda_grad_kernel",
}


def _trees():
    return {
        p.stem: ast.parse(p.read_text(encoding="utf-8"))
        for p in (_OPERATOR / "op_dsl" / "arch92").glob("*.py")
    }


def _device_methods(module, name, methods, namespace):
    """Execute selected DSL method bodies against CPU operation adapters."""
    node = next(
        n
        for n in _trees()[module].body
        if isinstance(n, ast.ClassDef) and n.name == name
    )
    node.body = [n for n in node.body if getattr(n, "name", None) in methods]
    node.decorator_list = []
    for method in node.body:
        method.decorator_list = []
        for arg in method.args.args:
            arg.annotation = None
    tree = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(tree, module, "exec"), namespace)
    return namespace[name]


def _device_functions(module, names, namespace, constants=False):
    nodes = []
    for node in _trees()[module].body:
        if (
            constants
            and isinstance(node, ast.Assign)
            and all(
                isinstance(target, ast.Name)
                and target.id.isupper()
                and not target.id.startswith("_")
                for target in node.targets
            )
        ):
            nodes.append(node)
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            node.returns = None
            for arg in node.args.args:
                arg.annotation = None
            nodes.append(node)
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
            module,
            "exec",
        ),
        namespace,
    )


class ArchitectureTest(unittest.TestCase):
    def test_causal_contraction_matches_relative_gate_derivatives(self):
        import numpy as np
        from contextlib import nullcontext
        from types import SimpleNamespace

        def load(source, offset):
            return source.reshape(-1)[offset : offset + 64].copy()

        def store(destination, offset, value, mask):
            destination.reshape(-1)[offset : offset + 64] = value

        namespace = {
            "vf": lambda **kw: nullcontext(),
            "const_expr": bool,
            "CHUNK_SIZE": 64,
            "D_HALF": 64,
            "dtypes": SimpleNamespace(float32=np.float32),
            "create_mask": lambda **kw: None,
            "vdups": lambda value, dtype, **kw: np.full(64, value, dtype=dtype),
            "vload": load,
            "vstore": store,
            "vload_broadcast": lambda source, offset: np.full(
                64, source.reshape(-1)[offset], dtype=np.float32
            ),
            "vstore_first": lambda destination, offset, value: destination.reshape(
                -1
            ).__setitem__(offset, value[0]),
            "vmem_bar": lambda kind: None,
            "vreduce_sum": lambda value, **kw: np.full(
                64, np.sum(value, dtype=np.float32), dtype=np.float32
            ),
            "vexp": lambda value, **kw: np.exp(value),
        }
        for name, op in (
            ("vadd", np.add),
            ("vsub", np.subtract),
            ("vmul", np.multiply),
            ("vmuls", np.multiply),
        ):
            namespace[name] = lambda a, b, _op=op, **kw: _op(a, b)
        causal = next(
            n
            for n in _trees()["flash_kda_grad_causal"].body
            if isinstance(n, ast.ClassDef) and n.name == "DirectCausalDeltaVector"
        )
        methods = {"_compute"} | {
            n.name
            for n in causal.body
            if isinstance(n, ast.FunctionDef) and n.name.startswith("_direct_")
        }
        vector_type = _device_methods(
            "flash_kda_grad_causal", "DirectCausalDeltaVector", methods, namespace
        )
        rng = np.random.default_rng(507015)
        q, k = (rng.normal(size=(64, 64)).astype(np.float32) for _ in range(2))
        beta = rng.uniform(-1, 1, 64).astype(np.float32)
        beta[::7] = 0
        for valid in (0, 1, 17, 63, 64):
            for bounded in (False, True):
                with self.subTest(valid=valid, bounded=bounded):
                    gamma = (
                        -rng.uniform(0, 5, (64, 64)).cumsum(0)
                        if bounded
                        else rng.normal(size=(64, 64))
                    )
                    gamma = gamma.astype(np.float32)
                    a = np.tril(rng.normal(size=(64, 64))).astype(np.float32)
                    lower = np.tril(rng.normal(size=(64, 64)), -1).astype(np.float32)
                    vector = vector_type.__new__(vector_type)
                    vector.beta = beta
                    vector.dq, vector.dk, dg = (
                        np.full((64, 64), np.nan, np.float32) for _ in range(3)
                    )
                    db = np.full(64, np.nan, np.float32)
                    vector._compute(
                        q, k, gamma.copy(), a, lower, dg, db, valid, bounded
                    )
                    # Independent FP64 Jacobian of the two triangular contractions.
                    x, y = q[:valid].astype(np.float64), k[:valid].astype(np.float64)
                    g = gamma[:valid].astype(np.float64)
                    decay = np.exp(g[:, None] - g[None, :])
                    aw = a[:valid, :valid, None] * decay
                    lw = lower[:valid, :valid, None] * decay
                    bw = lw * beta[:valid, None, None]
                    term = aw * x[:, None] * y[None, :] + bw * y[:, None] * y[None, :]
                    expected = (
                        (aw * y[None, :]).sum(1),
                        (aw * x[:, None]).sum(0)
                        + (bw * y[None, :]).sum(1)
                        + (bw * y[:, None]).sum(0),
                        term.sum(1) - term.sum(0),
                        (lw * y[:, None] * y[None, :]).sum((1, 2)),
                    )
                    for actual, reference in zip(
                        (vector.dq, vector.dk, dg, db), expected
                    ):
                        self.assertTrue(np.isfinite(actual).all())
                        np.testing.assert_allclose(
                            actual[:valid], reference, rtol=5e-5, atol=2e-4
                        )
                        np.testing.assert_array_equal(actual[valid:], 0)

    def test_centered_cube_causal_matches_fp64_with_real_buffer_aliases(self):
        import numpy as np
        from collections import Counter
        from contextlib import nullcontext
        from types import SimpleNamespace

        class Tensor:
            def __init__(self, data, nz=False):
                self.data, self.shape, self.dtype = data, data.shape, data.dtype
                self.nz = nz
                self.physical_layout = SimpleNamespace(
                    stride=tuple(i // data.itemsize for i in data.strides)
                )

            def logical(self):
                if self.nz:
                    rows, cols = self.shape
                    return (
                        self.data.reshape(cols // 16, rows // 16, 16, 16)
                        .transpose(1, 2, 0, 3)
                        .reshape(rows, cols)
                    )
                return self.data

            def permute(self, axes):
                return Tensor(self.logical().transpose(axes))

            def ptr(self, index):
                return self, index

        def tile(source, shape, index):
            if len(shape) == 1:
                start = shape[0] * index[0]
                return Tensor(source.data[start : start + shape[0]])
            data = source.logical().reshape(source.shape[-2:])
            row, col = (size * i for size, i in zip(shape, index))
            return Tensor(data[row : row + shape[0], col : col + shape[1]])

        def view(
            source,
            *,
            layout=None,
            dtype=None,
            data_format=None,
            physical_layout=None,
            offset=0,
        ):
            shape = layout or source.shape
            value = Tensor(
                source.data.view(np.uint8)
                .reshape(-1)[offset:]
                .view(dtype or source.dtype)
                .reshape(-1)[: int(np.prod(shape))]
                .reshape(shape),
                nz=data_format == "nz",
            )
            if value.nz:
                value.physical_layout = SimpleNamespace(
                    stride=(value.shape[0] * 16, 256, 16, 1)
                )
            return value

        pending_fixpipe = []
        handoffs = []

        def copy(destination, source):
            value = source.logical().copy()
            if getattr(source, "memloc", None) == "l0c":
                pending_fixpipe.append((destination, value))
                return
            if destination.nz:
                rows, cols = destination.shape
                value = (
                    value.reshape(rows // 16, 16, cols // 16, 16)
                    .transpose(2, 0, 1, 3)
                    .reshape(destination.shape)
                )
            np.copyto(destination.data, value)

        def handoff(*args, **kw):
            handoffs.append(len(pending_fixpipe))
            if len(pending_fixpipe) == 2:
                self.assertFalse(
                    np.shares_memory(
                        pending_fixpipe[0][0].data, pending_fixpipe[1][0].data
                    )
                )
            for destination, value in pending_fixpipe:
                np.copyto(destination.data, value)
            pending_fixpipe.clear()

        def strided(destination, offset, value, mask, block_stride, **kw):
            flat = destination.data.reshape(-1)
            for lane in np.nonzero(mask)[0]:
                index = offset + lane // 16 * block_stride * 16 + lane % 16
                flat[index] = value[lane]

        l0_pools = {
            "l0a": np.empty(32768, np.uint16),
            "l0b": np.empty(32768, np.uint16),
            "l0c": np.empty(32768, np.float32),
        }

        def ring(loc, dtype, shape, **kw):
            data = (
                l0_pools[loc][: int(np.prod(shape))].reshape(shape)
                if loc in l0_pools
                else np.empty(shape, dtype)
            )
            tensor = Tensor(data)
            tensor.memloc = loc
            return SimpleNamespace(next_write=lambda: tensor, next_read=lambda: tensor)

        def low(x):
            bits = x.astype(np.float32).view(np.uint32)
            return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)

        def high(x):
            return (x.astype(np.uint32) << 16).view(np.float32)

        def cast(x, dtype, **kw):
            if dtype == np.uint16:
                return low(x)
            return high(x) if x.dtype == np.uint16 else x.astype(np.float32)

        def load(x, offset):
            return x.data.reshape(-1)[offset : offset + 64].copy()

        def store(x, offset, value, mask, **kw):
            output = x.data.reshape(-1)[offset : offset + 64]
            output[mask] = value[mask]

        calls = []

        def mma(dst, left, right, init):
            calls.append((left.shape, right.shape))
            product = high(left.data) @ high(right.data).T
            dst.data[:] = product if init else dst.data + product

        namespace = {
            "CHUNK_SIZE": 64,
            "D_HALF": 64,
            "SUPPORTED_HEAD_DIM": 128,
            "Buffer": lambda loc, dtype, layout, **kw: Tensor(
                np.empty(layout, dtype),
                nz=loc == "l1" and kw.get("data_format") != "nd",
            ),
            "MemLoc": SimpleNamespace(
                UB="ub", L1="l1", L0A="l0a", L0B="l0b", L0C="l0c"
            ),
            "make_layout": tuple,
            "from_tensor": view,
            "tile_slice": tile,
            "_cube_ring": ring,
            "RingBuffer": ring,
            "matmul": mma,
            "const_expr": bool,
            "dtypes": SimpleNamespace(
                float32=np.float32,
                bfloat16=np.uint16,
                int32=np.int32,
                uint32=np.uint32,
                uint16=np.uint16,
                uint8=np.uint8,
            ),
            "RoundingMode": SimpleNamespace(RN=0),
            "PackMode": SimpleNamespace(B32_TO_B16=0),
            "vf": lambda **kw: nullcontext(),
            "vmem_bar": lambda *a: None,
            "create_mask": lambda **kw: np.ones(64, bool),
            "update_mask": lambda n, **kw: (np.arange(64) < n, None),
            "vload": load,
            "vstore": store,
            "vstore_pack": store,
            "vstore_strided": strided,
            "vreinterpret_lanes": lambda value, dtype: value.astype(dtype),
            "vreinterpret": lambda value, dtype: value,
            "vpack": lambda value, dtype: value.astype(dtype),
            "vstore_first": lambda x, offset, value: x.data.reshape(-1).__setitem__(
                offset, value[0]
            ),
            "vload_broadcast": lambda x, offset: np.full(
                64, x.data.reshape(-1)[offset], np.float32
            ),
            "vdups": lambda value, dtype, **kw: np.full(64, value, dtype),
            "vcast": cast,
            "vselect": lambda a, b, cond_mask: np.where(cond_mask, a, b),
            "vreduce_sum": lambda x, **kw: np.full(
                64, x.sum(dtype=np.float32), np.float32
            ),
            "vreduce_min": lambda x, **kw: np.full(64, x.min(), np.float32),
            "load_bypass": lambda pointer: int(pointer[0].data[pointer[1]]),
            "mem_copy": copy,
            "_sync_cube_vector_handoff": handoff,
            "_sync_completed_cube_epilogue": handoff,
        }
        for name, op in (
            ("vadd", np.add),
            ("vsub", np.subtract),
            ("vmul", np.multiply),
            ("vmuls", np.multiply),
            ("vles", np.less_equal),
            ("vlts", np.less),
            ("vabs", np.abs),
            ("vneg", np.negative),
            ("vexp", np.exp),
        ):
            namespace[name] = lambda *args, _op=op, **kw: _op(*args)
        methods = {
            n.name
            for n in _trees()["flash_kda_grad_causal"].body
            if isinstance(n, ast.ClassDef) and n.name == "CenteredCausalMatmul"
            for n in n.body
            if isinstance(n, ast.FunctionDef)
        }
        cls = _device_methods(
            "flash_kda_grad_causal", "CenteredCausalMatmul", methods, namespace
        )
        rng = np.random.default_rng(20261210)
        operations = Counter()

        def counted_vf(**kw):
            operations["vf"] += 1
            return nullcontext()

        def counted_exp(value, **kw):
            operations["exp"] += 1
            return np.exp(value)

        namespace["vf"], namespace["vexp"] = counted_vf, counted_exp
        for valid in (16, 17, 31, 63, 64):
            for decay in (0.0, 0.01, 0.3, 2.5, 5.0):
                # Keep actual aliases: lower is work[:64], dgate is work[64:].
                storage = Tensor(np.full((192, 64), np.nan, np.float32))
                work = tile(storage, (128, 64), (0, 0))
                lower = tile(work, (64, 64), (0, 0))
                dg = tile(work, (64, 64), (1, 0))
                result = [
                    Tensor(np.full((64, 64), np.nan, np.float32)) for _ in range(2)
                ]
                shared = SimpleNamespace(
                    fp32_rows=[
                        Tensor(np.zeros((1, 128), np.float32)) for _ in range(15)
                    ],
                    wy_diagonal_residual=result,
                    beta_tile=Tensor(np.zeros((64,), np.float32)),
                    value_gradient=SimpleNamespace(next_write=lambda: storage),
                )
                panel = cls(shared)
                q, k = (
                    rng.normal(size=(64, 128)).astype(np.float32)[:, ::2]
                    for _ in range(2)
                )
                beta = rng.uniform(-1, 1, 64).astype(np.float32)
                beta[::7] = 0
                shared.beta_tile.data[:] = beta
                gamma = -(np.arange(64, dtype=np.float32)[:, None] + 1) * decay
                # Per-channel constant offsets exercise row centering while
                # keeping exact nonincreasing temporal behavior.
                gamma = gamma + rng.uniform(-2, 2, (1, 64)).astype(np.float32)
                a = rng.normal(size=(64, 64)).astype(np.float32)
                l = np.tril(rng.normal(size=(64, 64)), -1).astype(np.float32)
                coeff = Tensor(a.copy())
                lower.data[:] = l
                for x in (q, k, gamma):
                    x[valid:] = np.nan
                coeff.data[valid:] = np.nan
                lower.data[valid:] = np.nan
                flags = Tensor(np.zeros((128, 128), np.float32))
                db = Tensor(np.full((64,), np.nan, np.float32))
                publish = panel._publish_features

                def checked_publish(query, key, gamma, valid):
                    before = gamma.data.copy()
                    forward, inverse = publish(query, key, gamma, valid)
                    shift = before - before[:, :1]
                    shift[valid:] = 0
                    ef, ei = np.exp(shift), np.exp(-shift)
                    np.testing.assert_array_equal(
                        forward.data.view(np.uint32), ef.view(np.uint32)
                    )
                    np.testing.assert_array_equal(
                        inverse.data.view(np.uint32), ei.view(np.uint32)
                    )
                    self.assertTrue(np.shares_memory(forward.data, panel.dk.data))
                    self.assertTrue(np.shares_memory(inverse.data, gamma.data))
                    inverse_key = key.data * ei
                    query_forward = query.data * ef
                    beta_key = (key.data * beta[:, None]) * ef
                    for x in (inverse_key, query_forward, beta_key):
                        x[valid:] = 0
                    # Each existing L1 operand must retain its exact high/low
                    # BF16 values, including the coefficient contraction order.
                    ih = low(inverse_key)
                    ihf = high(ih)
                    il = low(inverse_key - ihf)
                    stacked = np.concatenate((query_forward, beta_key))
                    sh = low(stacked)
                    sl = low(stacked - high(sh))
                    expected_features = (np.concatenate((ih, il)), sh, sl)
                    for operand, reference in zip(panel.features, expected_features):
                        np.testing.assert_array_equal(operand.logical(), reference)
                    return forward, inverse

                panel._publish_features = checked_publish
                calls.clear()
                handoffs.clear()
                operations.clear()
                with np.errstate(over="raise", invalid="raise", under="ignore"):
                    ready = panel.run(
                        Tensor(q),
                        Tensor(k),
                        Tensor(gamma.copy()),
                        coeff,
                        lower,
                        dg,
                        db,
                        flags,
                        1,
                        1,
                        valid,
                    )
                self.assertEqual(ready, 1)
                self.assertEqual(len(calls), 5)
                self.assertEqual(handoffs, [0, 0, 2])
                self.assertEqual(operations["exp"], 3 * 64)
                self.assertEqual(operations["vf"], 4)
                self.assertFalse(pending_fixpipe)
                # Re-run the old copy-based epilogue against the same raw Cube
                # results. The direct result views must preserve every FP32 bit.
                joined = [value.data.copy() for value in (*result, dg, db)]
                np.copyto(result[0].data, tile(panel.result, (64, 64), (2, 0)).data)
                panel._combine(
                    Tensor(q),
                    Tensor(k),
                    Tensor(gamma),
                    tile(panel.result, (128, 64), (0, 0)),
                    dg,
                    db,
                    valid,
                )
                for value, reference in zip((*result, dg, db), joined):
                    np.testing.assert_array_equal(value.data, reference)
                x, y, g = (v[:valid].astype(np.float64) for v in (q, k, gamma))
                weight = np.exp(g[:, None] - g[None, :])
                aw = np.tril(a[:valid, :valid])[:, :, None] * weight
                lw = l[:valid, :valid, None] * weight
                bw = lw * beta[:valid, None, None]
                terms = aw * x[:, None] * y[None, :] + bw * y[:, None] * y[None, :]
                expected = (
                    (aw * y[None, :]).sum(1),
                    (aw * x[:, None]).sum(0)
                    + (bw * y[None, :]).sum(1)
                    + (bw * y[:, None]).sum(0),
                    terms.sum(1) - terms.sum(0),
                    (lw * y[:, None] * y[None, :]).sum((1, 2)),
                )
                for actual, ref in zip(
                    (result[0].data, result[1].data, dg.data, db.data), expected
                ):
                    self.assertTrue(np.isfinite(actual).all())
                    error = np.linalg.norm(actual[:valid].astype(np.float64) - ref)
                    self.assertLess(
                        error / max(np.linalg.norm(ref), 1e-30),
                        3e-4,
                        (valid, decay, actual.shape, np.linalg.norm(ref)),
                    )
                    np.testing.assert_array_equal(actual[valid:], 0)
                # Safety failures must return before touching any product/output.
                panel._check_range(
                    Tensor(q), Tensor(k), Tensor(gamma), coeff, lower, valid
                )
                self.assertEqual(panel.flag.data[0, 0], 1)
                for kind in ("spread", "nonmonotone", "query", "beta", "coefficient"):
                    badq, badg = q.copy(), gamma.copy()
                    badc = Tensor(a.copy())
                    lower.data[:] = l
                    shared.beta_tile.data[:] = beta
                    if kind == "spread":
                        badg[0, 1] = badg[0, 0] + 9
                    if kind == "nonmonotone":
                        badg[1] = badg[0] + 1
                    if kind == "query":
                        badq[0, 1] = 65
                    if kind == "beta":
                        shared.beta_tile.data[0] = 3
                    if kind == "coefficient":
                        badc.data[0, 0] = 1e13
                    original_gamma = badg.copy()
                    calls.clear()
                    ready = panel.run(
                        Tensor(badq),
                        Tensor(k),
                        Tensor(badg),
                        badc,
                        lower,
                        dg,
                        db,
                        flags,
                        1,
                        1,
                        valid,
                    )
                    self.assertEqual(ready, 0)
                    self.assertFalse(calls)
                    np.testing.assert_array_equal(badg, original_gamma)

        namespace.update(
            CenteredCausalMatmul=cls,
            _single_aiv=lambda: True,
            get_subblock_id=lambda: 0,
            get_subblock_dim=lambda: 1,
            UnpackMode=SimpleNamespace(B16_TO_B32=0),
            vload_unpack=lambda source, offset, **kw: load(source, offset),
        )
        direct_methods = {
            f.name
            for c in _trees()["flash_kda_grad_causal"].body
            if isinstance(c, ast.ClassDef) and c.name == "DirectCausalDeltaVector"
            for f in c.body
            if isinstance(f, ast.FunctionDef)
        }
        direct = _device_methods(
            "flash_kda_grad_causal",
            "DirectCausalDeltaVector",
            direct_methods,
            namespace,
        )
        for valid in (1, 17, 64):
            for wide in (False, True):
                for bf16 in (False, True):
                    inputs = [
                        rng.normal(size=(64, 128)).astype(np.float32) for _ in range(2)
                    ]
                    if bf16:
                        inputs = [low(v) for v in inputs]
                    gamma = -np.arange(64, dtype=np.float32)[
                        :, None
                    ] * 0.2 + rng.uniform(-1, 1, (1, 128)).astype(np.float32)
                    if wide:
                        gamma[:, 1] = gamma[:, 0] + 9
                        gamma[:, 65] = gamma[:, 64] + 9
                    beta = rng.uniform(0, 1, 64).astype(np.float32)
                    if bf16:
                        beta = low(beta)
                    a, l = (
                        rng.normal(size=(64, 64)).astype(np.float32) for _ in range(2)
                    )
                    observed = []
                    for enabled in (False, True):

                        def channel(data):
                            value = Tensor(data)
                            return SimpleNamespace(
                                next_write=lambda: value, next_read=lambda: value
                            )

                        shared = SimpleNamespace(
                            fp32_rows=[
                                Tensor(np.zeros((1, 128), np.float32))
                                for _ in range(15)
                            ],
                            batch_fp32=[
                                Tensor(np.empty((32, 128), np.float32))
                                for _ in range(3)
                            ],
                            batch_bf16=[
                                Tensor(np.empty((32, 128), np.uint16)) for _ in range(2)
                            ],
                            wy_diagonal_residual=[
                                Tensor(np.empty((32, 128), np.float32))
                                for _ in range(2)
                            ],
                            beta_tile=Tensor(np.empty(64, np.float32)),
                            partial_beta=Tensor(np.empty(64, np.float32)),
                            bf16_scalars=channel(np.empty(64, np.uint16)),
                            beta_gradient=channel(np.empty(64, np.float32)),
                            value_gradient=channel(np.empty((96, 128), np.float32)),
                            value_output=channel(np.empty((128, 128), np.uint16)),
                            fuse_base=False,
                        )
                        obj = direct(shared, bounded_decay=1)
                        if not enabled:
                            obj.panel = None
                        outputs = [
                            Tensor(np.full((64, 128), np.nan, np.float32))
                            for _ in range(3)
                        ]
                        beta_out = Tensor(np.full(64, np.nan, np.float32))
                        flags = Tensor(np.zeros((64, 128), np.float32))
                        calls.clear()
                        obj.process_chunk(
                            Tensor(inputs[0]),
                            Tensor(inputs[1]),
                            Tensor(gamma),
                            Tensor(beta),
                            Tensor(a),
                            Tensor(l),
                            *outputs,
                            beta_out,
                            flags,
                            0.125,
                            0,
                            valid,
                        )
                        self.assertEqual(
                            len(calls),
                            10 if enabled and valid >= 16 and not wide else 0,
                        )
                        observed.append([v.data.copy() for v in [*outputs, beta_out]])
                    for before, after in zip(*observed):
                        self.assertTrue(np.isfinite(after).all())
                        if wide or valid < 16:
                            np.testing.assert_array_equal(after, before)
                        else:
                            self.assertLess(
                                np.linalg.norm(after - before)
                                / max(np.linalg.norm(before), 1e-30),
                                3e-4,
                            )

    def test_saved_bf16_staging_preserves_strided_bits_and_partitions(self):
        import numpy as np
        from types import SimpleNamespace

        def tile(source, shape, index):
            matrix = source.reshape(source.shape[-2:])
            row, col = (size * i for size, i in zip(shape, index))
            return matrix[row : row + shape[0], col : col + shape[1]]

        transfers = []

        def copy(destination, source):
            transfers.append(source.shape[0])
            np.copyto(destination, source)

        namespace = {
            "const_expr": bool,
            "dtypes": SimpleNamespace(bfloat16=np.uint16),
            "tile_slice": tile,
            "mem_copy": copy,
        }
        vector_type = _device_methods(
            "flash_kda_grad_state", "BackwardCastVector", {"run"}, namespace
        )
        rng = np.random.default_rng(507015)
        # Same H/chunk transpose as the reported cache; retain singleton axes.
        cache = rng.integers(0, 65536, (2, 2, 2, 128, 128), dtype=np.uint16)
        cache = cache.transpose(0, 2, 1, 3, 4)
        for height in (13, 128):
            for parts in (1, 2):
                with self.subTest(height=height, parts=parts):
                    source = cache[1:2, 0:1, 1:2, :height, :]
                    destination = np.empty((height, 128), dtype=np.uint16)
                    transfers.clear()
                    namespace["get_subblock_dim"] = lambda: parts
                    for part in range(parts):
                        namespace["get_subblock_id"] = lambda: part
                        scratch = np.empty((16, 128), dtype=np.uint16)
                        vector = vector_type.__new__(vector_type)
                        vector.rows, vector.width = 16, 128
                        vector.destination = SimpleNamespace(
                            next_write=lambda: scratch, next_read=lambda: scratch
                        )
                        vector.run(source, destination)
                    np.testing.assert_array_equal(
                        destination, source.reshape(height, 128)
                    )
                    self.assertEqual(len(transfers), 16 if height == 128 else 26)
                    self.assertEqual(set(transfers), {16} if height == 128 else {1})

    def test_gate_state_batch_promotion_preserves_strides_and_sum_order(self):
        import numpy as np
        from contextlib import nullcontext
        from types import SimpleNamespace

        class Tensor:
            def __init__(self, data):
                self.data = data
                self.shape, self.dtype = data.shape, data.dtype
                self.memloc = "gm"
                self.physical_layout = SimpleNamespace(
                    stride=tuple(v // data.itemsize for v in data.strides)
                )

            def __getitem__(self, key):
                key = tuple(slice(None) if item is None else item for item in key)
                return Tensor(self.data[key])

        def tile(source, shape, index):
            if getattr(source, "nz", False):
                row, col = (size * i for size, i in zip(shape, index))
                stride = source.physical_layout.stride[0]
                offset = (col // 16) * stride + row * 16 + col % 16
                result = Tensor(source.data[offset:])
                result.nz, result.shape = True, shape
                result.physical_layout = source.physical_layout
                return result
            data = source.data.reshape(source.shape[-2:])
            row, col = (size * i for size, i in zip(shape, index))
            result = Tensor(data[row : row + shape[0], col : col + shape[1]])
            result.memloc = source.memloc
            return result

        def slot(tensor):
            return SimpleNamespace(next_read=lambda: tensor, next_write=lambda: tensor)

        def ring(loc, dtype, shape, **kw):
            return slot(Tensor(np.empty(shape, dtype)))

        loads = []
        state_reads = []
        saved_reads = []

        def copy(dst, src):
            if getattr(src, "nz", False):
                stride = src.physical_layout.stride[0]
                decoded = np.stack(
                    [
                        src.data[column // 16 * stride + row * 16 + column % 16]
                        for row in range(dst.shape[0])
                        for column in range(64)
                    ]
                ).reshape(dst.shape)
                np.copyto(dst.data, decoded)
                return
            if np.shares_memory(src.data, state):
                state_reads.append(src.data.nbytes)
            if np.shares_memory(src.data, saved):
                saved_reads.append(src.data.nbytes)
            if src.dtype == np.uint16:
                loads.append(src.shape)
            np.copyto(dst.data, src.data)

        def low(x):
            bits = x.astype(np.float32).view(np.uint32)
            return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)

        def high(x):
            return (x.astype(np.uint32) << 16).view(np.float32)

        def load(x, offset):
            # VF offsets are physical element offsets, including the cached
            # tile's 128-column row pitch when reading one 64-feature half.
            import ctypes

            address = x.data.ctypes.data + offset * x.data.itemsize
            raw = (ctypes.c_uint8 * (64 * x.data.itemsize)).from_address(address)
            return np.ctypeslib.as_array(raw).view(x.dtype).copy()

        def cast(x, dtype, **kw):
            return low(x) if dtype == np.uint16 else high(x)

        def fma(a, b, c, **kw):
            return (a.astype(np.float64) * b.astype(np.float64) + c).astype(np.float32)

        namespace = {
            "D_HALF": 64,
            "VALUE_DIM": 128,
            "RingBuffer": ring,
            "MemLoc": SimpleNamespace(UB="ub", L1="l1"),
            "make_layout": tuple,
            "dtypes": SimpleNamespace(
                float32=np.float32,
                bfloat16=np.uint16,
                uint16=np.uint16,
                uint32=np.uint32,
            ),
            "_FixedScratchSlot": slot,
            "tile_slice": tile,
            "const_expr": bool,
            "mem_copy": copy,
            "vf": lambda **kw: nullcontext(),
            "create_mask": lambda **kw: None,
            "vload": load,
            "vload_unpack": lambda x, offset, **kw: load(x, offset),
            "vcast": cast,
            "vsub": lambda a, b, **kw: np.subtract(a, b),
            "from_tensor": lambda source, *, dtype, layout: Tensor(
                source.data.view(dtype).reshape(layout)
            ),
            "PackMode": SimpleNamespace(B32_TO_B16=0),
            "RoundingMode": SimpleNamespace(RN=0),
            "vmadd": fma,
            "vdups": lambda value, dtype, **kw: np.full(64, value, dtype),
            "vstore": lambda x, offset, value, mask: x.data.reshape(-1).__setitem__(
                slice(offset, offset + 64), value
            ),
            "vstore_pack": lambda x, offset, value, mask, **kw: x.data.reshape(
                -1
            ).__setitem__(slice(offset, offset + 64), value),
            "vmem_bar": lambda *a: None,
            "UnpackMode": SimpleNamespace(B16_TO_B32=0),
            "NZ_BLOCK_WIDTH": 16,
            "vreinterpret_lanes": lambda value, dtype: value,
            "vreinterpret": lambda value, dtype: value,
            "vpack": lambda value, dtype: value,
            "update_mask": lambda count, **kw: (count, count),
        }

        def store_nz(destination, offset, value, mask, *, block_stride, repeat_stride):
            for lane in range(mask):
                address = offset + (lane // 16) * block_stride * 16 + lane % 16
                destination.data[address] = value[lane]

        namespace["vstore_strided"] = store_nz
        _device_functions(
            "flash_kda_grad_state",
            {"_promote_state_row", "_cast_state_operand_nd", "_cast_reverse_state_nz"},
            namespace,
        )
        cls = _device_methods(
            "flash_kda_grad_state",
            "StateReductionVector",
            {
                "__init__",
                "reduce_gate_last",
                "_clear_gate",
                "_accumulate_gate",
                "prepare_state_operands",
                "_split_current",
                "prepare_state_operands_l1",
                "_store_state_nz",
            },
            namespace,
        )
        rng = np.random.default_rng(376384)
        for rows in (1, 16, 32, 64):
            for dtype in (np.uint16, np.float32):
                state = rng.normal(size=(256, 256)).astype(np.float32)[::2, ::2]
                state[0, :8] = [
                    0.0,
                    -0.0,
                    0.1,
                    -0.1,
                    1.00390625,
                    -1.00390625,
                    2.0**-120,
                    -(2.0**-120),
                ]
                raw = rng.normal(size=(256, 256)).astype(np.float32)
                saved = low(raw)[::2, ::2] if dtype == np.uint16 else raw[::2, ::2]
                result = Tensor(np.full((1, 128), np.nan, np.float32))
                vector = cls(rows)
                loads.clear()
                for half in range(2):
                    vector.reduce_gate_last(Tensor(state), Tensor(saved), result, half)
                rounded = high(saved) if dtype == np.uint16 else high(low(saved))
                reference = np.zeros(128, np.float32)
                for row in range(128):
                    reference = fma(state[row], rounded[row], reference)
                np.testing.assert_array_equal(result.data[0], reference)
                if dtype == np.uint16:
                    self.assertEqual(loads, [(rows, 64)] * (256 // rows))
                fused = cls(rows, stage_bf16=dtype == np.float32)
                upper = Tensor(np.full((128, 128), 0xFFFF, np.uint16))
                residual = Tensor(np.full((128, 128), 0xFFFF, np.uint16))
                fused_gate = Tensor(np.full((1, 128), np.nan, np.float32))
                state_reads.clear()
                saved_reads.clear()
                cached_saved = Tensor(saved.copy()) if dtype == np.uint16 else None
                prepared_saved = (
                    Tensor(np.full((128, 128), 0xBEEF, np.uint16))
                    if dtype == np.float32
                    else None
                )
                fused.prepare_state_operands(
                    Tensor(state),
                    Tensor(saved),
                    upper,
                    residual,
                    fused_gate,
                    cached_saved=cached_saved,
                    prepared_saved=prepared_saved,
                )
                np.testing.assert_array_equal(fused_gate.data, result.data)
                expected_upper = low(state)
                expected_low = low(state - high(expected_upper))
                np.testing.assert_array_equal(upper.data, expected_upper)
                np.testing.assert_array_equal(residual.data, expected_low)
                self.assertEqual(state_reads, [rows * 64 * 4] * (256 // rows))
                self.assertEqual(sum(state_reads), 65536)
                self.assertEqual(
                    sum(saved_reads), 0 if cached_saved is not None else 65536
                )
                if cached_saved is not None:
                    np.testing.assert_array_equal(cached_saved.data, saved)
                if prepared_saved is not None:
                    np.testing.assert_array_equal(prepared_saved.data, low(saved))
                # Run the same preparation through the actual ND-to-NZ publisher.
                # The source cache has a 128-element physical pitch; each L1
                # half-tile must use its own 64-column logical origin.
                stride = 3 * rows * 16 + 16
                packed = Tensor(np.full(4 * stride, 0xCAFE, np.uint16))
                packed.nz = True
                packed.physical_layout = SimpleNamespace(stride=(stride, 256, 16, 1))
                fused.packed_nz = slot(packed)
                saved_l1 = Tensor(np.full((128, 128), 0xDEAD, np.uint16))
                for destination in (upper, residual, saved_l1):
                    destination.memloc = "l1"
                state_reads.clear()
                saved_reads.clear()
                fused.prepare_state_operands_l1(
                    Tensor(state),
                    Tensor(saved),
                    upper,
                    residual,
                    fused_gate,
                    cached_saved=cached_saved,
                    prepared_saved=saved_l1,
                )
                np.testing.assert_array_equal(fused_gate.data, result.data)
                np.testing.assert_array_equal(upper.data, expected_upper)
                np.testing.assert_array_equal(residual.data, expected_low)
                np.testing.assert_array_equal(
                    saved_l1.data, saved if dtype == np.uint16 else low(saved)
                )
                self.assertEqual(sum(state_reads), 65536)
                self.assertEqual(sum(saved_reads), 0 if dtype == np.uint16 else 65536)
                for block in range(4):
                    np.testing.assert_array_equal(
                        packed.data[
                            block * stride + 3 * rows * 16 : (block + 1) * stride
                        ],
                        np.full(16, 0xCAFE, np.uint16),
                    )

        for rows in (32, 64, 128):
            raw = rng.normal(size=(2 * rows, 128)).astype(np.float32)[::2]
            raw[0, :4] = [1.00390625, -1.00390625, 0.0, -0.0]
            stride = rows * 16 + 16
            destination = Tensor(np.full(8 * stride, 0xCAFE, np.uint16))
            destination.physical_layout = SimpleNamespace(stride=(stride, 256, 16, 1))
            namespace["_cast_reverse_state_nz"](Tensor(raw), destination)
            decoded = np.array(
                [
                    destination.data[(column // 16) * stride + row * 16 + column % 16]
                    for row in range(rows)
                    for column in range(128)
                ],
                np.uint16,
            ).reshape(rows, 128)
            np.testing.assert_array_equal(decoded, low(raw))
            for block in range(8):
                np.testing.assert_array_equal(
                    destination.data[block * stride + rows * 16 : (block + 1) * stride],
                    np.full(16, 0xCAFE, np.uint16),
                )

    def test_staged_residents_survive_first_chunk_and_allocator_rewinds(self):
        import inspect
        import numpy as np
        from contextvars import ContextVar
        from types import SimpleNamespace

        memory = np.full(512 * 1024, 0xCC, np.uint8)
        cursor = 0

        def allocate(loc, dtype, shape, **kw):
            nonlocal cursor
            size = int(np.prod(shape)) * np.dtype(dtype).itemsize
            offset = (cursor + 31) // 32 * 32
            cursor = offset + size
            self.assertLessEqual(cursor, 376 * 1024)
            return memory[offset:cursor].view(dtype).reshape(shape)

        def rewind(**kw):
            nonlocal cursor
            cursor = 0

        def ring(*args, **kw):
            value = allocate(*args, **kw)
            return SimpleNamespace(next_write=lambda: value)

        def view(source, *, dtype, layout, offset):
            count = int(np.prod(layout)) * np.dtype(dtype).itemsize
            return source[offset : offset + count].view(dtype).reshape(layout)

        namespace = {
            "Buffer": allocate,
            "RingBuffer": ring,
            "make_layout": tuple,
            "MemLoc": SimpleNamespace(UB="ub", L1="l1"),
            "CHUNK_SIZE": 64,
            "KEY_DIM": 128,
            "SUPPORTED_HEAD_DIM": 128,
            "VALUE_DIM": 128,
            "CAUSAL_BATCH_ROWS": 8,
            "dtypes": SimpleNamespace(
                float32=np.float32, bfloat16=np.uint16, uint8=np.uint8, int64=int
            ),
            "from_tensor": view,
            "_single_aiv": lambda: True,
            "_CHUNK_SCRATCH_SCOPE": ContextVar("resident_test", default=None),
            "_rewind_grad_buffers": rewind,
            "const_expr": bool,
        }
        scope = _device_methods(
            "flash_kda_grad_buffer",
            "_ChunkScratchScope",
            {"__init__", "__enter__", "__exit__"},
            namespace,
        )
        namespace["_ChunkScratchScope"] = scope
        namespace["GATE_SCALAR_TRANSFER_WIDTH"] = 8
        _device_functions(
            "flash_kda_grad_outputs", {"_allocate_staged_gate_bins"}, namespace
        )
        namespace["_private_a6_gate_bins"] = lambda _: True
        namespace["_clear_staged_gate_bins"] = lambda bins: bins.fill(0)
        contributions = (2**24, 1, -(2**24))
        published = []
        count = 0
        expected = {}

        def produce(*args, **kw):
            nonlocal count
            count += 1
            for plane, name in enumerate(
                ("resident_dqg", "resident_dr", "resident_dw")
            ):
                tile = kw[name]
                offset = tile.ctypes.data - memory.ctypes.data
                self.assertEqual(offset, 544 + plane * 32768)
                tile.fill(count * 10 + plane)
                expected[name] = tile.copy()
            allocate("ub", np.float32, (16, 128)).fill(-100)

        def consume(*args, **kw):
            for name, value in expected.items():
                np.testing.assert_array_equal(kw[name], value)
            for value in namespace["_CHUNK_SCRATCH_SCOPE"].get().values():
                for name in expected:
                    self.assertFalse(np.shares_memory(value, kw[name]))
                value.fill(0)
            self.assertTrue(kw["use_staged_gate_bins"])
            bins = kw["staged_gate_bins"]
            self.assertEqual(bins.ctypes.data, memory.ctypes.data)
            bins += np.float32(contributions[count - 1])
            if kw["publish_staged_gate_bins"]:
                published.append(bins.copy())
            # The retired epoch may reuse scratch but must preserve gate bins.
            rewind()
            namespace["_allocate_staged_gate_bins"]()
            allocate("ub", np.uint8, (128 * 1024,)).fill(0xCC)

        def reverse(*args):
            # First chunk starts after a large, retired reverse-scan allocation.
            return SimpleNamespace(
                run=lambda *a, **kw: allocate("ub", np.uint8, (180 * 1024,))
            )

        def sync(*args, **kw):
            if kw.get("reset_sync_id"):
                rewind()

        meta = SimpleNamespace(
            CHUNK_SIZE=64,
            SUPPORTED_HEAD_DIM=128,
            HEADER_STATE_PARTS=5,
            STAGED_FULL_VALUE_ROWS=128,
            STAGED_SPLIT_VALUE_ROWS=64,
            STAGED_NARROW_VALUE_ROWS=32,
            _chunk_task_loop_bounds=lambda *a: (0, 1),
            _task_info=lambda *a: (0, 0, 0, 3, 130, 0, 0),
            _staged_chunk_bounds=lambda *a: (0, 3),
        )
        namespace.update(
            _metadata=meta,
            StagedStateBackward=reverse,
            StateGradientVector=lambda **kwargs: object(),
            _finish_track_chunk=produce,
            _finish_masked_track_chunk=consume,
            _sync_cube_vector_handoff=sync,
            HEADER_BATCH=0,
            HEADER_VALUE_HEADS=1,
            HEADER_STATUS=2,
            HEADER_MAGIC=3,
            HEADER_ABI_VERSION=4,
            STATUS_OK=0,
            MAGIC=123,
            ABI_VERSION=3,
        )
        _device_functions(
            "flash_kda_grad_staged", {"run_staged_flash_kda_grad"}, namespace
        )
        run = namespace["run_staged_flash_kda_grad"]
        arguments = {name: 1 for name in inspect.signature(run).parameters}
        arguments["stage_two_gm_task_metadata"] = [1, 1, 0, 123, 3, 1]
        run(**arguments)
        self.assertEqual(count, 3)
        self.assertEqual(len(published), 1)
        np.testing.assert_array_equal(published[0], np.zeros((1, 136), np.float32))

    def test_staged_device_loops_cover_the_aicpu_plan_once(self):
        from collections import Counter
        from types import SimpleNamespace
        import itertools
        import random

        namespace = {"dtypes": SimpleNamespace(int64=int), "const_expr": bool}
        names = {
            "flash_kda_grad_meta",
            "_sequence_length",
            "_task_info",
            "_staged_chunk_bounds",
            "_chunk_task_loop_bounds",
        }
        names.update(
            n.name
            for n in _trees()["flash_kda_grad_metadata"].body
            if isinstance(n, ast.FunctionDef) and n.name.startswith("_aicpu_")
        )
        _device_functions("flash_kda_grad_metadata", names, namespace, constants=True)
        rng = random.Random(20261209)
        fixtures = [
            ([8192], 96, 1),
            ([0, 1, 64, 65, 1024], 3, 4),
            ([0, 0], 2, 2),
            ([1, 63, 64, 65, 130], 1, 1),
        ]
        fixtures += [
            (
                [rng.choice([0, 1, 63, 64, 65, 128, 8192]) for _ in range(5)],
                rng.choice([1, 2, 3, 16]),
                rng.choice([1, 2, 4]),
            )
            for _ in range(8)
        ]
        for (lengths, heads, ratio), cores, packed in itertools.product(
            fixtures, [1, 16, 32, 48, 64], [False, True]
        ):
            with self.subTest(
                lengths=lengths, heads=heads, ratio=ratio, cores=cores, packed=packed
            ):
                offsets = [0, *itertools.accumulate(lengths)]
                table = [0] * namespace["METADATA_WORDS"]
                args = SimpleNamespace(
                    metadata=table,
                    capacity=len(table),
                    batch=len(lengths),
                    query_heads=heads,
                    value_heads=heads * ratio,
                    storage_length=sum(lengths) if packed else max(lengths),
                    core_num=cores,
                    has_cu=int(packed),
                    has_seqused=int(not packed),
                    is_packed=int(packed),
                    cu_seqlens=offsets,
                    seqused=lengths,
                )
                self.assertEqual(namespace["flash_kda_grad_meta"](args), 0)
                seq_input = offsets if packed else lengths
                observed = Counter()
                for block in range(cores):
                    namespace["get_block_idx"] = lambda: block
                    begin, end = namespace["_chunk_task_loop_bounds"](table, ratio)
                    for task in range(begin, end, ratio):
                        context = namespace["_task_info"](table, seq_input, task)
                        bounds = namespace["_staged_chunk_bounds"](
                            table, seq_input, task, ratio
                        )
                        self.assertEqual(
                            bounds,
                            namespace["_staged_chunk_bounds"](
                                table, seq_input, task, ratio, context
                            ),
                        )
                        for chunk in range(*bounds):
                            for local_head in range(ratio):
                                cached = (
                                    *context[:5],
                                    context[5] + local_head,
                                    context[6] + local_head * context[3],
                                )
                                self.assertEqual(
                                    cached,
                                    namespace["_task_info"](
                                        table, seq_input, task + local_head
                                    ),
                                )
                                observed[(cached[0], cached[5], chunk)] += 1
                expected = Counter(
                    (seq, head, chunk)
                    for seq, length in enumerate(lengths)
                    for head in range(heads * ratio)
                    for chunk in range(max((length + 63) // 64, 1))
                )
                self.assertEqual(observed, expected)

    def test_masked_phase_reads_resident_tiles_at_local_rows(self):
        import inspect
        from types import SimpleNamespace

        class Tensor:
            dtype = "bf16"
            shape = (1, 1, 4096, 128)
            physical_layout = SimpleNamespace(stride=(524288, 524288, 128, 1))

            def __init__(self, name):
                self.name = name

            def __getitem__(self, index):
                return self

        class StagingComplete(Exception):
            pass

        def stop(*args, **kwargs):
            raise StagingComplete

        transfers = {}

        class Vector:
            correct_wy_diagonal = False

            def load_full_chunk_rows(self, source, row, destination, *args, **kw):
                transfers.setdefault(destination.name, []).append((source.name, row))

            def __getattr__(self, name):
                return lambda *args, **kwargs: None

        namespace = {
            "ChunkBackward": lambda **kw: SimpleNamespace(vector=Vector()),
            "get_block_idx": lambda: 3,
            "get_subblock_id": lambda: 0,
            "get_subblock_dim": lambda: 1,
            "_single_aiv": lambda: True,
            "const_expr": bool,
            "dtypes": SimpleNamespace(int64=int),
            "CHUNK_SIZE": 64,
            "SUPPORTED_HEAD_DIM": 128,
            "make_layout": lambda shape: shape,
            "from_tensor": lambda source, **kw: source,
            "_sync_cube_vector_handoff": stop,
        }
        _device_functions(
            "flash_kda_grad_chunk", {"_finish_masked_track_chunk"}, namespace
        )
        function = namespace["_finish_masked_track_chunk"]
        import itertools

        for valid in [17, 64]:
            for resident, cached_low in itertools.product([False, True], repeat=2):
                arguments = {
                    name: Tensor(name) if name.startswith("gm_") else 0
                    for name in inspect.signature(function).parameters
                }
                arguments.update(
                    staged=True,
                    selected_task=7,
                    selected_chunk=1,
                    task_context=(0, 0, 0, 2, 64 + valid, 0, 100),
                    fused_gate=1,
                    heads_per_key_head=1,
                    padded_layout=0,
                    resident_dr=Tensor("resident_dr") if resident else None,
                    resident_dw=Tensor("resident_dw") if resident else None,
                    resident_dqg=Tensor("resident_dqg") if resident else None,
                    cached_dr_low=Tensor("cached_dr_low") if cached_low else None,
                )
                transfers.clear()
                with self.assertRaises(StagingComplete):
                    function(**arguments)
                for dest, gm_source, cached in [
                    ("gm_d_v_new_low", "gm_stage_two_d_v_new", "resident_dr"),
                    ("gm_d_w_low", "gm_stage_two_d_w", "resident_dw"),
                    ("gm_d_qg", "gm_stage_two_d_qg", "resident_dqg"),
                ]:
                    if (dest == "gm_d_v_new_low" and cached_low) or (
                        dest == "gm_d_qg" and resident
                    ):
                        self.assertNotIn(dest, transfers)
                        continue
                    first = 0 if resident else (100 + 7 + 1) * 64
                    source = cached if resident else gm_source
                    self.assertEqual(
                        transfers[dest], [(source, first), (source, first + 32)]
                    )

    def test_direct_chunk_inputs_match_staging_and_keep_output_origins(self):
        import inspect
        import itertools
        import numpy as np
        from types import SimpleNamespace

        class Tensor:
            def __init__(self, data, name=""):
                self.data, self.name = data, name
                self.dtype, self.shape = data.dtype, data.shape
                self.physical_layout = SimpleNamespace(
                    stride=tuple(n // data.itemsize for n in data.strides)
                )

            def __getitem__(self, key):
                if not isinstance(key, tuple):
                    key = (key,)
                return Tensor(
                    self.data[
                        tuple(
                            (
                                slice(None)
                                if v is None
                                else slice(v, v + 1)
                                if isinstance(v, int)
                                else v
                            )
                            for v in key
                        )
                    ],
                    self.name,
                )

        def matrix(t):
            return t.data.reshape(t.shape[-2:])

        def tile(source, shape, index):
            data = source.data.reshape(source.shape[-len(shape) :])
            starts = [a * b for a, b in zip(shape, index)]
            return Tensor(
                data[tuple(slice(a, a + b) for a, b in zip(starts, shape))], source.name
            )

        def full(source, row, width):
            return Tensor(matrix(source)[row : row + 64, :width], source.name)

        def low(value):
            bits = value.astype(np.float32).view(np.uint32)
            return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)

        def promote(value):
            return (value.astype(np.uint32) << 16).view(np.float32)

        def convert(value, dtype):
            if dtype == np.uint16 and value.dtype == np.float32:
                return low(value)
            if dtype == np.float32 and value.dtype == np.uint16:
                return promote(value)
            return value

        staged_sources = []
        staged_write_bytes = []

        class Vector:
            correct_wy_diagonal = True

            def load_full_chunk_rows(
                self,
                source,
                first,
                destination,
                row,
                width,
                cast_bf16=False,
                *args,
                rows=32,
                valid_rows=32,
                column_limit=64,
                **kw,
            ):
                staged_sources.append(source.name)
                staged_write_bytes.append(rows * width * destination.data.itemsize)
                out = matrix(destination)[row : row + rows, :width]
                out.fill(0)
                if valid_rows:
                    out[:valid_rows] = convert(
                        matrix(source)[first : first + valid_rows, :width],
                        destination.dtype,
                    )
                if width == 64:
                    out[:, column_limit:] = 0

            def load_fp32_row(self, source, row, destination, out_row, *args):
                staged_write_bytes.append(128 * 4)
                matrix(destination)[out_row : out_row + 1] = matrix(source)[
                    row : row + 1
                ]

            def load_beta_window(self, source, row, destination, chunk, valid):
                staged_write_bytes.append(64 * destination.data.itemsize)
                out = destination.data.reshape(-1)[chunk * 64 : (chunk + 1) * 64]
                out.fill(0)
                out[:valid] = convert(
                    matrix(source)[row : row + valid, 0], destination.dtype
                )

            def load_contiguous_beta_chunk(self, *args):
                self.load_beta_window(*args, 64)

            def load_strided_beta_chunk(self, *args):
                self.load_beta_window(*args, 64)

            def __getattr__(self, name):
                return lambda *args, **kw: None

        class Complete(Exception):
            pass

        body = next(
            n
            for n in _trees()["flash_kda_grad_chunk"].body
            if getattr(n, "name", None) == "ChunkBackward"
        )
        method = next(
            n for n in body.body if getattr(n, "name", None) == "process_chunk"
        )
        arg_names = [a.arg for a in method.args.args][1:]
        inputs = {
            "gm_inverse",
            "gm_values",
            "gm_keys",
            "gm_gamma",
            "gm_beta",
            "gm_d_v_new_low",
            "gm_d_w_low",
            "gm_qg",
            "gm_kg",
            "gm_d_qg",
            "gm_d_kg",
            "gm_d_gate_last",
            "gm_query",
            "gm_d_Aqk",
        }
        outputs = [n for n in arg_names if n.startswith("gm_") and n not in inputs]
        vectors = {"gm_beta", "gm_d_beta_wy", "gm_d_beta_pair", "gm_d_beta"}
        squares = {"gm_inverse", "gm_d_lower_unmasked", "gm_d_Aqk"}
        bf16_work = {
            "gm_inverse",
            "gm_values",
            "gm_keys",
            "gm_d_v_new_low",
            "gm_d_w_low",
            "gm_weighted_v",
            "gm_weighted_k",
            "gm_qg",
            "gm_kg",
            "gm_query",
        }
        captured = {}
        scratch = 7

        def local(value, name, index):
            if name == "gm_d_gate_last":
                return tile(value, (1, 128), (index, 0))
            if name in vectors:
                return tile(value, (64,), (index,))
            return tile(value, (64, 64 if name in squares else 128), (index, 0))

        def capture(*args, **kw):
            values = dict(zip(arg_names, args))
            index = values["chunk"]
            captured.clear()
            for name in inputs:
                captured[name] = local(values[name], name, index).data.copy()
            for name in ("wy_d_v_new", "wy_d_w"):
                captured[name] = values[name].data.copy()
            captured["prepared_dr"] = kw["prepared_dr"].data.copy()
            for marker, name in enumerate(outputs, 1):
                selected = local(values[name], name, index)
                expected = local(arguments[name], name, scratch)
                self.assertEqual(
                    selected.data.ctypes.data, expected.data.ctypes.data, name
                )
                self.assertEqual(selected.shape, expected.shape, name)
                selected.data.fill(marker)
                root = arguments[name].data
                before = (
                    root[: scratch * 64]
                    if name in vectors
                    else matrix(arguments[name])[: scratch * 64]
                )
                self.assertTrue(
                    (
                        np.isnan(before).all()
                        if root.dtype == np.float32
                        else np.equal(before, 0xCAFE).all()
                    ),
                    name,
                )
            raise Complete

        namespace = dict(
            ChunkBackward=lambda **kw: SimpleNamespace(
                vector=Vector(), process_chunk=capture
            ),
            get_block_idx=lambda: 3,
            get_subblock_id=lambda: 0,
            get_subblock_dim=lambda: 1,
            const_expr=bool,
            dtypes=SimpleNamespace(int64=int),
            CHUNK_SIZE=64,
            SUPPORTED_HEAD_DIM=128,
            make_layout=tuple,
            tile_slice=tile,
            _full_token_tile=full,
            from_tensor=lambda source, *, layout: Tensor(
                source.data.reshape(layout), source.name
            ),
            _sync_cube_vector_handoff=lambda *a, **kw: None,
        )
        _device_functions(
            "flash_kda_grad_chunk",
            {"_select_chunk_input", "_finish_masked_track_chunk"},
            namespace,
        )
        run = namespace["_finish_masked_track_chunk"]
        rng = np.random.default_rng(140010)

        def data(shape, dtype):
            value = rng.normal(size=shape).astype(np.float32)
            return low(value) if dtype == np.uint16 else value

        def raw(heads, width, name, dtype=np.uint16, strided_columns=False):
            storage = data(
                (2, 256, heads, width * (2 if strided_columns else 1)), dtype
            )
            value = storage.transpose(0, 2, 1, 3)
            if strided_columns:
                value = value[..., ::2]
            return Tensor(value, name)

        for valid, packed, noncontiguous in itertools.product(
            (17, 64), (False, True), (False, True)
        ):
            originals = {
                "gm_effective_query": raw(2, 128, "query"),
                "gm_effective_key": raw(2, 128, "key", strided_columns=noncontiguous),
                "gm_value": raw(4, 128, "value"),
                "gm_saved_qg": raw(4, 128, "qg"),
                "gm_saved_kg": raw(4, 128, "kg"),
                "gm_g_cumsum": raw(4, 128, "gamma", np.float32),
                "gm_Akk": raw(4, 64, "inverse"),
                "gm_activated_beta": raw(4, 1, "beta"),
                "gm_raw_gate": raw(4, 128, "raw_gate"),
                "gm_public_d_query": raw(2, 128, "public_dq"),
                "gm_public_d_key": raw(2, 128, "public_dk"),
                "gm_public_d_value": raw(4, 128, "public_dv"),
                "gm_public_d_gate": raw(4, 128, "public_dg"),
                "gm_public_d_beta": raw(4, 1, "public_db"),
                "gm_q_rstd": raw(2, 1, "qrstd", np.float32),
                "gm_k_rstd": raw(2, 1, "krstd", np.float32),
            }
            for name in (
                "gm_stage_two_d_v_new",
                "gm_stage_two_d_w",
                "gm_stage_two_d_qg",
                "gm_stage_two_d_kg",
            ):
                originals[name] = Tensor(data((1, 1, 109 * 64, 128), np.float32), name)
            originals["gm_stage_two_d_gate_last"] = Tensor(
                data((1, 1, 109, 128), np.float32), "gate_last"
            )
            originals["gm_stage_two_d_Aqk"] = Tensor(
                data((109, 1, 64, 64), np.float32), "daqk"
            )
            residents = {
                name: Tensor(data((64, 128), np.float32), name)
                for name in ("resident_dr", "resident_dw", "resident_dqg")
            }
            for value in residents.values():
                value.data[valid:] = 0
            low_cache = Tensor(data((4 * 64, 128), np.uint16), "cached_dr_low")
            snapshots = {k: v.data.copy() for k, v in originals.items()}
            observed = []
            writes = []
            for single in (False, True):
                namespace["_single_aiv"] = lambda: single
                arguments = {name: 0 for name in inspect.signature(run).parameters}
                for name in arguments:
                    if not name.startswith("gm_"):
                        continue
                    if name in originals:
                        arguments[name] = originals[name]
                    else:
                        dtype = np.uint16 if name in bf16_work else np.float32
                        shape = (
                            (8 * 64,)
                            if name in vectors
                            else (
                                8 if name == "gm_d_gate_last" else 8 * 64,
                                64 if name in squares else 128,
                            )
                        )
                        arguments[name] = Tensor(
                            np.full(
                                shape, 0xCAFE if dtype == np.uint16 else np.nan, dtype
                            ),
                            name,
                        )
                arguments.update(
                    staged=True,
                    selected_task=7,
                    selected_chunk=1,
                    task_context=(1, 31, 0, 2, 64 + valid, 3, 100),
                    fused_gate=1,
                    heads_per_key_head=2,
                    padded_layout=int(not packed),
                    cached_dr_low=low_cache,
                    **residents,
                )
                staged_sources.clear()
                staged_write_bytes.clear()
                with self.assertRaises(Complete):
                    run(**arguments)
                observed.append({k: v.copy() for k, v in captured.items()})
                writes.append(sum(staged_write_bytes))
                direct = single and valid == 64 and not noncontiguous
                for source in (
                    "query",
                    "key",
                    "value",
                    "qg",
                    "kg",
                    "gamma",
                    "inverse",
                    "daqk",
                    "gm_stage_two_d_kg",
                ):
                    self.assertEqual(
                        source not in staged_sources,
                        direct,
                        (source, valid, packed, noncontiguous, single),
                    )
                self.assertEqual("resident_dqg" not in staged_sources, single)
            expected_saved = (
                200.5 if valid == 64 and not noncontiguous else 32.5
            ) * 1024
            self.assertEqual(writes[0] - writes[1], expected_saved)
            for name in observed[0]:
                left, right = observed[0][name], observed[1][name]
                dtype = np.uint16 if left.dtype == np.uint16 else np.uint32
                np.testing.assert_array_equal(left.view(dtype), right.view(dtype), name)
            for name, saved in snapshots.items():
                np.testing.assert_array_equal(originals[name].data, saved, name)

    def test_completed_cube_epilogue_publishes_pending_local_writes(self):
        import numpy as np

        for single in (False, True):
            for reset in (False, True):
                pending, events = [], []
                source = np.arange(128, dtype=np.float32).reshape(2, 64)
                destination = np.full_like(source, np.nan)
                pending.append(lambda: np.copyto(destination, source))

                def drain():
                    events.append("vector")
                    for operation in pending:
                        operation()
                    pending.clear()

                def rewind(**kw):
                    self.assertFalse(pending)
                    events.append(("rewind", kw["reset_sync_id"]))

                def pair(flag, reset_sync_id=False):
                    events.append(("pair", flag, reset_sync_id))
                    drain()
                    namespace["_rewind_grad_buffers"](reset_sync_id)

                namespace = dict(
                    _single_aiv=lambda: single,
                    vec_sync_all=drain,
                    onchip_rewind=rewind,
                    _sync_cube_vector_handoff=pair,
                )
                _device_functions(
                    "flash_kda_grad_buffer",
                    {"_sync_completed_cube_epilogue", "_rewind_grad_buffers"},
                    namespace,
                )
                namespace["_sync_completed_cube_epilogue"](3, reset_sync_id=reset)
                np.testing.assert_array_equal(destination, source)
                expected = ["vector", ("rewind", reset and not single)]
                if not single:
                    expected.insert(0, ("pair", 3, reset))
                self.assertEqual(events, expected)

    def test_chunk_epilogue_keeps_cube_retirement_and_final_reuse_boundary(self):
        import inspect
        from types import SimpleNamespace

        # Model separate asynchronous Cube and AIV queues. Local publication is
        # legal only after the existing WY/panel completion joined Cube. The
        # beta consumer must see completed AIV stores, including rejected panels.
        for single in (False, True):
            for accepted in (False, True):
                pending = {"cube": False, "vector": False}
                pairs, local, consumers = [], [], []

                def vector_write(*args, **kw):
                    pending["vector"] = True

                def drain():
                    pending["vector"] = False

                def pair(flag, reset_sync_id=False):
                    pairs.append(flag)
                    pending["cube"] = False
                    drain()

                namespace = dict(
                    CHUNK_SIZE=64,
                    SUPPORTED_HEAD_DIM=128,
                    const_expr=bool,
                    _single_aiv=lambda: single,
                    get_subblock_id=lambda: 0,
                    tile_slice=lambda *args: args,
                    vec_sync_all=drain,
                    _rewind_grad_buffers=lambda reset: None,
                    _sync_cube_vector_handoff=pair,
                )
                _device_functions(
                    "flash_kda_grad_buffer",
                    {"_sync_completed_cube_epilogue"},
                    namespace,
                )
                publish = namespace["_sync_completed_cube_epilogue"]

                def local_join(flag, reset_sync_id=False):
                    self.assertFalse(pending["cube"], "Cube still owns live scratch")
                    local.append(flag)
                    publish(flag, reset_sync_id=reset_sync_id)

                namespace["_sync_completed_cube_epilogue"] = local_join
                cls = _device_methods(
                    "flash_kda_grad_chunk",
                    "ChunkBackward",
                    {"process_chunk"},
                    namespace,
                )
                obj = cls.__new__(cls)
                obj.cube_causal = obj.prefetch_base = False
                obj.vector = SimpleNamespace(fuse_base=False)

                def weighted(*args, **kw):
                    pending["cube"] = True
                    return object(), object()

                def inverse(*args, **kw):
                    pending["cube"] = True

                def direct(*args, **kw):
                    self.assertFalse(
                        pending["cube"], "WY Cube results are not published"
                    )
                    if accepted:
                        pending["cube"] = True
                        pair(88)  # Model the retained panel FIXPIPE completion.
                    vector_write()
                    local_join(1, reset_sync_id=True)
                    vector_write()  # The feature-beta reduction follows its drain.

                def combine(*args, **kw):
                    self.assertFalse(pending["cube"])
                    self.assertFalse(
                        pending["vector"], "beta producer stores are pending"
                    )
                    consumers.append("beta")
                    vector_write()

                obj.matmul = SimpleNamespace(
                    compute_weighted_beta_gradient=weighted,
                    compute_inverse_chain=inverse,
                )
                obj.wy_operands = SimpleNamespace(process_chunk=vector_write)
                obj.wy_result = SimpleNamespace(process_chunk=vector_write)
                obj.base_gradient = SimpleNamespace(process_chunk=vector_write)
                obj.direct_delta = SimpleNamespace(process_chunk=direct)
                obj.value_beta = SimpleNamespace(process_chunk=vector_write)
                obj.beta_combine = SimpleNamespace(process_chunk_single_pair=combine)
                arguments = {
                    name: name
                    for name in inspect.signature(obj.process_chunk).parameters
                }
                arguments.update(prepared_dr=None, valid_rows=64 if accepted else 1)
                obj.process_chunk(**arguments)
                self.assertEqual(consumers, ["beta"])
                self.assertEqual(local, [1, 3, 0])
                expected = [0, 1] + ([88] if accepted else [])
                self.assertEqual(pairs, expected if single else expected + [1, 3, 0])
                self.assertFalse(any(pending.values()))

        # The enclosing masked schedule must still hold Cube at the chunk end
        # and at function return before the next state scan reuses physical UB.
        outer = next(
            n
            for n in _trees()["flash_kda_grad_chunk"].body
            if getattr(n, "name", None) == "_finish_masked_track_chunk"
        )
        final = outer.body[-1].value
        self.assertEqual(final.func.id, "_sync_cube_vector_handoff")
        self.assertEqual(ast.literal_eval(final.args[0]), 2)
        calls = [
            n
            for n in ast.walk(outer)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "_sync_cube_vector_handoff"
        ]
        self.assertEqual([ast.literal_eval(n.args[0]) for n in calls].count(2), 2)
        self.assertTrue(
            all(not any(k.arg == "grid" for k in n.keywords) for n in calls)
        )

    def test_cached_dr_operand_reaches_both_wy_contractions(self):
        import inspect
        from types import SimpleNamespace

        class Complete(Exception):
            pass

        weighted = []
        chain = []

        def stop(*args, **kwargs):
            chain.append((args, kwargs))
            raise Complete

        def weighted_product(*args, **kwargs):
            weighted.append((args, kwargs))
            return kwargs.get("cached_inverse", object()), object()

        namespace = {
            "CHUNK_SIZE": 64,
            "SUPPORTED_HEAD_DIM": 128,
            "const_expr": bool,
            "_single_aiv": lambda: True,
            "tile_slice": lambda *args: args,
            "_sync_cube_vector_handoff": lambda *a, **kw: None,
        }
        cls = _device_methods(
            "flash_kda_grad_chunk", "ChunkBackward", {"process_chunk"}, namespace
        )
        obj = cls.__new__(cls)
        obj.matmul = SimpleNamespace(
            compute_weighted_beta_gradient=weighted_product,
            compute_inverse_chain=stop,
        )
        obj.wy_operands = SimpleNamespace(process_chunk=lambda *args: None)
        for prepared in (None, object()):
            args = {
                name: name for name in inspect.signature(obj.process_chunk).parameters
            }
            args.update(prepared_dr=prepared, chunk=3)
            weighted.clear()
            chain.clear()
            with self.assertRaises(Complete):
                obj.process_chunk(**args)
            expected = (
                prepared
                if prepared is not None
                else ("gm_d_v_new_low", (64, 128), (3, 0))
            )
            self.assertEqual(weighted[0][0][1], expected)
            self.assertEqual(chain[0][0][1], expected)
            self.assertIs(
                weighted[1][1]["cached_inverse"], chain[0][1]["cached_inverse"]
            )
            self.assertTrue(weighted[1][1]["key_gradient"])

    def test_wy_inverse_cache_preserves_rounding_and_reads_each_operand_once(self):
        import numpy as np
        from collections import Counter
        from types import SimpleNamespace

        def low(value):
            bits = value.astype(np.float32).view(np.uint32)
            return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)

        def promote(value):
            return (value.astype(np.uint32) << 16).view(np.float32)

        class Tensor:
            def __init__(self, data, name=None):
                self.data, self.dtype, self.shape = data, data.dtype, data.shape
                self.name = name

            def permute(self, axes):
                return Tensor(self.data.transpose(axes))

        reads = Counter()

        def copy(destination, source):
            if source.name is not None:
                reads[source.name] += source.data.nbytes
            value = source.data
            if destination.dtype == np.uint16 and source.dtype == np.float32:
                value = low(value)
            np.copyto(destination.data, value)

        def product(destination, left, right, *, init):
            value = promote(left.data) @ promote(right.data).T
            np.copyto(destination.data, value if init else destination.data + value)

        namespace = {"mem_copy": copy, "matmul": product, "const_expr": bool}
        cls = _device_methods(
            "flash_kda_grad_chunk",
            "ChunkGradientMatmul",
            {"compute_weighted_beta_gradient", "compute_inverse_chain"},
            namespace,
        )
        rng = np.random.default_rng(160005)
        inputs = [
            Tensor(low(rng.normal(size=shape).astype(np.float32)), name)
            for name, shape in [
                ("inverse", (64, 64)),
                ("dr", (64, 128)),
                ("dw", (64, 128)),
                ("weighted_v", (64, 128)),
                ("weighted_k", (64, 128)),
            ]
        ]
        inverse, dr, dw, weighted_v, weighted_k = inputs
        observed = []
        for cached in (False, True):
            obj = cls.__new__(cls)
            obj.use_stacked = obj.direct_results = False

            def slot(tensor):
                return SimpleNamespace(
                    next_write=lambda: tensor, next_read=lambda: tensor
                )

            def fresh(shape, dtype=np.uint16):
                return slot(Tensor(np.empty(shape, dtype)))

            # All matrix views share the same physical L0 allocations, including
            # the result overwritten between beta, pair-sum and inverse products.
            a = np.empty(32768, np.uint16)
            b = np.empty(32768, np.uint16)
            c = np.empty(32768, np.float32)
            for name, storage, shape in [
                ("inverse_l0a", a, (64, 64)),
                ("gradient_l0b", b, (128, 64)),
                ("gradient_l0c", c, (64, 128)),
                ("pair_left_l0a", a, (64, 128)),
                ("pair_right_l0b", b, (64, 128)),
                ("pair_l0c", c, (64, 64)),
                ("left_l0a", a, (64, 64)),
                ("right_l0b", b, (64, 64)),
                ("inverse_result_l0c", c, (64, 64)),
            ]:
                setattr(
                    obj,
                    name,
                    slot(Tensor(storage[: int(np.prod(shape))].reshape(shape))),
                )
            for name, shape in [
                ("inverse_l1", (64, 64)),
                ("gradient_l1", (64, 128)),
                ("key_gradient_l1", (64, 128)),
                ("pair_left_l1", (64, 128)),
                ("pair_right_l1", (64, 128)),
                ("left_l1", (64, 64)),
                ("right_l1", (64, 64)),
            ]:
                setattr(obj, name, fresh(shape))
            outputs = [
                Tensor(np.empty(shape, np.float32))
                for shape in [(64, 128), (64, 128), (64, 64)]
            ]
            reads.clear()
            selected_inverse, selected_dr = obj.compute_weighted_beta_gradient(
                inverse, dr, outputs[0]
            )
            selected_inverse, selected_dw = obj.compute_weighted_beta_gradient(
                inverse,
                dw,
                outputs[1],
                cached_inverse=selected_inverse if cached else None,
                key_gradient=cached,
            )
            obj.compute_inverse_chain(
                inverse,
                dr,
                dw,
                weighted_v,
                weighted_k,
                outputs[2],
                cached_inverse=selected_inverse if cached else None,
                cached_dr=selected_dr if cached else None,
                cached_dw=selected_dw if cached else None,
            )
            observed.append([tensor.data.copy() for tensor in outputs])
            self.assertEqual(
                reads["inverse"], inverse.data.nbytes * (1 if cached else 4)
            )
            self.assertEqual(reads["dr"], dr.data.nbytes * (1 if cached else 2))
            self.assertEqual(reads["dw"], dw.data.nbytes * (1 if cached else 2))
            self.assertEqual(sum(reads.values()), (72 if cached else 128) * 1024)
        for before, after in zip(*observed):
            np.testing.assert_array_equal(before, after)
        av, rv, wv, vv, kv = [promote(tensor.data) for tensor in inputs]
        expected_pair = promote(low(rv @ vv.T + wv @ kv.T))
        expected_mid = promote(low(av.T @ expected_pair))
        for actual, expected in zip(
            observed[1], (av.T @ rv, av.T @ wv, expected_mid @ av.T)
        ):
            np.testing.assert_array_equal(actual, expected)

    def test_saved_state_operand_caches_bf16_and_retains_private_cube_tile(self):
        import numpy as np
        from types import SimpleNamespace

        class Tensor:
            def __init__(self, data):
                self.data, self.dtype = data, data.dtype
                self.physical_layout = SimpleNamespace(
                    stride=tuple(n // data.itemsize for n in data.strides)
                )

        calls = []

        def cast(source, destination):
            calls.append(source)
            if source.dtype == np.uint16:
                value = source.data
            else:
                bits = source.data.view(np.uint32)
                value = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
            np.copyto(destination.data, value.reshape(128, 128))

        namespace = {
            "const_expr": bool,
            "KEY_DIM": 128,
            "VALUE_DIM": 128,
            "dtypes": SimpleNamespace(bfloat16=np.uint16),
            "make_layout": tuple,
            "mem_copy": lambda destination, source: np.copyto(
                destination.data, source.data
            ),
            "vec_sync_all": lambda: None,
            "from_tensor": lambda source, *, layout: Tensor(
                source.data.reshape(layout)
            ),
        }
        _device_functions(
            "flash_kda_grad_state", {"_prepare_saved_state_operand"}, namespace
        )
        prepare = namespace["_prepare_saved_state_operand"]
        rng = np.random.default_rng(17000005)
        cache = rng.integers(0, 65536, (2, 2, 2, 128, 128), np.uint16).transpose(
            0, 2, 1, 3, 4
        )
        sources = [
            cache[1:2, 0:1, 1:2],
            rng.integers(0, 65536, (128, 256), np.uint16)[:, ::2],
            rng.normal(size=(128, 128)).astype(np.float32),
        ]
        for index, source in enumerate(sources):
            private = Tensor(np.full((128, 128), 0xDEAD, np.uint16))
            calls.clear()
            cached = (
                Tensor(np.full((128, 128), 0xBEEF, np.uint16)) if index < 2 else None
            )
            operand = prepare(
                Tensor(source), private, SimpleNamespace(run=cast), cached
            )
            self.assertEqual(len(calls), int(index != 0))
            self.assertIs(operand, private)
            if cached is not None:
                np.testing.assert_array_equal(cached.data, source.reshape(128, 128))
                np.testing.assert_array_equal(private.data, cached.data)
                private.data.fill(0xDEAD)
                calls.clear()
                prepare(
                    Tensor(source),
                    private,
                    SimpleNamespace(run=cast),
                    cached,
                    publish_private=False,
                )
                np.testing.assert_array_equal(cached.data, source.reshape(128, 128))
                np.testing.assert_array_equal(
                    private.data,
                    (
                        np.full((128, 128), 0xDEAD, np.uint16)
                        if index == 0
                        else cached.data
                    ),
                )
                self.assertEqual(len(calls), int(index != 0))

    def test_saved_l1_operand_is_loaded_once_for_q_and_w(self):
        import numpy as np
        from types import SimpleNamespace

        class Tensor:
            def __init__(self, data):
                self.data, self.shape = data, data.shape
                self.memloc = "gm"

            def permute(self, axes):
                return Tensor(self.data.transpose(axes))

            def partition(self, **kw):
                raise AssertionError("A6 must keep the whole result")

        def slot(value):
            return SimpleNamespace(next_write=lambda: value, next_read=lambda: value)

        transfers = []

        def copy(dst, src):
            transfers.append(src)
            np.copyto(dst.data, src.data)

        def product(dst, left, right, *, init):
            result = left.data @ right.data.T
            np.copyto(dst.data, result if init else dst.data + result)

        namespace = {
            "mem_copy": copy,
            "const_expr": bool,
            "MemLoc": SimpleNamespace(L1="l1"),
            "matmul": product,
        }
        cls = _device_methods(
            "flash_kda_grad_state",
            "StateGradientMatmul",
            {
                "load_saved_state",
                "load_saved_state_right",
                "compute_token_state",
                "compute_d_Aqk",
                "compute_token_state_split",
            },
            namespace,
        )
        rng = np.random.default_rng(17000006)
        saved = Tensor(rng.normal(size=(128, 128)).astype(np.float32))
        q, w = (Tensor(rng.normal(size=(64, 128)).astype(np.float32)) for _ in range(2))
        obj = cls.__new__(cls)
        obj.token_left_l1 = slot(Tensor(np.empty((64, 128), np.float32)))
        obj.state_l1 = slot(Tensor(np.empty((128, 128), np.float32)))
        obj.token_l0a = slot(Tensor(np.empty((64, 128), np.float32)))
        obj.state_l0b = slot(Tensor(np.empty((128, 128), np.float32)))
        obj.token_result_l0c = slot(Tensor(np.empty((64, 128), np.float32)))
        selected = obj.load_saved_state(saved)
        right = obj.load_saved_state_right(selected, True)
        for token in (q, w):
            output = Tensor(np.empty((64, 128), np.float32))
            obj.compute_token_state(
                token,
                saved,
                output,
                True,
                split_result=False,
                saved_state_l1=selected,
                saved_state_l0b=right,
            )
            np.testing.assert_array_equal(output.data, token.data @ saved.data)
        self.assertEqual(sum(source is saved for source in transfers), 1)
        self.assertEqual(len(transfers), 8)
        # Mirror dAqk -> dQ -> dW -> dK with one captured output/value version.
        # Poisoned GM arguments catch accidental reloads of the cached tokens.
        transfers.clear()
        obj.token_right_l1 = slot(Tensor(np.empty((64, 128), np.float32)))
        obj.token_l0b = slot(Tensor(np.empty((64, 128), np.float32)))
        obj.matrix_result_l0c = slot(Tensor(np.empty((64, 64), np.float32)))
        obj._l0c_fixpipe_source = lambda value: value
        value = Tensor(rng.normal(size=(64, 128)).astype(np.float32))
        aqk = Tensor(np.empty((64, 64), np.float32))
        output_l1, value_l1 = obj.compute_d_Aqk(q, value, aqk)
        np.testing.assert_array_equal(aqk.data, q.data @ value.data.T)
        saved.memloc = "l1"
        high, low = (
            Tensor(rng.normal(size=(128, 128)).astype(np.float32)) for _ in range(2)
        )
        high.memloc = low.memloc = "l1"
        selected = obj.load_saved_state(saved)
        self.assertIs(selected, saved)
        right = obj.load_saved_state_right(selected, True)
        poison = Tensor(np.full((64, 128), np.nan, np.float32))
        output = Tensor(np.empty((64, 128), np.float32))
        obj.compute_token_state(
            poison,
            saved,
            output,
            True,
            split_result=False,
            saved_state_l0b=right,
            token_l1=output_l1,
        )
        np.testing.assert_array_equal(output.data, q.data @ saved.data)
        obj.compute_token_state(
            w, saved, output, True, split_result=False, saved_state_l0b=right
        )
        np.testing.assert_array_equal(output.data, w.data @ saved.data)
        obj.compute_token_state_split(poison, high, low, output, token_l1=value_l1)
        np.testing.assert_array_equal(
            output.data, value.data @ high.data + value.data @ low.data
        )
        self.assertEqual(len(transfers), 15)
        self.assertFalse(any(source is poison for source in transfers))
        self.assertEqual(sum(source is q or source is value for source in transfers), 2)

    def test_resident_cast_keeps_unrounded_fp32_for_the_next_phase(self):
        import numpy as np
        from types import SimpleNamespace

        def tile(source, shape, index):
            row, col = (size * i for size, i in zip(shape, index))
            return source[row : row + shape[0], col : col + shape[1]]

        namespace = {
            "const_expr": bool,
            "dtypes": SimpleNamespace(bfloat16=np.uint16),
            "tile_slice": tile,
            "mem_copy": np.copyto,
            "get_subblock_dim": lambda: 1,
            "get_subblock_id": lambda: 0,
        }
        cls = _device_methods(
            "flash_kda_grad_state", "BackwardCastVector", {"run"}, namespace
        )
        rng = np.random.default_rng(20261209)
        for rows in [1, 13, 64]:
            source = rng.normal(size=(rows, 128)).astype(np.float32)
            high = np.empty((rows, 128), dtype=np.uint16)
            resident = np.full_like(source, np.nan)
            vec = cls.__new__(cls)
            vec.rows, vec.width = 16, 128
            fp = np.empty((16, 128), np.float32)
            low = np.empty((16, 128), np.uint16)
            vec.source = SimpleNamespace(next_write=lambda: fp, next_read=lambda: fp)
            vec.destination = SimpleNamespace(
                next_write=lambda: low, next_read=lambda: low
            )

            def cast(x, y):
                # A distinct lossy output exposes accidentally caching BF16 values.
                np.copyto(y, (x.view(np.uint32) >> 16).astype(np.uint16))

            vec._cast = cast
            vec.run(source, high, resident_source=resident)
            np.testing.assert_array_equal(resident, source)
            np.testing.assert_array_equal(
                high, (source.view(np.uint32) >> 16).astype(np.uint16)
            )

    def test_direct_resident_cast_preserves_bits_and_reduces_fragmented_transfers(self):
        import numpy as np
        from contextlib import nullcontext
        from types import SimpleNamespace

        class Tensor:
            def __init__(self, data, memloc="UB"):
                self.data, self.memloc = data, memloc
                self.dtype, self.shape = data.dtype, data.shape
                self.physical_layout = SimpleNamespace(
                    stride=tuple(v // data.itemsize for v in data.strides)
                )

            def __getitem__(self, index):
                return Tensor(
                    self.data[tuple(slice(None) if v is None else v for v in index)],
                    self.memloc,
                )

        def tile(source, shape, index):
            start = tuple(n * i for n, i in zip(shape, index))
            return Tensor(
                source.data[tuple(slice(a, a + n) for a, n in zip(start, shape))],
                source.memloc,
            )

        allocations, copies, vectors = [], [], []

        def channel(tensor):
            return SimpleNamespace(next_write=lambda: tensor, next_read=lambda: tensor)

        def ring(loc, dtype, layout, **kw):
            tensor = Tensor(np.empty(layout, dtype), loc)
            allocations.append(tensor.data.nbytes)
            return channel(tensor)

        def copy(destination, source):
            copies.append((destination.memloc, source.memloc, source.data.nbytes))
            np.copyto(destination.data, source.data)

        def low(value):
            bits = value.astype(np.float32).view(np.uint32)
            return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)

        def vector(**kw):
            vectors.append(1)
            return nullcontext()

        namespace = dict(
            RingBuffer=ring,
            _FixedScratchSlot=channel,
            MemLoc=SimpleNamespace(UB="UB"),
            dtypes=SimpleNamespace(float32=np.float32, bfloat16=np.uint16),
            make_layout=tuple,
            const_expr=bool,
            tile_slice=tile,
            mem_copy=copy,
            get_subblock_dim=lambda: 1,
            get_subblock_id=lambda: 0,
            vf=vector,
            create_mask=lambda **kw: np.ones(64, bool),
            D_HALF=64,
            RoundingMode=SimpleNamespace(RN=0),
            PackMode=SimpleNamespace(B32_TO_B16=0),
            vload=lambda x, offset: x.data.reshape(-1)[offset : offset + 64].copy(),
            vcast=lambda value, dtype, **kw: low(value),
            vstore_pack=lambda x, offset, value, mask, **kw: x.data.reshape(
                -1
            ).__setitem__(slice(offset, offset + 64), value),
        )
        _device_functions("flash_kda_grad_state", {"_cast_state_operand_nd"}, namespace)
        cls = _device_methods(
            "flash_kda_grad_state",
            "BackwardCastVector",
            {"__init__", "run", "_cast"},
            namespace,
        )
        rng = np.random.default_rng(20261211)
        for height in (1, 13, 16, 17, 63, 64, 128):
            for strided in (False, True):
                raw = rng.normal(size=(height + 17, 256)).astype(np.float32)
                source_data = raw[7 : height + 7, :128]
                if not strided:
                    source_data = source_data.copy()
                source_data[0, :8] = [
                    0.0,
                    -0.0,
                    1.00390625,
                    -1.00390625,
                    0.1,
                    -0.1,
                    2.0**-120,
                    -(2.0**-120),
                ]
                original = source_data.copy()
                source = Tensor(source_data, "GM")
                results = []
                statistics = []
                for direct in (False, True):
                    allocations.clear()
                    copies.clear()
                    vectors.clear()
                    caster = cls(
                        128,
                        rows=64 if direct else 16,
                        stage_fp32=not direct,
                        split_output=not direct,
                    )
                    self.assertEqual(sum(allocations), 16384)
                    self.assertEqual(len(allocations), 1 if direct else 2)
                    if direct:
                        self.assertIsNone(caster.source)
                        self.assertIsNone(caster.residual_destination)
                    # Only the middle resident is writable; neighboring live
                    # dQg/dW reservations and strided GM gaps remain untouched.
                    resident_storage = np.full(3 * height * 128, 0xA5A5A5A5, np.uint32)
                    resident_data = (
                        resident_storage[height * 128 : 2 * height * 128]
                        .view(np.float32)
                        .reshape(height, 128)
                    )
                    resident = Tensor(resident_data)
                    gm_storage = np.full((height + 11, 256), 0xCAFE, np.uint16)
                    output = Tensor(gm_storage[5 : height + 5, 64:192], "GM")
                    caster.run(source, output, resident_source=resident)
                    np.testing.assert_array_equal(
                        resident_data.view(np.uint32), original.view(np.uint32)
                    )
                    np.testing.assert_array_equal(output.data, low(original))
                    np.testing.assert_array_equal(
                        source_data.view(np.uint32), original.view(np.uint32)
                    )
                    self.assertTrue(
                        (resident_storage[: height * 128] == 0xA5A5A5A5).all()
                    )
                    self.assertTrue(
                        (resident_storage[2 * height * 128 :] == 0xA5A5A5A5).all()
                    )
                    self.assertTrue((gm_storage[:5] == 0xCAFE).all())
                    self.assertTrue((gm_storage[height + 5 :] == 0xCAFE).all())
                    self.assertTrue((gm_storage[:, :64] == 0xCAFE).all())
                    self.assertTrue((gm_storage[:, 192:] == 0xCAFE).all())
                    results.append((resident_data.copy(), output.data.copy()))
                    statistics.append((list(copies), len(vectors)))
                for a, b in zip(*results):
                    np.testing.assert_array_equal(a.view(np.uint16), b.view(np.uint16))
                self.assertEqual(
                    sum(n for dst, src, n in statistics[0][0] if src == "GM"),
                    height * 128 * 4,
                )
                self.assertEqual(
                    sum(n for dst, src, n in statistics[1][0] if src == "GM"),
                    height * 128 * 4,
                )
                self.assertEqual(
                    sum(n for dst, src, n in statistics[1][0] if dst == src == "UB"), 0
                )
                if height % 64 == 0:
                    groups = height // 64
                    self.assertEqual(statistics[0][1], 4 * groups)
                    self.assertEqual(statistics[1][1], groups)
                    self.assertEqual(len(statistics[0][0]), 12 * groups)
                    self.assertEqual(len(statistics[1][0]), 2 * groups)

    def test_state_result_writes_the_selected_destination_without_rounding(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        import numpy as np

        def tile(source, shape, index):
            row, col = (size * i for size, i in zip(shape, index))
            return source[row : row + shape[0], col : col + shape[1]]

        namespace = {
            "vf": lambda **kw: nullcontext(),
            "const_expr": bool,
            "KEY_DIM": 128,
            "LANES": 64,
            "D_HALF": 64,
            "create_mask": lambda **kw: 64,
            "vload": lambda x, i: x.reshape(-1)[i : i + 64].copy(),
            "vstore": lambda x, i, value, mask: x.reshape(-1).__setitem__(
                slice(i, i + 64), value
            ),
            "vmuls": lambda x, scale, **kw: x * scale,
            "tile_slice": tile,
            "mem_copy": np.copyto,
        }
        cls = _device_methods(
            "flash_kda_grad_state",
            "StateReductionResultVector",
            {"finish_token_gradient"},
            namespace,
        )
        rng = np.random.default_rng(20261209)
        for live in [17, 64]:
            raw = rng.normal(size=(64, 128)).astype(np.float32)
            raw[live:] = 0
            for scale in [0.125, -1.0]:
                for use_resident in [False, True]:
                    result = raw.copy()
                    gm = np.full_like(raw, np.nan)
                    resident = np.full_like(raw, np.nan) if use_resident else None
                    vec = cls.__new__(cls)
                    vec.rows = 64
                    vec.result = SimpleNamespace(next_read=lambda: result)
                    vec.finish_token_gradient(gm, scale, 0, resident)
                    np.testing.assert_array_equal(
                        resident if use_resident else gm, raw * scale
                    )
                    if use_resident:
                        self.assertTrue(np.isnan(gm).all())

    def test_a6_gate_reduction_matches_ordered_bins_and_exclusive_public_blocks(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        import numpy as np

        class Tensor:
            def __init__(self, value):
                self.data = value
                self.shape = value.shape
                self.physical_layout = SimpleNamespace(
                    stride=tuple(s // 4 for s in value.strides)
                )

            def __getitem__(self, index):
                if isinstance(index, tuple):
                    index = tuple(
                        slice(None) if item is None else item for item in index
                    )
                return Tensor(self.data[index])

            def view(self, size):
                return Tensor(self.data.reshape(size))

        def layout(shape, stride=None):
            return SimpleNamespace(shape=shape, stride=stride)

        def alias(source, *, offset, layout, physical_layout):
            self.assertEqual(layout.stride, physical_layout.stride)
            data = source.data.reshape(-1)[offset // 4 :]
            shape, strides = layout.shape, layout.stride
            # Reject a strided DMA that extends beyond its GM allocation.
            self.assertLessEqual(
                sum((d - 1) * s for d, s in zip(shape, strides)) + 1, data.size
            )
            return Tensor(
                np.lib.stride_tricks.as_strided(
                    data, shape=shape, strides=tuple(s * 4 for s in strides)
                )
            )

        def load(tensor, offset):
            value = tensor.data.reshape(-1)[offset : offset + 64].copy()
            self.assertEqual(value.size, 64)
            return value

        def store(tensor, offset, value, mask):
            tensor.data.reshape(-1)[offset : offset + mask] = value[:mask]

        writes = []
        reads = []

        def copy(destination, source):
            if np.shares_memory(source.data, da.data) or np.shares_memory(
                source.data, db.data
            ):
                reads.append(source.shape)
            if destination.data.ndim == 1:
                writes.append(
                    (
                        block,
                        destination.data.__array_interface__["data"][0]
                        - da.data.__array_interface__["data"][0],
                    )
                )
            np.copyto(destination.data, source.data)

        namespace = {
            "dtypes": SimpleNamespace(float32=np.float32, int64=int),
            "MemLoc": SimpleNamespace(UB=0),
            "MAX_AIC_CORES": 64,
            "GATE_SCALAR_TRANSFER_WIDTH": 8,
            "make_layout": layout,
            "from_tensor": alias,
            "Buffer": lambda mem, dtype, layout: Tensor(np.zeros(layout.shape, dtype)),
            "mem_copy": copy,
            "vf": lambda **kw: nullcontext(),
            "create_mask": lambda **kw: 64,
            "update_mask": lambda n, **kw: (n, None),
            "vdups": lambda val, dtype, **kw: np.full(64, val, dtype),
            "vload": load,
            "vadd": lambda x, y, **kw: x + y,
            "vload_broadcast": lambda t, i: np.full(
                64, t.data.reshape(-1)[i], np.float32
            ),
            "vstore": store,
            "vmem_bar": lambda kind: None,
            "vstore_first": lambda t, i, v: t.data.reshape(-1).__setitem__(i, v[0]),
            "tile_slice": lambda t, shape, index: Tensor(
                t.data[
                    index[0] * shape[0] : (index[0] + 1) * shape[0],
                    index[1] * shape[1] : (index[1] + 1) * shape[1],
                ]
            ),
        }
        _device_functions(
            "flash_kda_grad_outputs",
            {"_finish_a6_parameter_bins", "_reduce_deterministic_parameter_bins"},
            namespace,
        )
        rng = np.random.default_rng(20261209)
        for heads in [1, 15, 16, 17, 63, 96]:
            for cores in [1, 32, 64]:
                for has_bias in [False, True]:
                    da = Tensor(np.zeros(((1 + 2 * cores) * heads, 16), np.float32))
                    db = Tensor(np.zeros(((1 + 2 * cores) * heads, 128), np.float32))
                    expected_a = np.zeros(heads, np.float32)
                    expected_b = np.zeros((heads, 128), np.float32)
                    # Poison unused second-AIV bins to expose a wrong stride.
                    for writer in range(cores):
                        first = (1 + 2 * writer) * heads
                        a = rng.normal(size=heads).astype(np.float32)
                        b = rng.normal(size=(heads, 128)).astype(np.float32)
                        da.data[first : first + heads, 0] = a
                        db.data[first : first + heads] = b
                        da.data[first + heads : first + 2 * heads] = np.nan
                        db.data[first + heads : first + 2 * heads] = np.nan
                        expected_a += a
                        expected_b += b
                    writes.clear()
                    reads.clear()
                    namespace["get_block_num"] = lambda: cores
                    for block in range(cores):
                        namespace["get_block_idx"] = lambda: block
                        namespace["_finish_a6_parameter_bins"](da, db, has_bias)
                    np.testing.assert_array_equal(
                        da.data.reshape(-1)[:heads], expected_a
                    )
                    np.testing.assert_array_equal(
                        db.data[:heads], expected_b if has_bias else 0
                    )
                    self.assertEqual(reads, [(cores, 8), (cores, 128)] * heads)
                    addresses = [offset for _, offset in writes]
                    self.assertEqual(sorted(addresses), list(range(0, heads * 4, 64)))
                    self.assertEqual(len(set(addresses)), len(addresses))

    def test_reverse_scan_forms_qterm_without_prepared_gm_state(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        import numpy as np

        def bf16(value):
            x = np.array(value, dtype=np.float32, copy=True)
            bits = x.view(np.uint32)
            return (
                (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
            ).view(np.float32)

        class Tensor:
            def __init__(self, data, dtype="f32", space=None):
                self.data, self.dtype, self.space = data, dtype, space
                self.shape = data.shape
                self.physical_layout = SimpleNamespace(
                    stride=tuple(x // 4 for x in data.strides)
                )

            def __getitem__(self, index):
                if not isinstance(index, tuple):
                    index = (index,)
                keep = tuple(
                    (
                        slice(None)
                        if x is None
                        else slice(x, x + 1)
                        if isinstance(x, int)
                        else x
                    )
                    for x in index
                )
                return Tensor(self.data[keep], self.dtype, self.space)

            def permute(self, axes):
                return Tensor(self.data.transpose(axes), self.dtype, self.space)

        def matrix(value):
            return value.data.reshape(value.shape[-2:])

        def tile(source, shape, index):
            row, col = (x * i for x, i in zip(shape, index))
            return Tensor(
                matrix(source)[row : row + shape[0], col : col + shape[1]],
                source.dtype,
                source.space,
            )

        pending_reads = set()
        exchanges = []
        pending_fixpipe = []

        def region(tensor):
            return (tensor.data.__array_interface__["data"][0], tensor.data.nbytes)

        def handoff(*args, **kwargs):
            # The real handoff drains MTE2/MTE3 and FIXPIPE before returning.
            pending_reads.clear()
            for destination, value in pending_fixpipe:
                np.copyto(destination.data, value.reshape(destination.shape))
            pending_fixpipe.clear()

        def copy(destination, source):
            if source.space == "L0C":
                self.assertEqual(destination.space, "UB")
                exchanges.append(region(destination))
                pending_fixpipe.append((destination, source.data.copy()))
                return
            if source.space == "GM" and destination.space == "UB":
                pending_reads.add(region(source))
            value = bf16(source.data) if destination.dtype == "bf16" else source.data
            np.copyto(destination.data, value.reshape(destination.shape))

        class Ring:
            def __init__(self, mem, dtype, layout, **kwargs):
                self.tensor = Tensor(np.zeros(layout, np.float32), dtype)

            def next_write(self):
                return self.tensor

            def next_read(self):
                return self.tensor

        class Vector:
            def __init__(self, window_rows):
                self.rows = window_rows
                self.state_row = Ring(0, "f32", (1, 128))

            def copy_window(
                self,
                source,
                first,
                destination,
                row,
                valid,
                width,
                fp32,
                column_limit=64,
            ):
                out = matrix(destination)[row : row + self.rows, :width]
                out[:] = 0
                if valid:
                    out[:valid] = matrix(source)[first : first + valid, :width]
                if width == 64:
                    out[:, column_limit:] = 0

        def full(source, row, width):
            return Tensor(matrix(source)[row : row + 64, :width], source.dtype)

        def tokens(source, row, rows, width, part):
            return Tensor(
                matrix(source)[row : row + rows, part * width : (part + 1) * width],
                source.dtype,
            )

        def product(destination, left, right, init):
            self.assertEqual(left.shape[1], 128 if init else 64)
            self.assertEqual(right.shape[1], 128 if init else 64)
            value = matrix(left) @ matrix(right).T
            if not init:
                value = destination.data + value
            np.copyto(destination.data, value)

        namespace = {
            "vf": lambda **kw: nullcontext(),
            "const_expr": bool,
            "dtypes": SimpleNamespace(float32="f32", bfloat16="bf16", int64=int),
            "MemLoc": SimpleNamespace(UB=0, L1=1, L0A=2, L0B=3),
            "RingBuffer": Ring,
            "_cube_ring": Ring,
            "make_layout": lambda shape, **kwargs: shape,
            "StateGradientVector": Vector,
            "tile_slice": tile,
            "_full_token_tile": full,
            "_token_rows_tile": tokens,
            "mem_copy": copy,
            "_cast_state_operand_nd": copy,
            "matmul": product,
            "KEY_DIM": 128,
            "VALUE_DIM": 128,
            "CHUNK_SIZE": 64,
            "D_HALF": 64,
            "get_block_idx": lambda: 0,
            "get_subblock_id": lambda: 0,
            "get_subblock_dim": lambda: 1,
            "_sync_cube_vector_handoff": handoff,
            "drange": range,
            "create_mask": lambda **kw: None,
            "vdups": lambda x, dtype, **kw: np.full(64, x, np.float32),
            "vload": lambda x, i: x.data.reshape(-1)[i : i + 64].copy(),
            "vstore": lambda x, i, value, mask: x.data.reshape(-1).__setitem__(
                slice(i, i + 64), value
            ),
            "vexp": lambda x, **kw: np.exp(x),
            "vmul": lambda x, y, **kw: x * y,
            "vmuls": lambda x, y, **kw: x * y,
            "vadd": lambda x, y, **kw: x + y,
            "vsub": lambda x, y, **kw: x - y,
            "vmem_bar": lambda kind: None,
        }
        # _cast_state_operand_nd takes source then destination.
        namespace["_cast_reverse_state_nz"] = lambda source, dest: copy(dest, source)
        namespace["_StateUpdate"] = _device_methods(
            "flash_kda_grad_state",
            "_StateUpdate",
            {"prepare_state_update", "finish_state_update"},
            namespace,
        )
        cls = _device_methods(
            "flash_kda_grad_state",
            "StagedStateBackward",
            {"run", "_load_terminal_state"},
            namespace,
        )
        rng = np.random.default_rng(20261210)
        for length in [0, 1, 17, 64, 65, 130]:
            chunks = (length + 63) // 64
            qg, kg, w, do = (bf16(rng.normal(0, 0.02, (length, 128))) for _ in range(4))
            if length == 65:
                storage = np.full((length, 256), np.nan, np.float32)
                storage[:, ::2] = qg
                qg = storage[:, ::2]
            gamma = -rng.uniform(0, 0.03, (length, 128)).cumsum(0).astype(np.float32)
            aqk = np.zeros((length, 64), np.float32)
            for chunk in range(chunks):
                first, count = chunk * 64, min(64, length - chunk * 64)
                aqk[first : first + count, :count] = bf16(
                    np.tril(rng.normal(0, 0.02, (count, count)))
                )
                # Undefined padded cache columns must never reach the state.
                aqk[first : first + count, count:] = np.nan
            terminal = rng.normal(0, 0.02, (128, 128)).astype(np.float32)
            for parts in [1, 2, 4]:
                for has_dht in [False, True]:
                    with self.subTest(length=length, parts=parts, has_dht=has_dht):
                        rows = 128 // parts
                        high_ring, token_ring = (
                            Ring(1, "bf16", (max(rows, 64), 128)),
                            Ring(1, "bf16", (64, 128)),
                        )
                        value_product = SimpleNamespace(
                            operand_shape=(rows, 128),
                            operand_l1=high_ring,
                            token_gm_l1=token_ring,
                            left_l0a=Ring(2, "bf16", (64, 128)),
                            right_l0b=Ring(3, "bf16", (rows, 128)),
                            result_l0c=Ring(2, "f32", (64, rows)),
                        )
                        state_product = SimpleNamespace(
                            token_gm_l1=token_ring,
                            _matmul=lambda x, y: Tensor(
                                matrix(x).T @ matrix(y), space="L0C"
                            ),
                        )
                        vec = cls.__new__(cls)
                        vec.shared_vector = None
                        vec.direct_reverse = True
                        vec.single_aiv, vec.aiv_parts, vec.scale = True, 1, 0.125
                        vec.value_parts, vec.value_rows, vec.live_rows = (
                            parts,
                            rows,
                            rows,
                        )
                        vec.state_gradient = Tensor(np.zeros((rows, 128), np.float32))
                        vec.output_state_gradient = Tensor(
                            np.zeros((rows, 128), np.float32), space="UB"
                        )
                        vec.gate_last = Tensor(np.zeros((1, 128), np.float32))
                        vec.d_v_new_state_matmul, vec.d_state_value_matmul = (
                            value_product,
                            state_product,
                        )
                        namespace["_metadata"] = SimpleNamespace(
                            _staged_reverse_loop_bounds=lambda tasks, n: (0, n, 1),
                            _staged_reverse_owner=lambda owner, n: (0, owner),
                            _task_info=lambda *a: (0, 0, 0, chunks, length, 0, 0),
                        )
                        state_gm = Tensor(
                            np.full((2 * (chunks + 1) * 128, 128), np.nan, np.float32),
                            space="GM",
                        )
                        dr = Tensor(
                            np.full((1, 1, (chunks + 1) * 64, 128), np.nan, np.float32)
                        )
                        dh0 = Tensor(np.full((1, 1, 128, 128), np.nan, np.float32))
                        as_token = lambda a: Tensor(a.reshape(1, 1, *a.shape), "bf16")
                        cache = lambda width, dtype="bf16": Tensor(
                            np.zeros((64, width), np.float32), dtype
                        )
                        dht = Tensor(
                            (
                                terminal if has_dht else np.full_like(terminal, np.nan)
                            ).reshape(1, 1, 128, 128)
                        )
                        pending_reads.clear()
                        exchanges.clear()
                        vec.run(
                            as_token(kg),
                            as_token(w),
                            Tensor(gamma.reshape(1, 1, length, 128)),
                            dr,
                            dht,
                            [],
                            [],
                            state_gm,
                            dh0,
                            as_token(aqk),
                            as_token(do),
                            cache(64),
                            cache(128),
                            cache(128),
                            cache(128),
                            cache(128, "f32"),
                            Tensor(np.zeros((128, 128), np.float32), "bf16"),
                            1,
                            1,
                            1,
                            gm_qg=as_token(qg),
                            has_dht=int(has_dht),
                        )
                        # Each shard publishes QTerm and its later contribution.
                        self.assertEqual(len(exchanges), 2 * chunks * parts)
                        self.assertFalse(pending_fixpipe)
                        for index in range(chunks):
                            self.assertTrue(
                                np.isnan(
                                    state_gm.data[
                                        2 * index * 128 : (2 * index + 1) * 128
                                    ]
                                ).all(),
                                "reverse scan wrote an obsolete GM exchange slot",
                            )
                        # Independent FP64 recurrence with explicit BF16 operand boundaries.
                        state = (
                            terminal.copy()
                            if has_dht
                            else np.zeros((128, 128), np.float32)
                        )
                        for chunk in reversed(range(chunks)):
                            first, count = chunk * 64, min(64, length - chunk * 64)
                            token = slice(first, first + count)
                            actual_state = matrix(state_gm)[
                                (2 * chunk + 1) * 128 : (2 * chunk + 2) * 128
                            ]
                            np.testing.assert_allclose(
                                actual_state, state, rtol=3e-4, atol=3e-6
                            )
                            expected_dr = (
                                kg[token].astype(np.float64)
                                @ bf16(state).astype(np.float64).T
                                + aqk[token, :count].astype(np.float64).T
                                @ do[token].astype(np.float64)
                            ).astype(np.float32)
                            np.testing.assert_allclose(
                                matrix(dr)[token], expected_dr, rtol=3e-4, atol=3e-6
                            )
                            qterm = (
                                do[token].astype(np.float64).T
                                @ qg[token].astype(np.float64)
                            ).astype(np.float32)
                            contribution = (
                                bf16(expected_dr).astype(np.float64).T
                                @ w[token].astype(np.float64)
                            ).astype(np.float32)
                            state = (
                                state * np.exp(gamma[first + count - 1])
                                + np.float32(0.125) * qterm
                                - contribution
                            ).astype(np.float32)
                        np.testing.assert_allclose(
                            dh0.data.reshape(128, 128), state, rtol=3e-4, atol=3e-6
                        )

    def test_larger_base_and_head_batches_preserve_bits_and_reduce_dma(self):
        import numpy as np
        from contextlib import nullcontext
        from types import SimpleNamespace

        class Tensor:
            def __init__(self, data):
                self.data, self.shape, self.dtype = data, data.shape, data.dtype
                self.physical_layout = SimpleNamespace(
                    stride=tuple(v // data.itemsize for v in data.strides)
                )

            def __getitem__(self, key):
                if not isinstance(key, tuple):
                    key = (key,)
                return Tensor(
                    self.data[
                        tuple(
                            (
                                slice(None)
                                if v is None
                                else slice(v, v + 1)
                                if isinstance(v, int)
                                else v
                            )
                            for v in key
                        )
                    ]
                )

        def tile(source, shape, index):
            data = source.data.reshape(source.shape[-len(shape) :])
            start = tuple(a * b for a, b in zip(shape, index))
            return Tensor(data[tuple(slice(a, a + b) for a, b in zip(start, shape))])

        def view(source, *, layout, dtype=None, offset=0, **kw):
            dtype = dtype or source.dtype
            count = int(np.prod(layout)) * np.dtype(dtype).itemsize
            raw = source.data.view(np.uint8).reshape(-1)[offset : offset + count]
            return Tensor(raw.view(dtype).reshape(layout))

        def tokens(source, row, rows, width, column=0):
            data = source.data.reshape(source.shape[-2:])
            return Tensor(data[row : row + rows, column : column + width])

        def slot(tensor):
            return SimpleNamespace(next_write=lambda: tensor, next_read=lambda: tensor)

        transfers = []

        def copy(destination, source):
            transfers.append(source.data.nbytes)
            np.copyto(destination.data, source.data)

        def low(value):
            bits = value.astype(np.float32).view(np.uint32)
            return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)

        def promote(value):
            return (value.astype(np.uint32) << 16).view(np.float32)

        def load(source, offset):
            if source.data.ndim == 2 and not source.data.flags.c_contiguous:
                row, col = divmod(offset, source.physical_layout.stride[0])
                return source.data[row, col : col + 64].copy()
            return source.data.reshape(-1)[offset : offset + 64].copy()

        def ping_pong(dtype):
            from collections import deque

            free = deque(Tensor(np.empty((3 * 8, 64), dtype)) for _ in range(2))
            ready = deque()

            def write():
                tensor = free.popleft()
                ready.append(tensor)
                return tensor

            def read():
                tensor = ready.popleft()
                free.append(tensor)
                return tensor

            return SimpleNamespace(next_write=write, next_read=read)

        def store(destination, offset, value, mask, **kw):
            destination.data.reshape(-1)[offset : offset + 64] = value

        namespace = dict(
            vf=lambda **kw: nullcontext(),
            const_expr=bool,
            CHUNK_SIZE=64,
            CAUSAL_BATCH_ROWS=8,
            D_HALF=64,
            LANES=64,
            SUPPORTED_HEAD_DIM=128,
            FP32_ELEMENT_BYTES=4,
            BF16_ELEMENT_BYTES=2,
            dtypes=SimpleNamespace(
                float32=np.float32, bfloat16=np.uint16, int32=np.int32
            ),
            UnpackMode=SimpleNamespace(B16_TO_B32=0),
            PackMode=SimpleNamespace(B32_TO_B16=0),
            ChunkWorkspace=object,
            create_mask=lambda **kw: np.ones(64, bool),
            update_mask=lambda n, **kw: (np.arange(64) < n, None),
            vload=load,
            vload_unpack=lambda x, i, **kw: load(x, i),
            vstore=store,
            vstore_pack=store,
            vstore_first=lambda x, i, v: x.data.reshape(-1).__setitem__(i, v[0]),
            vload_broadcast=lambda x, i: np.full(64, x.data.reshape(-1)[i], np.float32),
            vdups=lambda x, dtype, **kw: np.full(64, x, dtype),
            vcast=lambda x, dtype, **kw: (
                low(x)
                if dtype == np.uint16
                else promote(x)
                if x.dtype == np.uint16
                else x.astype(dtype)
            ),
            vselect=lambda a, b, cond_mask: np.where(cond_mask, a, b),
            vdup=lambda x, **kw: np.full(64, x[0], np.float32),
            vreduce_sum=lambda x, **kw: np.full(
                64, x.sum(dtype=np.float32), np.float32
            ),
            vmem_bar=lambda *a: None,
            mem_copy=copy,
            tile_slice=tile,
            from_tensor=view,
            make_layout=tuple,
            _token_rows_tile=tokens,
            get_subblock_id=lambda: 0,
            get_subblock_dim=lambda: 1,
        )
        for name, operation in [
            ("vadd", np.add),
            ("vsub", np.subtract),
            ("vmul", np.multiply),
            ("vexp", np.exp),
            ("vlts", np.less),
            ("veqs", np.equal),
        ]:
            namespace[name] = lambda *args, op=operation, **kw: op(*args)
        base_cls = _device_methods(
            "flash_kda_grad_outputs",
            "BaseGradientVector",
            {
                "_batch_plane",
                "_load_batch",
                "_reset_terminal",
                "_process_chunk_batch",
                "_compute_batch",
            },
            namespace,
        )
        head_cls = _device_methods(
            "flash_kda_grad_outputs",
            "ChunkGradientVector",
            {
                "_head_batch_plane",
                "finish_single_head_chunk",
                "_finish_single_head_batch",
                "_finish_single_head_batch_constexpr",
            },
            namespace,
        )
        rng = np.random.default_rng(100016)
        base_inputs = [
            Tensor(low(rng.normal(size=(64, 128)).astype(np.float32))) for _ in range(3)
        ]
        base_inputs += [Tensor(rng.uniform(-2, 0, size=(64, 128)).astype(np.float32))]
        base_inputs += [
            Tensor(rng.normal(size=(64, 128)).astype(np.float32)) for _ in range(3)
        ]
        beta = Tensor(rng.uniform(0, 1, size=64).astype(np.float32))
        terminal = Tensor(rng.normal(size=(1, 64)).astype(np.float32))
        last_gamma = Tensor(np.zeros((1, 64), np.float32))
        for valid in (1, 17, 64):
            observed = []
            modes = [(8, False), (16, False)]
            if valid == 64:
                modes.append((8, True))
            for rows, prefetch in modes:
                obj = base_cls.__new__(base_cls)
                if prefetch:
                    obj.prefetch_low = ping_pong(np.uint16)
                    obj.prefetch_float = ping_pong(np.float32)
                obj.batch_rows = rows
                obj.batch_float = slot(Tensor(np.empty((132, 128), np.float32)))
                obj.batch_low = slot(Tensor(np.empty((128, 128), np.uint16)))
                obj.terminal_sum = Tensor(np.empty((1, 64), np.float32))
                outputs = [
                    Tensor(np.full((64, 128), np.nan, np.float32)) for _ in range(3)
                ]
                transfers.clear()
                for half in (0, 1):
                    obj._reset_terminal()
                    obj._process_chunk_batch(
                        *base_inputs,
                        *outputs,
                        beta,
                        last_gamma,
                        terminal,
                        0,
                        half,
                        valid,
                        prefetch=prefetch,
                    )
                observed.append(
                    [v.data.copy() for v in outputs] + [obj.terminal_sum.data.copy()]
                )
                self.assertEqual(
                    len(transfers), 2 * (64 // rows) * (9 if prefetch else 10)
                )
            for candidate in observed[1:]:
                for before, after in zip(observed[0], candidate):
                    np.testing.assert_array_equal(
                        before.view(np.uint32), after.view(np.uint32)
                    )

        grad = [Tensor(rng.normal(size=(64, 128)).astype(np.float32)) for _ in range(4)]
        norms = [
            Tensor(low(rng.normal(0, 0.1, size=(1, 1, 64, 128)).astype(np.float32)))
            for _ in range(2)
        ]
        rstd = [
            Tensor(rng.uniform(0.1, 2, size=(1, 1, 64, 1)).astype(np.float32))
            for _ in range(2)
        ]
        for normalize in (0, 1):
            observed = []
            for rows in (8, 32):
                obj = head_cls.__new__(head_cls)
                obj.head_batch_rows, obj.batch_rows, obj.fuse_base = rows, True, False
                fp_storage = np.full(132 * 128 + 16, 0x42, np.uint32)
                obj.value_gradient = slot(
                    Tensor(fp_storage[:-16].view(np.float32).reshape(132, 128))
                )
                obj.value_output = slot(Tensor(np.empty((128, 128), np.uint16)))
                outputs = [
                    Tensor(np.full((1, 1, 64, 256), 0xCAFE, np.uint16)[..., ::2])
                    for _ in range(2)
                ]
                transfers.clear()
                obj.finish_single_head_chunk(
                    *grad, *norms, *rstd, *outputs, 0, 0, 0, 0, 0, 0, normalize
                )
                observed.append([v.data.copy() for v in outputs])
                self.assertEqual(
                    len(transfers), (64 // rows) * (10 if normalize else 6)
                )
                np.testing.assert_array_equal(
                    fp_storage[-16:], np.full(16, 0x42, np.uint32)
                )
            for before, after in zip(*observed):
                np.testing.assert_array_equal(before, after)

    def test_late_daqk_masks_causal_and_invalid_rows(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        import numpy as np

        namespace = {
            "vf": lambda **kw: nullcontext(),
            "CHUNK_SIZE": 64,
            "create_mask": lambda **kw: np.ones(64, dtype=bool),
            "update_mask": lambda n, **kw: (np.arange(64) < n, None),
            "vdups": lambda x, dtype, **kw: np.full(64, x, dtype),
            "dtypes": SimpleNamespace(float32=np.float32, int32=np.int32),
            "vlts": lambda x, y, **kw: x < y,
            "vselect": lambda x, y, cond_mask: np.where(cond_mask, x, y),
            "vload": lambda x, i: x.reshape(-1)[i : i + 64].copy(),
            "vstore": lambda x, i, value, mask: x.reshape(-1).__setitem__(
                slice(i, i + 64), value
            ),
        }
        cls = _device_methods(
            "flash_kda_grad_state", "StateOutputVector", {"_mask_matrix"}, namespace
        )
        vec = cls.__new__(cls)
        vec.rows = 64
        rng = np.random.default_rng(20261210)
        do, value = (rng.normal(size=(64, 128)).astype(np.float32) for _ in range(2))
        for valid in [0, 1, 17, 63, 64]:
            raw = do @ value.T
            raw[valid:] = np.nan
            raw[:, valid:] = np.nan
            output = np.empty_like(raw)
            vec._mask_matrix(raw, output, valid, 0)
            expected = np.zeros_like(raw)
            expected[:valid, :valid] = np.tril(
                (
                    do[:valid].astype(np.float64) @ value[:valid].astype(np.float64).T
                ).astype(np.float32)
            )
            np.testing.assert_allclose(output, expected, rtol=2e-4, atol=2e-5)
            self.assertTrue(np.isfinite(output).all())

    def test_module_contract(self):
        self.assertEqual(set(_trees()), _MODULES)

    def test_chunk_calculations_have_separate_owners(self):
        trees = _trees()
        expected = {
            "flash_kda_grad_chunk": {
                "ChunkBackward",
                "ChunkGradientMatmul",
                "WyOperandVector",
                "WyResultVector",
            },
            "flash_kda_grad_causal": {
                "InverseMaskVector",
                "CausalOperandVector",
                "CausalResultVector",
                "DirectCausalDeltaVector",
                "CenteredCausalMatmul",
            },
            "flash_kda_grad_outputs": {
                "ChunkGradientVector",
                "BaseGradientVector",
                "ValueBetaEpilogueVector",
                "BetaCombineVector",
            },
        }
        for module, classes in expected.items():
            actual = {n.name for n in trees[module].body if isinstance(n, ast.ClassDef)}
            self.assertEqual(actual, classes)

    def test_host_guards_and_device_entries_have_clear_owners(self):
        trees = _trees()
        checks = {getattr(n, "name", None) for n in trees["flash_kda_grad_check"].body}
        self.assertIn("_validate_input_structure", checks)
        self.assertIn("_validate_saved_cache_contract", checks)
        forbidden = {
            "wait_metadata_ready",
            "metadata_host_info",
            "flash_kda_grad_metadata",
        }
        for n in ast.walk(trees["flash_kda_grad_check"]):
            if isinstance(n, ast.Call):
                name = (
                    n.func.id
                    if isinstance(n.func, ast.Name)
                    else n.func.attr
                    if isinstance(n.func, ast.Attribute)
                    else None
                )
                self.assertNotIn(name, forbidden)
        entries = []
        for module, tree in trees.items():
            for n in tree.body:
                if isinstance(n, ast.ClassDef) and any(
                    isinstance(d, ast.Call)
                    and isinstance(d.func, ast.Name)
                    and d.func.id == "kernel"
                    for d in n.decorator_list
                ):
                    entries.append((module, n.name))
        self.assertEqual(entries, [("flash_kda_grad_kernel", "FlashKDAGradKernel")])
        for suffix in ("persistent", "staged"):
            calls = {
                n.func.id
                for n in ast.walk(trees["flash_kda_grad_" + suffix])
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            }
            self.assertNotIn("_initialize_backward_gradients", calls)

    def test_causal_consumes_neutral_workspace(self):
        trees = _trees()
        vector = next(
            n
            for n in trees["flash_kda_grad_outputs"].body
            if isinstance(n, ast.ClassDef) and n.name == "ChunkGradientVector"
        )
        self.assertEqual([ast.unparse(b) for b in vector.bases], ["ChunkWorkspace"])
        self.assertNotIn("__init__", {getattr(n, "name", None) for n in vector.body})
        for n in ast.walk(trees["flash_kda_grad_causal"]):
            if isinstance(n, ast.ImportFrom):
                self.assertNotEqual(n.module, "flash_kda_grad_outputs")
        buffers = {
            getattr(n, "name", None) for n in trees["flash_kda_grad_buffer"].body
        }
        self.assertIn("ChunkWorkspace", buffers)
        self.assertIn("_gradient_slot", buffers)

    def test_semantic_calculation_names(self):
        for tree in _trees().values():
            for node in ast.walk(tree):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                    self.assertFalse(node.name.startswith(("StageOne", "StageTwo")))

    def test_templates_keep_math_in_shared_implementations(self):
        mathematical_calls = {
            "matmul",
            "vadd",
            "vsub",
            "vmul",
            "vmuls",
            "vexp",
            "vcast",
            "vf",
        }
        for suffix in ("persistent", "staged"):
            tree = _trees()["flash_kda_grad_" + suffix]
            calls = {
                node.func.id
                for node in ast.walk(tree)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            }
            self.assertFalse(calls & mathematical_calls)
            self.assertIn("_finish_masked_track_chunk", calls)

    def test_eager_module_dependencies_have_no_cycles(self):
        graph = {name: set() for name in _MODULES}

        def imports(statements):
            for node in statements:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    yield node
                elif isinstance(node, ast.If):
                    yield from imports(node.body)
                    yield from imports(node.orelse)
                elif isinstance(node, ast.Try):
                    yield from imports(node.body)
                    for handler in node.handlers:
                        yield from imports(handler.body)

        for name, tree in _trees().items():
            for node in imports(tree.body):
                if isinstance(node, ast.ImportFrom) and node.module in _MODULES:
                    graph[name].add(node.module)
                elif isinstance(node, ast.ImportFrom) and node.module is None:
                    graph[name].update(a.name for a in node.names if a.name in _MODULES)
                elif isinstance(node, ast.Import):
                    graph[name].update(a.name for a in node.names if a.name in _MODULES)

        def visit(name, active, complete):
            self.assertNotIn(name, active, f"eager import cycle at {name}")
            if name in complete:
                return
            active.add(name)
            for dependency in graph[name]:
                visit(dependency, active, complete)
            active.remove(name)
            complete.add(name)

        complete = set()
        for name in graph:
            visit(name, set(), complete)
        self.assertNotIn("flash_kda_grad_recompute", graph["flash_kda_grad_buffer"])

    def test_both_schedules_share_state_update(self):
        tree = _trees()["flash_kda_grad_state"]
        classes = {
            node.name: node for node in tree.body if isinstance(node, ast.ClassDef)
        }
        for name in ("PersistentStateBackward", "StagedStateBackward"):
            self.assertEqual(
                [base.id for base in classes[name].bases], ["_StateUpdate"]
            )
            own = {
                node.name
                for node in classes[name].body
                if isinstance(node, ast.FunctionDef)
            }
            self.assertFalse(own & {"prepare_state_update", "finish_state_update"})

    def test_mocked_imports_routes_and_aot(self):
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--mock-dsl"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("All four host routes", result.stdout)


def _check_host_input_guards(checks):
    case = unittest.TestCase()
    assert checks._validate_scale(None) is None
    assert checks._validate_scale("0.125") == 0.125
    for scale in (float("nan"), float("inf"), object(), "bad"):
        with case.assertRaisesRegex(ValueError, "(?i)scale must be a finite number"):
            checks._validate_scale(scale)
    with case.assertRaisesRegex(ValueError, "(?i)do must be a Tensor"):
        checks._validate_input_structure(checks.BackwardInputs(*([None] * 21)))
    with case.assertRaisesRegex(ValueError, "(?i)layout must be TND"):
        checks._validate_state_backward_inputs(
            aqk=None,
            qg=None,
            kg=None,
            w=None,
            v_new=None,
            g_cumsum=None,
            chunk_states=None,
            layout="bad",
            metadata=None,
        )
    with case.assertRaisesRegex(ValueError, "(?i)effective Q/K heads"):
        checks._validate_chunk_heads(2, 3)
    checks._validate_forward_outputs((None,) * 16)
    with case.assertRaisesRegex(ValueError, "(?i)training forward must return 16"):
        checks._validate_forward_outputs((None,) * 15)
    print("Pure input checks reject invalid arguments without metadata execution.")


def _check_shared_cube_buffers(buffers):
    import types
    from unittest.mock import patch

    calls = []

    class Ring:
        def __init__(self, mem_loc, dtype, layout, **kw):
            calls.append((mem_loc, dtype, layout, kw))

        def next_write(self):
            return object()

    original = buffers._CUBE_SCRATCH_SCOPE.get()
    with patch.multiple(
        buffers,
        RingBuffer=Ring,
        make_layout=tuple,
        MemLoc=types.SimpleNamespace(L0A="L0A", L0B="L0B", L0C="L0C"),
    ):
        with buffers._SharedCubeScope():
            assert list(buffers._CUBE_SCRATCH_SCOPE.get()) == ["L0A", "L0B", "L0C"]
        assert buffers._CUBE_SCRATCH_SCOPE.get() is original
    assert [(loc, layout, kw) for loc, _, layout, kw in calls] == [
        (
            "L0A",
            (128, 128),
            {"depth": 1, "data_format": "nz", "physical_layout": (8, 8, 16, 16)},
        ),
        (
            "L0B",
            (128, 128),
            {"depth": 1, "data_format": "nz", "physical_layout": (8, 8, 16, 16)},
        ),
        (
            "L0C",
            (128, 256),
            {"depth": 1, "data_format": "nz", "physical_layout": (16, 8, 16, 16)},
        ),
    ]
    assert [dtype for _, dtype, _, _ in calls] == [
        buffers.dtypes.bfloat16,
        buffers.dtypes.bfloat16,
        buffers.dtypes.float32,
    ]
    print("Shared L0 allocation order, dtype, shape and NZ layout passed.")


def _check_device_entry_routes(kernels):
    import inspect
    from contextlib import nullcontext
    from unittest.mock import patch

    for staged in (False, True):
        for recompute in (False, True):
            for full, masked, cube in (
                (True, False, False),
                (False, True, False),
                (True, True, True),
            ):
                entry = kernels.FlashKDAGradKernel()
                arguments = {
                    n: object() for n in inspect.signature(entry.__call__).parameters
                }
                arguments.update(
                    staged=staged,
                    recompute=recompute,
                    use_full_chunks=full,
                    needs_masked_chunks=masked,
                    cube_causal=cube,
                )
                calls = []

                def rebuild(use_staged):
                    assert use_staged == (staged or masked or not full)
                    return lambda *args: calls.append(("recompute", args))

                def backward(use_staged):
                    assert use_staged == staged
                    return lambda *args: calls.append(("backward", args))

                with patch.multiple(
                    kernels,
                    _SharedCubeScope=nullcontext,
                    const_expr=bool,
                    _initialize_backward_gradients=lambda *args: calls.append(
                        ("initialize", args)
                    ),
                    _finish_deterministic_gate_gradients=lambda *args: calls.append(
                        ("finish", args)
                    ),
                    _recompute_implementation=rebuild,
                    _backward_implementation=backward,
                    _sync_cube_vector_handoff=lambda *args, **kw: calls.append(
                        ("sync", args, kw)
                    ),
                ):
                    entry(**arguments)
                assert [c[0] for c in calls] == (
                    ["initialize", "recompute", "sync", "backward", "finish"]
                    if recompute
                    else ["initialize", "backward", "finish"]
                )
                names = inspect.signature(
                    kernels.run_persistent_flash_kda_grad
                ).parameters
                expected = tuple(arguments[n] for n in names if n != "recomputed") + (
                    recompute,
                )
                assert calls[-2][1] == expected
                assert calls[0][1][-2] is arguments["has_dht"]
                assert calls[0][1][-1] is staged
                if recompute:
                    # ABI v2 adds the stage-two sequence-length input, so the
                    # reconstruction route forwards one more argument.
                    assert len(calls[1][1]) == 27
                    assert calls[1][1][-2] is arguments["gm_owner_schedule"]
                    assert calls[1][1][-1] is arguments["round_u_pre"]
                    reset = full and masked and cube and not staged
                    assert calls[2] == (
                        "sync",
                        (2,),
                        {"grid": True, **({"reset_sync_id": True} if reset else {})},
                    )
    print(
        "One device entry preserves all cache/schedule routes, arguments and synchronization."
    )


def _check_execution_plans(host, dtypes):
    import inspect
    from contextlib import nullcontext

    assert (
        inspect.signature(host._metadata.backward_chunk_paths)
        .parameters["staged"]
        .default
        is False
    )
    import types
    from unittest.mock import patch

    m = host._metadata
    assert m.ABI_VERSION == 3 and m.metadata_capacity(1, 1) == 3104
    active_stream = types.SimpleNamespace(cube_core_num=64, vector_core_num=64)
    npu = types.SimpleNamespace(
        device=lambda _: nullcontext(), current_stream=lambda _: active_stream
    )
    ref = types.SimpleNamespace(device=types.SimpleNamespace(type="npu", index=0))
    with (
        patch.object(host.torch, "npu", npu, create=True),
        patch.object(m, "get_platform_info", lambda *, stream: stream),
    ):
        for cube, vector, expected in (
            (80, 80, 64),
            (64, 64, 64),
            (64, 48, 48),
            (36, 64, 36),
        ):
            active_stream.cube_core_num = cube
            active_stream.vector_core_num = vector
            assert (
                m._metadata_core_num(ref.device)
                == host._device_block_num(ref)
                == expected
            )

    cases = [
        (64, 32, 32, 32, True, -0.1, False, (True, False, False, True, 32)),
        (64, 64, 64, 64, True, -0.1, False, (True, False, False, True, 64)),
        (65, 32, 32, 32, True, -0.1, False, (True, True, False, True, 32)),
        (65, 32, 32, 32, True, -0.1, True, (False, True, True, False, 96)),
        (64, 2, 2, 32, True, -0.1, False, (False, True, True, False, 4)),
        (64, 1, 2, 1, True, -0.1, False, (False, True, False, False, 1)),
        (0, 32, 32, 32, True, -0.1, False, (True, True, False, True, 32)),
        (64, 32, 32, 32, True, None, False, (False, True, False, False, 32)),
        (64, 32, 32, 32, False, -0.1, False, (False, True, False, False, 32)),
        (64, 32, 32, 32, True, -2.0, False, (True, False, False, False, 32)),
    ]
    with patch.object(
        host._metadata, "metadata_host_info", lambda metadata: metadata.info
    ):
        for length, qh, vh, cores, gate, bound, recompute, expected in cases:
            chunks = (length + 63) // 64
            header = [0] * 32
            header[host._metadata.HEADER_VALUE_HEADS] = vh
            header[host._metadata.HEADER_QUERY_HEADS] = qh
            header[host._metadata.HEADER_CORE_NUM] = cores
            header[host._metadata.HEADER_HAS_MASKED] = int(
                length == 0 or length % 64 != 0
            )
            header[host._metadata.HEADER_GRADIENT_SLOTS] = (chunks + 1) * vh
            header[host._metadata.HEADER_PERSIST_BALANCED] = int(not expected[2])
            meta = types.SimpleNamespace(
                info=types.SimpleNamespace(header=tuple(header))
            )
            plan = host.make_backward_plan(
                meta,
                qh,
                vh,
                cores,
                use_gate=gate,
                lower_bound=bound,
                recompute=recompute,
            )
            assert (
                plan.use_full_chunks,
                plan.needs_masked_chunks,
                plan.staged,
                plan.cube_causal,
                plan.gradient_slots,
            ) == expected
            assert plan.template == ("staged" if plan.staged else "persistent")
            # A6 admits the same owner balance for both cache modes. Even
            # aligned chunks use the single-AIV, tail-capable data path.
            meta.device = types.SimpleNamespace(type="npu")
            npu = types.SimpleNamespace(device=lambda _: nullcontext())
            with (
                patch.object(host.torch, "npu", npu, create=True),
                patch(
                    "cannbotdsl.get_platform_info",
                    return_value=types.SimpleNamespace(npu_arch="dav-9201"),
                ),
                patch.dict("os.environ", {"CANNBOTDSL_NPU_ARCH": "dav-3510"}),
            ):
                a6_plan = host.make_backward_plan(
                    meta,
                    qh,
                    vh,
                    cores,
                    use_gate=gate,
                    lower_bound=bound,
                    recompute=recompute,
                )
            assert a6_plan.cube_causal == (
                a6_plan.use_full_chunks and bound is not None and abs(bound) * 63 <= 70
            )
            assert a6_plan.staged == (
                not bool(header[host._metadata.HEADER_PERSIST_BALANCED])
            )
            assert a6_plan.use_full_chunks == (
                not a6_plan.staged and qh == vh and gate and bound is not None
            )
            assert a6_plan.needs_masked_chunks
            assert a6_plan.gradient_slots == (
                vh * ((length + 63) // 64 + 1) if a6_plan.staged else cores
            )
    raw = (0.125, 1, 0.5, 2, 1, 1, 1, 1, 0.0, True, 0, True, False, False, True)
    config = host.BackwardConfig.from_abi(raw)
    assert tuple(config) == raw
    assert config.scalar_specs(dtypes) == tuple(
        (
            v
            if i in (9, 11, 12, 13, 14)
            else dtypes.float32
            if i in (0, 2, 8)
            else dtypes.int64
        )
        for i, v in enumerate(raw)
    )
    assert config.runtime_values() == tuple(
        float(v) if i in (0, 2, 8) else int(v)
        for i, v in enumerate(raw)
        if i not in (9, 11, 12, 13, 14)
    )
    print(
        "Execution plans cover full/tail/empty/GVA/cache modes and preserve the scalar ABI."
    )


def _check_saved_input_contracts(g, checks, torch):
    import math
    import types
    from unittest.mock import patch

    class Tensor(torch.Tensor):
        def __init__(self, shape, dtype, device):
            self.shape, self.dtype, self.device = tuple(shape), dtype, device
            self.ndim = len(self.shape)
            self.last_stride = 1

        def numel(self):
            return math.prod(self.shape)

        def is_contiguous(self):
            return True

        def stride(self, axis):
            return self.last_stride if axis == -1 else 1

    case = unittest.TestCase()
    device = types.SimpleNamespace(type="npu", index=0)
    waits = []
    snapshots = []

    def snapshot(metadata):
        snapshots.append(metadata)
        return metadata.info

    with (
        patch.object(g, "wait_metadata_ready", lambda m: waits.append(m)),
        patch.object(g._metadata, "metadata_host_info", snapshot),
    ):
        tested = 0
        for layout in ("TND", "BNSD", "BSND"):
            for length in (0, 1, 17, 64, 65):
                for saved in (False, True):
                    for g_dtype in (torch.bfloat16, torch.float32):
                        for beta_dtype in (torch.bfloat16, torch.float32):

                            def tensor(shape, dtype=torch.bfloat16):
                                return Tensor(shape, dtype, device)

                            chunks = (length + 63) // 64
                            qs = (
                                (length, 1, 128)
                                if layout == "TND"
                                else (
                                    (1, 1, length, 128)
                                    if layout == "BNSD"
                                    else (1, length, 1, 128)
                                )
                            )
                            vs = (
                                (length, 2, 128)
                                if layout == "TND"
                                else (
                                    (1, 2, length, 128)
                                    if layout == "BNSD"
                                    else (1, length, 2, 128)
                                )
                            )
                            caches = (
                                (length, 2, 128)
                                if layout == "TND"
                                else (1, 2, length, 128)
                            )
                            norms = (length, 1) if layout == "TND" else (1, 1, length)
                            matrices = (
                                (2, length, 64)
                                if layout == "TND"
                                else (1, 2, length, 64)
                            )
                            states = (
                                (chunks + 1, 2, 128, 128)
                                if layout == "TND"
                                else (1, 2, chunks, 128, 128)
                            )
                            m = g._metadata
                            meta = tensor((m.METADATA_WORDS,), torch.int32)
                            header = [0] * m.HEADER_WORDS
                            header[m.HEADER_MAGIC] = m.MAGIC
                            header[m.HEADER_ABI_VERSION] = m.ABI_VERSION
                            header[m.HEADER_STATUS] = m.STATUS_OK
                            header[m.HEADER_BATCH] = 1
                            header[m.HEADER_VALUE_HEADS] = 2
                            header[m.HEADER_STORAGE_LENGTH] = length
                            header[m.HEADER_CHUNK_COUNT] = chunks
                            header[m.HEADER_FLAGS] = 3 if layout == "TND" else 0
                            header[m.HEADER_QUERY_HEADS] = 1
                            header[m.HEADER_CORE_NUM] = 32
                            header[m.HEADER_CHUNK_WORK] = max(chunks, 1)
                            header[m.HEADER_STATE_PARTS] = 1
                            header[m.HEADER_PERSIST_BALANCED] = 1
                            header[m.HEADER_GRADIENT_SLOTS] = (chunks + 1) * 2
                            header[m.HEADER_CAPACITY] = m.METADATA_WORDS
                            header[m.HEADER_CORE_CAPACITY] = m.MAX_AIC_CORES
                            meta.info = types.SimpleNamespace(header=tuple(header))
                            args = dict(
                                q=tensor(qs),
                                k=tensor(qs),
                                v=tensor(vs),
                                g=tensor(vs, g_dtype),
                                beta=tensor(vs[:-1], beta_dtype),
                                do=tensor(vs),
                                dht=tensor((1, 2, 128, 128), torch.float32),
                                Aqk=tensor(matrices),
                                Akk=tensor(matrices),
                                q_rstd=tensor(norms, torch.float32),
                                k_rstd=tensor(norms, torch.float32),
                                beta_sigmoid=tensor(caches[:-1], torch.float32),
                                A_log=tensor((2,), torch.float32),
                                dt_bias=tensor((2, 128), torch.float32),
                                metadata=meta,
                                layout=layout,
                                disable_recompute=saved,
                                initial_state=tensor((1, 2, 128, 128), torch.float32),
                            )
                            for name in ("w", "u", "v_new", "qg", "kg"):
                                args[name] = tensor(caches) if saved else None
                            args["g_cumsum"] = (
                                tensor(caches, torch.float32) if saved else None
                            )
                            args["chunk_states"] = (
                                tensor(states, torch.bfloat16) if saved else None
                            )
                            scalar_names = ("q_rstd", "k_rstd", "beta_sigmoid")
                            if layout != "TND" and length == 1:
                                for name in scalar_names:
                                    args[name].last_stride = 2
                            if layout != "TND" and length == 17:
                                for name in scalar_names:
                                    args[name].last_stride = 2
                                    with case.assertRaisesRegex(
                                        ValueError,
                                        rf"{name} must have last-dimension stride 1",
                                    ):
                                        g._validate_backward_inputs(**args)
                                    args[name].last_stride = 1
                            waits.clear()
                            snapshots.clear()
                            g._validate_backward_inputs(**args)
                            assert waits == snapshots == [meta]
                            tested += 1
        waits.clear()
        snapshots.clear()
        with case.assertRaisesRegex(ValueError, "(?i)do must be a Tensor"):
            g._validate_backward_inputs(**dict(args, do=None))
        assert not waits and not snapshots
        with case.assertRaisesRegex(
            ValueError, "metadata must use the fixed backward int32"
        ):
            g._validate_backward_inputs(
                **dict(args, metadata=tensor((m.METADATA_WORDS,), torch.bfloat16))
            )
        assert not waits and not snapshots
        bad_header = list(meta.info.header)
        bad_header[0] = 0
        meta.info = types.SimpleNamespace(header=tuple(bad_header))
        with case.assertRaisesRegex(
            ValueError, "(?i)backward metadata ABI does not match"
        ):
            g._validate_backward_inputs(**args)
        assert waits == snapshots == [meta]
    assert tested == 120
    print(
        "120 saved/recompute input contracts cover all layouts, tails, empty inputs and dtype combinations; rejection order passed."
    )


def _run_mock_dsl_checks():
    import ast
    import importlib
    import os
    import sys
    import types
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    folder = root / "op_dsl" / "arch92"

    class Symbol:
        def __init__(self, key=""):
            self.key = key

        def __getattr__(self, name):
            return Symbol((self.key, name))

        def __getitem__(self, key):
            return Symbol((self.key, key))

        def __call__(self, *args, **kwargs):
            return Symbol((self.key, args))

        def __mul__(self, other):
            return Symbol((self.key, "*", other))

        def __rmul__(self, other):
            return Symbol((other, "*", self.key))

        def __eq__(self, other):
            return isinstance(other, Symbol) and self.key == other.key

    def module(name):
        obj = types.ModuleType(name)
        obj.__path__ = []
        obj.__getattr__ = lambda prop: Symbol((name, prop))
        sys.modules[name] = obj
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, obj)
        return obj

    def identity(fn):
        return fn

    def jit(fn):
        fn.fn = fn
        return fn

    names = (
        "torch",
        "cannbotdsl",
        "cannbotdsl.core",
        "cannbotdsl.core.toolchain",
        "cannbotdsl.core.toolchain.ascendc",
        "cannbotdsl.lang",
        "cannbotdsl.lang.jit",
        "cannbotdsl.lang.vf",
        "cannbotdsl.lang.host",
        "cannbotdsl.lang.kernel",
        "cannbotdsl.lang.constexpr",
        "cannbotdsl.lang.control_flow",
        "cannbotdsl.ops",
        "cannbotdsl.ops.reg",
        "cannbotdsl.ops.arch",
        "cannbotdsl.ops.matmul",
        "cannbotdsl.ops.scalar",
        "cannbotdsl.ops.memcpy",
        "cannbotdsl.ops.sync",
        "cannbotdsl.ring_buffer",
        "cannbotdsl.buffer",
        "cannbotdsl.tensor",
        "cannbotdsl.aicpu",
        "cannbotdsl.aicpu.toolchain",
        "cannbotdsl.aot",
    )
    for name in names:
        module(name)
    sys.modules["torch"].Tensor = type("Tensor", (), {})
    dsl = sys.modules["cannbotdsl"]
    toolchain = sys.modules["cannbotdsl.core.toolchain.ascendc"]
    toolchain.resolve_npu_arch = lambda: os.environ.get(
        "CANNBOTDSL_NPU_ARCH", "dav-3510"
    )
    toolchain.npu_arch_mix_aiv_per_aic = lambda: (
        1 if toolchain.resolve_npu_arch() == "dav-9201" else 2
    )
    dsl.ProfileSpec = lambda **kw: kw
    dsl.Dim = lambda *args, **kw: Symbol(args)
    dsl.TensorSpec = lambda shape, dtype, **kw: types.SimpleNamespace(
        shape=shape, dtype=dtype, **kw
    )
    sys.modules["cannbotdsl.lang.jit"].jit = jit
    sys.modules["cannbotdsl.lang.host"].host = jit
    sys.modules["cannbotdsl.lang.kernel"].kernel = lambda **kw: identity
    sys.modules["cannbotdsl.aicpu"].aicpu_kernel = identity

    def compile_cache(fn):
        def collect(*args):
            fn(*args).close()

        collect.fn = fn
        return collect

    sys.modules["cannbotdsl.aot"].compile_cache = compile_cache
    sys.modules["cannbotdsl.aot"].export = lambda name: identity
    package = module("local_kdag")
    package.__path__ = [str(folder)]
    sys.path.insert(0, str(folder))
    for prefix in ("local_kdag.", ""):
        os.environ.pop("CANNBOTDSL_FLASH_KDA_GRAD_EXPORT_SHARD", None)
        importlib.import_module(prefix + "flash_kda_grad_causal")
        assert prefix + "flash_kda_grad_outputs" not in sys.modules
        for p in sorted(folder.glob("*.py")):
            importlib.import_module(prefix + p.stem)
        g = importlib.import_module(prefix + "flash_kda_grad")
        a5_variants = g._all_export_variants("dav-3510")
        a6_variants = g._all_export_variants("dav-9201")
        assert len(a5_variants) == 54
        assert len(set(a6_variants)) == len(a6_variants) == 48
        assert all(v[3] for v in a6_variants)
        assert sum(v[2] for v in a6_variants) == 24
        assert all(not v[5] for v in a6_variants if v[2])
        cube_variants = [v for v in a6_variants if v[7]]
        assert all(v[2] and not v[5] for v in cube_variants)
        assert sum(not v[0] for v in cube_variants) == 6
        assert sum(v[0] for v in cube_variants) == 6
        assert {(v[0], v[5]) for v in a6_variants} == {
            (a, b) for a in (False, True) for b in (False, True)
        }
        _check_host_input_guards(
            importlib.import_module(prefix + "flash_kda_grad_check")
        )
        _check_shared_cube_buffers(
            importlib.import_module(prefix + "flash_kda_grad_buffer")
        )
        _check_saved_input_contracts(
            g,
            importlib.import_module(prefix + "flash_kda_grad_check"),
            sys.modules["torch"],
        )
        _check_device_entry_routes(
            importlib.import_module(prefix + "flash_kda_grad_kernel")
        )
        kernels = importlib.import_module(prefix + "flash_kda_grad_kernel")
        assert kernels._backward_implementation(False).__module__.endswith(
            "_persistent"
        )
        assert kernels._backward_implementation(True).__module__.endswith("_staged")
        _check_execution_plans(g, dsl.dtypes)
        assert kernels._recompute_implementation(False).__name__ == "recompute_tracks"
        assert (
            kernels._recompute_implementation(True).__name__
            == "recompute_staged_tracks"
        )
        saved = list(g._backward_variants())
        expected = [("backward", v) for v in saved] + [
            ("recompute", v) for v in saved if v[4] or not v[2]
        ]
        marker = [(kind == "recompute", *v) for kind, v in expected]
        assert len(saved) == 36
        assert sum(kind == "recompute" for kind, _ in expected) == 18
        assert len(set(expected)) == 54
        assert list(g._export_variant_calls()) == marker
        launchers = {"backward": g.FlashKDAGrad, "recompute": g._RecomputeBackward}
        for kind, v in expected:
            request = (
                g.backward_dynamic_compile_request
                if kind == "backward"
                else g._recompute_dynamic_compile_request
            )
            import inspect

            specs, scalars = request(*v)
            assert len(specs) + len(scalars) == len(
                inspect.signature(launchers[kind]().run).parameters
            )
        for full, masked, staged in (
            (False, True, False),
            (True, False, False),
            (True, True, False),
            (False, True, True),
        ):
            for recompute in (False, True):
                want = (
                    (False, True, True)
                    if recompute and masked and not staged
                    else (full, masked, staged)
                )
                assert (
                    g._resolve_chunk_template(full, masked, staged, recompute=recompute)
                    == want
                )

        def check_shards(count):
            seen = []
            for idx in range(count):
                close_count = []
                calls = []

                def compile_mock(fn, *args):
                    calls.append((fn.__qualname__, args))
                    return types.SimpleNamespace(close=lambda: close_count.append(True))

                dsl.compile = compile_mock
                os.environ["CANNBOTDSL_FLASH_KDA_GRAD_EXPORT_SHARD"] = f"{idx}/{count}"
                g.export_flash_kda_grad()
                assert len(calls) == len(close_count) == len(expected[idx::count])
                for (name, args), (kind, v) in zip(
                    calls, expected[idx::count], strict=True
                ):
                    request = (
                        g.backward_dynamic_compile_request
                        if kind == "backward"
                        else g._recompute_dynamic_compile_request
                    )
                    assert name == launchers[kind].run.__qualname__
                    specs, scalars = request(*v)
                    assert args == (*specs, *scalars)
                seen.extend(range(idx, len(expected), count))
            assert sorted(seen) == list(range(54))

        for n in (1, 2, 7, 8, 54):
            check_shards(n)
        print(
            prefix or "flat",
            ": imports, 54 unique AOT requests, launch ABI and shard coverage passed",
        )
    test = ast.parse(
        (root / "tests/ut/test_flash_kda_grad_ut.py").read_text(encoding="utf-8")
    )
    names = {
        "test_vf_branches_are_compile_time_only",
        "test_gate_reduction_assigns_one_half_per_aiv",
        "test_fused_gate_reduction_keeps_chunk_sums_in_ub",
        "test_head_reduction_assigns_disjoint_token_rows_to_both_aivs",
        "test_fused_phases_publish_caches_for_the_selected_owners",
    }
    import inspect

    env = dict(
        integration=g,
        kernel_module=kernels,
        buffer_module=importlib.import_module("flash_kda_grad_buffer"),
        chunk_module=importlib.import_module("flash_kda_grad_chunk"),
        outputs_module=importlib.import_module("flash_kda_grad_outputs"),
        causal_module=importlib.import_module("flash_kda_grad_causal"),
        ast=ast,
        Path=Path,
        inspect=inspect,
    )
    for fn in test.body:
        if isinstance(fn, ast.FunctionDef) and fn.name in names:
            fn.decorator_list = []
            exec(
                compile(ast.Module(body=[fn], type_ignores=[]), "<whitebox>", "exec"),
                env,
            )
            env[fn.name]()
            print(fn.name, "passed")

    from unittest.mock import patch

    fn = next(
        n
        for n in test.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "test_host_launches_one_bound_template"
    )
    fn.decorator_list = []
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<host_route>", "exec"), env)

    class Patch:
        def __init__(self):
            self.patches = []

        def setattr(self, *args):
            item = patch.object(*args)
            item.start()
            self.patches.append(item)

        def close(self):
            while self.patches:
                self.patches.pop().stop()

    for staged in (False, True):
        for recompute in (False, True):
            p = Patch()
            try:
                env[fn.name](p, staged, recompute)
            finally:
                p.close()
    print("All four host routes bind one template with the expected device ABI.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--mock-dsl"]:
        _run_mock_dsl_checks()
    else:
        unittest.main()
