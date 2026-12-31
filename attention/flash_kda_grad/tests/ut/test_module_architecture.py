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


def _mock_single_aiv(namespace):
    namespace.update(get_subblock_id=lambda: 0, get_subblock_dim=lambda: 1)

    # Hardware unrolling must leave the trip count and row order unchanged.
    def drange(*args, unroll=1):
        assert unroll in (1, 2, 4)
        return range(*args)

    namespace["drange"] = drange
    namespace.setdefault("range_constexpr", range)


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
        for arg in method.args.args + method.args.kwonlyargs:
            arg.annotation = None
    tree = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    _mock_single_aiv(namespace)
    exec(compile(tree, module, "exec"), namespace)
    return namespace[name]


def _device_functions(module, names, namespace, constants=False):
    _mock_single_aiv(namespace)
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


def _vmadd(x, y, z, **kwargs):
    """Emulate the vector multiply-add with one final float32 rounding."""
    import numpy as np

    return (x.astype(np.float64) * y + z).astype(np.float32)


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
            "vmadd": _vmadd,
            "vmula": lambda acc, x, y, **kw: _vmadd(x, y, acc),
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
        for valid in range(65):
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
                    vector.shared = SimpleNamespace(
                        fp32_rows=np.empty((3, 128), np.float32)
                    )
                    vector.beta = beta
                    vector.dq, vector.dk, dg = (
                        np.full((64, 64), np.nan, np.float32) for _ in range(3)
                    )
                    db = np.full(64, np.nan, np.float32)
                    vector._compute(
                        q, k, gamma.copy(), a, lower, dg, db, valid, bounded
                    )
                    if bounded:
                        reference_rows = [
                            x.copy() for x in (vector.dq, vector.dk, dg, db)
                        ]
                        for x in (vector.dq, vector.dk, dg, db):
                            x.fill(np.nan)
                        vector._compute(
                            q,
                            k,
                            gamma.copy(),
                            a,
                            lower,
                            dg,
                            db,
                            valid,
                            True,
                            pair_rows=True,
                        )
                        for original, paired in zip(
                            reference_rows, (vector.dq, vector.dk, dg, db)
                        ):
                            np.testing.assert_array_equal(
                                original.view(np.uint32), paired.view(np.uint32)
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

            def __getitem__(self, index):
                return Tensor(
                    self.logical()[
                        tuple(slice(None) if i is None else i for i in index)
                    ]
                )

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
            if loc in l0_pools:
                # _cube_ring selects one of two independent physical slots.
                pool = l0_pools[loc].reshape(2, -1)[kw.get("_slot", 0)]
                data = pool[: int(np.prod(shape))].reshape(shape)
            else:
                data = np.empty(shape, dtype)
            tensor = Tensor(data)
            tensor.memloc = loc
            return SimpleNamespace(next_write=lambda: tensor, next_read=lambda: tensor)

        def low(x):
            bits = x.astype(np.float32).view(np.uint32)
            return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)

        def high(x):
            return (x.astype(np.uint32) << 16).view(np.float32)

        odd = object()

        def cast(x, dtype, reg_layout=None, **kw):
            if reg_layout is not None:
                # RegLayout.ONE puts the BF16 value in the high half of each word.
                self.assertIs(reg_layout, odd)
                self.assertEqual(dtype, np.uint16)
                lanes = np.zeros(2 * x.size, np.uint16)
                lanes[1::2] = low(x)
                return lanes
            if dtype == np.uint16:
                return low(x)
            return high(x) if x.dtype == np.uint16 else x.astype(np.float32)

        def load(x, offset, width=64):
            # In the pipelined case each first consumer waits on its own
            # FIXPIPE result. The row read precedes the column transfer.
            if pending_fixpipe and pending_fixpipe[0][0] is x:
                self.assertEqual(len(calls) % 5, 0)
                self.assertEqual(len(pending_fixpipe), 1)
                self.assertIn(x.shape, ((128, 64), (64, 64)))
                self.assertEqual(offset, 0)
                destination, value = pending_fixpipe.pop()
                np.copyto(destination.data, value)
            if (
                x.dtype == np.uint16
                and x.shape == (64, 64)
                and x.physical_layout.stride[0] == 128
            ):
                return x.data[offset // 128].copy()
            return x.data.reshape(-1)[offset : offset + width].copy()

        def store(x, offset, value, mask, **kw):
            output = x.data.reshape(-1)[offset : offset + len(mask)]
            output[mask] = value[mask]

        calls = []

        def mma(dst, left, right, init):
            calls.append((left.shape, right.shape))
            product = high(left.data) @ high(right.data).T
            dst.data[:] = product if init else dst.data + product

        namespace = {
            "vmadd": _vmadd,
            "vmula": lambda acc, x, y, **kw: _vmadd(x, y, acc),
            "CHUNK_SIZE": 64,
            "D_HALF": 64,
            "SUPPORTED_HEAD_DIM": 128,
            "_GATHER_DIAG": True,
            "BF16_ELEMENT_BYTES": 2,
            "rr": SimpleNamespace(
                varange=lambda start, dtype: np.arange(start, start + 64, dtype=dtype),
                vadds=lambda x, y, **kw: x + y,
                vgather=lambda src, offsets, mask: np.where(
                    mask, src.data.reshape(-1)[offsets], np.float32(0)
                ),
            ),
            "range_constexpr": range,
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
                int64=np.int64,
                uint32=np.uint32,
                uint16=np.uint16,
                uint8=np.uint8,
            ),
            "RoundingMode": SimpleNamespace(RN=0),
            "RegLayout": SimpleNamespace(ONE=odd),
            "vreinterpret": lambda value, dtype: value.view(dtype),
            "vreinterpret_lanes": lambda value, dtype: value.view(dtype),
            "PackMode": SimpleNamespace(B32_TO_B16=0),
            "vf": lambda **kw: nullcontext(),
            "vmem_bar": lambda *a: None,
            "create_mask": lambda **kw: np.ones(64, bool),
            "vabs_sub": lambda x, y, *, mask: np.where(
                mask, np.abs(np.subtract(x, y)), 0
            ),
            "vle": lambda x, y, *, mask: np.less_equal(x, y) & mask,
            "vles": lambda x, y, *, mask: np.less_equal(x, y) & mask,
            "update_mask": lambda n, elem_bits: (
                np.arange(2048 // elem_bits) < n,
                None,
            ),
            "vload": lambda x, i: load(x, i, 128 if x.dtype == np.uint16 else 64),
            "vstore": store,
            "vstore_pack": store,
            "vstore_strided": strided,
            "vdeinterleave": lambda a, b: (
                np.concatenate((a[::2], b[::2])),
                np.concatenate((a[1::2], b[1::2])),
            ),
            "vinterleave": lambda x, y: np.column_stack((x, y)).reshape(2, 128),
            "vbitwise_and": lambda x, y, **kw: np.bitwise_and(x, y),
            "vmax": lambda x, y, **kw: np.maximum(x, y),
            "vpack": lambda value, dtype: value.astype(dtype),
            "vstore_first": lambda x, offset, value: x.data.reshape(-1).__setitem__(
                offset, value[0]
            ),
            "vload_broadcast": lambda x, offset: np.full(
                64, x.data.reshape(-1)[offset], np.float32
            ),
            "vdups": lambda value, dtype, **kw: np.full(len(kw["mask"]), value, dtype),
            "vcast": cast,
            "vselect": lambda a, b, cond_mask: np.where(cond_mask, a, b),
            "vreduce_sum": lambda x, **kw: np.full(
                64, x.sum(dtype=np.float32), np.float32
            ),
            "vreduce_min": lambda x, **kw: np.full(64, x.min(), np.float32),
            "load_bypass": lambda pointer: int(pointer[0].data[pointer[1]]),
            "mem_copy": copy,
            "_sync_cube_vector_handoff": handoff,
            "_sync_causal_decision": handoff,
            "_sync_completed_cube_epilogue": handoff,
        }
        for name, op in (
            ("vadd", np.add),
            ("vsub", np.subtract),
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
        _device_functions("flash_kda_grad_buffer", {"_split_bf16_odd"}, namespace)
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

        # Masked arithmetic zeroes inactive lanes, including poisoned padding.
        def masked_exp(x, y, *, mask):
            value = np.subtract(x, y, where=mask, out=np.zeros_like(x))
            return np.where(mask, counted_exp(value), np.float32(0))

        namespace["vexp_sub"] = masked_exp
        for op in ("vmul", "vmuls"):
            namespace[op] = lambda x, y, *, mask: np.multiply(
                x, y, where=mask, out=np.zeros_like(x)
            )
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

                def checked_publish(query, key, gamma, valid, center_offset):
                    before = gamma.data.copy()
                    forward, inverse = publish(query, key, gamma, valid, center_offset)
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
                # The strict triangle omits row zero and its exponential.
                self.assertEqual(operations["exp"], 3 * valid - 1)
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
                    coeff,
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
                # Ignore padding, including NaN, in the shared beta tile.
                shared.beta_tile.data[valid:] = np.nan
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
                        shared.beta_tile.data[valid - 1] = 3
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
                    # Shared beta/coefficients must reject both panels,
                    # while an unsafe first Q/K or gate rejects only that one.
                    panel._check_range(
                        Tensor(badq),
                        Tensor(k),
                        Tensor(badg),
                        badc,
                        lower,
                        valid,
                        (Tensor(q), Tensor(k), Tensor(gamma)),
                    )
                    np.testing.assert_array_equal(
                        panel.flag.data[0, :2], [0, kind not in ("beta", "coefficient")]
                    )

        namespace.update(
            CenteredCausalMatmul=cls,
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
        namespace["vadds"] = namespace["vadd"]
        combine_cls = _device_methods(
            "flash_kda_grad_outputs",
            "BetaCombineVector",
            {
                "process_chunk_single_pair",
                "_save_wy_gradient",
                "_combine_single_pair",
                "_combine_single_pair_constexpr",
            },
            namespace,
        )
        for valid in (1, 17, 64):
            for wide, bad_qk in (
                (0, None),
                (1, None),
                (2, None),
                (3, None),
                (0, 0),
                (0, 1),
            ):
                for bf16 in (False, True):
                    inputs = [
                        rng.normal(size=(64, 128)).astype(np.float32) for _ in range(2)
                    ]
                    if bad_qk is not None:
                        # Check the second panel independently, including BF16 unpack.
                        inputs[bad_qk][0, 127] = -65
                    if bf16:
                        inputs = [low(v) for v in inputs]
                    gamma = -np.arange(64, dtype=np.float32)[
                        :, None
                    ] * 0.2 + rng.uniform(-1, 1, (1, 128)).astype(np.float32)
                    if wide & 1:
                        gamma[:, 1] = gamma[:, 0] + 9
                    if wide & 2:
                        gamma[:, 65] = gamma[:, 64] + 9
                    beta = rng.uniform(0, 1, 64).astype(np.float32)
                    if bf16:
                        beta = low(beta)
                    a, l = (
                        rng.normal(size=(64, 64)).astype(np.float32) for _ in range(2)
                    )
                    observed = []
                    common = (
                        bf16
                        and valid == 64
                        and not wide
                        and bad_qk is None
                        and np.all(np.abs(gamma[:, 64:] - gamma[:, :1]) <= 8)
                    )
                    for enabled, prefetch, mode in (
                        (False, False, None),
                        (True, False, None),
                        (True, True, None),
                        (True, True, "independent"),
                        (True, True, "repack"),
                        (True, True, "resident"),
                    ):
                        resident = mode is not None
                        if mode in ("independent", "repack") and not common:
                            continue
                        if resident and not bf16:
                            continue

                        def channel(data):
                            value = Tensor(data)
                            return SimpleNamespace(
                                next_write=lambda: value, next_read=lambda: value
                            )

                        shared = SimpleNamespace(
                            causal_pack=None,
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
                            value_gradient=channel(np.empty((132, 128), np.float32)),
                            value_output=channel(np.empty((128, 128), np.uint16)),
                            fuse_base=False,
                        )
                        scratch = None
                        cached_key = None
                        if resident:
                            scratch = Tensor(np.empty((64, 128), np.float32))
                            shared.wy_gamma = Tensor(gamma.copy())
                            shared.batch_fp32[1:] = [
                                Tensor(half)
                                for half in np.split(shared.wy_gamma.data, 2)
                            ]
                            batch = np.empty((64, 128), np.uint16)
                            shared.batch_bf16 = [
                                Tensor(half) for half in np.split(batch, 2)
                            ]
                            shared.causal_coeff = Tensor(batch.view(np.float32))
                            cached_key = tile(
                                shared.value_output.next_write(), (64, 128), (1, 0)
                            )
                            cached_key.data[:] = inputs[1]
                            shared.causal_gates = Tensor(
                                shared.value_output.next_write().data.view(np.float32)
                            )
                            # Supply the padded tiles in WY's dedicated caches.
                            shared.wy_gamma.data[valid:].fill(0)
                            cached_key.data[valid:].fill(0)
                            base_gate = shared.value_gradient.next_write().data[64:128]
                            base_gate.fill(12.5)
                        obj = direct(
                            shared,
                            panel_scratch=scratch,
                            bounded_decay=1,
                            prefetch_qk=prefetch,
                            pipeline_centered=prefetch,
                            keep_key=resident,
                        )
                        if not enabled:
                            obj.panel.run = lambda *args, **kw: 0
                        if mode in ("independent", "repack"):
                            run = obj.panel.run

                            def explicit_pack(*args, **kw):
                                # Compute the second pack explicitly, either with
                                # its own center or the first panel's center.
                                self.assertEqual(
                                    kw["decision_bits"], np.float32(4).view(np.int32)
                                )
                                kw["decision_bits"] = np.float32(3).view(np.int32)
                                if mode == "repack" and args[9] == 1:
                                    centers = obj.panel.centers.data.reshape(-1)
                                    centers[64:] = centers[:64]
                                return run(*args, **kw)

                            obj.panel.run = explicit_pack
                        outputs = [
                            Tensor(np.full((64, 128), np.nan, np.float32))
                            for _ in range(3)
                        ]
                        beta_out = Tensor(np.full(64, np.nan, np.float32))
                        flags = Tensor(np.zeros((64, 128), np.float32))
                        second_qk_copies = []
                        panel_reads = []
                        panels = (
                            Tensor(np.full((1, 128), np.nan, np.float32))
                            if prefetch
                            else None
                        )
                        beta_reads = []

                        def track_copy(destination, source):
                            if np.shares_memory(source.data, beta):
                                beta_reads.append(source.shape)
                            if resident:
                                for number, original in enumerate((*inputs, gamma)):
                                    if np.shares_memory(source.data, original):
                                        panel_reads.append((number, source.shape))
                            if any(
                                np.shares_memory(destination.data, raw.data)
                                and np.shares_memory(source.data, original[:, 64:])
                                for raw, original in zip(shared.batch_bf16, inputs)
                            ):
                                second_qk_copies.append(
                                    (len(calls), len(pending_fixpipe))
                                )
                            copy(destination, source)

                        handoffs.clear()
                        calls.clear()
                        namespace["mem_copy"] = track_copy
                        matrix = Tensor(a.copy())
                        raw_query = (
                            Tensor(matrix.data.view(np.uint16)) if resident else None
                        )
                        obj.process_chunk(
                            Tensor(inputs[0]),
                            Tensor(inputs[1]),
                            Tensor(gamma),
                            Tensor(beta),
                            matrix,
                            Tensor(l),
                            *outputs,
                            beta_out,
                            flags,
                            0.125,
                            0,
                            valid,
                            panels=panels,
                            cached_key=cached_key,
                            fused_gate=1,
                            retain_qk_pair=resident and valid == 64,
                            retained_query=raw_query,
                        )
                        if resident:
                            np.testing.assert_array_equal(
                                raw_query.data[:valid], inputs[0][:valid]
                            )
                            np.testing.assert_array_equal(raw_query.data[valid:], 0)
                        if resident and valid == 64:
                            np.testing.assert_array_equal(
                                obj.normalized_key.data, inputs[1]
                            )
                            for dst, src in zip(
                                outputs[:2], (shared.wy_gamma, scratch)
                            ):
                                self.assertTrue(np.isnan(dst.data).all())
                                dst.data[:] = np.concatenate(
                                    src.data.reshape(2, 64, 64), axis=1
                                )
                            self.assertTrue(np.isnan(outputs[2].data).all())
                            outputs[2].data[:] = np.concatenate(
                                np.split(shared.causal_gates.data, 2),
                                axis=1,
                            )
                        if resident:
                            np.testing.assert_array_equal(base_gate, 12.5)
                            self.assertEqual(panel_reads, [(0, (valid, 128))])
                        # Both panels share one beta tile with or without prefetch.
                        self.assertEqual(len(beta_reads), 1)
                        if prefetch:
                            self.assertTrue(np.isnan(beta_out.data).all())
                            # Exercise the actual combine VF against the GM route,
                            # including FP32 output aliasing the WY accumulator.
                            combine = combine_cls.__new__(combine_cls)
                            combine.beta = channel(np.empty(64, np.float32))
                            combine.d_beta_wy = channel(np.empty(64, np.float32))
                            combine.d_beta_out = channel(np.empty(64, np.uint16))
                            wy = np.linspace(-0.3, 0.3, 64, dtype=np.float32)
                            gm_beta = observed[1][-1]
                            if mode == "repack":
                                gm_beta = panels.data[0, :64] + panels.data[0, 64:]
                            elif common and mode == "resident":
                                gm_beta = observed[-1][-1]
                            for dtype in (np.float32, np.uint16):
                                for fused in (False, True):
                                    results = []
                                    for resident_beta in (True, False):
                                        combine.beta_gradient_sum = Tensor(wy.copy())
                                        out = Tensor(np.empty(64, dtype))
                                        combine.process_chunk_single_pair(
                                            Tensor(shared.beta_tile.data.copy()),
                                            Tensor(wy),
                                            Tensor(gm_beta),
                                            out,
                                            0,
                                            valid,
                                            fused,
                                            0.5,
                                            panels=panels if resident_beta else None,
                                            cached_beta=shared.beta_tile
                                            if resident_beta
                                            else None,
                                        )
                                        results.append(out.data.view(np.uint8))
                                    np.testing.assert_array_equal(*results)
                            beta_out.data[:] = panels.data[0, :64] + panels.data[0, 64:]
                        first_centered = enabled and valid >= 16 and not (wide & 1)
                        second_centered = (
                            enabled
                            and valid >= 16
                            and not (wide & 2)
                            and bad_qk is None
                        )
                        self.assertEqual(
                            len(calls), 5 * (first_centered + second_centered)
                        )
                        if bf16:
                            if prefetch and first_centered and valid == 64:
                                # Two row MMADs issued, row FIXPIPE still pending.
                                expected = (2, 1)
                            else:
                                expected = (5 * first_centered, 0)
                            count = 0 if resident else 2
                            self.assertEqual(
                                second_qk_copies,
                                [expected] * count,
                                (valid, wide, enabled, prefetch, resident),
                            )
                        else:
                            self.assertEqual(second_qk_copies, [])
                        observed.append([v.data.copy() for v in [*outputs, beta_out]])
                        # Paired range checks publish two independent decisions
                        # in the same aligned transaction before either MMA.
                        expected_handoffs = []
                        if enabled and valid >= 16:
                            if resident:
                                np.testing.assert_array_equal(
                                    flags.data[0, :2], [first_centered, second_centered]
                                )
                                if valid == 64:
                                    self.assertEqual(flags.data[0, 2], common)
                                self.assertTrue((flags.data[1:] == 0).all())
                                expected_handoffs.append(0)
                            else:
                                for accepted in (first_centered, second_centered):
                                    expected_handoffs.append(0)
                                    if accepted and not prefetch:
                                        expected_handoffs.extend([0, 2])
                        expected_handoffs.append(0)  # Final beta join.
                        self.assertEqual(handoffs, expected_handoffs)
                        self.assertFalse(pending_fixpipe)
                        if prefetch:
                            # The GM-only path reuses row zero to reduce dBeta.
                            self.assertTrue((flags.data[:, 8:] == 0).all())
                    if common:
                        # Reusing coefficients must be bitwise identical to
                        # repacking with the same center and match direct math.
                        for direct_out, repacked, shared_out in zip(
                            observed[0], observed[-2], observed[-1]
                        ):
                            np.testing.assert_array_equal(
                                shared_out.view(np.uint32), repacked.view(np.uint32)
                            )
                            self.assertLess(
                                np.linalg.norm(shared_out - direct_out)
                                / max(np.linalg.norm(direct_out), 1e-30),
                                3e-4,
                            )
                    independent = observed[:-2] if common else observed
                    for variant in independent[2:]:
                        for before, after in zip(observed[1], variant):
                            np.testing.assert_array_equal(
                                before.view(np.uint32), after.view(np.uint32)
                            )
                    for before, after in zip(observed[0], observed[1]):
                        self.assertTrue(np.isfinite(after).all())
                        if wide == 3 or valid < 16:
                            np.testing.assert_array_equal(after, before)
                        else:
                            self.assertLess(
                                np.linalg.norm(after - before)
                                / max(np.linalg.norm(before), 1e-30),
                                3e-4,
                            )
        namespace["mem_copy"] = copy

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
            with self.subTest(height=height):
                source = cache[1:2, 0:1, 1:2, :height, :]
                destination = np.empty((height, 128), dtype=np.uint16)
                transfers.clear()
                scratch = np.empty((16, 128), dtype=np.uint16)
                vector = vector_type.__new__(vector_type)
                vector.rows, vector.width = 16, 128
                vector.destination = SimpleNamespace(
                    next_write=lambda: scratch, next_read=lambda: scratch
                )
                vector.run(source, destination)
                np.testing.assert_array_equal(destination, source.reshape(height, 128))
                self.assertEqual(len(transfers), 16 if height == 128 else 26)
                self.assertEqual(set(transfers), {16} if height == 128 else {1})

    def test_gate_state_batch_promotion_preserves_strides_and_sum_order(self):
        import numpy as np
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import patch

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
                        for column in range(dst.shape[1])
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
            "range_constexpr": range,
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
            # The mock casts return the even BF16 lanes already packed.
            "vdeinterleave": lambda lo, hi: (np.concatenate((lo, hi)), None),
            "update_mask": lambda count, **kw: (count, count),
        }

        def store_nz(destination, offset, value, mask, *, block_stride, repeat_stride):
            for lane in range(mask):
                address = offset + (lane // 16) * block_stride * 16 + lane % 16
                destination.data[address] = value[lane]

        namespace["vstore_strided"] = store_nz
        _device_functions(
            "flash_kda_grad_state",
            {
                "_promote_state_row",
                "_cast_state_operand_nd",
                "_cast_reverse_state_nz",
                "_read_reverse_row",
                "_store_reverse_row",
            },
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
                # Staged state preparation shares one unpacked half-row
                # between the gate and the bit-preserving NZ pack.
                reads = []
                nz_reads = []

                def unpack_cached(source, offset, **kw):
                    self.assertTrue(np.shares_memory(source.data, cached_saved.data))
                    reads.append(source.data.ctypes.data + offset * 2)
                    return load(source, offset).astype(np.uint32)

                def cast_lanes(value, dtype, **kw):
                    if dtype == np.uint16:
                        return low(value).astype(np.uint32)
                    return high(value.astype(np.uint16))

                def load_state(source, offset, nz_reads=nz_reads):
                    if np.shares_memory(source.data, cached_saved.data):
                        nz_reads.append(source.data.ctypes.data + offset * 2)
                    return load(source, offset)

                overrides = {}
                if cached_saved is not None:
                    overrides = dict(
                        vload_unpack=unpack_cached,
                        vload=load_state,
                        vcast=cast_lanes,
                        vpack=lambda x, dtype: x.astype(dtype),
                    )
                # The cached BF16 route converts each row in registers and
                # leaves the FP32 saved-state window untouched.
                if cached_saved is not None:
                    fused.saved_state.next_write().data.fill(np.nan)
                with patch.dict(namespace, overrides):
                    fused.prepare_state_operands_l1(
                        Tensor(state),
                        Tensor(saved),
                        upper,
                        residual,
                        fused_gate,
                        cached_saved=cached_saved,
                        prepared_saved=saved_l1,
                    )
                if cached_saved is not None:
                    base = cached_saved.data.ctypes.data
                    addresses = [base + i * 128 for i in range(256)]
                    self.assertEqual(sorted(reads), addresses)
                    self.assertEqual(nz_reads, [])
                    self.assertTrue(np.isnan(fused.saved_state.next_read().data).all())
                    np.testing.assert_array_equal(cached_saved.data, saved)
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

        # WY casts dW in the same padded format before the cache is filled.
        def dw_view(source, *, dtype, layout, physical_layout, data_format):
            self.assertEqual(data_format, "nz")
            self.assertEqual(
                (layout, physical_layout.stride), ((64, 128), (1040, 256, 16, 1))
            )
            result = Tensor(source.data.view(dtype).reshape(-1))
            result.nz, result.shape, result.physical_layout = (
                True,
                layout,
                physical_layout,
            )
            return result

        namespace.update(
            CHUNK_SIZE=64,
            SUPPORTED_HEAD_DIM=128,
            LANES=64,
            from_tensor=dw_view,
            make_layout=lambda shape, stride=None: SimpleNamespace(stride=stride)
            if stride
            else shape,
            vstore=lambda x, i, v, mask: x.data.reshape(-1).__setitem__(
                slice(i, i + 64), v
            ),
            vdups=lambda x, dtype, **kw: np.full(64, x, dtype),
        )
        wy_cls = _device_methods(
            "flash_kda_grad_chunk", "WyOperandVector", {"publish_dw"}, namespace
        )
        wy = wy_cls.__new__(wy_cls)
        for valid in (1, 31, 32, 33, 63, 64):
            pool = Tensor(np.full((128, 128), 0xCAFE, np.uint16))
            wy.exp_pool = slot(pool)
            raw = rng.normal(size=(64, 128)).astype(np.float32)
            raw[valid:] = np.nan
            raw[0, :4] = [1.00390625, -1.00390625, 0.0, -0.0]
            expected = raw.copy()
            expected[valid:] = 0
            out = Tensor(np.empty((64, 128), np.uint16))
            wy.publish_dw(Tensor(raw), out, valid)
            np.testing.assert_array_equal(out.data, low(expected))
            np.testing.assert_array_equal(raw.view(np.uint32), expected.view(np.uint32))
            self.assertTrue((pool.data.reshape(-1)[8 * 1040 :] == 0xCAFE).all())

    def test_staged_residents_survive_first_chunk_and_allocator_rewinds(self):
        import inspect
        import numpy as np
        from contextvars import ContextVar
        from types import SimpleNamespace

        memory = np.full(512 * 1024, 0xCC, np.uint8)
        l1 = np.full(512 * 1024, 0xBC, np.uint8)
        cursor = l1_cursor = 0

        def allocate(loc, dtype, shape, **kw):
            nonlocal cursor, l1_cursor
            size = int(np.prod(shape)) * np.dtype(dtype).itemsize
            if loc == "l1":
                if shape in ((64, 128), (192, 128)):
                    self.assertEqual(kw["data_format"], "nz")
                offset = l1_cursor
                l1_cursor += size
                return l1[offset:l1_cursor].view(dtype).reshape(shape)
            offset = (cursor + 31) // 32 * 32
            cursor = offset + size
            self.assertLessEqual(cursor, 376 * 1024)
            return memory[offset:cursor].view(dtype).reshape(shape)

        def rewind(**kw):
            nonlocal cursor, l1_cursor
            cursor = l1_cursor = 0

        def ring(*args, **kw):
            if args[0] == "l1":
                kw.setdefault("data_format", "nz")  # L1 RingBuffer default
            value = allocate(*args, **kw)
            return SimpleNamespace(next_write=lambda: value)

        def view(source, *, dtype, layout, offset):
            count = int(np.prod(layout)) * np.dtype(dtype).itemsize
            return source[offset : offset + count].view(dtype).reshape(layout)

        namespace = {
            "Buffer": allocate,
            "tile_slice": lambda x, shape, index: x[
                index[0] * shape[0] : (index[0] + 1) * shape[0],
                index[1] * shape[1] : (index[1] + 1) * shape[1],
            ],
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
        _device_functions(
            "flash_kda_grad_buffer", {"_allocate_chunk_gradients"}, namespace
        )
        namespace["GATE_SCALAR_TRANSFER_WIDTH"] = 8
        _device_functions(
            "flash_kda_grad_outputs",
            {"_allocate_gate_bins", "_load_gate_bias"},
            namespace,
        )
        namespace["_private_a6_gate_bins"] = lambda _: True
        namespace["_clear_gate_bins"] = lambda bins: bins.fill(0)
        contributions = (2**24, 1, -(2**24))
        published = []
        count = 0
        expected = {}
        staged = True
        # Both masked schedules keep the FP32 sums and bias across rewinds.
        gate_bytes = (136 + 128) * np.dtype(np.float32).itemsize
        prefix = gate_bytes
        state_pending = False

        def produce(*args, **kw):
            nonlocal count, state_pending
            self.assertEqual(kw.get("staged", False), staged)
            self.assertFalse(state_pending)
            state_pending = True
            count += 1
            expected.clear()
            names = ["resident_dqg", "resident_dr", "resident_dw"]
            if kw["resident_dkg"] is not None:
                names.append("resident_dkg")
            for plane, name in enumerate(names):
                tile = kw[name]
                offset = tile.ctypes.data - memory.ctypes.data
                self.assertEqual(offset, prefix + plane * 32768)
                tile.fill(count * 10 + plane)
                expected[name] = tile.copy()
            aux = kw["resident_aux"]
            if "resident_dkg" in expected:
                self.assertEqual(
                    aux.ctypes.data - memory.ctypes.data, prefix + 4 * 32768
                )
                self.assertEqual(aux.shape, (33, 128))
                aux[:32].fill(count + 0.25)
                aux[32].fill(count - 0.5)
                expected["resident_aux"] = aux.copy()
            else:
                self.assertIsNone(aux)
            dr = kw["resident_dr_low"]
            self.assertEqual(dr.ctypes.data, l1.ctypes.data)
            # The state producer also reserves H after the low dR tile.
            self.assertEqual(dr.shape, (192, 128))
            dr[:64].fill(100 + count)
            dr[64:].fill(0xBAD)
            allocate("l1", np.uint16, (128, 128), data_format="nz").fill(0xBAD)
            allocate("ub", np.float32, (16, 128)).fill(-100)
            return 0  # No WY prefetch in the mock producer.

        def consume(*args, **kw):
            self.assertFalse(state_pending, "WY must wait for the state producer")
            for name, value in expected.items():
                np.testing.assert_array_equal(kw[name], value)
            for (field, _, _), value in namespace["_CHUNK_SCRATCH_SCOPE"].get().items():
                if field == "batch" and "resident_dkg" in expected:
                    self.assertIs(value, kw["resident_dkg"])
                    continue
                for name in expected:
                    self.assertFalse(np.shares_memory(value, kw[name]))
                value.fill(0)
            dr = kw["cached_dr_low"]
            self.assertEqual(dr.ctypes.data, l1.ctypes.data)
            self.assertEqual(l1_cursor, 16384)
            self.assertTrue((dr == 100 + count).all())
            if not staged:
                rewind()
                return
            self.assertTrue(kw["use_gate_bins"])
            bins = kw["gate_bins"]
            self.assertEqual(bins.ctypes.data, memory.ctypes.data)
            self.assertEqual(kw["group_alog"], -3.5)
            self.assertEqual(
                kw["gate_bias"].ctypes.data, bins.ctypes.data + bins.nbytes
            )
            np.testing.assert_array_equal(
                kw["gate_bias"], arguments["stage_one_gm_dt_bias"]
            )
            bins += np.float32(contributions[count - 1])
            if kw["publish_gate_bins"]:
                published.append(bins.copy())
            # The retired epoch may reuse scratch but must preserve gate bins.
            rewind()
            namespace["_allocate_gate_bins"]()
            allocate("ub", np.uint8, (128 * 1024,)).fill(0xCC)
            return 0  # No state prefetch in the mock consumer.

        cached_dr, masked_qg = object(), object()

        def check_reverse_tiles(args):
            self.assertIs(args[13], cached_dr)  # Padded Kg borrows the BF16 dR tile.
            self.assertIs(args[15], masked_qg)

        def staged_reverse(*args, **kw):
            check_reverse_tiles(args)
            # First chunk starts after a large, retired reverse-scan allocation.
            allocate("ub", np.uint8, (180 * 1024,))

        def reverse(*args):
            return SimpleNamespace(run=staged_reverse)

        def sync(*args, **kw):
            nonlocal state_pending
            if state_pending:
                self.assertEqual(args, (2,))
                self.assertTrue(kw.get("reset_sync_id"))
                self.assertFalse(kw.get("grid"))
                state_pending = False
            if kw.get("reset_sync_id"):
                rewind()

        meta = SimpleNamespace(
            CHUNK_SIZE=64,
            SUPPORTED_HEAD_DIM=128,
            HEADER_CORE_NUM=5,
            HEADER_STAGED_TAIL=6,
            HEADER_CHUNK_COUNT=7,
            _staged_wave=lambda *args: (0, 1, 0, 0, 0, 0, 1),
            _staged_wave_tasks=lambda window, wave, start, end: (start, end, 0, 0),
            _staged_slot_base=lambda task, flat, window: flat + task,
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
            get_block_num=lambda: 1,
            get_block_idx=lambda: 0,
            mem_copy=np.copyto,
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
        arguments = {
            name: 1 if param.default is inspect.Parameter.empty else param.default
            for name, param in inspect.signature(run).parameters.items()
        }
        arguments["stage_two_gm_task_metadata"] = [1, 1, 0, 123, 3, 1, 0, 3]
        arguments["stage_one_gm_A_log"] = np.array([-3.5], np.float32)
        arguments["stage_one_gm_dt_bias"] = np.arange(128, dtype=np.float32)[None, :]
        arguments["stage_one_softplus"] = 0
        arguments["stage_two_gm_chunk_states"] = SimpleNamespace(dtype=np.uint16)
        arguments["stage_two_gm_d_v_new_low"] = cached_dr
        arguments["stage_two_gm_masked_qg"] = masked_qg
        run(**arguments)
        self.assertEqual(count, 3)
        self.assertEqual(len(published), 1)
        np.testing.assert_array_equal(published[0], np.zeros((1, 136), np.float32))

        # Full chunks own their gate sums. The masked-only persistent
        # specialization keeps the same prefix as staged and consumes dKg.
        staged = False
        order = []

        def reverse_step(*args, **kw):
            check_reverse_tiles(args)
            task, chunk = args[-2:]
            self.assertEqual(kw["task_context"], (1, 11, 1, 3, 130, task, 8 + 3 * task))
            self.assertEqual(kw["has_dht"], 0)
            self.assertIs(kw["gm_qg"], qg)
            dr, state = kw["scan_outputs"]
            _, saved = kw["prefetch_state"]
            self.assertEqual(saved.ctypes.data, memory.ctypes.data + prefix)
            self.assertEqual(dr.ctypes.data, saved.ctypes.data + saved.nbytes)
            saved.fill(0x4040)
            dr.fill(task + 0.25)
            state[:64].fill(chunk + 0.5)
            state[64:].fill(chunk + 0.75)
            allocate("ub", np.uint8, (145 * 1024,)).fill(0xCD)
            order.append((task, chunk))
            rewind()

        def full(*args, **kw):
            self.assertEqual(kw["task_context"][5], 0)
            consume(
                resident_dqg=args[-3],
                resident_dr=args[-2],
                resident_dw=args[-1],
                cached_dr_low=kw["cached_dr_low"],
            )

        def finish(*args, **kw):
            self.assertEqual(kw["task_context"][5], order[-1][0])
            self.assertIs(kw["gm_d_Aqk"], daqk)
            task, chunk = order[-1]
            np.testing.assert_array_equal(kw["resident_dqg"].view(np.uint16), 0x4040)
            np.testing.assert_array_equal(kw["resident_dr"], task + 0.25)
            np.testing.assert_array_equal(kw["scan_state"][:64], chunk + 0.5)
            np.testing.assert_array_equal(kw["scan_state"][64:], chunk + 0.75)
            self.assertTrue(np.shares_memory(kw["resident_dw"], kw["scan_state"][:64]))
            if kw["resident_dkg"] is not None:
                self.assertTrue(
                    np.shares_memory(kw["resident_dkg"], kw["scan_state"][64:])
                )
            return produce(*args, **kw)

        meta._task_info = lambda *a: (1, 11, 1, 3, 130, 0, 8)
        namespace.update(
            _owner_loop_bounds=lambda *a: (0, 1, 1),
            _scheduled_owner=lambda *a: 0,
            StagedStateBackward=lambda *a, **kw: SimpleNamespace(run=reverse_step),
            _finish_full_track_chunk=full,
            _finish_track_chunk=finish,
        )
        _device_functions(
            "flash_kda_grad_persistent", {"run_persistent_flash_kda_grad"}, namespace
        )
        run = namespace["run_persistent_flash_kda_grad"]
        for heads in (1, 2, 3, 4):
            prefix = 0 if heads == 1 else gate_bytes
            rewind()
            order.clear()
            count = 0
            qg, daqk = object(), object()
            arguments = {
                name: 1
                for name, arg in inspect.signature(run).parameters.items()
                if arg.default is inspect.Parameter.empty
            }
            arguments.update(
                stage_two_gm_task_metadata=[1, heads, 0, 123, 3],
                gm_owner_schedule=[1, heads, 0, 123, 3, 1],
                stage_one_heads_per_key_head=heads,
                stage_two_gm_chunk_states=SimpleNamespace(dtype=np.uint16),
                stage_two_gm_d_v_new_low=cached_dr,
                stage_two_gm_masked_qg=masked_qg,
                stage_two_gm_d_Aqk=daqk,
                stage_two_gm_qg=qg,
                has_dht=0,
                use_full_chunks=heads == 1,
            )
            run(**arguments)
            self.assertEqual(count, 3 * heads)
            self.assertEqual(order, [(h, c) for c in (2, 1, 0) for h in range(heads)])

    def test_segmented_staged_preserves_uniform_owner_ranges(self):
        from types import SimpleNamespace

        cores = 64
        ns = dict(
            const_expr=bool,
            get_block_idx=lambda: block,
            get_block_num=lambda: cores,
            dtypes=SimpleNamespace(int64=int),
            metadata_host_info=lambda m: SimpleNamespace(header=m[:32]),
        )
        module = "flash_kda_grad_metadata"
        names = {
            "flash_kda_grad_meta",
            "_sequence_length",
            "_task_info",
            "_uniform_gate_writers",
            "_staged_chunk_bounds",
            "_chunk_task_loop_bounds",
        }
        names.update(
            n.name
            for n in _trees()[module].body
            if isinstance(n, ast.FunctionDef) and n.name.startswith("_aicpu_")
        )
        _device_functions(module, names, ns, constants=True)
        m = ns["_metadata"] = SimpleNamespace(**ns)
        _device_functions("flash_kda_grad", {"_use_segmented_staged"}, ns)
        dense = SimpleNamespace(shape=(64, 128), stride=lambda i: (128, 1)[i])
        pitched = SimpleNamespace(shape=(64, 128), stride=lambda i: (256, 1)[i])

        def plan(heads, length, ratio=1, batch=1):
            meta = [0] * m.METADATA_WORDS
            args = SimpleNamespace(
                metadata=meta,
                capacity=len(meta),
                batch=batch,
                query_heads=heads // ratio,
                value_heads=heads,
                storage_length=length,
                core_num=cores,
                has_cu=0,
                has_seqused=0,
                is_packed=0,
                cu_seqlens=[],
                seqused=[],
            )
            self.assertEqual(m.flash_kda_grad_meta(args), m.STATUS_OK)
            self.assertEqual(meta[m.HEADER_STATUS], m.STATUS_OK)
            return meta

        def eligible(meta, layout="BNSD", saved=True, tensor=dense):
            schedule = SimpleNamespace(
                staged=not meta[m.HEADER_PERSIST_BALANCED],
                staged_tail_heads=meta[m.HEADER_STAGED_TAIL],
                core_num=cores,
            )
            return ns["_use_segmented_staged"](schedule, meta, layout, saved, (tensor,))

        for parts in (2, 4, 8):
            heads = cores // parts
            length = 64 * 64 * parts
            meta = plan(heads, length)
            self.assertTrue(eligible(meta))
            self.assertEqual(meta[m.HEADER_STATE_PARTS], parts)
            self.assertEqual(m._uniform_gate_writers(meta, True), parts)
            for block in range(cores):
                head, segment = divmod(block, parts)
                self.assertEqual(m._chunk_task_loop_bounds(meta, 1), (head, head + 1))
                self.assertEqual(
                    m._staged_chunk_bounds(meta, [], head, 1),
                    (64 * segment, 64 * (segment + 1)),
                )
            self.assertFalse(eligible(meta, saved=False))
            self.assertFalse(eligible(meta, layout="TND"))
            self.assertFalse(eligible(meta, tensor=pitched))
            self.assertFalse(eligible(plan(heads, length - 1)))
            self.assertFalse(eligible(plan(heads, length + 64)))
            self.assertFalse(eligible(plan(heads, length, ratio=2)))
            # Keep the owner count fixed while moving heads between batches.
            for batch in (2, 4, 8):
                count = heads // batch
                multi = plan(count, length, batch=batch)
                self.assertEqual(multi[m.HEADER_STATE_PARTS], parts)
                if parts != m.DENSE_GROUP_SIZE:
                    self.assertFalse(eligible(multi))
                    continue
                self.assertTrue(eligible(multi))
                self.assertEqual(m._uniform_gate_writers(multi, True), 0)
                self.assertFalse(eligible(plan(count, length + 64, batch=batch)))
                for block in range(cores):
                    task, segment = divmod(block, parts)
                    self.assertEqual(
                        m._chunk_task_loop_bounds(multi, 1), (task, task + 1)
                    )
                    self.assertEqual(
                        m._staged_chunk_bounds(multi, [], task, 1),
                        (64 * segment, 64 * (segment + 1)),
                    )
                    seq, head = divmod(task, count)
                    context = m._task_info(multi, [], task)
                    self.assertEqual((context[0], context[5]), (seq, head))
        self.assertFalse(eligible(plan(64, 4096)))
        self.assertFalse(eligible(plan(96, 8192)))

    def test_hybrid_waves_cover_each_value_shard_and_reuse_only_private_slots(self):
        from collections import Counter
        from types import SimpleNamespace

        namespace = {
            "dtypes": SimpleNamespace(int64=int),
            "metadata_host_info": lambda meta: SimpleNamespace(header=meta[:32]),
            "const_expr": bool,
        }
        names = {
            "flash_kda_grad_meta",
            "_staged_wave",
            "_staged_wave_tasks",
            "_staged_slot_base",
            "_staged_reverse_loop_bounds",
            "_staged_reverse_owner",
            "backward_gradient_slots",
        }
        names.update(
            n.name
            for n in _trees()["flash_kda_grad_metadata"].body
            if isinstance(n, ast.FunctionDef) and n.name.startswith("_aicpu_")
        )
        _device_functions("flash_kda_grad_metadata", names, namespace, constants=True)
        min_width = namespace["PERSISTENT_WINDOW"]

        def plan(heads, cores, length, ratio=1, batch=1):
            table = [0] * namespace["METADATA_WORDS"]
            a = SimpleNamespace(
                metadata=table,
                capacity=len(table),
                batch=batch,
                query_heads=heads // ratio,
                value_heads=heads,
                storage_length=length,
                core_num=cores,
                has_cu=0,
                has_seqused=0,
                is_packed=0,
                cu_seqlens=[],
                seqused=[],
            )
            self.assertEqual(namespace["flash_kda_grad_meta"](a), 0)
            self.assertEqual(table[namespace["HEADER_STATUS"]], 0)
            return table

        field = namespace["HEADER_STAGED_TAIL"]
        for args in (
            (64, 64, 8192),
            (96, 64, 128),
            (96, 64, 8192, 2),
            (96, 64, 8192, 1, 2),
            (97, 64, 8192),
            (32, 64, 8192),
            (24, 16, 0),
        ):
            self.assertEqual(plan(*args)[field], 0)
        for heads, cores, length in (
            (96, 64, 8192),
            (40, 32, 1024),
            (19, 16, 1043),
            (9, 4, 2063),
            (17, 8, 4096),
            (7, 6, 2048),
            (3, 2, 1984),
            (3, 2, 2048),
            (6, 4, 2049),
            (9, 4, 4352),
        ):
            table = plan(heads, cores, length)
            tail = table[field]
            self.assertEqual(tail, heads % cores)
            chunks = (length + 63) // 64
            work = tail * chunks
            reuse = work >= min_width * cores
            width = max(min_width, work // cores)
            windows = (chunks + width - 1) // width
            slots = namespace["backward_gradient_slots"](table, heads, cores, True)
            self.assertEqual(slots, work if reuse else cores * width + work)
            tail_owner = {}
            legacy = table.copy()
            legacy[field] = 0
            self.assertEqual(
                namespace["backward_gradient_slots"](legacy, heads, cores, True),
                heads * (chunks + 1),
            )
            expected = {(h, k) for h in range(heads) for k in range(chunks)}
            visited = set()
            last = [chunks] * heads
            namespace["get_block_num"] = lambda: cores
            for wave in range(1 + windows * (heads // cores)):
                namespace["get_block_idx"] = lambda: 0
                window = namespace["_staged_wave"](table, heads, tail, windows, wave)
                offset, count, first, end, pitch, base, parts = window
                if wave:
                    self.assertEqual((count, pitch, base, parts), (cores, width, 0, 1))
                else:
                    self.assertEqual(
                        (offset, count, parts),
                        (heads - tail, tail, 4 if tail * 4 <= cores else 2),
                    )
                reverse = Counter()
                consumers = {}
                producers = {}
                for block in range(cores):
                    namespace["get_block_idx"] = lambda: block
                    window = namespace["_staged_wave"](
                        table, heads, tail, windows, wave
                    )
                    for owner in range(
                        *namespace["_staged_reverse_loop_bounds"](count, parts)
                    ):
                        relative, part = namespace["_staged_reverse_owner"](
                            owner, parts
                        )
                        reverse[offset + relative, part] += 1
                        head = offset + relative
                        origin = namespace["_staged_slot_base"](
                            head, head * chunks, window
                        )
                        if part:
                            self.assertEqual(producers[head], origin)
                        producers[head] = origin
                    begin, stop, left, right = namespace["_staged_wave_tasks"](
                        window, wave, 0, 0
                    )
                    for head in range(begin, stop):
                        start = (head - offset) * chunks
                        lo, hi = (
                            (first, end)
                            if wave
                            else (max(left - start, 0), min(right - start, chunks))
                        )
                        origin = namespace["_staged_slot_base"](
                            head, head * chunks, window
                        )
                        if wave:
                            self.assertEqual(head, offset + block)
                        for chunk in range(lo, hi):
                            slot = origin + chunk
                            self.assertLessEqual(0, slot)
                            self.assertLess(slot, slots)
                            self.assertNotIn(slot, consumers)
                            if not wave:
                                tail_owner[slot] = block
                            elif reuse:
                                self.assertEqual(tail_owner[slot], block)
                            else:
                                self.assertNotIn(slot, tail_owner)
                                self.assertLess(slot, cores * width)
                            consumers[slot] = (head, chunk)
                self.assertEqual(
                    reverse,
                    Counter(
                        (h, j)
                        for h in range(offset, offset + count)
                        for j in range(parts)
                    ),
                )
                for head in range(offset, offset + count):
                    self.assertEqual(last[head], end)
                    last[head] = first
                    for chunk in range(first, end):
                        slot = producers[head] + chunk
                        self.assertEqual(consumers.pop(slot), (head, chunk))
                        self.assertNotIn((head, chunk), visited)
                        visited.add((head, chunk))
                self.assertFalse(consumers)
            self.assertEqual(visited, expected)
            self.assertEqual(last, [0] * heads)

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

        def select(*args, **kwargs):
            # Direct rows join Stage 2 before entering this template.
            self.assertTrue(resident and cached_low and valid == 64)
            raise StagingComplete

        transfers = {}
        resident_halves = []

        class Vector:
            correct_wy_diagonal = False

            def load_full_chunk_rows(self, source, row, destination, *args, **kw):
                transfers.setdefault(destination.name, []).append((source.name, row))
                if kw.get("resident") is not None:
                    resident_halves.append(kw["resident"])

            def __getattr__(self, name):
                return lambda *args, **kwargs: None

        namespace = {
            "ChunkBackward": lambda **kw: SimpleNamespace(
                vector=Vector(), direct_delta=SimpleNamespace(normalized_key=None)
            ),
            "get_block_idx": lambda: 3,
            "const_expr": bool,
            "dtypes": SimpleNamespace(int64=int, bfloat16="bf16"),
            "CHUNK_SIZE": 64,
            "SUPPORTED_HEAD_DIM": 128,
            "make_layout": lambda shape: shape,
            "from_tensor": lambda source, **kw: source,
            "tile_slice": lambda source, shape, index: (source.name, shape, index),
            "_sync_cube_vector_handoff": stop,
            "_select_chunk_input": select,
        }
        _device_functions(
            "flash_kda_grad_chunk", {"_finish_masked_track_chunk"}, namespace
        )
        function = namespace["_finish_masked_track_chunk"]
        import itertools

        for valid in [17, 33, 63, 64]:
            for resident, cached_low, staged_slot in itertools.product(
                (False, True), (False, True), (None, 0, 9)
            ):
                arguments = {
                    name: Tensor(name) if name.startswith("gm_") else 0
                    for name in inspect.signature(function).parameters
                }
                arguments.update(
                    staged=True,
                    staged_slot=staged_slot,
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
                resident_halves.clear()
                with self.assertRaises(StagingComplete):
                    function(**arguments)
                self.assertFalse(resident_halves)
                for dest, gm_source, cached in [
                    ("gm_d_v_new_low", "gm_stage_two_d_v_new", "resident_dr"),
                    ("gm_d_w_low", "gm_stage_two_d_w", "resident_dw"),
                    ("gm_d_qg", "gm_stage_two_d_qg", "resident_dqg"),
                ]:
                    if (dest == "gm_d_v_new_low" and cached_low) or (
                        dest in ("gm_d_qg", "gm_d_w_low") and resident
                    ):
                        self.assertNotIn(dest, transfers)
                        continue
                    slot = 100 + 7 + 1 if staged_slot is None else staged_slot
                    # Only dR crosses owners. Other nonresident gradients
                    # are read back by the same core that produced them.
                    owner = (
                        slot
                        if dest == "gm_d_v_new_low"
                        else namespace["get_block_idx"]()
                    )
                    first = 0 if resident else owner * 64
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
                    resident = kw.get("resident")
                    data = (
                        matrix(resident)
                        if resident is not None
                        else matrix(source)[first : first + valid_rows, :width]
                    )
                    out[:valid_rows] = convert(data, destination.dtype)
                if width == 64:
                    out[:, column_limit:] = 0

            def load_fp32_row(self, source, row, destination, out_row, *args):
                staged_write_bytes.append(128 * 4)
                matrix(destination)[out_row : out_row + 1] = matrix(source)[
                    row : row + 1
                ]

            def load_beta_window(self, source, row, destination, chunk, valid):
                assert destination is None, "resident activation should stay in UB"
                beta_ub.fill(0)
                beta_ub[:valid] = convert(
                    matrix(source)[row : row + valid, 0], beta_ub.dtype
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
            "gm_d_value",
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
        beta_ub = np.empty(64, np.float32)
        stage_joins = []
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
                if name == "gm_beta":
                    self.assertIsNone(values[name])
                    captured[name] = beta_ub.copy()
                else:
                    captured[name] = local(values[name], name, index).data.copy()
            for name in ("wy_d_v_new", "wy_d_w"):
                captured[name] = values[name].data.copy()
            captured["prepared_dr"] = kw["prepared_dr"].data.copy()
            for marker, name in enumerate(outputs, 1):
                selected = local(values[name], name, index)
                if name == "gm_d_value" and valid == 64:
                    # A full window is published directly even when the
                    # input key has to be staged. Keep guard rows untouched.
                    start = 31 + 64 if packed else 64
                    public = originals["gm_public_d_value"].data
                    expected = public[0 if packed else 1, 3, start : start + 64]
                    self.assertEqual(selected.data.ctypes.data, expected.ctypes.data)
                    self.assertEqual(selected.data.strides, expected.strides)
                    continue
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
            const_expr=bool,
            dtypes=SimpleNamespace(int64=int, bfloat16=np.uint16),
            CHUNK_SIZE=64,
            SUPPORTED_HEAD_DIM=128,
            make_layout=tuple,
            tile_slice=tile,
            _full_token_tile=full,
            from_tensor=lambda source, *, layout: Tensor(
                source.data.reshape(layout), source.name
            ),
            _sync_cube_vector_handoff=lambda flag, **kw: stage_joins.append(flag),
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
            low_cache = Tensor(data((64, 128), np.uint16), "cached_dr_low")
            snapshots = {k: v.data.copy() for k, v in originals.items()}
            observed = []
            writes = []
            for allow_direct in (False, True):
                # Force the scratch path with the same data and a strided key.
                key = originals["gm_effective_key"]
                if not allow_direct:
                    padded = np.repeat(key.data, 2, axis=-1)
                    key = Tensor(padded[..., ::2], "key")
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
                    staged_slot=None,
                    selected_task=7,
                    selected_chunk=1,
                    task_context=(1, 31, 0, 2, 64 + valid, 3, 100),
                    fused_gate=1,
                    heads_per_key_head=2,
                    padded_layout=int(not packed),
                    cached_dr_low=low_cache,
                    saved_lambda=None,
                    resident_dkg=None,
                    resident_aux=None,
                    **residents,
                )
                arguments["gm_effective_key"] = key
                staged_sources.clear()
                staged_write_bytes.clear()
                stage_joins.clear()
                beta_ub.fill(np.nan)
                with self.assertRaises(Complete):
                    run(**arguments)
                # The FP32 resident now feeds both the diagonal and the L1 cast.
                np.testing.assert_array_equal(
                    captured["wy_d_w"], residents["resident_dw"].data
                )
                self.assertNotIn("resident_dw", staged_sources)
                self.assertTrue((captured["gm_d_w_low"] == 0xCAFE).all())
                observed.append({k: v.copy() for k, v in captured.items()})
                writes.append(sum(staged_write_bytes))
                direct = allow_direct and valid == 64 and not noncontiguous
                self.assertEqual(stage_joins, [] if direct else [0])
                self.assertTrue(np.isnan(arguments["gm_beta"].data).all())
                self.assertTrue(np.isfinite(beta_ub).all())
                self.assertTrue((beta_ub[valid:] == 0).all())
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
                        (source, valid, packed, noncontiguous, allow_direct),
                    )
                self.assertNotIn("resident_dqg", staged_sources)
            expected_saved = (168 if valid == 64 and not noncontiguous else 0) * 1024
            self.assertEqual(writes[0] - writes[1], expected_saved)
            for name in observed[0]:
                left, right = observed[0][name], observed[1][name]
                dtype = np.uint16 if left.dtype == np.uint16 else np.uint32
                np.testing.assert_array_equal(left.view(dtype), right.view(dtype), name)
            for name, saved in snapshots.items():
                np.testing.assert_array_equal(originals[name].data, saved, name)

    def test_completed_cube_epilogue_publishes_pending_local_writes(self):
        import numpy as np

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
            expected = ["vector", ("rewind", False)]
            self.assertEqual(events, expected)

    def test_chunk_epilogue_keeps_cube_retirement_and_final_reuse_boundary(self):
        import inspect
        from types import SimpleNamespace

        # Model separate asynchronous Cube and AIV queues. Local publication is
        # legal only after the existing WY/panel completion joined Cube. The
        # beta consumer must see completed AIV stores, including rejected panels.
        for accepted, staged, valid in (
            (False, False, 1),
            (True, False, 64),
            (False, True, 1),
            (True, True, 33),
            (False, True, 64),
            (True, True, 64),
        ):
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
                VALUE_DIM=128,
                const_expr=bool,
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
            obj.cube_causal = False
            obj.resident_beta = staged
            terms = object()
            obj.vector = SimpleNamespace(
                fuse_base=False,
                wy_dkbeta=object(),
                value_gradient=SimpleNamespace(next_write=object, next_read=object),
                wy_gamma=object(),
                value_output=SimpleNamespace(next_write=object),
                beta_gradient_sum=object(),
                beta_panels=SimpleNamespace(view=lambda rows: terms),
                beta_tile=object(),
            )

            products = []
            # V is reduced and stored before the same FIXPIPE slot is reused for K.
            order = ["v", "reduce v", "store v", "k", "read k", "reduce k"]

            def weighted(*args, **kw):
                if staged:
                    self.assertIs(args[2], obj.direct_delta.panel.result)
                    self.assertFalse(
                        pending["cube"], "previous FIX result is still live"
                    )
                    products.append("k" if kw.get("key_gradient") else "v")
                pending["cube"] = True
                return object(), object()

            def inverse(*args, **kw):
                if staged:
                    self.assertEqual(products, order)
                    self.assertFalse(
                        pending["cube"], "K must retire before the inverse"
                    )
                pending["cube"] = True

            def direct(*args, **kw):
                if staged:
                    # Raw dLower uses the FIXPIPE slot too. The first feature
                    # must consume it before either causal branch reuses it.
                    self.assertTrue(pending["cube"])
                    self.assertIs(args[5][0], obj.direct_delta.panel.result)
                    self.assertEqual(args[5][2], (2, 0))
                    pending["cube"] = False
                self.assertFalse(pending["cube"], "WY Cube results are not published")
                if accepted:
                    pending["cube"] = True
                    pair(88)  # Model the retained panel FIXPIPE completion.
                vector_write()
                local_join(1, reset_sync_id=True)
                if kw["panels"] is None:
                    vector_write()  # GM beta reduction follows the causal drain.

            def combine(*args, staged=staged, **kw):
                self.assertFalse(pending["cube"])
                self.assertFalse(pending["vector"], "beta producer stores are pending")
                self.assertIs(kw["panels"], obj.vector.beta_panels if staged else None)
                self.assertIs(
                    kw["cached_beta"], obj.vector.beta_tile if staged else None
                )
                consumers.append("beta")
                vector_write()

            obj.matmul = SimpleNamespace(
                compute_weighted_beta_gradient=weighted,
                compute_inverse_chain=inverse,
                key_gradient_l1=SimpleNamespace(next_write=object),
            )
            obj.wy_operands = SimpleNamespace(
                process_chunk=vector_write, publish_dw=vector_write
            )

            expected_key = obj.vector.wy_dkbeta if staged else None

            def check_cached_key(*args, expected_key=expected_key, **kwargs):
                self.assertIs(kwargs["cached_dkbeta"], expected_key)
                vector_write()

            def accumulate(product, features, grad, ready, panels, **kw):
                self.assertIs(panels, terms)
                if "gate" in kw:
                    self.assertIs(product, expected_key)
                    self.assertFalse(pending["cube"])
                    self.assertIs(kw["result"], obj.vector.beta_gradient_sum)
                    products.append("reduce k")
                else:
                    self.assertIs(product, obj.direct_delta.panel.result)
                    self.assertTrue(pending["cube"])
                    products.append("reduce v")
                vector_write()

            def store_rows(dst, src, chunk, part, rows, width, retired_dr):
                self.assertIs(dst, arguments["gm_d_value"])
                self.assertEqual(chunk, arguments["chunk"])
                self.assertIs(src, obj.direct_delta.panel.result)
                self.assertEqual((part, rows, width), (0, valid, 64))
                self.assertIs(retired_dr, arguments["wy_d_v_new"])
                self.assertTrue(pending["cube"])
                products.append("store v")
                pending["cube"] = False
                vector_write()

            obj.wy_result = SimpleNamespace(
                process_chunk=check_cached_key, accumulate_half=accumulate
            )
            obj.base_gradient = SimpleNamespace(
                process_chunk=check_cached_key, prefetch=staged, resident_dkg=None
            )
            obj.direct_delta = SimpleNamespace(
                process_chunk=direct,
                panel=SimpleNamespace(result=object(), coeff_high=object()),
            )
            obj.value_beta = SimpleNamespace(
                process_chunk=vector_write, store_wy_rows=store_rows
            )
            obj.beta_combine = SimpleNamespace(process_chunk_single_pair=combine)
            arguments = {
                name: name for name in inspect.signature(obj.process_chunk).parameters
            }

            def consume_product(dst, src):
                self.assertIs(src, obj.direct_delta.panel.result)
                self.assertIs(dst, obj.vector.wy_dkbeta)
                self.assertTrue(pending["cube"])
                pending["cube"] = False
                products.append("read k")

            namespace.update(
                dtypes=SimpleNamespace(bfloat16="bf16", int64=int),
                mem_copy=consume_product,
                from_tensor=lambda value, **kw: value,
                make_layout=tuple,
            )
            arguments.update(
                prepared_dr=None,
                staged=staged,
                wy_sources=None,
                beta_diagonal=None,
                retain_qk_base=staged,
                valid_rows=valid,
                reuse_wy_for_qk=staged,
                gm_query=SimpleNamespace(dtype="bf16"),
                gm_keys=SimpleNamespace(dtype="bf16"),
            )
            obj.process_chunk(**arguments)
            self.assertEqual(consumers, ["beta"])
            self.assertEqual(products, order if staged else [])
            self.assertEqual(local, [1, 0] if staged else [1, 3, 0])
            expected = ([] if staged else [0, 1]) + ([88] if accepted else [])
            self.assertEqual(pairs, expected)
            self.assertFalse(any(pending.values()))
        # The enclosing masked schedule joins both units at chunk exit.
        # The earlier staged gate-bin boundary drains only the local AIV.
        outer = next(
            n
            for n in _trees()["flash_kda_grad_chunk"].body
            if getattr(n, "name", None) == "_finish_masked_track_chunk"
        )
        self.assertIsInstance(outer.body[-1], ast.Return)
        self.assertEqual(outer.body[-1].value.id, "next_ready")
        final = outer.body[-2].value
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

    def test_arch92_beta_windows_preserve_public_layout(self):
        import numpy as np
        from types import SimpleNamespace

        class View:
            def __init__(self, data):
                self.data = data

            def __getitem__(self, key):
                return View(self.data[key])

            def transpose(self, a, b):
                return View(self.data.swapaxes(a, b))

        def allocate(shape, *, dtype, device):
            self.assertEqual(device, "cpu")
            return View(np.zeros(shape, dtype=dtype))

        env = {"torch": SimpleNamespace(empty=allocate)}
        _device_functions("flash_kda_grad", {"_allocate_beta_gradient"}, env)
        for dtype in (np.uint16, np.float32):
            for rows in (0, 1, 31, 63, 64, 65, 129):
                for layout, shape in (
                    ("TND", (rows, 3, 128)),
                    ("BSND", (2, rows, 3, 128)),
                    ("BNSD", (2, 3, rows, 128)),
                ):
                    values = SimpleNamespace(shape=shape, device="cpu")
                    inner = env["_allocate_beta_gradient"](values, layout, dtype)
                    public = inner.transpose(1, 2) if layout == "BNSD" else inner
                    out = public.data
                    expected = (rows, 3) if layout == "TND" else (2, rows, 3)
                    self.assertEqual(out.shape, expected)
                    if not rows:
                        continue
                    self.assertEqual(out.strides[-2], out.itemsize)
                    self.assertEqual(out.strides[-1], (rows + rows % 2) * out.itemsize)
                    ref = np.arange(out.size, dtype=dtype).reshape(expected)
                    for head in range(3):
                        for start in range(0, rows, 64):
                            window = slice(start, start + 64)
                            out[..., window, head] = ref[..., window, head]
                    np.testing.assert_array_equal(out, ref)

    def test_single_aiv_beta_stays_live_across_row_halves(self):
        from types import SimpleNamespace

        beta_source, beta_slot = object(), object()
        copies, offsets = [], []

        def slot(tensor):
            return SimpleNamespace(next_write=lambda: tensor, next_read=lambda: tensor)

        def use_beta(beta, start):
            self.assertIs(beta, beta_slot)
            self.assertEqual(copies.count((beta_slot, beta_source)), 1)
            offsets.append(start)

        env = {
            "CHUNK_SIZE": 64,
            "VALUE_DIM": 128,
            "SUPPORTED_HEAD_DIM": 128,
            "get_subblock_id": lambda: 0,
            "get_subblock_dim": lambda: 1,
            "tile_slice": lambda source, *a: source,
            "mem_copy": lambda dst, src: copies.append((dst, src)),
            "const_expr": bool,
        }
        for module, name in (
            ("flash_kda_grad_chunk", "WyOperandVector"),
            ("flash_kda_grad_outputs", "ValueBetaEpilogueVector"),
        ):
            cls = _device_methods(module, name, {"process_chunk"}, env)
            obj = cls.__new__(cls)
            obj.beta = slot(beta_slot)
            copies.clear()
            offsets.clear()
            if name == "WyOperandVector":
                obj.batch_values, obj.batch_keys, obj.batch_gamma = 1, 2, 3
                obj.cache_exp = False
                obj._weight_chunk = lambda v, k, g, beta, start, *a, **kw: use_beta(
                    beta, start
                )
                obj.process_chunk(4, 5, 6, beta_source, 7, 8, 0)
            else:
                obj.d_value, obj.d_value_out = slot(1), slot(2)
                obj._compute = lambda beta, v, out, rows, start, *a, **kw: use_beta(
                    beta, start
                )
                obj.process_chunk(beta_source, 3, 4, 0, 53)
            self.assertEqual(offsets, [0, 32])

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
            "dtypes": SimpleNamespace(int64=int),
            "SUPPORTED_HEAD_DIM": 128,
            "const_expr": bool,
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
        obj.wy_operands = SimpleNamespace(process_chunk=lambda *args, **kw: None)
        obj.resident_beta = False
        obj.wy_result = SimpleNamespace(process_chunk=lambda *args, **kw: None)
        for prepared in (None, object()):
            args = {
                name: name for name in inspect.signature(obj.process_chunk).parameters
            }
            args.update(prepared_dr=prepared, chunk=3, reuse_wy_for_qk=False)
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
            self.assertEqual(weighted[0][1]["prefetch_dw"], weighted[1][0][1])
            self.assertTrue(weighted[1][1]["use_prefetched_dw"])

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
                self.memloc = "gm"

            def permute(self, axes):
                return Tensor(self.data.transpose(axes))

        reads = Counter()

        def copy(destination, source):
            if source.name is not None and source.memloc == "gm":
                reads[source.name] += source.data.nbytes
            value = source.data
            if destination.dtype == np.uint16 and source.dtype == np.float32:
                value = low(value)
            np.copyto(destination.data, value)

        def product(destination, left, right, *, init):
            value = promote(left.data) @ promote(right.data).T
            np.copyto(destination.data, value if init else destination.data + value)

        namespace = {
            "mem_copy": copy,
            "matmul": product,
            "const_expr": bool,
            "MemLoc": SimpleNamespace(L1="l1"),
        }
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
        for cached, in_l1 in ((False, False), (True, False), (True, True)):
            dr.memloc = "l1" if in_l1 else "gm"
            obj = cls.__new__(cls)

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
                inverse, dr, outputs[0], prefetch_dw=dw if cached else None
            )
            selected_inverse, selected_dw = obj.compute_weighted_beta_gradient(
                inverse,
                dw,
                outputs[1],
                cached_inverse=selected_inverse if cached else None,
                key_gradient=cached,
                use_prefetched_dw=cached,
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
            if in_l1:
                self.assertIs(selected_dr, dr)
                self.assertEqual(reads["dr"], 0)
            else:
                self.assertEqual(reads["dr"], dr.data.nbytes * (1 if cached else 2))
            self.assertEqual(reads["dw"], dw.data.nbytes * (1 if cached else 2))
            self.assertEqual(
                sum(reads.values()), (56 if in_l1 else 72 if cached else 128) * 1024
            )
        for before, after, resident in zip(*observed):
            np.testing.assert_array_equal(before, after)
            np.testing.assert_array_equal(before, resident)
        av, rv, wv, vv, kv = [promote(tensor.data) for tensor in inputs]

        # The simulated Cube copies each input into a contiguous L0 tile,
        # then reads the right tile transposed. Keep the reference in that
        # layout too so BLAS cannot pick a different FP32 reduction order.
        def reference_mm(left, right):
            return np.ascontiguousarray(left) @ np.asfortranarray(right)

        expected_pair = promote(low(rv @ vv.T + wv @ kv.T))
        expected_mid = promote(low(reference_mm(av.T, expected_pair)))
        for actual, expected in zip(
            observed[1],
            (
                reference_mm(av.T, rv),
                reference_mm(av.T, wv),
                expected_mid @ av.T,
            ),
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
        obj.high_l0b = slot(Tensor(np.empty((128, 128), np.float32)))
        obj.dw_l0a = slot(Tensor(np.empty((64, 128), np.float32)))
        obj.dw_l0c = slot(Tensor(np.empty((64, 128), np.float32)))
        obj.token_result_l0c = slot(Tensor(np.empty((64, 128), np.float32)))
        # L0B stores the transpose contiguously. The reference must read
        # the same column-major right operand for bitwise FP32 comparisons.
        expected_state = np.asfortranarray(saved.data)
        selected = obj.load_saved_state(saved)
        right = obj.load_saved_state_right(selected, True)
        for token in (q, w):
            output = Tensor(np.empty((64, 128), np.float32))
            obj.compute_token_state(
                token,
                saved,
                output,
                True,
                saved_state_l1=selected,
                saved_state_l0b=right,
            )
            np.testing.assert_array_equal(output.data, token.data @ expected_state)
        self.assertEqual(sum(source is saved for source in transfers), 1)
        self.assertEqual(len(transfers), 8)
        # Mirror dAqk -> dQ -> dW -> dK with one captured output/value version.
        # Poisoned GM arguments catch accidental reloads of the cached tokens.
        transfers.clear()
        obj.token_right_l1 = slot(Tensor(np.empty((64, 128), np.float32)))
        obj.token_l0b = slot(Tensor(np.empty((64, 128), np.float32)))
        obj.matrix_result_l0c = slot(Tensor(np.empty((64, 64), np.float32)))
        value = Tensor(rng.normal(size=(64, 128)).astype(np.float32))
        aqk = Tensor(np.empty((64, 64), np.float32))
        output_l0a, value_l1 = obj.compute_d_Aqk(q, value, aqk)
        np.testing.assert_array_equal(aqk.data, q.data @ value.data.T)
        # dQg must use dO already in L0A even if its L1 slot has been reused.
        obj.token_left_l1.next_write().data.fill(np.nan)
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
            saved_state_l0b=right,
            token_l0a=output_l0a,
        )
        np.testing.assert_array_equal(output.data, q.data @ expected_state)
        obj.compute_token_state(
            w, saved, output, True, saved_state_l0b=right, weight=True
        )
        np.testing.assert_array_equal(output.data, w.data @ expected_state)
        obj.compute_token_state_split(poison, high, low, output, token_l1=value_l1)
        np.testing.assert_array_equal(
            output.data,
            value.data @ np.asfortranarray(high.data)
            + value.data @ np.asfortranarray(low.data),
        )
        self.assertEqual(len(transfers), 14)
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
                    direct = use_resident and live == 64
                    vec.finish_token_gradient(
                        gm, scale, 0, resident, direct_resident=direct
                    )
                    np.testing.assert_array_equal(
                        (resident if use_resident else gm).view(np.uint32),
                        (raw * scale).view(np.uint32),
                    )
                    if direct:
                        np.testing.assert_array_equal(
                            result.view(np.uint32), raw.view(np.uint32)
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
            for destination, value, _ in pending_fixpipe:
                np.copyto(destination.data, value.reshape(destination.shape))
            pending_fixpipe.clear()

        def load(source, offset):
            # The first read of the exact UB slot waits for its automatic
            # FIXPIPE event. No other transfer can satisfy this dependency.
            if pending_fixpipe and region(pending_fixpipe[0][0]) == region(source):
                self.assertEqual(offset, 0)
                destination, value, issued_reads = pending_fixpipe.pop(0)
                # The product is complete. Its own GM operands are retired.
                pending_reads.difference_update(issued_reads)
                np.copyto(destination.data, value.reshape(destination.shape))
            return source.data.reshape(-1)[offset : offset + 64].copy()

        def copy(destination, source):
            if source.space == "L0C":
                self.assertFalse(pending_fixpipe, "FIXPIPE slot overwritten before use")
                self.assertEqual(destination.space, "UB")
                exchanges.append(region(destination))
                pending_fixpipe.append(
                    (destination, source.data.copy(), pending_reads.copy())
                )
                return
            if source.space == "GM":
                # AIC and AIV advance independently. A GM read may still be
                # pending until the next handoff, even after this Python copy.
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
                if region(destination) in pending_reads:
                    raise AssertionError("masked GM tile reused before the AIC read")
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
            "_sync_cube_vector_handoff": handoff,
            "drange": range,
            "create_mask": lambda **kw: None,
            "vdups": lambda x, dtype, **kw: np.full(64, x, np.float32),
            "vload": load,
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
        # The NZ layout is checked separately. Here we use logical rows.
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
            {"run", "_load_terminal_state", "_load_full_reverse_do"},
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
            for parts in [1, 2, 4, 8]:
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
                        pending_qterm = []

                        def complete_product(x, y):
                            self.assertFalse(pending_qterm)
                            return Tensor(matrix(x).T @ matrix(y), space="L0C")

                        def issue_qterm(x, y):
                            pending_qterm.append(complete_product(x, y))

                        state_product = SimpleNamespace(
                            token_gm_l1=token_ring,
                            _issue_matmul=issue_qterm,
                            _read_result=pending_qterm.pop,
                            _matmul=complete_product,
                        )
                        vec = cls.__new__(cls)
                        vec.shared_vector = None
                        vec.direct_reverse = True
                        vec.defer_export = False
                        vec.retained_do = None
                        vec.scale = 0.125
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
                        cache = lambda width: Tensor(
                            np.zeros((64, width), np.float32), "bf16", space="GM"
                        )
                        dht = Tensor(
                            (
                                terminal if has_dht else np.full_like(terminal, np.nan)
                            ).reshape(1, 1, 128, 128)
                        )
                        pending_reads.clear()
                        exchanges.clear()
                        arguments = (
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
                            cache(128),
                            Tensor(np.zeros((128, 128), np.float32), "bf16"),
                            1,
                            1,
                            1,
                        )
                        vec.run(
                            *arguments,
                            gm_qg=as_token(qg),
                            has_dht=int(has_dht),
                        )
                        # Each shard publishes QTerm and its later contribution.
                        self.assertEqual(len(exchanges), 2 * chunks * parts)
                        self.assertFalse(pending_fixpipe)
                        self.assertFalse(pending_qterm)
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

                        if parts != 1:
                            continue
                        # Persistent shares the reverse computation but reuses
                        # one core slot. Poison UB and GM between steps so
                        # missing dh0 carries and stale prepared QTerms fail.
                        expected_dh0 = dh0.data.copy()
                        reference_dr = matrix(dr).copy()
                        reference_states = matrix(state_gm).copy()
                        context = (0, 0, 0, chunks, length, 0, 0)
                        namespace["_metadata"] = SimpleNamespace()
                        for initial in (0, 1):
                            dh0.data.fill(np.nan)
                            exchanges.clear()
                            for chunk in reversed(range(max(1, chunks))):
                                vec.state_gradient.data.fill(np.nan)
                                vec.output_state_gradient.data.fill(np.nan)
                                dr.data.fill(np.nan)
                                state_gm.data.fill(np.nan)
                                vec.run(
                                    *arguments[:-1],
                                    initial,
                                    selected_task=0,
                                    selected_chunk=chunk,
                                    gm_qg=as_token(qg),
                                    has_dht=int(has_dht),
                                    task_context=context,
                                )
                                self.assertFalse(pending_fixpipe)
                                self.assertFalse(pending_qterm)
                                self.assertTrue(np.isnan(matrix(state_gm)[:128]).all())
                                if chunks:
                                    first = 64 * chunk
                                    count = min(64, length - first)
                                    np.testing.assert_array_equal(
                                        matrix(dr)[:count],
                                        reference_dr[first : first + count],
                                    )
                                    offset = (2 * chunk + 1) * 128
                                    np.testing.assert_array_equal(
                                        matrix(state_gm)[128:256],
                                        reference_states[offset : offset + 128],
                                    )
                            self.assertEqual(len(exchanges), 2 * chunks)
                            if initial:
                                np.testing.assert_array_equal(dh0.data, expected_dh0)
                            elif chunks < 2:
                                self.assertTrue(np.isnan(dh0.data).all())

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

            def view(self, *shape):
                assert self.data.flags.c_contiguous
                return Tensor(self.data.reshape(*shape))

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
            return Tensor(data[row : row + rows, column * width : (column + 1) * width])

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

        def load(source, offset, width=64):
            if source.data.ndim == 2 and not source.data.flags.c_contiguous:
                row, col = divmod(offset, source.physical_layout.stride[0])
                return source.data[row, col : col + width].copy()
            return source.data.reshape(-1)[offset : offset + width].copy()

        def ping_pong(dtype, height):
            from collections import deque

            free = deque(Tensor(np.empty((height, 64), dtype)) for _ in range(2))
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
            if destination.data.ndim == 2 and not destination.data.flags.c_contiguous:
                row, col = divmod(offset, destination.physical_layout.stride[0])
                destination.data[row, col : col + 64] = value
            else:
                destination.data.reshape(-1)[offset : offset + 64] = value

        namespace = dict(
            vf=lambda **kw: nullcontext(),
            const_expr=bool,
            CHUNK_SIZE=64,
            CAUSAL_BATCH_ROWS=8,
            range_constexpr=range,
            D_HALF=64,
            LANES=64,
            SUPPORTED_HEAD_DIM=128,
            FP32_ELEMENT_BYTES=4,
            BF16_ELEMENT_BYTES=2,
            dtypes=SimpleNamespace(
                float32=np.float32,
                bfloat16=np.uint16,
                int32=np.int32,
                uint16=np.uint16,
                uint32=np.uint32,
            ),
            UnpackMode=SimpleNamespace(B16_TO_B32=0),
            PackMode=SimpleNamespace(B32_TO_B16=0),
            ChunkWorkspace=object,
            create_mask=lambda **kw: np.ones(64, bool),
            update_mask=lambda n, elem_bits=32: (
                np.arange(2048 // elem_bits) < n,
                None,
            ),
            vload=lambda x, i: load(x, i, 128 if x.dtype == np.uint16 else 64),
            vreinterpret=lambda x, dtype: x.view(dtype),
            vreinterpret_lanes=lambda x, dtype: x.view(dtype),
            vinterleave=lambda x, y: np.column_stack((x, y)).reshape(2, 128),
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
            vneg=lambda x, **kw: -x,
            vmadd=_vmadd,
            vreduce_sum=lambda x, **kw: np.full(
                64, x.sum(dtype=np.float32), np.float32
            ),
            vmem_bar=lambda *a: None,
            mem_copy=copy,
            tile_slice=tile,
            from_tensor=view,
            make_layout=tuple,
            _token_rows_tile=tokens,
            _full_token_tile=lambda source, row, width: tokens(source, row, 64, width),
        )
        for name, operation in [
            ("vadd", np.add),
            ("vsub", np.subtract),
            ("vmul", np.multiply),
            ("vexp", np.exp),
            ("vexp_sub", lambda a, b: np.exp(np.subtract(a, b))),
            ("vlts", np.less),
            ("veqs", np.equal),
        ]:
            namespace[name] = lambda *args, op=operation, **kw: op(*args)
        base_cls = _device_methods(
            "flash_kda_grad_outputs",
            "BaseGradientVector",
            {
                "process_chunk",
                "_batch_plane",
                "process_resident_chunk",
                "load_resident_inputs",
                "_expand_private_row",
                "_read_private_key",
                "_compute_adjoint",
                "_adjoint_half",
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
                "_accumulate_head_batch",
                "gate_external_chunk",
                "_head_batch_plane",
                "gate_full_chunk",
                "finish_single_head_chunk",
                "_load_head_rstd",
                "_read_projection_row",
                "_write_projection_row",
                "_project_resident_head",
                "_finish_head_component",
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
        terminal = Tensor(np.concatenate((terminal.data, -terminal.data), axis=1))
        for valid in (1, 17, 63, 64):
            observed = []
            modes = [
                (8, False, False, False),
                (16, False, False, False),
                (8, True, False, True),
                (16, True, False, True),
            ]
            if valid == 64:
                modes.extend([(8, True, True, True), (16, True, True, True)])
            for rows, prefetch, resident_base, cache_key in modes:
                obj = base_cls.__new__(base_cls)
                if prefetch:
                    obj.prefetch_low = ping_pong(np.uint16, 2 * rows)
                    obj.prefetch_float = ping_pong(np.float32, rows)
                obj.batch_rows = rows
                pool = Tensor(np.empty((132, 128), np.float32))
                obj.batch_float = slot(pool)
                if prefetch:
                    cached = tile(pool, (64, 128), (1, 0))
                    cached.data[:] = np.exp(base_inputs[3].data)
                obj.batch_low = slot(Tensor(np.empty((128, 128), np.uint16)))
                obj.terminal_sum = Tensor(np.empty((1, 64), np.float32))
                outputs = [
                    Tensor(np.full((64, 128), np.nan, np.float32)) for _ in range(3)
                ]
                obj.prefetch = prefetch
                obj.resident_dkg = base_inputs[-1] if prefetch and rows == 16 else None
                obj.beta = slot(Tensor(np.empty(64, np.float32)))
                obj.last_gamma = Tensor(np.empty((1, 128), np.float32))
                obj.dgamma = Tensor(np.empty((1, 128), np.float32))
                cached_dkbeta = None
                cached_key = None
                cached_gamma = None
                if cache_key:
                    cached_gamma = Tensor(np.full((64, 128), np.nan, np.float32))
                    cached_dkbeta = Tensor(np.full((64, 128), np.nan, np.float32))
                    cached_key = Tensor(np.full((64, 128), 0xFFFF, np.uint16))
                    if valid == 64:
                        cached_key.data[:] = base_inputs[0].data
                        cached_gamma.data[:] = base_inputs[3].data
                        cached_dkbeta.data[:] = base_inputs[4].data
                transfers.clear()
                obj.process_chunk(
                    *base_inputs[:4],
                    beta,
                    *base_inputs[4:],
                    terminal,
                    *outputs,
                    0,
                    valid,
                    resident_base=resident_base,
                    cached_dkbeta=cached_dkbeta,
                    cached_key=cached_key,
                    cached_gamma=cached_gamma,
                    keep_gate=resident_base,
                )
                # Cached gamma also supplies the last row for the terminal term.
                live = cache_key and valid == 64
                fixed = 1 if live else 2
                per_half = fixed + (64 // rows) * (
                    (9 if prefetch and valid == 64 else 10)
                    - 2 * resident_base
                    - 4 * live
                    - int(obj.resident_dkg is not None)
                )
                self.assertEqual(
                    len(transfers), 1 + 2 * per_half + int(live and not resident_base)
                )
                if live:
                    if resident_base:
                        self.assertTrue(np.isnan(outputs[2].data).all())
                        outputs[2].data[:] = cached.data
                    else:
                        self.assertEqual(transfers[-1], 64 * 128 * 4)
                        np.testing.assert_array_equal(cached.data, outputs[2].data)
                self.assertEqual(transfers[0], 256)
                for start in (1, 1 + per_half):
                    self.assertEqual(transfers[start : start + fixed], [256] * fixed)
                observed.append(
                    [v.data.copy() for v in outputs] + [obj.terminal_sum.data.copy()]
                )
            for candidate in observed[1:]:
                for before, after in zip(observed[0], candidate):
                    np.testing.assert_array_equal(
                        before.view(np.uint32), after.view(np.uint32)
                    )

            # The resident path consumes both BF16 input tiles in a single
            # batch per feature panel, including short chunks. Poison the
            # inactive values so an off-by-one terminal load is observable.
            for keep_gate in (False, True):
                resident = base_cls.__new__(base_cls)
                resident.beta = slot(beta)
                data = [Tensor(x.data.copy()) for x in base_inputs]
                for tensor in data:
                    tensor.data[valid:] = (
                        0xFFFF if tensor.dtype == np.uint16 else np.nan
                    )
                resident.resident_dkg = data[-1]
                pool = Tensor(np.empty((128, 128), np.float32))
                resident.batch_float = slot(pool)
                cached = tile(pool, (64, 128), (1, 0))
                cached.data[:] = np.exp(data[3].data)
                out = [Tensor(np.full((64, 128), np.nan, np.float32)) for _ in range(3)]
                transfers.clear()
                resident.input_panels = Tensor(np.empty((64, 128), np.float32))
                resident.load_resident_inputs(data[1], data[2], 0)
                self.assertEqual(transfers, [16384, 16384])
                resident.process_resident_chunk(
                    data[1],
                    data[2],
                    data[5],
                    terminal,
                    *out,
                    0,
                    valid,
                    data[0],
                    data[3],
                    data[4],
                    keep_gate,
                )
                live = keep_gate and valid == 64
                self.assertEqual(transfers, [16384, 16384] + ([] if live else [32768]))
                if live:
                    self.assertTrue(np.isnan(out[2].data).all())
                    out[2] = cached
                for before, after in zip(observed[0][:3], out):
                    np.testing.assert_array_equal(
                        before.view(np.uint32), after.data.view(np.uint32)
                    )

        # Exercise both cached WY halves and the BF16 dV epilogue with the
        # same strided tensor adapters as the downstream Base phase.
        namespace["VALUE_DIM"] = 128
        operand = _device_methods(
            "flash_kda_grad_chunk",
            "WyOperandVector",
            {"process_chunk", "_weight_chunk", "_weight_half"},
            namespace,
        )
        result = _device_methods(
            "flash_kda_grad_chunk",
            "WyResultVector",
            {"process_chunk", "_reduce_beta_chunk", "_reduce_beta_chunk_constexpr"},
            namespace,
        )
        epilogue = _device_methods(
            "flash_kda_grad_outputs",
            "ValueBetaEpilogueVector",
            {"process_chunk", "_compute", "store_wy_rows"},
            namespace,
        )
        wy, reduction, dv = (cls.__new__(cls) for cls in (operand, result, epilogue))
        for half in range(2):
            values, keys, _, gamma, dv_in, dk_in, _ = [
                tile(x, (32, 128), (half, 0)) for x in base_inputs
            ]
            plane = tile(pool, (32, 128), (2 + half, 0))
            wy._weight_chunk(
                Tensor(values.data.copy()),
                Tensor(keys.data.copy()),
                gamma,
                beta,
                half * 32,
                Tensor(np.empty_like(values.data)),
                Tensor(np.empty_like(keys.data)),
                plane,
            )
            np.testing.assert_array_equal(
                plane.data.view(np.uint32), np.exp(gamma.data).view(np.uint32)
            )
            reduction.diagonal_value, reduction.diagonal_key = dk_in, dv_in
            for diagonal in (False, True):
                results = []
                for cached_mode in (False, True):
                    reduction.cache_exp = cached_mode
                    out = Tensor(np.empty(32, np.float32))
                    reduction._reduce_beta_chunk_constexpr(
                        dv_in,
                        dk_in,
                        values,
                        keys,
                        plane if cached_mode else gamma,
                        out,
                        dk_in,
                        dv_in,
                        diagonal,
                    )
                    results.append(out.data.view(np.uint32))
                np.testing.assert_array_equal(*results)
            for valid in (1, 33, 63, 64):
                out = Tensor(np.empty_like(values.data))
                dv._compute(beta, dv_in, out, valid, half * 32, valid == 64)
                expected = low(
                    dv_in.data * beta.data[half * 32 : (half + 1) * 32, None]
                )
                expected[max(0, valid - half * 32) :] = 0
                np.testing.assert_array_equal(out.data, expected)

        # The two 32-row WY writes target disjoint halves. Poison the old
        # beta slot to catch stale reads in the dV path.
        reduction.block_fp32 = [
            Tensor(np.empty((32, 128), np.float32)) for _ in range(3)
        ]
        reduction.block_bf16 = [
            Tensor(np.empty((32, 128), np.uint16)) for _ in range(2)
        ]
        reduction.block_beta = Tensor(np.empty(32, np.float32))
        reduction.cache_exp = False
        dv.beta = slot(Tensor(np.empty(64, np.float32)))
        dv.d_value = slot(reduction.block_fp32[0])
        dv.d_value_out = slot(reduction.block_bf16[0])
        values, keys, _, gamma, dr, dw, _ = base_inputs
        reference = Tensor(np.empty(64, np.float32))
        resident = Tensor(np.full(64, np.nan, np.float32))
        reduction.process_chunk(
            dr, dw, values, keys, gamma, reference, 0, False, None, None
        )
        reduction.process_chunk(
            dr,
            dw,
            values,
            keys,
            gamma,
            None,
            0,
            False,
            None,
            None,
            resident_wy=resident,
        )
        np.testing.assert_array_equal(
            reference.data.view(np.uint32), resident.data.view(np.uint32)
        )
        for valid in (1, 33, 64):
            expected = Tensor(np.empty((64, 128), np.uint16))
            actual = Tensor(np.empty_like(expected.data))
            dv.process_chunk(beta, dr, expected, 0, valid)
            dv.beta.next_write().data.fill(np.nan)
            dv.process_chunk(None, dr, actual, 0, valid, cached_beta=beta)
            np.testing.assert_array_equal(expected.data, actual.data)

        # Staged dV consumes the FP32 WY tile exactly once per half. Include
        # nonzero diagonal corrections to catch accidental use of corrected dV.
        reduction.value_beta = dv
        reduction.diagonal_value = Tensor(np.empty((32, 128), np.float32))
        reduction.diagonal_key = Tensor(np.empty((32, 128), np.float32))
        dv.beta = slot(beta)
        dv.d_value_out = slot(Tensor(np.empty((128, 128), np.uint16)))
        for diagonal in (False, True):
            for valid in (33, 64):
                reads = []

                def track_wy(dst, src, reads=reads):
                    if np.shares_memory(src.data, dr.data):
                        reads.append(src.data.nbytes)
                    copy(dst, src)

                namespace["mem_copy"] = track_wy
                actual = Tensor(np.full((64, 128), 0xFFFF, np.uint16))
                reduction.process_chunk(
                    dr,
                    dw,
                    values,
                    keys,
                    gamma,
                    None,
                    0,
                    diagonal,
                    dw,
                    gamma,
                    resident_wy=resident,
                    gm_dv_out=actual,
                    valid_rows=valid,
                )
                self.assertEqual(reads, [16384, 16384])
                expected = low(dr.data * beta.data[:, None])
                expected[valid:] = 0
                np.testing.assert_array_equal(actual.data, expected)
        namespace["mem_copy"] = copy

        # Keep the original gamma in the last two WY planes while the
        # reduction reuses the first one for the FP32 value product.
        planes = Tensor(np.empty((96, 128), np.float32))
        reduction.block_fp32 = [tile(planes, (32, 128), (i, 0)) for i in range(3)]
        raw_gamma = planes[32:, None]
        wy.batch_gamma = reduction.block_fp32[0]
        wy.cache_exp = True
        wy.exp_pool = slot(pool)
        wy.beta = slot(Tensor(np.empty_like(beta.data)))
        wy.batch_values, wy.batch_keys = reduction.block_bf16
        causal = _device_methods(
            "flash_kda_grad_causal",
            "CenteredCausalMatmul",
            {"_convert_qk"},
            namespace,
        )
        convert = causal.__new__(causal)
        # Both half-tile copies must stay below the cached exponentials.
        raw_key = Tensor(np.empty((64, 128), np.float32))
        reduction.cache_exp = True
        reduction.exp_pool = slot(pool)
        reduction.diagonal_value = pool[:32, None]
        reduction.diagonal_key = pool[32:64, None]
        reduction.process_chunk(
            dr, dw, values, keys, gamma, reference, 0, True, dw, gamma
        )
        for valid in (33, 64):
            raw_key.data.fill(np.nan)
            raw_gamma.data.fill(np.nan)
            out_pool = Tensor(np.full((128, 128), 0xFFFF, np.uint16))
            dv.d_value_out = slot(out_pool)
            original_key = out_pool[64:, None]
            original_value = out_pool[:64, None]
            weighted_value = Tensor(np.empty_like(values.data))
            weighted_key = Tensor(np.empty_like(keys.data))
            transfers.clear()
            wy.process_chunk(
                values,
                keys,
                gamma,
                beta,
                weighted_value,
                weighted_key,
                0,
                valid_rows=valid,
                cached_gamma=raw_gamma,
                cached_key=original_key,
                cached_value=original_value,
            )
            self.assertEqual(transfers.count(16 * 1024), 2)
            self.assertEqual(transfers.count(32 * 1024), 1)
            np.testing.assert_array_equal(
                weighted_value.data, low(beta.data[:, None] * promote(values.data))
            )
            np.testing.assert_array_equal(original_value.data, values.data)
            np.testing.assert_array_equal(
                weighted_key.data,
                low(beta.data[:, None] * (np.exp(gamma.data) * promote(keys.data))),
            )
            # Check both disjoint 32-row NZ publications and the padding
            # between column groups. The upper 32 KiB still contain exp(gamma).
            from unittest.mock import patch

            nz_writes = []

            def nz_view(source, *, data_format=None, physical_layout=None, **kw):
                if data_format != "nz":
                    return view(source, **kw)
                self.assertEqual(kw["layout"], (32, 128))
                self.assertEqual(physical_layout.stride, (528, 256, 16, 1))
                start = kw.get("offset", 0)
                raw = source.data.view(np.uint8).reshape(-1)
                out = Tensor(raw[start : start + 8448].view(np.uint16))
                out.physical_layout = physical_layout
                return out

            def publish(dst, src):
                if not hasattr(src.physical_layout, "nz"):
                    copy(dst, src)
                    return
                groups = src.data.reshape(8, 33, 16)
                self.assertTrue((groups[:, 32] == 0xBEEF).all())
                nz_writes.append(dst.data.ctypes.data)
                dst.data[:] = groups[:, :32].transpose(1, 0, 2).reshape(32, 128)

            def scatter(dst, start, lanes, active, block_stride, repeat_stride):
                self.assertEqual((block_stride, repeat_stride), (33, 0))
                self.assertEqual(lanes.size, 128)
                np.testing.assert_array_equal(active, np.ones(128, bool))
                i = np.arange(lanes.size)
                dst.data[start + (i // 16) * block_stride * 16 + i % 16] = lanes

            packed = (
                Tensor(np.zeros_like(values.data)),
                Tensor(np.zeros_like(keys.data)),
            )
            pool.data[:64].view(np.uint16).fill(0xBEEF)
            with patch.dict(
                namespace,
                make_layout=lambda shape, stride=None: SimpleNamespace(
                    stride=stride, nz=True
                )
                if stride
                else shape,
                dtypes=SimpleNamespace(
                    bfloat16=np.uint16,
                    float32=np.float32,
                    uint32=np.uint32,
                    uint16=np.uint16,
                ),
                mem_copy=publish,
                from_tensor=nz_view,
                vstore_strided=scatter,
                vreinterpret=lambda x, dtype: x,
                vdeinterleave=lambda a, b: (np.concatenate((a, b)), None),
            ):
                wy.process_chunk(
                    values,
                    keys,
                    gamma,
                    beta,
                    None,
                    None,
                    0,
                    valid_rows=valid,
                    cached_gamma=raw_gamma,
                    cached_key=original_key,
                    cached_value=original_value,
                    weighted_l1=packed,
                )
            self.assertEqual(len(set(nz_writes)), 4)
            np.testing.assert_array_equal(packed[0].data, weighted_value.data)
            np.testing.assert_array_equal(packed[1].data, weighted_key.data)
            np.testing.assert_array_equal(pool.data[64:128], np.exp(gamma.data))
            value_out = Tensor(np.full((64, 128), 0xFFFF, np.uint16))
            transfers.clear()
            reduction.process_chunk(
                dr,
                dw,
                values,
                keys,
                gamma,
                None,
                0,
                valid == 64,
                dw,
                gamma,
                resident_wy=resident,
                valid_rows=valid,
                cached_dkbeta=raw_key,
                cached_key=original_key,
                cached_value=original_value,
                gm_dv_out=value_out,
            )
            self.assertEqual(sum(transfers), (144 if valid == 64 else 80) * 1024)
            if valid == 64:
                np.testing.assert_array_equal(out_pool.data[32:64], values.data[32:])
                np.testing.assert_array_equal(out_pool.data[:32], value_out.data[32:])
                # The dV epilogue may reuse the front 16 KiB. Both
                # feature panels still read the original K with row stride 128.
                out_pool.data[:64] = 0xFFFF
                np.testing.assert_array_equal(original_key.data, keys.data)
                for feature in (0, 1):
                    panel = tile(original_key, (64, 64), (0, feature))
                    q = Tensor(np.empty((64, 64), np.float32))
                    k = Tensor(np.empty_like(q.data))
                    convert._convert_qk(Tensor(panel.data.copy()), panel, q, k)
                    np.testing.assert_array_equal(k.data, promote(panel.data))
                np.testing.assert_array_equal(
                    value_out.data, low(dr.data * beta.data[:, None])
                )
            else:
                expected = low(dr.data * beta.data[:, None])
                expected[valid:] = 0
                np.testing.assert_array_equal(value_out.data, expected)
                np.testing.assert_array_equal(out_pool.data[:32], expected[32:])
                np.testing.assert_array_equal(out_pool.data[32:64], values.data[32:])
                np.testing.assert_array_equal(original_key.data, keys.data)
            np.testing.assert_array_equal(pool.data[64:128], np.exp(gamma.data))
            if valid == 64:
                np.testing.assert_array_equal(raw_gamma.data, gamma.data)
                np.testing.assert_array_equal(
                    raw_key.data.view(np.uint32), dw.data.view(np.uint32)
                )
                np.testing.assert_array_equal(
                    resident.data.view(np.uint32), reference.data.view(np.uint32)
                )
            else:
                self.assertTrue(np.isnan(raw_key.data).all())

            # Place the V product in the same raw space as both legacy
            # diagonal slots. Neither correction may overwrite it.
            expected_beta = resident.data.copy()
            raw_key.data[:] = dw.data
            # Only the resident WY path uses dKbeta directly on a tail.
            # The legacy reduction above used a batch slot inside gamma.
            raw_gamma.data[:] = gamma.data
            original_value.data[:] = values.data
            raw_value = pool[:64, None]
            raw_value.data[:] = dr.data
            value_out.data.fill(0xFFFF)
            transfers.clear()
            reduction.process_chunk(
                raw_value,
                None,
                values,
                keys,
                gamma,
                None,
                0,
                valid == 64,
                dw,
                gamma,
                resident_wy=resident,
                valid_rows=valid,
                cached_dkbeta=raw_key,
                cached_key=original_key,
                cached_value=original_value,
                gm_dv_out=value_out,
                products_ready=True,
            )
            self.assertEqual(transfers, [16 * 1024])
            np.testing.assert_array_equal(raw_gamma.data, gamma.data)
            np.testing.assert_array_equal(original_key.data, keys.data)
            np.testing.assert_array_equal(raw_value.data, dr.data)
            np.testing.assert_array_equal(raw_key.data, dw.data)
            expected = low(dr.data * beta.data[:, None])
            expected[valid:] = 0
            np.testing.assert_array_equal(value_out.data, expected)
            np.testing.assert_array_equal(
                resident.data.view(np.uint32), expected_beta.view(np.uint32)
            )

        # Consume both resident gate panels, including the FP32 raw/output
        # alias. The second half must survive all first-half input DMA.
        namespace["GATE_BATCH_ROWS"] = 64
        expected_pair = np.arange(64 * 128, dtype=np.float32).reshape(64, 128)
        gate = head_cls.__new__(head_cls)
        gate.fuse_base = False
        gate.fp32_rows = [Tensor(np.empty((1, 128), np.float32)) for _ in range(3)]
        gate.value_output = slot(Tensor(np.empty((128, 128), np.uint16)))
        gate.value_gradient = slot(Tensor(np.empty((132, 128), np.float32)))

        gate.causal_gates = Tensor(gate.value_output.next_write().data.view(np.float32))

        def check_gate(base, pair, raw, bias, out, *args):
            np.testing.assert_array_equal(
                base.data, -expected_pair[:, half * 64 : (half + 1) * 64]
            )
            np.testing.assert_array_equal(
                pair.data, expected_pair[:, half * 64 : (half + 1) * 64]
            )
            np.testing.assert_array_equal(raw.data, np.ones_like(raw.data))
            out.data.fill(7)

        gate._compute_gate_batch = check_gate
        for dtype in (np.float32, np.uint16):
            gate.value_gradient.next_write().data[64:128] = -expected_pair
            gate.causal_gates.data[:] = np.concatenate(
                np.split(expected_pair, 2, axis=1), axis=0
            )
            raw_gate = Tensor(np.ones((64, 128), dtype))
            result = Tensor(np.zeros_like(raw_gate.data))
            for half in range(2):
                gate.gate_full_chunk(
                    None,
                    None,
                    raw_gate,
                    Tensor(np.zeros((1, 128), np.float32)),
                    result,
                    0,
                    0,
                    half,
                    0,
                    0.0,
                    1,
                    0,
                    -1.0,
                    panel_pair=True,
                )
            np.testing.assert_array_equal(result.data, np.full_like(result.data, 7))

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
            for rows, resident_base, panel_pair, retained in (
                (8, False, False, False),
                (32, False, False, False),
                (32, True, False, False),
                (32, True, True, False),
                (32, True, True, True),
            ):
                pair_tiles = None
                if panel_pair:
                    pair_tiles = tuple(
                        Tensor(np.concatenate(np.split(x.data, 2, axis=1), axis=0))
                        for x in (grad[1], grad[3])
                    )
                obj = head_cls.__new__(head_cls)
                obj.head_batch_rows, obj.batch_rows, obj.fuse_base = rows, True, False
                fp_storage = np.full(128 * 128 + 16, 0x42, np.uint32)
                obj.value_gradient = slot(
                    Tensor(fp_storage[:-16].view(np.float32).reshape(128, 128))
                )
                rstd_storage = np.full(8 * 128 + 16, 0x42, np.uint32)
                obj.head_rstd = Tensor(
                    rstd_storage[:-16].view(np.float32).reshape(8, 128)
                )
                obj.value_output = slot(Tensor(np.empty((128, 128), np.uint16)))
                outputs = [
                    Tensor(np.full((1, 1, 64, 256), 0xCAFE, np.uint16)[..., ::2])
                    for _ in range(2)
                ]
                transfers.clear()
                obj.finish_single_head_chunk(
                    *grad,
                    *norms,
                    *rstd,
                    *outputs,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    normalize,
                    resident_base=resident_base,
                    pair_tiles=pair_tiles,
                    retained_query=Tensor(norms[0].data[0, 0]) if retained else None,
                    retained_key=Tensor(norms[1].data[0, 0]) if retained else None,
                )
                observed.append([v.data.copy() for v in outputs])
                self.assertEqual(
                    len(transfers),
                    (4 if normalize else 2)
                    if retained
                    else (64 // rows)
                    * ((10 if normalize else 6) - 2 * resident_base - 2 * panel_pair),
                )
                np.testing.assert_array_equal(
                    fp_storage[-16:], np.full(16, 0x42, np.uint32)
                )
                np.testing.assert_array_equal(
                    rstd_storage[-16:], np.full(16, 0x42, np.uint32)
                )
            for candidate in observed[1:]:
                for before, after in zip(observed[0], candidate):
                    np.testing.assert_array_equal(before, after)

        obj = head_cls.__new__(head_cls)
        obj.value_gradient = slot(Tensor(np.empty((132, 128), np.float32)))
        # Check external gate prefixes at both half offsets, with a
        # nonzero private chunk slot and a strided public destination.
        for valid in (1, 7, 17, 32, 33, 63, 64):
            inputs = [rng.normal(size=(128, 128)).astype(np.float32) for _ in range(2)]
            for src in inputs:
                src[64 + valid :] = np.nan
            if valid > 3:
                inputs[0][64:67, 0] = -(2**24), 1, 2**24
                inputs[1][64:67, 0] = 0
            backing = np.full((1, 1, 70, 256), -77, np.float32)
            grad = Tensor(backing[..., ::2])
            expected = np.full_like(backing, -77)
            running = np.zeros(128, np.float32)
            for row in reversed(range(valid)):
                running += inputs[0][64 + row] + inputs[1][64 + row]
                expected[0, 0, row + 3, ::2] = running
            transfers.clear()
            for half in (0, 1):
                obj.gate_external_chunk(
                    Tensor(inputs[0]), Tensor(inputs[1]), grad, 1, 3, valid, half
                )
            self.assertEqual(len(transfers), 6)
            np.testing.assert_array_equal(
                backing.view(np.uint32), expected.view(np.uint32)
            )

        # Use the old per-row addition order as the reference. Clip both
        # dimensions at nonzero origins and guard all invalid output lanes.
        for heads in (1, 2, 3, 4):
            for valid in (0, 1, 7, 17, 31, 32, 33, 63, 64):
                for normalize in (0, 1):
                    obj = head_cls.__new__(head_cls)
                    obj.head_batch_rows = 32
                    obj.head_rstd = Tensor(np.full((4, 128), np.nan, np.float32))
                    obj.batch_rows, obj.fuse_base = True, False
                    obj.batch_fp32 = tuple(
                        Tensor(np.full((32, 128), np.nan, np.float32)) for _ in range(3)
                    )
                    obj.value_gradient = slot(Tensor(np.empty((128, 128), np.float32)))
                    obj.value_output = slot(Tensor(np.empty((128, 128), np.uint16)))
                    scratch = [
                        rng.normal(size=(heads + 2, 64, 128)).astype(np.float32)
                        for _ in range(4)
                    ]
                    if heads == 4:
                        scratch[0][2:, :, 0] = np.array(
                            [2**24, 1, -(2**24), 0], np.float32
                        )[:, None]
                        scratch[1][2:, :, 0] = 0
                    origin = 5
                    norm = [
                        low(rng.normal(0, 0.1, (1, 1, origin + valid, 256)))[..., ::2]
                        for _ in range(2)
                    ]
                    scales = [
                        rng.uniform(0.1, 2, (1, 1, origin + valid, 3)).astype(
                            np.float32
                        )[..., :1]
                        for _ in range(2)
                    ]
                    storage = [
                        np.full((1, 1, origin + valid + 3, 256), 0xCAFE, np.uint16)
                        for _ in range(2)
                    ]
                    transfers.clear()
                    obj.finish_single_head_chunk(
                        *[Tensor(x.reshape(-1, 128)) for x in scratch],
                        *[Tensor(x) for x in norm + scales],
                        *[Tensor(x[..., ::2]) for x in storage],
                        2,
                        0,
                        0,
                        origin,
                        0,
                        origin,
                        normalize,
                        valid_rows=valid,
                        group_heads=heads if heads > 1 else None,
                    )
                    self.assertEqual(
                        len(transfers),
                        ((valid + 31) // 32) * (4 * heads + 2 + normalize * 4),
                    )
                    for side, result in enumerate(storage):
                        total = np.zeros((valid, 128), np.float32)
                        for h in range(heads):
                            total += (
                                scratch[2 * side][2 + h, :valid]
                                + scratch[2 * side + 1][2 + h, :valid]
                            )
                        if normalize:
                            x = promote(norm[side][0, 0, origin:])
                            row = total * x
                            dot = row[:, :64].sum(1) + row[:, 64:].sum(1)
                            total = (total - x * dot[:, None]) * scales[side][
                                0, 0, origin:
                            ]
                        expected = np.full_like(result, 0xCAFE)
                        expected[0, 0, origin : origin + valid, ::2] = low(total)
                        np.testing.assert_array_equal(result, expected)

    def test_late_daqk_masks_causal_and_invalid_rows(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        import numpy as np

        namespace = {
            "vf": lambda **kw: nullcontext(),
            "CHUNK_SIZE": 64,
            "const_expr": bool,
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
        self.assertEqual(classes["StagedStateBackward"].bases[0].id, "_StateUpdate")
        for schedule in ("persistent", "staged"):
            tree = _trees()["flash_kda_grad_" + schedule]
            self.assertTrue(
                any(
                    isinstance(n, ast.Name) and n.id == "StagedStateBackward"
                    for n in ast.walk(tree)
                )
            )
        for tree in _trees().values():
            self.assertFalse(
                any(
                    isinstance(n, ast.Name)
                    and n.id
                    in {
                        "_single_aiv",
                        "npu_arch_mix_aiv_per_aic",
                    }
                    for n in ast.walk(tree)
                )
            )

    def test_single_aiv_owns_both_gate_halves_and_head_tail(self):
        trees = _trees()
        gate = next(
            node
            for node in ast.walk(trees["flash_kda_grad_outputs"])
            if isinstance(node, ast.FunctionDef)
            and node.name == "finish_gate_task_atomic"
        )
        self.assertIn(
            "for half in range(get_subblock_id(), 2, get_subblock_dim()):",
            ast.unparse(gate),
        )
        self.assertEqual(ast.unparse(gate).count("atomic_add=True"), 2)
        chunk = next(
            node
            for node in trees["flash_kda_grad_chunk"].body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_finish_masked_track_chunk"
        )
        self.assertEqual(ast.unparse(chunk).count(".finish_head_row("), 2)
        self.assertIn(
            "range(head_output_start + get_subblock_id(), head_output_rows, get_subblock_dim())",
            ast.unparse(chunk),
        )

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
            resources = buffers._CUBE_SCRATCH_SCOPE.get()
            assert list(resources) == ["L0A", "L0B", "L0C"]
            for first, second in resources.values():
                assert first is not second
        assert buffers._CUBE_SCRATCH_SCOPE.get() is original
    assert [(loc, dtype) for loc, dtype, _, _ in calls] == [
        (loc, buffers.dtypes.float32 if loc == "L0C" else buffers.dtypes.bfloat16)
        for loc in ("L0A", "L0B", "L0C")
        for _ in range(2)
    ]
    for _, _, shape, options in calls:
        assert shape == (128, 128)
        assert options == {
            "depth": 1,
            "data_format": "nz",
            "physical_layout": (8, 8, 16, 16),
        }
    print("Shared L0 allocation order, dtype, shape and NZ layout passed.")


def _check_device_entry_routes(kernels):
    import inspect
    from contextlib import nullcontext
    from unittest.mock import patch

    for staged in (False, True):
        for recompute in (False, True):
            for full, masked, cube in (
                (True, True, False),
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

                def rebuild():
                    return lambda *args: calls.append(("recompute", args))

                def backward(use_staged):
                    assert use_staged == staged
                    return lambda *args, **kw: calls.append(("backward", args, kw))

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
                assert names["segment_width"].default is None
                assert names["consumer_window"].default is None
                expected = tuple(
                    arguments[n]
                    for n, param in names.items()
                    if param.default is inspect.Parameter.empty
                )
                assert calls[-2][1] == expected
                assert calls[-2][2] == {
                    k: arguments[k] for k in ("dense_track", "fused_saved")
                }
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
        (64, 32, 32, 32, True, -0.1, False, (True, True, False, True, 32)),
        (64, 64, 64, 64, True, -0.1, False, (True, True, False, True, 64)),
        (65, 32, 32, 32, True, -0.1, False, (True, True, False, True, 32)),
        (65, 32, 32, 32, True, -0.1, True, (False, True, True, False, 96)),
        (64, 2, 2, 32, True, -0.1, False, (False, True, True, False, 4)),
        (64, 1, 2, 1, True, -0.1, False, (False, True, False, False, 1)),
        (0, 32, 32, 32, True, -0.1, False, (True, True, False, True, 32)),
        (64, 32, 32, 32, True, None, False, (False, True, False, False, 32)),
        (64, 32, 32, 32, False, -0.1, False, (False, True, False, False, 32)),
        (64, 32, 32, 32, True, -2.0, False, (False, True, False, False, 32)),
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
                not a6_plan.staged
                and qh == vh
                and gate
                and bound is not None
                and abs(bound) * 63 <= 70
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
                            args["dt_bias"].last_stride = 2
                            with case.assertRaisesRegex(
                                ValueError, "dt_bias must have last-dimension stride 1"
                            ):
                                g._validate_backward_inputs(**args)
                            args["dt_bias"].last_stride = 1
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
        "CANNBOTDSL_NPU_ARCH", "dav-9201"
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
        assert g._all_export_variants() == g._all_export_variants("dav-9201")
        variants = g._all_export_variants("dav-9201")
        assert len(set(variants)) == len(variants) == 52
        a6_variants = variants[:48]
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
        assert kernels._recompute_implementation().__name__ == "recompute_staged_tracks"
        saved = list(g._backward_variants())
        expected = [("backward", v) for v in saved] + [("recompute", v) for v in saved]
        marker = [(kind == "recompute", *v) for kind, v in expected]
        assert len(saved) == 24
        assert sum(kind == "recompute" for kind, _ in expected) == 24
        assert len(set(expected)) == 48
        fused = [
            (True, staged, True, False, staged, False, False, True, dense)
            for staged in (False, True)
            for dense in (False, True)
        ]
        assert marker == list(variants[:48])
        expected += [("backward", v) for v in fused]
        marker += [(False, *v) for v in fused]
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
            signature = inspect.signature(launchers[kind]().run)
            bound = signature.bind(*specs, *scalars)
            bound.apply_defaults()
            assert len(bound.arguments) == len(signature.parameters)
            if kind == "backward":
                assert bound.arguments["fused_saved"] is (v in fused)
                assert bound.arguments["dense_track"] is (v in fused and v[-1])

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
            assert sorted(seen) == list(range(len(expected)))

        for n in (1, 2, 7, 8, 48, 52):
            check_shards(n)
        os.environ.pop("CANNBOTDSL_FLASH_KDA_GRAD_EXPORT_SHARD")
        assert tuple(g._export_variant_calls()) == variants
        print(
            prefix or "flat",
            ": imports, 52 unique AOT requests, launch ABI and shard coverage passed",
        )
    test = ast.parse(
        (root / "tests/ut/test_flash_kda_grad_ut.py").read_text(encoding="utf-8")
    )
    names = {
        "test_vf_branches_are_compile_time_only",
        "test_fused_gate_reduction_keeps_chunk_sums_in_ub",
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
