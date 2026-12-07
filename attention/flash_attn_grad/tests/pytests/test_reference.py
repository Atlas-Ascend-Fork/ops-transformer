# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU-only numerical/contract tests; does not import torch_npu or touch NPU."""

import math
import unittest

import torch

from assets.impl import golden, inputs, low_precision


def attrs_for(case):
    layout = case.get("layout", "BSND")
    return dict(
        softmax_scale=case.get("softmax_scale", 0.0),
        mask_mode=case.get("mask_mode", 0),
        win_left=case.get("win_left", -1),
        win_right=case.get("win_right", -1),
        layout_q=layout,
        layout_kv=layout,
        layout_out=layout,
        max_seqlen_q=case.get("S1", 5),
        max_seqlen_kv=case.get("S2", 7),
    )


def small_case(**updates):
    case = dict(
        B=2,
        S1=5,
        S2=7,
        N1=4,
        N2=2,
        D=8,
        Dv=8,
        layout="BSND",
        dtype="float16",
        mask_mode=0,
        win_left=-1,
        win_right=-1,
        use_sinks=False,
        seed=42,
        noncontiguous=False,
    )
    case.update(updates)
    return case


def independent_autograd(data, case):
    """Scalar-row softmax oracle; deliberately avoids reference layout/mask helpers."""
    q, k, v = [t.double().detach().requires_grad_() for t in data[:3]]
    dout = data[3].double()
    sink = None if data[10] is None else data[10].double().detach().requires_grad_()
    layout = case["layout"]
    lengths_q = case.get("q_lengths", [case["S1"]] * case["B"])
    lengths_k = case.get("kv_lengths", [case["S2"]] * case["B"])
    used_q, used_k = (
        case.get("seqused_q") or lengths_q,
        case.get("seqused_kv") or lengths_k,
    )
    output = torch.zeros_like(dout)
    lse_shape = (
        (case["N1"], q.shape[0])
        if layout == "TND"
        else (case["B"], case["N1"], case["S1"])
    )
    lse = torch.full(lse_shape, float("inf"), dtype=torch.float64)
    scale = case.get("softmax_scale", 0.0) or 1.0 / math.sqrt(case["D"])
    loss = (q.sum() + k.sum() + v.sum()) * 0.0
    if sink is not None:
        loss = loss + sink.sum() * 0.0
    qoff = koff = 0
    for b in range(case["B"]):

        def row(tensor, head, index, offset):
            if layout == "TND":
                return tensor[offset + index, head]
            return (
                tensor[b, head, index] if layout == "BNSD" else tensor[b, index, head]
            )

        for h in range(case["N1"]):
            kh = h // (case["N1"] // case["N2"])
            for i in range(used_q[b]):
                selected = []
                for j in range(used_k[b]):
                    aligned = i + used_k[b] - used_q[b]
                    mode = case.get("mask_mode", 0)
                    left, right = case.get("win_left", -1), case.get("win_right", -1)
                    keep = (
                        mode == 0
                        or (mode == 3 and j <= aligned)
                        or (
                            mode == 4
                            and (left == -1 or j >= aligned - left)
                            and (right == -1 or j <= aligned + right)
                        )
                    )
                    if keep:
                        selected.append(j)
                score_list = [
                    (row(q, h, i, qoff) * row(k, kh, j, koff)).sum() * scale
                    for j in selected
                ]
                if sink is not None:
                    score_list.append(sink[h])
                if not score_list:
                    continue
                logits = torch.stack(score_list)
                prob = torch.softmax(logits, dim=0)
                value = torch.zeros(case["Dv"], dtype=torch.float64)
                for pos, j in enumerate(selected):
                    value = value + prob[pos] * row(v, kh, j, koff)
                loss = loss + (value * row(dout, h, i, qoff)).sum()
                row(output, h, i, qoff).copy_(value.detach())
                lognorm = torch.logsumexp(logits, dim=0).detach()
                if layout == "TND":
                    lse[h, qoff + i] = lognorm
                else:
                    lse[b, h, i] = lognorm
        qoff += lengths_q[b]
        koff += lengths_k[b]
    leaves = [q, k, v] + ([] if sink is None else [sink])
    grads = list(torch.autograd.grad(loss, leaves))
    if sink is None:
        grads.append(None)
    actual_inputs = list(data)
    actual_inputs[:3] = [q.detach(), k.detach(), v.detach()]
    actual_inputs[3:6] = [dout, output, lse]
    actual_inputs[10] = None if sink is None else sink.detach()
    return actual_inputs, grads


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Prevent BLAS thread startup from dominating these tiny CPU oracles.
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_fp64_against_independent_autograd(self):
        for layout in ("BSND", "BNSD", "TND"):
            for mask in (0, 3, 4):
                for sink in (False, True):
                    with self.subTest(layout=layout, mask=mask, sink=sink):
                        case = small_case(
                            layout=layout,
                            mask_mode=mask,
                            use_sinks=sink,
                            win_left=2,
                            win_right=1,
                            seqused_q=[5, 2],
                            seqused_kv=[3, 6],
                        )
                        if layout == "TND":
                            case.update(q_lengths=[5, 3], kv_lengths=[3, 7])
                        data, expected = independent_autograd(
                            inputs.make_inputs(case), case
                        )
                        output, lse = golden.forward_saved(data, **attrs_for(case))
                        torch.testing.assert_close(
                            output, data[4], rtol=1e-11, atol=1e-11
                        )
                        torch.testing.assert_close(lse, data[5], rtol=1e-11, atol=1e-11)
                        for actual, wanted in zip(
                            golden.backward(data, **attrs_for(case)), expected
                        ):
                            if wanted is None:
                                self.assertIsNone(actual)
                            else:
                                torch.testing.assert_close(
                                    actual, wanted, rtol=1e-10, atol=1e-10
                                )

    def test_actual_saved_state_is_consumed(self):
        case = small_case(use_sinks=True)
        data = inputs.make_inputs(case)
        original = golden.backward(data, **attrs_for(case))
        changed_out = list(data)
        changed_out[4] = data[4] + 0.125
        changed = golden.backward(changed_out, **attrs_for(case))
        self.assertGreater((original[0] - changed[0]).abs().max().item(), 1e-6)
        torch.testing.assert_close(original[2], changed[2])
        # dSink uses P*dP in the FAG contract, not rounded out*dOut.
        torch.testing.assert_close(original[3], changed[3])
        changed_lse = list(data)
        changed_lse[5] = data[5] + 0.125
        changed = golden.backward(changed_lse, **attrs_for(case))
        self.assertGreater((original[2] - changed[2]).abs().max().item(), 1e-6)
        benchmark = low_precision.backward(data, **attrs_for(case))
        shifted_benchmark = low_precision.backward(changed_out, **attrs_for(case))
        self.assertFalse(torch.equal(benchmark[0], shifted_benchmark[0]))

    def test_low_precision_is_independent_and_typed(self):
        for dtype in ("float16", "bfloat16"):
            case = small_case(dtype=dtype, use_sinks=True)
            data = inputs.make_inputs(case)
            high = golden.backward(data, **attrs_for(case))
            low = low_precision.backward(data, **attrs_for(case))
            self.assertTrue(all(t.dtype == torch.float64 for t in high))
            self.assertTrue(all(t.dtype == data[0].dtype for t in low[:3]))
            self.assertEqual(low[3].dtype, torch.float32)
            self.assertTrue(
                any(not torch.equal(h.to(l.dtype), l) for h, l in zip(high, low))
            )

    def test_empty_and_inactive_tokens_are_zero(self):
        variants = [
            ([0, 5], [7, 5], None, None),
            ([5, 0], [0, 7], None, None),
            ([0, 0], [7, 5], None, None),
            ([5, 7], [0, 0], None, None),
            ([0, 0], [0, 0], None, None),
            ([5, 5], [7, 7], [0, 0], [0, 0]),
        ]
        for qs, ks, uq, uk in variants:
            for sink in (False, True):
                case = small_case(
                    layout="TND",
                    q_lengths=qs,
                    kv_lengths=ks,
                    seqused_q=uq,
                    seqused_kv=uk,
                    use_sinks=sink,
                )
                with self.subTest(case=case):
                    data = inputs.make_inputs(case)
                    for fn in (golden.backward, low_precision.backward):
                        grads = fn(data, **attrs_for(case))
                        for grad in grads:
                            if grad is not None:
                                self.assertTrue(torch.isfinite(grad).all())
                        if sum(qs) == 0 or sum(ks) == 0 or uq == [0, 0]:
                            self.assertTrue(
                                all(
                                    t is None or torch.count_nonzero(t).item() == 0
                                    for t in grads
                                )
                            )

    def test_effective_lengths_preserve_physical_span_and_zero_tail(self):
        for layout in ("BSND", "BNSD", "TND"):
            case = small_case(
                layout=layout, seqused_q=[3, 0], seqused_kv=[4, 2], use_sinks=True
            )
            data = inputs.make_inputs(case)
            high = golden.backward(data, **attrs_for(case))
            self.assertEqual(high[0].shape, data[0].shape)
            if layout == "TND":
                self.assertEqual(torch.count_nonzero(high[0][3:]).item(), 0)
                self.assertEqual(torch.count_nonzero(high[1][4:7]).item(), 0)
                self.assertEqual(torch.count_nonzero(high[1][7:]).item(), 0)
            elif layout == "BNSD":
                self.assertEqual(torch.count_nonzero(high[0][0, :, 3:]).item(), 0)
                self.assertEqual(torch.count_nonzero(high[0][1]).item(), 0)
                self.assertEqual(torch.count_nonzero(high[1][0, :, 4:]).item(), 0)
            else:
                self.assertEqual(torch.count_nonzero(high[0][0, 3:]).item(), 0)
                self.assertEqual(torch.count_nonzero(high[0][1]).item(), 0)
                self.assertEqual(torch.count_nonzero(high[1][0, 4:]).item(), 0)

    def test_noncontiguous_inputs_and_seed(self):
        for layout in ("BSND", "BNSD", "TND"):
            case = small_case(layout=layout, noncontiguous=True)
            a, b = inputs.make_inputs(case), inputs.make_inputs(case)
            for idx in range(5):
                self.assertFalse(a[idx].is_contiguous())
                self.assertEqual(a[idx].stride()[-2], (case["D"] + 1))
                self.assertTrue(torch.equal(a[idx], b[idx]))
            high = golden.backward(a, **attrs_for(case))
            contiguous = tuple(t.contiguous() if t is not None else None for t in a)
            expected = golden.backward(contiguous, **attrs_for(case))
            for actual, wanted in zip(high, expected):
                if wanted is not None:
                    torch.testing.assert_close(actual, wanted)
            self.assertIsNone(a[12])

    def test_special_value_dimension(self):
        case = small_case(B=1, S1=2, S2=3, N1=2, N2=1, D=192, Dv=128, use_sinks=True)
        data, expected = independent_autograd(inputs.make_inputs(case), case)
        for actual, wanted in zip(golden.backward(data, **attrs_for(case)), expected):
            torch.testing.assert_close(actual, wanted, rtol=1e-10, atol=1e-10)

    def test_input_dtype_independent_of_global_default(self):
        previous = torch.get_default_dtype()
        try:
            for dtype in ("float16", "bfloat16"):
                case = small_case(dtype=dtype, use_sinks=True)
                torch.set_default_dtype(torch.float32)
                expected = inputs.make_inputs(case)
                torch.set_default_dtype(torch.float64)
                actual = inputs.make_inputs(case)
                self.assertEqual(actual[10].dtype, torch.float32)
                for a, e in zip(actual, expected):
                    if e is None:
                        self.assertIsNone(a)
                    else:
                        self.assertEqual(a.dtype, e.dtype)
                        self.assertTrue(torch.equal(a, e))
        finally:
            torch.set_default_dtype(previous)

    def test_invalid_saved_state_is_rejected(self):
        case = small_case()
        data = list(inputs.make_inputs(case))
        data[5] = torch.zeros((1,))
        with self.assertRaisesRegex(ValueError, "saved"):
            golden.backward(data, **attrs_for(case))
        data[5] = None
        with self.assertRaisesRegex(ValueError, "requires saved"):
            low_precision.backward(data, **attrs_for(case))


if __name__ == "__main__":
    unittest.main(verbosity=2)
