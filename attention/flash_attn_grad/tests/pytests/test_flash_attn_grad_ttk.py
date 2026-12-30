# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Cross-module contracts, replay and source-interface checks (CPU only)."""

import ast
import inspect
import os
from pathlib import Path
import re
from types import SimpleNamespace
import unittest

import torch

from assets import spec
from assets.case_converter.case_schema import (
    ACLNN_API,
    ACLNN_ATTRIBUTE_NAMES,
    ACLNN_INPUT_NAMES,
    ATTRIBUTE_MAP,
    ATTRIBUTE_NAMES,
    E2E_API,
    E2E_DROPOUT_ARGS,
    INPUT_NAMES,
    OUTPUT_NAMES,
    api_attributes,
    normalize_case,
)
from assets.impl import golden, inputs, low_precision
from assets.impl.compare import compare


class IntegrationTests(unittest.TestCase):
    def case(self, **overrides):
        case = dict(B=2, S1=3, S2=4, N1=4, N2=2, D=8, use_sinks=True)
        case.update(overrides)
        return normalize_case(case)

    def test_e2e_aclnn_plugin_binding_and_comparison(self):
        for layout in ("BSND", "BNSD", "TND"):
            for dtype in ("float16", "bfloat16"):
                with self.subTest(layout=layout, dtype=dtype):
                    case = self.case(layout=layout, dtype=dtype)
                    values = inputs.make_inputs(case)
                    attrs = api_attributes(case)
                    g = spec.e2e_golden(*values, **attrs)
                    r = low_precision.backward(values, **attrs)
                    ctx = SimpleNamespace(
                        api_name=E2E_API,
                        testcase_name="binding",
                        input_tensors=values,
                        attributes=attrs,
                    )
                    self.assertTrue(
                        all(x["pass"] for x in compare(*(r + g), compare_context=ctx))
                    )
                    buffers = tuple(torch.empty_like(x) for x in r)
                    acl_inputs = values + (None, None)
                    acl = dict(zip(ACLNN_INPUT_NAMES, acl_inputs))
                    acl.update({ATTRIBUTE_MAP[k]: v for k, v in attrs.items()})
                    acl.update(dict(zip(OUTPUT_NAMES, buffers)))
                    g2 = spec.aclnn_golden(**acl)
                    for x, y in zip(g, g2):
                        self.assertTrue(torch.equal(x, y))
                    ac = {ATTRIBUTE_MAP[k]: v for k, v in attrs.items()}
                    ctx2 = SimpleNamespace(
                        api_name=ACLNN_API,
                        testcase_name="binding_aclnn",
                        input_tensors=acl_inputs + buffers,
                        attributes=ac,
                    )
                    self.assertTrue(
                        all(x["pass"] for x in compare(*(r + g2), compare_context=ctx2))
                    )
                    regenerated = spec.aclnn_inputs(**acl, fag_case=case)
                    # TTK excludes pure output buffers from customize_inputs results.
                    self.assertEqual(len(regenerated), 15)
                    self.assertEqual(regenerated[13:], (None, None))
                    for old, new in zip(values[:6], regenerated[:6]):
                        self.assertTrue(torch.equal(old, new))

    def test_api_and_business_attributes_must_agree(self):
        case = self.case()
        values = inputs.make_inputs(case)
        attrs = api_attributes(case)
        attrs["mask_mode"] = 3
        with self.assertRaisesRegex(ValueError, "differs from fag_case"):
            spec.e2e_inputs(*values, **attrs, fag_case=case)

    def test_dsink_roundoff_is_checked_per_head(self):
        case = self.case(B=1, S1=8, S2=1, N1=2, N2=2, D=1, layout="BSND")
        attrs = api_attributes(case)
        values = inputs.make_inputs(case)
        # Equal logits give P = P_sink = 1/2. The first head has eight
        # signed terms of magnitude 1/4. The second head is 64 times larger.
        q, k, v, dy, out, lse = values[:6]
        q.zero_()
        k.zero_()
        v.fill_(1)
        dy.fill_(1)
        dy[:, 5:] = -1
        dy[:, :, 1] *= 64
        out.fill_(0.5)
        lse.fill_(2).log_()
        values[10].zero_()
        ctx = SimpleNamespace(api_name=E2E_API, input_tensors=values, attributes=attrs)
        ref = low_precision.backward(values, **attrs)
        gold = golden.backward(values, **attrs)

        def check(delta):
            actual = ref[:3] + [ref[3] + torch.tensor([delta, 0.0])]
            return compare(*(actual + gold), compare_context=ctx)[3]

        result = check(2**-22)
        self.assertTrue(result["pass"])
        self.assertEqual(result["precision"], "FP32_ROUNDOFF")
        self.assertEqual(result["metrics"]["statuses"]["max_re"], "error")
        self.assertEqual(result["metrics"]["dsink_roundoff"]["depth"], 3)
        # A global allowance based on the second head would hide this error.
        failed = check(2**-21)
        self.assertFalse(failed["pass"])
        self.assertEqual(failed["metrics"]["dsink_roundoff"]["failed_heads"], 1)
        self.assertEqual(failed["metrics"]["dsink_roundoff"]["worst_head"], 0)
        self.assertFalse(check(float("nan"))["pass"])

    def test_dsink_scale_counts_only_visible_rows(self):
        case = self.case(
            layout="TND",
            S1=5,
            S2=3,
            mask_mode=3,
            seqused_q=[5, 2],
            seqused_kv=[2, 0],
        )
        attrs = api_attributes(case)
        values = inputs.make_inputs(case)
        stats = {}
        baseline = low_precision.backward(values, **attrs)
        observed = low_precision.backward(values, sink_stats=stats, **attrs)
        self.assertEqual(stats["rows"], 2)
        self.assertEqual(stats["row_l1"].shape, baseline[3].shape)
        for x, y in zip(baseline, observed):
            self.assertTrue(torch.equal(x, y))

    def test_replay_uses_current_saved_inputs_not_cached_reference(self):
        case = self.case()
        values = inputs.make_inputs(case)
        attrs = api_attributes(case)
        r = low_precision.backward(values, **attrs)
        changed = list(values)
        changed[3] = changed[3] * 4
        g2 = golden.backward(changed, **attrs)
        ctx = SimpleNamespace(
            api_name=E2E_API,
            testcase_name="replay",
            input_tensors=changed,
            attributes=attrs,
        )
        self.assertFalse(
            all(x["pass"] for x in compare(*(r + g2), compare_context=ctx))
        )
        r2 = low_precision.backward(changed, **attrs)
        self.assertTrue(
            all(x["pass"] for x in compare(*(r2 + g2), compare_context=ctx))
        )

    def test_hook_context_is_explicit(self):
        self.assertIn("compare_context", inspect.signature(spec.compare).parameters)
        for function in (spec.e2e_preprocess, spec.aclnn_preprocess):
            self.assertNotIn("context", inspect.signature(function).parameters)

    def test_torch_schema_matches_real_source(self):
        root = os.environ.get("FAG_SOURCE_ROOT")
        if not root:
            self.fail(
                "FAG_SOURCE_ROOT must identify the read-only source operator directory"
            )
        path = Path(root) / "torch_extension" / "flash_attn_grad.py"
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        schema = next(
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Constant)
            and isinstance(n.value, str)
            and n.value.startswith("flash_attn_grad(Tensor q,")
        )
        signature = schema.split("(", 1)[1].split(") ->", 1)[0]
        entries = [x.strip().split("=", 1)[0].split() for x in signature.split(",")]
        names = [entry[-1] for entry in entries]
        self.assertEqual(names[:13], list(INPUT_NAMES))
        self.assertEqual(names[13:], list(ATTRIBUTE_NAMES + E2E_DROPOUT_ARGS))

    def test_aclnn_schema_matches_real_generated_header(self):
        root = os.environ.get("TTK_OP_API_HEADER_PATH")
        if not root:
            self.fail(
                "TTK_OP_API_HEADER_PATH must identify the matching real generated headers"
            )
        matches = [
            p
            for directory in root.split(":")
            if directory
            for p in Path(directory).glob("*.h")
            if "flash_attn_grad" in p.name
        ]
        self.assertTrue(matches, "generated FAG header missing")
        text = "\n".join(p.read_text() for p in matches)
        signature = re.search(
            r"aclnnInnerFlashAttnGradGetWorkspaceSize\s*\((.*?)\)\s*;", text, re.S
        )
        self.assertIsNotNone(signature)
        names = [re.findall(r"\w+", part)[-1] for part in signature.group(1).split(",")]
        self.assertEqual(
            names,
            list(ACLNN_INPUT_NAMES)
            + list(ACLNN_ATTRIBUTE_NAMES)
            + ["dropoutP"]
            + list(OUTPUT_NAMES)
            + ["workspaceSize", "executor"],
        )


if __name__ == "__main__":
    unittest.main()
