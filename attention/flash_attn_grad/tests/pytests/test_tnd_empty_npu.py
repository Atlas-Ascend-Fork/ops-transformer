# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Device regressions for empty TND inputs and unpaired sequences in FlashAttnGrad."""

from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from assets.case_converter.case_schema import E2E_API, api_attributes
from assets.case_converter.convert import load_cases
from assets.impl import golden, npu_preprocess
from assets.impl.compare import compare
from assets.impl.inputs import make_inputs


CASE_FILE = (
    Path(__file__).resolve().parents[1] / "assets/testcase/fag_tnd_empty.cases.json"
)


class _PrefillGradBuffers(TorchDispatchMode):
    """Fill the real NPU output allocations before the FAG kernel writes them."""

    def __init__(self):
        super().__init__()
        self.filled = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func == torch.ops.cann_ops_transformer.flash_attn_grad.default:
            # Dispatch FAG to its NPU implementation once and observe its nested at::empty calls.
            with self:
                npu_key = torch._C.DispatchKeySet(torch._C.DispatchKey.PrivateUse1)
                return func.redispatch(npu_key, *args, **kwargs)
        out = func(*args, **kwargs)
        if (
            func == torch.ops.aten.empty.memory_format
            and out.device.type == "npu"
            and out.dtype in (torch.float16, torch.bfloat16)
            and out.numel()
        ):
            out.fill_(13)
            self.filled[out.data_ptr()] = out
        return out


class TndEmptyNpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if find_spec("torch_npu") is None:
            raise unittest.SkipTest("requires an Ascend NPU")
        import torch_npu

        if (
            not torch_npu.npu.is_available()
            or not torch_npu.npu.get_device_name().startswith("Ascend950")
        ):
            raise unittest.SkipTest("requires an Ascend 950 NPU")
        import cann_ops_transformer  # noqa: F401; registers the device operators

    def setUp(self):
        self.addCleanup(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
            warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        )
        torch.use_deterministic_algorithms(False)

    def _run_prefilled(self, host_inputs, attrs):
        inputs = tuple(t.npu() if t is not None else None for t in host_inputs)
        metadata = npu_preprocess.run(inputs, attrs, key="metadata")
        with _PrefillGradBuffers() as buffers:
            outputs = torch.ops.cann_ops_transformer.flash_attn_grad(
                *inputs[:12], **metadata, **attrs
            )
        torch.npu.synchronize(inputs[0].device)
        for name, grad, source in zip(("dQ", "dK", "dV"), outputs[:3], inputs[:3]):
            self.assertEqual(grad.device, source.device)
            self.assertEqual(grad.shape, source.shape)
            self.assertEqual(grad.dtype, source.dtype)
            if grad.numel():
                self.assertIn(
                    grad.data_ptr(), buffers.filled, f"{name} was not prefilled"
                )
        return tuple(t.cpu() if t is not None else None for t in outputs)

    def test_physical_empty_gradients(self):
        for case in load_cases(CASE_FILE):
            with self.subTest(case=case["testcase_name"]):
                outputs = self._run_prefilled(make_inputs(case), api_attributes(case))
                for name, grad in zip(("dQ", "dK", "dV"), outputs[:3]):
                    self.assertEqual(torch.count_nonzero(grad).item(), 0, name)

    def test_unpaired_batch_gradients(self):
        for case in load_cases(CASE_FILE.with_name("fag_tnd_unpaired.cases.json")):
            with self.subTest(case=case["testcase_name"]):
                attrs = api_attributes(case)
                inputs = make_inputs(case)
                outputs = self._run_prefilled(inputs, attrs)
                cuq, cuk = inputs[6].tolist(), inputs[7].tolist()
                for name, grad, own, peer in (
                    ("dQ", outputs[0], cuq, cuk),
                    ("dK", outputs[1], cuk, cuq),
                    ("dV", outputs[2], cuk, cuq),
                ):
                    for b in range(case["B"]):
                        if peer[b] == peer[b + 1] and own[b] < own[b + 1]:
                            span = grad[own[b] : own[b + 1]]
                            self.assertEqual(
                                torch.count_nonzero(span).item(), 0, (name, b)
                            )
                context = SimpleNamespace(
                    api_name=E2E_API,
                    input_tensors=inputs,
                    attributes=attrs,
                    testcase_name=case["testcase_name"],
                )
                reference = golden.backward(inputs, **attrs)
                for result in compare(*outputs, *reference, compare_context=context):
                    self.assertTrue(result["pass"], result)


if __name__ == "__main__":
    unittest.main()
