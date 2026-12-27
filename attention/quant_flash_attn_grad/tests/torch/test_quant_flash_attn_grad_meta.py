# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run the Torch schema and Meta kernel without compiling a device extension."""

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


@pytest.fixture(scope="module")
def grad():
    library = torch.library.Library("test_quant_flash_attn_grad", "FRAGMENT")

    class Builder:
        def __init__(self, name, **kwargs):
            self.name = name

        def _ensure_initialized(self):
            library.define(self.schema())
            self.register_meta()

    builder = SimpleNamespace(OpBuilder=Builder, get_as_library=lambda: library)
    source = (
        Path(__file__).resolve().parents[2] / "torch_extension/quant_flash_attn_grad.py"
    )
    with patch.dict(
        sys.modules,
        {"cann_ops_transformer.op_builder": builder, "torch_npu": SimpleNamespace()},
    ):
        runpy.run_path(str(source))
    yield torch.ops.test_quant_flash_attn_grad.quant_flash_attn_grad


def invoke(grad, q, k, v, layout):
    scale = q.new_empty((1,), dtype=torch.float32)
    return grad(
        q,
        k,
        v,
        q,
        q.to(torch.bfloat16),
        *([scale] * 7),
        layout_q=layout,
        layout_kv=layout,
    )


@pytest.mark.parametrize(
    "layout,q_shape,kv_shape",
    [
        ("BSND", (1, 128, 8, 128), (1, 256, 8, 128)),
        ("BNSD", (1, 8, 128, 128), (1, 8, 256, 128)),
        ("TND", (128, 8, 128), (256, 8, 128)),
        # These two cases only check shape inference. Tiling still requires equal head counts.
        ("BSND", (1, 128, 8, 128), (1, 256, 2, 128)),
        ("BNSD", (1, 8, 128, 128), (1, 2, 256, 128)),
    ],
)
def test_gradient_outputs(grad, layout, q_shape, kv_shape):
    q = torch.empty(q_shape, dtype=torch.uint8, device="meta")
    k, v = q.new_empty(kv_shape), q.new_empty(kv_shape)
    dq, dk, dv, dsink = invoke(grad, q, k, v, layout)
    for result, source in ((dq, q), (dk, k), (dv, v)):
        assert result.shape == source.shape
        assert result.dtype == torch.bfloat16
    assert dsink.shape == (8,)
    assert dsink.dtype == torch.float32


def test_unsupported_layout(grad):
    q = torch.empty((1, 128, 8, 128), dtype=torch.uint8, device="meta")
    with pytest.raises(RuntimeError, match="Unsupported layout_q"):
        invoke(grad, q, q, q, "INVALID")
