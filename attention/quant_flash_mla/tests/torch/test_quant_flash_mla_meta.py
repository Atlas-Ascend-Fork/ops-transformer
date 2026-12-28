# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check scale forwarding without loading an NPU extension."""

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch


@pytest.fixture(scope="module")
def mla():
    implementations = {}
    extension = Mock()

    class Builder:
        def __init__(self, name, **kwargs):
            self.name = name

        def _ensure_initialized(self):
            self.register_meta()

        def load(self, **kwargs):
            return extension

    def register(library, name, dispatch):
        return lambda fn: implementations.setdefault(name, fn)

    builder = SimpleNamespace(OpBuilder=Builder, get_as_library=lambda: None)
    source = Path(__file__).resolve().parents[2] / "torch_extension/quant_flash_mla.py"
    with (
        patch.dict(
            sys.modules,
            {
                "cann_ops_transformer.op_builder": builder,
                "torch_npu": SimpleNamespace(),
            },
        ),
        patch("torch.library.impl", register),
        patch("torch.library.register_fake", lambda name: register(None, name, "Meta")),
        patch("torch.library.register_kernel", lambda *args: lambda fn: fn),
        patch.object(torch.ops, "cann_ops_transformer", Mock()),
    ):
        runpy.run_path(str(source))
    return (
        implementations["quant_flash_mla"],
        implementations["cann_ops_transformer::quant_flash_mla"],
        extension.quant_flash_mla,
    )


@pytest.mark.parametrize("layout", ["BSH", "TND"])
@pytest.mark.parametrize("heads", [1, 8])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"softmax_scale": None},
        {"softmax_scale": 512**-0.5},
        {"softmax_scale": 0.25},
    ],
)
def test_int8_scale(mla, layout, heads, options):
    eager, meta, binding = mla
    q_shape = (1, 1, heads * 512) if layout == "BSH" else (1, heads, 512)
    q = torch.empty(q_shape, dtype=torch.int8, device="meta")
    scale = q.new_empty((heads,), dtype=torch.float32)
    lengths = q.new_empty((1,), dtype=torch.int32)
    args = (
        q,
        q.new_empty((1, 1, 16, 128, 32)),
        scale,
        scale[:1],
        lengths.view(1, 1),
        lengths,
        2,
    )
    kwargs = dict(
        layout_q=layout,
        layout_kv="PA_NZ",
        layout_out=layout,
        q_rope=q.new_empty(
            (1, 1, heads, 64) if layout == "BSH" else (1, heads, 64),
            dtype=torch.bfloat16,
        ),
        k_rope=q.new_empty((1, 1, 4, 128, 16), dtype=torch.bfloat16),
        metadata=lengths.new_empty((2, 4096)),
        cu_seqlens_q=lengths.new_empty((2,)) if layout == "TND" else None,
        **options,
    )
    out, _ = meta(*args, **kwargs)
    assert out.shape == q.shape
    binding.reset_mock()
    eager(*args, **kwargs)
    binding.assert_called_once()
    # The C++ binding receives softmax_scale immediately after head_dim_v.
    scale_arg = options.get("softmax_scale")
    expected = 512**-0.5 if scale_arg is None else scale_arg
    assert binding.call_args.args[14] == pytest.approx(expected)


@pytest.mark.parametrize("layout", ["BSND", "BNSD"])
def test_hif8_keeps_rope_in_head_dim(mla, layout):
    eager, _, binding = mla
    shape = (1, 1, 8, 576) if layout == "BSND" else (1, 8, 1, 576)
    q = torch.empty(shape, dtype=torch.uint8, device="meta")
    scale = q.new_empty((8,), dtype=torch.float32)
    lengths = q.new_empty((1,), dtype=torch.int32)
    binding.reset_mock()
    eager(
        q,
        q.new_empty((1, 1, 128, 576)),
        scale,
        scale[:1],
        lengths.view(1, 1),
        lengths,
        0,
        layout_q=layout,
        layout_out=layout,
        metadata=lengths.new_empty((2, 4096)),
    )
    binding.assert_called_once()
    assert binding.call_args.args[14] == pytest.approx(576**-0.5)
