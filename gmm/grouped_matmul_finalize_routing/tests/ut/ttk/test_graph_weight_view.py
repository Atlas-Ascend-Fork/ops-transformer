# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import sys
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def graph_class(monkeypatch):
    def api(x, w, group_list, **kwargs):
        return w, kwargs.get("scale")

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            npu_grouped_matmul_finalize_routing=api,
            float4_e2m1fn_x2=296,
        ),
    )
    plugin = Path(__file__).resolve().parents[2] / "assets/gmmfr_e2e_golden.py"
    return run_path(str(plugin))["PreparedRoutingGraph"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.int8, torch.uint8])
@pytest.mark.parametrize("transposed", [False, True])
def test_weight_view_is_restored_without_copy(graph_class, dtype, transposed):
    base = torch.arange(24).reshape(2, 3, 4).to(dtype)
    weight = base.transpose(-1, -2) if transposed else base
    scale = torch.ones(2, 1, 4)
    model = graph_class(weight, scale)
    assert model.weight.is_contiguous()
    assert model.weight.data_ptr() == base.data_ptr()
    actual, actual_scale = model(torch.empty(0), torch.empty(0))
    torch.testing.assert_close(actual, weight)
    assert actual.stride() == weight.stride()
    assert actual_scale is scale


def test_unsupported_weight_slice_is_rejected(graph_class):
    weight = torch.arange(48).reshape(2, 4, 6)[..., ::2]
    with pytest.raises(ValueError, match="dense transposed weight"):
        graph_class(weight)


def test_packed_fp4_layout_is_restored_in_forward(graph_class):
    base = torch.arange(24, dtype=torch.uint8).reshape(2, 3, 4)
    scale = torch.arange(16).reshape(2, 2, 4, 1)
    model = graph_class(
        base.transpose(-1, -2), scale.transpose(-3, -2), w_dtype=296, x_dtype=292
    )
    # RoutingGraph reconstructs the mixed FP8/FP4 API views during tracing.
    actual, actual_scale = model(
        torch.empty(1, dtype=torch.float8_e4m3fn), torch.empty(0)
    )
    torch.testing.assert_close(actual, base.transpose(-1, -2))
    torch.testing.assert_close(actual_scale, scale.transpose(-3, -2))
