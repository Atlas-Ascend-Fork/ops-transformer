# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Arch92 descriptor and Python entry checks. No device allocation is required."""

from pathlib import Path
from runpy import run_path
from unittest.mock import Mock

import pytest
import torch


_DSL = Path(__file__).resolve().parents[2] / "op_dsl" / "arch92"
_CHECKS = run_path(str(_DSL / "sparse_flash_mla_checks.py"))
_INT32_MAX = (1 << 31) - 1


def _inputs(device="meta"):
    return dict(
        q=torch.empty(1, 2, 4, 512, dtype=torch.bfloat16, device=device),
        ori_kv=torch.empty(1, 3, 1, 512, dtype=torch.bfloat16, device=device),
        sinks=torch.empty(4, device=device, dtype=torch.float32),
        metadata=torch.empty(2048, dtype=torch.int32, device=device),
    )


@pytest.mark.parametrize(
    "layout,pages,rows,strides,valid",
    [
        ("BSND", 1, 3, (1536, 512, 512, 1), True),
        ("BSND", 1, 3, (2048, 512, 512, 1), False),
        ("BSND", 1, 3, (1536, 1, 512, 3), False),
        ("PA_BBND", 2, 1, (544, 512, 1, 1), True),
        ("PA_BBND", 2, 1, (544, 1, 512, 1), False),
        ("PA_BBND", 2, 3, (1600, 512, 0, 1), True),
        ("PA_BBND", 1, 3, (0, 512, 512, 1), True),
        ("PA_BBND", 2, 3, (1024, 512, 512, 1), False),
        ("PA_BBND", 2, 3, (3072, 512, 512, 2), False),
        ("PA_BBND", 2, 1024, (524288, 512, 512, 1), True),
        ("PA_BBND", 2, 1025, (524800, 512, 512, 1), False),
    ],
)
@pytest.mark.parametrize("side", ["ori", "cmp"])
def test_cache_strides(layout, pages, rows, strides, valid, side):
    args = _inputs()
    args["layout_kv"] = layout
    if layout == "PA_BBND":
        for name in ("ori", "cmp"):
            args[name + "_kv"] = args["ori_kv"]
            args[name + "_block_table"] = torch.empty(
                1, 2, dtype=torch.int32, device="meta"
            )
            args["seqused_" + name + "_kv"] = torch.empty(
                1, dtype=torch.int32, device="meta"
            )
    name = side + "_kv"
    storage = torch.empty(2 * 1025 * 512, device="meta", dtype=args["q"].dtype)
    args[name] = storage.as_strided((pages, rows, 1, 512), strides)
    call = _CHECKS["SparseN64Call"](**args)
    if valid:
        _CHECKS["check_tiling"](call, (64, 64))
    else:
        with pytest.raises(_CHECKS["TilingError"], match=name):
            _CHECKS["check_tiling"](call, (64, 64))


@pytest.mark.parametrize("field", ["sinks", "metadata", "core_counts"])
def test_invalid_descriptor(field):
    args = _inputs()
    if field == "sinks":
        args[field] = None
    if field == "metadata":
        args[field] = args[field][:1024]
    counts = (64, 0) if field == "core_counts" else (64, 64)
    with pytest.raises(_CHECKS["TilingError"], match=field):
        _CHECKS["check_tiling"](_CHECKS["SparseN64Call"](**args), counts)


@pytest.fixture(scope="module")
def entry():
    pytest.importorskip("cannbotdsl")
    return run_path(str(_DSL / "sparse_flash_mla.py"))["sparse_flash_mla"]


@pytest.mark.parametrize("side", ["ori_win_left", "ori_win_right"])
@pytest.mark.parametrize(
    "value", [-2, -1, 0, _INT32_MAX, 1 << 31, 1 << 40, (1 << 63) - 1, 1 << 63]
)
def test_window_bounds(entry, monkeypatch, side, value):
    args = _inputs()
    args.update(ori_mask_mode=4, _core_counts=(64, 64))
    args[side] = value
    dispatch = Mock()
    monkeypatch.setitem(entry.__globals__, "_run_n64", dispatch)
    if value < -1 or value >= 1 << 63:
        with pytest.raises(ValueError, match=side):
            entry(**args)
        dispatch.assert_not_called()
    else:
        entry(**args)
        assert getattr(dispatch.call_args.args[0], side) == min(value, _INT32_MAX)


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_missing_sinks(entry, device):
    with pytest.raises(ValueError, match="sinks"):
        entry(**dict(_inputs(device), sinks=None), _core_counts=(64, 64))


@pytest.mark.parametrize("failure", [None, OSError("logger unavailable")])
def test_npu_diagnostic_preserves_error(entry, monkeypatch, failure):
    scope = entry.__globals__
    query = Mock(spec=torch.Tensor)
    query.device.type = "npu"
    error = scope["checks"].TilingError("sinks", "missing")
    emit = Mock(side_effect=failure)
    monkeypatch.setattr(
        scope["cbd"].log, "error_for_invalid_argument_with_reason", emit
    )
    with pytest.raises(ValueError, match="sinks") as exc:
        scope["_report_tiling_error"](query, error)
    assert exc.value is error
    emit.assert_called_once_with("SparseFlashMla", "sinks", "missing")
