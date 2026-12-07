# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Entry validation: reject rank/dtype/axis-order mistakes before any device work.

These cases are metadata-only, so they run without an NPU.  They cover the
inputs that used to pass the numel views silently: one-byte bool/int8 scales,
a rank-2 ND weight, and NZ-ordered scales attached to an ND weight.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch


pytest.importorskip("cannbotdsl", reason="the entry imports op_dsl constants")

_OP_DIR = Path(__file__).resolve().parents[2]
_TORCH_EXTENSION = _OP_DIR / "torch_extension" / "attn_epilogue.py"

FP8 = torch.float8_e4m3fn
E8M0 = torch.float8_e8m0fnu
F, O_LORA, DIM, MX_DIVISOR = 4096, 1024, 5120, 64


def _load_entry():
    """Load the shipped adapter by path; the installed package is not required."""
    package_name = "attn_epilogue_validation_test"
    from torch.library import Library

    # The installed package registers the operator in its own namespace, so the
    # repository adapter is rebound to a private library instead of colliding.
    library = Library("attn_epilogue_validation_test", "DEF")
    try:
        from cann_ops_transformer import op_builder
    except ImportError:
        package = types.ModuleType("cann_ops_transformer")
        package.__path__ = []
        op_builder = types.ModuleType("cann_ops_transformer.op_builder")
        package.op_builder = op_builder
        sys.modules["cann_ops_transformer"] = package
        sys.modules["cann_ops_transformer.op_builder"] = op_builder

    original_get_as_library = getattr(op_builder, "get_as_library", None)
    op_builder.get_as_library = lambda: library

    system_package = types.ModuleType(package_name)
    system_package.__path__ = [str(_TORCH_EXTENSION.parent)]
    sys.modules[package_name] = system_package
    op_dsl_package = types.ModuleType(package_name + ".op_dsl")
    op_dsl_package.__path__ = [str(_OP_DIR / "op_dsl")]
    sys.modules[package_name + ".op_dsl"] = op_dsl_package
    spec = importlib.util.spec_from_file_location(
        package_name + ".attn_epilogue", _TORCH_EXTENSION
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if original_get_as_library is None:
            del op_builder.get_as_library
        else:
            op_builder.get_as_library = original_get_as_library
    return module


_ENTRY = _load_entry()


def _meta(shape, dtype):
    return torch.empty(shape, dtype=dtype, device="meta")


def _inputs(ng, nz):
    """Build one contract-conforming argument set for ``ng`` and layout ``nz``."""
    t = 17
    k2 = ng * O_LORA
    shapes = [
        ((t, ng * 8, 512), torch.bfloat16),
        ((ng, F, O_LORA) if nz else (ng, O_LORA, F), FP8),
        ((k2, DIM) if nz else (DIM, k2), FP8),
        (
            (ng, F // MX_DIVISOR, O_LORA, 2)
            if nz
            else (ng, O_LORA, F // MX_DIVISOR, 2),
            E8M0,
        ),
        ((k2 // MX_DIVISOR, DIM, 2) if nz else (DIM, k2 // MX_DIVISOR, 2), E8M0),
    ]
    return tuple(_meta(shape, dtype) for shape, dtype in shapes)


@pytest.mark.parametrize("ng,nz", [(8, False), (8, True), (2, True), (1, False)])
def test_contract_inputs_pass(ng, nz):
    """Documented ND/NZ layouts still pass and report their own layout."""
    t, ng_ret, first_nz, second_nz = _ENTRY._projection_shape(*_inputs(ng, nz))
    assert (t, ng_ret, first_nz, second_nz) == (17, ng, nz, nz)


def test_mixed_layout_passes():
    """One NZ weight with one ND weight is a legal combination."""
    x, woa, wob, dwa, dwb = _inputs(8, False)
    k2 = 8 * O_LORA
    woa = _meta((8, F, O_LORA), FP8)
    dwa = _meta((8, F // MX_DIVISOR, O_LORA, 2), E8M0)
    _, ng, first_nz, second_nz = _ENTRY._projection_shape(x, woa, wob, dwa, dwb)
    assert (ng, first_nz, second_nz) == (8, True, False)


@pytest.mark.parametrize("dtype", [torch.bool, torch.int8])
def test_reject_non_e8m0_woa_scale(dtype):
    """bool/int8 are one byte wide, so .view(uint8) used to accept them silently."""
    x, woa, wob, dwa, dwb = _inputs(8, False)
    bad = _meta((8, O_LORA, F // MX_DIVISOR, 2), dtype)
    with pytest.raises(TypeError, match="descale_woa must be float8_e8m0fnu"):
        _ENTRY._projection_shape(x, woa, wob, bad, dwb)


@pytest.mark.parametrize("dtype", [torch.bool, torch.int8])
def test_reject_non_e8m0_wob_scale(dtype):
    """The second projection's scale follows the same dtype contract."""
    x, woa, wob, dwa, dwb = _inputs(8, False)
    bad = _meta((DIM, 8 * O_LORA // MX_DIVISOR, 2), dtype)
    with pytest.raises(TypeError, match="descale_wob must be float8_e8m0fnu"):
        _ENTRY._projection_shape(x, woa, wob, dwa, bad)


def test_reject_rank2_woa_when_ng1():
    """A rank-2 [1024, 4096] weight satisfies the ND numel view but not the contract."""
    x, _, wob, dwa, dwb = _inputs(1, False)
    bad = _meta((O_LORA, F), FP8)
    with pytest.raises(ValueError, match="woa must be"):
        _ENTRY._projection_shape(x, bad, wob, dwa, dwb)


def test_reject_nz_axis_order_scale_for_nd_woa():
    """NZ-ordered scales fit the ND view shape but carry the wrong axis order."""
    x, woa, wob, dwa, dwb = _inputs(8, False)
    nz_order = _meta((8, F // MX_DIVISOR, O_LORA, 2), E8M0)
    with pytest.raises(ValueError, match="descale_woa must be"):
        _ENTRY._projection_shape(x, woa, wob, nz_order, dwb)


def test_reject_nz_axis_order_scale_for_nd_wob():
    """The second scale must also keep the axis order of its own weight layout."""
    x, woa, wob, dwa, dwb = _inputs(8, False)
    nz_order = _meta((8 * O_LORA // MX_DIVISOR, DIM, 2), E8M0)
    with pytest.raises(ValueError, match="descale_wob must be"):
        _ENTRY._projection_shape(x, woa, wob, dwa, nz_order)


def test_reject_non_fp8_weight_dtype():
    """Weights are quantized bytes; another dtype would silently misread them."""
    x, woa, wob, dwa, dwb = _inputs(8, False)
    with pytest.raises(TypeError, match="woa must be float8_e4m3fn"):
        _ENTRY._projection_shape(
            x, _meta((8, O_LORA, F), torch.bfloat16), wob, dwa, dwb
        )


def test_meta_entry_uses_same_checks():
    """FakeTensor tracing goes through the Meta kernel and must reject as well."""
    x, woa, wob, dwa, dwb = _inputs(8, False)
    out = _ENTRY._attn_epilogue_meta(x, woa, wob, dwa, dwb, None, None)
    assert tuple(out.shape) == (17, DIM) and out.dtype == torch.bfloat16
    bad = _meta((8, O_LORA, F // MX_DIVISOR, 2), torch.bool)
    with pytest.raises(TypeError, match="descale_woa must be float8_e8m0fnu"):
        _ENTRY._attn_epilogue_meta(x, woa, wob, bad, dwb, None, None)
