# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise the DSL host checks before any kernel dispatch or storage conversion."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cannbotdsl")

from attention.mixed_quant_sparse_flash_mla.op_dsl.arch35 import (
    mixed_quant_sparse_flash_mla as mq35,
)
from attention.mixed_quant_sparse_flash_mla.op_dsl.arch92 import (
    mixed_quant_sparse_flash_mla as grouped,
    mixed_quant_sparse_flash_mla_checks as mq92,
)
from attention.quant_sparse_flash_mla.op_dsl import quant_sparse_flash_mla as qs92
from attention.sparse_flash_mla.op_dsl.arch35 import sparse_flash_mla_checks as s35
from attention.sparse_flash_mla.op_dsl.arch92 import sparse_flash_mla_checks as s92


def _check_pa(op, mode, name, kv):
    q = torch.empty((1, 1, 8, 512), dtype=torch.bfloat16, device="meta")
    table = torch.empty((1, 2), dtype=torch.int32, device=q.device)
    inputs = dict(q=q, layout_kv="PA_BBND", ori_kv=None, cmp_kv=None)
    inputs[name] = kv
    if op == "smla35":
        call = s35.SparseN64RawInputs(**inputs)
        s35.CommonChecker().check_single_para(call, 0)
    elif op == "smla92":
        side = name.removesuffix("_kv")
        inputs[side + "_block_table"] = table
        s92._check_cache(s92.SparseN64Call(**inputs), side, 1)
    elif op == "mqsmla35":
        mq35._validate_pa_side(kv, table, name=name, row_bytes=kv.shape[-1])
    elif op == "mqsmla92":
        call = mq92.MixedQuantRawInputs(
            **inputs,
            quant_mode=mode,
            layout_q="BSND",
            attention_out=q,
            softmax_lse=None,
        )
        mq92.CommonChecker().check_multi_para(call)
        mq92.MixedQuantVariantChecker().check_multi_para(call)
    elif op == "qsmla92":
        qs92._page_layout(kv, name)
    else:
        raise AssertionError(op)


@pytest.mark.parametrize(
    "op,mode,widths",
    [
        ("smla35", None, (512, 512)),
        ("smla92", None, (512, 512)),
        ("mqsmla35", 4, (544, 320)),
        ("mqsmla92", 1, (608, 608)),
        ("mqsmla92", 2, (584, 584)),
        ("mqsmla92", 4, (544, 320)),
        ("qsmla92", None, (512, 512)),
    ],
)
@pytest.mark.parametrize("name", ["ori_kv", "cmp_kv"])
@pytest.mark.parametrize(
    "case,axis",
    [
        ("small", None),
        ("padded", None),
        ("max", None),
        ("zero", 0),
        ("overflow", 0),
        ("row", 1),
        ("singleton", 2),
        ("inner", 3),
        ("high_bits", 3),
    ],
)
def test_pa_strides(op, mode, widths, name, case, axis):
    # Meta tensors preserve explicit strides without allocating a multi-GB page.
    dim = widths[0 if name == "ori_kv" else 1]
    is_smla = op.startswith("smla")
    limit = (1 << (32 if is_smla else 31)) - 1
    dtype = torch.bfloat16 if is_smla else torch.uint8
    strides = [8 * dim, dim, dim, 1]
    if axis is None:
        strides[0] = {"small": 1, "padded": 8 * dim + 1, "max": limit}[case]
    elif axis == 0:
        strides[0] = 0 if case == "zero" else limit + 1
    else:
        strides[axis] += (1 << 32) if case == "high_bits" else 1

    kv = torch.empty_strided((2, 8, 1, dim), strides, dtype=dtype, device="meta")
    if axis is None:
        _check_pa(op, mode, name, kv)
    else:
        with pytest.raises(
            (ValueError, RuntimeError), match=rf"{name}.*axis {axis}\b"
        ) as error:
            _check_pa(op, mode, name, kv)
        assert str(strides[axis]) in str(error.value)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float8_e4m3fn])
def test_grouped_pa_view_preserves_singleton_stride(dtype):
    # A same-shape view used to rewrite the invalid N2 stride before validation.
    kv = torch.empty_strided(
        (2, 8, 1, 584), (4672, 584, 585, 1), dtype=dtype, device="meta"
    )
    view = grouped._normalize_grouped_kv_view(kv)
    assert view.dtype == torch.uint8
    assert view.stride() == kv.stride()
    with pytest.raises(RuntimeError, match="ori_kv axis 2"):
        _check_pa("mqsmla92", 2, "ori_kv", view)


@pytest.mark.parametrize("arch", ["arch35", "arch92"])
@pytest.mark.parametrize("batch_stride", [4096, 4097])
def test_bsnd_batch_stride(arch, batch_stride):
    q = torch.empty((2, 1, 8, 512), dtype=torch.bfloat16, device="meta")
    kv = torch.empty_strided(
        (2, 8, 1, 512), (batch_stride, 512, 512, 1), dtype=q.dtype, device=q.device
    )

    def check():
        if arch == "arch35":
            s35.CommonChecker().check_single_para(s35.SparseN64RawInputs(q, kv), 0)
        else:
            s92._check_cache(s92.SparseN64Call(q, kv), "ori", 2)

    if batch_stride == 4096:
        check()
    else:
        with pytest.raises(ValueError, match="(O|o)ri_kv"):
            check()
