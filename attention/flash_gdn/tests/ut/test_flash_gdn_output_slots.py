# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Full 14-slot and simplified 3-slot contracts using real dispatcher Meta calls."""

import importlib

import pytest
import torch


SLOTS = (
    "out",
    "final_state",
    "chunk_states",
    "Akk",
    "Aqk",
    "w",
    "u",
    "v_new",
    "g_cumsum",
    "q_norm",
    "q_rstd",
    "k_norm",
    "k_rstd",
    "beta_activated",
)


@pytest.mark.parametrize("layout", ["BNSD", "BSND", "TND"])
@pytest.mark.parametrize(
    "inference,disable_recompute,norm,sigmoid,requires_grad,return_states",
    [
        (True, True, True, True, False, False),
        (True, False, False, False, True, True),
        (False, True, False, False, False, False),
        (False, True, True, True, True, True),
        (False, False, True, False, True, False),
        (False, False, False, True, False, True),
    ],
)
def test_public_output_slots(
    layout, inference, disable_recompute, norm, sigmoid, requires_grad, return_states
):
    binding = importlib.import_module("attention.flash_gdn.torch_extension.flash_gdn")
    entry = importlib.import_module("attention.flash_gdn.op_dsl.flash_gdn")
    length, nq, nv, dim = 65, 2, 4, 128
    shape = (
        (length, nq, dim)
        if layout == "TND"
        else ((1, nq, length, dim) if layout == "BNSD" else (1, length, nq, dim))
    )
    vshape = (
        (length, nv, dim)
        if layout == "TND"
        else ((1, nv, length, dim) if layout == "BNSD" else (1, length, nv, dim))
    )
    scalar = (length, nv) if layout == "TND" else (1, length, nv)
    q = torch.empty(shape, dtype=torch.bfloat16, device="meta")
    q.requires_grad_(requires_grad)
    v = torch.empty(vshape, dtype=torch.bfloat16, device="meta")
    gate = torch.empty(scalar, dtype=torch.float32, device="meta")
    md = torch.empty(1000, dtype=torch.int32, device="meta")
    lengths = (
        {"cu_seqlens": torch.empty(2, dtype=torch.int32, device="meta")}
        if layout == "TND"
        else {}
    )
    inputs = (q, q, v, gate, gate, md)
    options = dict(
        layout=layout,
        disable_recompute=disable_recompute,
        use_qk_l2norm_in_kernel=norm,
        use_beta_sigmoid_in_kernel=sigmoid,
        output_final_state=True,
        return_intermediate_states=return_states,
        **lengths,
    )
    with torch.inference_mode(inference), torch.no_grad():
        direct = entry.flash_gdn_fwd(*inputs, **options)
        full = binding.flash_gdn_fwd(*inputs, **options)
        short = binding.flash_gdn(*inputs, **options)
    assert len(binding.flash_gdn_fwd._schema.returns) == len(full) == len(direct) == 14
    assert len(binding.flash_gdn._schema.returns) == len(short) == 3
    training = not inference
    cache = training and disable_recompute
    save_chunks = return_states  # All three calls above run under no_grad.
    enabled = (
        True,
        True,
        save_chunks,
        training,
        cache,
        cache,
        cache,
        cache,
        cache,
        training and norm,
        training and norm,
        training and norm,
        training and norm,
        training and sigmoid,
    )
    token_shape = (nv, length, dim) if layout == "TND" else (1, nv, length, dim)
    scalar_shape = token_shape[:-1]
    rstd = (nq, length) if layout == "TND" else (1, nq, length)
    chunks = (3, nv, dim, dim) if layout == "TND" else (1, 2, nv, dim, dim)
    shapes = (
        (length, nv, dim) if layout == "TND" else (1, length, nv, dim),
        (1, nv, dim, dim),
        chunks,
        scalar_shape + (64,),
        scalar_shape + (64,),
        token_shape,
        token_shape,
        token_shape,
        scalar_shape,
        shape,
        rstd,
        shape,
        rstd,
        scalar_shape,
    )
    for i, (value, other, on, expected_shape) in enumerate(
        zip(full, direct, enabled, shapes)
    ):
        assert (value is not None) == (other is not None) == on, SLOTS[i]
        if on:
            dtype = torch.float32 if i in (1, 8, 10, 12, 13) else torch.bfloat16
            assert value.shape == other.shape == expected_shape, SLOTS[i]
            assert value.dtype == other.dtype == dtype, SLOTS[i]
    for value, other in zip(short, full[:3]):
        assert (value is None) == (other is None)
        if value is not None:
            assert value.shape == other.shape and value.dtype == other.dtype
