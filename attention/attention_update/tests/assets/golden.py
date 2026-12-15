#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""
attention_update golden
"""

__golden__ = {
    "kernel": {"attention_update": "attention_update_golden"},
    "aclnn": {"aclnnAttentionUpdate": "aclnn_attention_update_golden"},
    "e2e": {"torch_npu.npu_attention_update": "torch_attention_update_golden"},
}


def _to_torch_tensor(x):
    import torch

    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    from ttk.utilities import numpy_to_torch_tensor

    return numpy_to_torch_tensor(x)


def _to_numpy_tensor(x):
    if x is None:
        return None
    from ttk.utilities import torch_to_numpy_tensor

    return torch_to_numpy_tensor(x)


def _compute_attention_update(lse, go, *, update_type=0):
    """Shared reference computation for kernel, aclnn, and e2e golden functions."""
    import torch

    torch.set_printoptions(threshold=torch.inf)

    all_lse = [_to_torch_tensor(x_lse) for x_lse in lse]
    all_local_out = []
    out_dtype = None

    for x_out in go:
        local_out = _to_torch_tensor(x_out)
        if out_dtype is None:
            out_dtype = local_out.dtype
        if local_out.dtype in (torch.float16, torch.bfloat16):
            local_out = local_out.to(torch.float32)
        all_local_out.append(local_out)

    if (
        len(all_lse) == 1
        and len(all_local_out) == 1
        and all_lse[0].ndim == 2
        and all_local_out[0].ndim == 3
    ):
        all_lse = all_lse[0]
        all_out = all_local_out[0]
    else:
        all_lse = torch.stack(all_lse)
        all_out = torch.stack(all_local_out)

    sp = all_out.shape[0]
    hd = all_out.shape[-1]
    total_length = all_out.shape[1]

    lse_max, _ = torch.max(all_lse, dim=0)
    lse_max_expand = lse_max.unsqueeze(0)
    lse_sub = all_lse - lse_max_expand
    lse_sub_exp = torch.exp(lse_sub)
    lse_sub_exp_sum = torch.sum(lse_sub_exp, dim=0)
    lse_out = lse_max + torch.log(lse_sub_exp_sum)

    lse_out_expand = lse_out.unsqueeze(0)
    lse_out_expand = all_lse - lse_out_expand

    lse_out_expand = lse_out_expand.unsqueeze(2)
    lse_out_expand = lse_out_expand.expand(sp, total_length, hd)
    lse_out_expand = torch.exp(lse_out_expand)

    prod_per_sp = all_out * lse_out_expand
    all_out = torch.sum(prod_per_sp, dim=0)

    if update_type == 0:
        lse_out = torch.ones(0)
    if out_dtype in (torch.float16, torch.bfloat16):
        all_out = all_out.to(out_dtype)

    return all_out, lse_out


def attention_update_golden(lse, go, *, update_type=0, **kwargs):
    """
    Golden function for attention_update (kernel).
    All the parameters (names and order) follow @attention_update_def.cpp without outputs.
    lse / go are TensorList (ParamType=DYNAMIC) inputs: nested sequences of numpy.ndarray.
    update_type / sp are attributes.

    Args:
        lse: TensorList of lse numpy.ndarray, shape (total_length,), float32
        go: TensorList of localOut numpy.ndarray, shape (total_length, hd), float32/float16/bfloat16
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name, sp

    Returns:
        (output, lse_m)
    """
    all_out, lse_out = _compute_attention_update(lse, go, update_type=update_type)
    return _to_numpy_tensor(all_out), _to_numpy_tensor(lse_out)


def aclnn_attention_update_golden(
    lse, localOut, updateType=0, out=None, lseOut=None, **kwargs
):
    """
    Golden function for aclnnAttentionUpdate.
    Parameters follow aclnnAttentionUpdateGetWorkspaceSize (excluding workspaceSize and executor).
    """
    import torch

    all_out, lse_out = _compute_attention_update(lse, localOut, update_type=updateType)
    if updateType == 0 and lseOut is None:
        lse_out = None

    use_torch = bool(
        kwargs.get(
            "use_torch",
            (len(localOut) > 0 and isinstance(localOut[0], torch.Tensor))
            or isinstance(out, torch.Tensor),
        )
    )
    if use_torch:
        return all_out, lse_out
    return _to_numpy_tensor(all_out), _to_numpy_tensor(lse_out)


def torch_attention_update_golden(lse, local_out, update_type=0, **kwargs):
    """
    Golden function for torch_npu.npu_attention_update (e2e).
    Parameters follow torch_npu.npu_attention_update(lse, local_out, update_type).
    """
    return _compute_attention_update(lse, local_out, update_type=update_type)
