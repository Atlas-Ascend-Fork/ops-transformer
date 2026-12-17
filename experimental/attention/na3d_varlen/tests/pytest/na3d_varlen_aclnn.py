#!/usr/bin/python
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Na3dVarlen 的 aclnn 直调绑定（ctypes）。

不走 torch_npu 自定义算子注册，直接加载算子包里的 libcust_opapi.so：
    export NA3D_VARLEN_OPAPI=/path/to/vendors/custom_transformer/op_api/lib/libcust_opapi.so
未设置时按 $ASCEND_HOME_PATH/opp/vendors/ 下自动探测。
"""

import ctypes
import glob
import os
from ctypes import (
    POINTER,
    byref,
    c_bool,
    c_double,
    c_int32,
    c_int64,
    c_uint64,
    c_void_p,
)

import torch
import torch_npu  # noqa: F401  # 仅用于申请 NPU 显存与取 stream

OP_NAME = os.environ.get("NA3D_VARLEN_OP_NAME", "Na3dVarlen")
SYM_GET_WORKSPACE = "aclnn%sGetWorkspaceSize" % OP_NAME
SYM_RUN = "aclnn%s" % OP_NAME

_DTYPE_TO_ACL = {
    torch.float16: 1,
    torch.float32: 0,
    torch.bfloat16: 27,
}
ACL_FORMAT_ND = 2

_acl = None
_op = None


def _candidates():
    env = os.environ.get("NA3D_VARLEN_OPAPI")
    if env:
        return [env]
    roots = [
        os.environ.get("ASCEND_HOME_PATH", ""),
        "/usr/local/Ascend/ascend-toolkit/latest",
    ]
    out = []
    for root in roots:
        if not root:
            continue
        out.extend(
            glob.glob(
                os.path.join(
                    root, "opp", "vendors", "*", "op_api", "lib", "libcust_opapi.so"
                )
            )
        )
    return out


def _load():
    global _acl, _op
    if _op is not None:
        return
    libs = _candidates()
    if not libs:
        raise RuntimeError("找不到 libcust_opapi.so，请设置 NA3D_VARLEN_OPAPI")
    _acl = ctypes.CDLL(libs[0])
    _op = _acl
    if not hasattr(_acl, SYM_GET_WORKSPACE):
        raise RuntimeError("%s 中不存在符号 %s" % (libs[0], SYM_GET_WORKSPACE))

    _acl.aclCreateIntArray.restype = c_void_p
    _acl.aclCreateIntArray.argtypes = [POINTER(c_int64), c_uint64]
    _acl.aclCreateBoolArray.restype = c_void_p
    _acl.aclCreateBoolArray.argtypes = [POINTER(c_bool), c_uint64]

    # 关键：不显式声明 argtypes 时 ctypes 会按 32 位 int 传参，
    # 指针会被截断，调用直接挂死。
    _create = _acl.aclCreateTensor
    _create.restype = c_void_p
    _create.argtypes = [
        POINTER(c_int64),
        c_uint64,
        c_int32,  # view dims / num / dtype
        POINTER(c_int64),
        c_int64,
        c_int32,  # strides / offset / format
        POINTER(c_int64),
        c_uint64,
        c_void_p,  # storage dims / num / data
    ]
    _acl.aclDestroyTensor.argtypes = [c_void_p]
    _acl.aclDestroyIntArray.argtypes = [c_void_p]
    _acl.aclDestroyBoolArray.argtypes = [c_void_p]

    get_ws = getattr(_acl, SYM_GET_WORKSPACE)
    get_ws.restype = c_int32
    get_ws.argtypes = [
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_double,
        c_void_p,
        POINTER(c_uint64),
        POINTER(c_void_p),
    ]
    run = getattr(_acl, SYM_RUN)
    run.restype = c_int32
    run.argtypes = [c_void_p, c_uint64, c_void_p, c_void_p]


def _make_tensor(tensor):
    shape = list(tensor.shape)
    n = len(shape)
    dims = (c_int64 * n)(*shape)
    strides, step = [], 1
    for d in reversed(shape):
        strides.insert(0, step)
        step *= d
    strd = (c_int64 * n)(*strides)
    return _acl.aclCreateTensor(
        dims,
        n,
        _DTYPE_TO_ACL[tensor.dtype],
        strd,
        0,
        ACL_FORMAT_ND,
        dims,
        n,
        c_void_p(tensor.data_ptr()),
    )


def forward(
    q,
    k,
    v,
    sample_shapes,
    kernel_size=(3, 3, 3),
    is_causal=(True, False, False),
    scale=None,
):
    """执行一次 Na3dVarlen 前向，返回同 shape/dtype 的输出张量。"""
    _load()
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    out = torch.empty_like(q)
    if scale is None or scale <= 0:
        scale = float(q.shape[-1]) ** -0.5

    flat = [int(x) for s in sample_shapes for x in s]
    ss = (c_int64 * len(flat))(*flat)
    ks = (c_int64 * 3)(*[int(x) for x in kernel_size])
    ca = (c_bool * 3)(*[bool(x) for x in is_causal])
    acl_ss = _acl.aclCreateIntArray(ss, len(flat))
    acl_ks = _acl.aclCreateIntArray(ks, 3)
    acl_ca = _acl.aclCreateBoolArray(ca, 3)

    refs = [_make_tensor(t) for t in (q, k, v, out)]
    try:
        ws = c_uint64(0)
        ex = c_void_p(0)
        status = getattr(_acl, SYM_GET_WORKSPACE)(
            refs[0],
            refs[1],
            refs[2],
            acl_ss,
            acl_ks,
            acl_ca,
            c_double(scale),
            refs[3],
            byref(ws),
            byref(ex),
        )
        if status != 0:
            raise RuntimeError("%s failed, status=%d" % (SYM_GET_WORKSPACE, status))

        workspace = None
        if ws.value > 0:
            workspace = torch.empty(ws.value, dtype=torch.uint8, device=q.device)
            ptr = workspace.data_ptr()
        else:
            ptr = 0
        stream = torch_npu.npu.current_stream(q.device)
        status = getattr(_acl, SYM_RUN)(ptr, ws.value, ex, stream.npu_stream)
        if status != 0:
            raise RuntimeError("%s failed, status=%d" % (SYM_RUN, status))
        torch.npu.synchronize()
        del workspace
        return out
    finally:
        _acl.aclDestroyIntArray(acl_ss)
        _acl.aclDestroyIntArray(acl_ks)
        _acl.aclDestroyBoolArray(acl_ca)
        for t in refs:
            _acl.aclDestroyTensor(t)
