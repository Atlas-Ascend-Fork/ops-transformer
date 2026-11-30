#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""ATK executor for CompressorGrad (A2/A3, arch22).

The CPU branch reuses the pytest high-precision golden; the NPU branch calls
aclnnCompressorGrad through AclnnBaseApi.
"""

import ctypes
import os
import sys

import torch

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import OutputData
from atk.tasks.api_execute import register
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclTensor

_HERE = os.path.dirname(os.path.abspath(__file__))
_PYTEST = os.path.abspath(os.path.join(_HERE, "..", "..", "pytest"))
if _PYTEST not in sys.path:
    sys.path.insert(0, _PYTEST)

from compressor_grad_cpu_golden import compressor_grad_golden  # noqa: E402


SIGNATURE = (
    "aclnnStatus aclnnCompressorGradGetWorkspaceSize("
    "const aclTensor *x, const aclTensor *wkv, const aclTensor *wgate, "
    "const aclTensor *dCmpKv, const aclTensor *softmaxScore, const aclTensor *kv, "
    "const aclTensor *cuSeqlensOptional, const aclTensor *sequsedOptional, "
    "const aclTensor *startPosOptional, int64_t cmpRatio, int64_t coff, bool enableApe, "
    "const aclTensor *dXOut, const aclTensor *dWkvOut, const aclTensor *dWgateOut, "
    "const aclTensor *dApeOut, uint64_t *workspaceSize, aclOpExecutor **executor)"
)

_OPTIONAL_TENSORS = ("cu_seqlens", "seqused", "start_pos")


def prepare_inputs(args):
    """Empty tensors in the corpus mean absent optional inputs."""
    if args["x"].dim() == 3:
        args["cu_seqlens"] = None
    for name in _OPTIONAL_TENSORS:
        value = args.get(name)
        if value is not None and value.numel() == 0:
            args[name] = None
        elif value is not None and value.dim() == 0:
            args[name] = value.reshape(1)


def golden(args):
    d_x, d_wkv, d_wgate, d_ape = compressor_grad_golden(
        args["x"],
        args["wkv"],
        args["wgate"],
        args["d_cmp_kv"],
        args["softmax_score"],
        args["kv"],
        cu_seqlens=args["cu_seqlens"],
        seqused=args["seqused"],
        start_pos=args["start_pos"],
        cmp_ratio=int(args["cmp_ratio"]),
        coff=int(args["coff"]),
        device="cpu",
        compute_dtype=torch.float64,
    )
    return (
        d_x.to(args["x"].dtype),
        d_wkv.to(args["x"].dtype),
        d_wgate.to(args["x"].dtype),
        d_ape.float(),
    )


@register("executor_compressor_grad")
class CompressorGradApi(BaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        prepare_inputs(input_data.kwargs)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        return golden(input_data.kwargs)

    def get_cpp_func_signature_type(self):
        return SIGNATURE


def _output_info(args):
    x = args["x"]
    coff = int(args["coff"])
    head_dim = args["wkv"].shape[0] // coff
    return [
        OutputData(dtype=str(x.dtype), shape=list(x.shape), stride=list(x.stride())),
        OutputData(
            dtype=str(x.dtype),
            shape=list(args["wkv"].shape),
            stride=list(args["wkv"].stride()),
        ),
        OutputData(
            dtype=str(x.dtype),
            shape=list(args["wgate"].shape),
            stride=list(args["wgate"].stride()),
        ),
        OutputData(
            dtype="torch.float32",
            shape=[int(args["cmp_ratio"]), coff * head_dim],
            stride=None,
        ),
    ]


@register("aclnn_compressor_grad")
class CompressorGradAclnnApi(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        prepare_inputs(input_data.kwargs)
        if not self.task_result.output_info_list:
            self.task_result.output_info_list = _output_info(input_data.kwargs)
        input_args, output_packages = super().init_by_input_data(input_data)
        null_tensor = ctypes.cast(ctypes.c_void_p(None), ctypes.POINTER(AclTensor))
        for index, name in zip((6, 7, 8), _OPTIONAL_TENSORS):
            if input_data.kwargs.get(name) is None:
                input_args[index] = null_tensor
        return input_args, output_packages

    def get_cpp_func_signature_type(self):
        return SIGNATURE
