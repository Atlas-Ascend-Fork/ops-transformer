# ------------------------------------------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2012-2023. All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ------------------------------------------------------------------------------------------------------------
"""Adapt the supplied V1 benchmark to the V2 ABI with sinks omitted.

The original registered CPU/NPU pair retains its mathematics and cache handling.
V2 adds a null sinks input and an empty FP32 dSinks output. Non-null sinks need a
sink-aware golden and are deliberately rejected by this adapter.
"""

import ctypes
import importlib.util
import sys
from pathlib import Path

import torch
from atk.tasks.api_execute import ApiExecuteFactory, register
from atk.tasks.backends.lib_interface.acl_wrapper import AclTensor


def _original_executors():
    """Reuse main registrations, loading the adjacent V1 plugin only if needed."""
    cpu_key = "execute_aclnnSparseFlashAttentionGrad"
    npu_key = "pyaclnn_execute_aclnnSparseFlashAttentionGrad"
    try:
        return (
            ApiExecuteFactory.get_executor(cpu_key),
            ApiExecuteFactory.get_executor(npu_key),
        )
    except KeyError:
        module_name = "_atk_sparse_flash_attention_grad_v1_benchmark"
        if module_name not in sys.modules:
            path = (
                Path(__file__).resolve().parent.parent
                / "aclnnSparseFlashAttentionGrad"
                / "execute_aclnnSparseFlashAttentionGrad.py"
            )
            spec = importlib.util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load the V1 benchmark from {path}") from None
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(module_name, None)
                raise
        return (
            ApiExecuteFactory.get_executor(cpu_key),
            ApiExecuteFactory.get_executor(npu_key),
        )


_OriginalCpu, _OriginalNpu = _original_executors()

_V2_SIGNATURE = (
    "aclnnStatus aclnnSparseFlashAttentionGradV2GetWorkspaceSize("
    "const aclTensor *query, const aclTensor *key, const aclTensor *value, "
    "const aclTensor *sparseIndices, const aclTensor *dOut, const aclTensor *out, "
    "const aclTensor *softmaxMax, const aclTensor *softmaxSum, "
    "const aclTensor *sinks, const aclTensor *actualSeqLengthsQueryOptional, "
    "const aclTensor *actualSeqLengthsKvOptional, const aclTensor *queryRopeOptional, "
    "const aclTensor *keyRopeOptional, double scaleValue, int64_t sparseBlockSize, "
    "char *layoutOptional, int64_t sparseMode, int64_t preTokens, int64_t nextTokens, "
    "bool deterministic, const aclTensor *dQueryOut, const aclTensor *dKeyOut, "
    "const aclTensor *dValueOut, const aclTensor *dQueryRopeOutOptional, "
    "const aclTensor *dKeyRopeOutOptional, const aclTensor *dSinksOptional, "
    "uint64_t *workspaceSize, aclOpExecutor **executor)"
)


@register("execute_aclnnSparseFlashAttentionGradV2")
class AclnnSparseFlashAttentionGradV2(_OriginalCpu):
    def __call__(self, input_data, with_output=False):
        if input_data.kwargs["sinks"] is not None:
            raise ValueError("The V2 benchmark adapter requires sinks=None")
        gradients = super().__call__(input_data, with_output=with_output)
        return (*gradients, torch.empty(0, dtype=torch.float32, device="cpu"))

    def get_cpp_func_signature_type(self):
        return _V2_SIGNATURE


@register("pyaclnn_execute_aclnnSparseFlashAttentionGradV2")
class PyaclnnSparseFlashAttentionGradV2Api(_OriginalNpu):
    def init_by_input_data(self, input_data):
        if input_data.kwargs["sinks"] is not None:
            raise ValueError("The V2 benchmark adapter requires sinks=None")
        input_args, output_packages = super().init_by_input_data(input_data)
        # ATK converts None to void*. Preserve the aclTensor* null pointer type
        # required by the native signature and ATK's ABI validation.
        input_args[8] = ctypes.POINTER(AclTensor)()
        return input_args, output_packages

    def get_cpp_func_signature_type(self):
        return _V2_SIGNATURE
