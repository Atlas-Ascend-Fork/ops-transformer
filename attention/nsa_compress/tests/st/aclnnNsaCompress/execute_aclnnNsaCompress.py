# ------------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ------------------------------------------------------------------------------------------------------------

"""ATK compression golden and explicit-output ABI from the supplied benchmark."""

import torch
from atk.tasks.api_execute import register
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.api_execute.base_api import BaseApi

_SIGNATURE = (
    "aclnnStatus aclnnNsaCompressGetWorkspaceSize("
    "const aclTensor *input, const aclTensor *weight, "
    "const aclIntArray *actSeqLenOptional, char *layoutOptional, "
    "int64_t compressBlockSize, int64_t compressStride, int64_t actSeqLenType, "
    "aclTensor *output, uint64_t *workspaceSize, aclOpExecutor **executor)"
)


@register("function_aclnn_nsa_compress")
class MethodTorchNsaCompressApi(BaseApi):
    def get_cpp_func_signature_type(self):
        return _SIGNATURE

    @torch.no_grad()
    def __call__(self, input_data, with_output=False):
        source = input_data.kwargs["input"]
        weight = input_data.kwargs["weight"]
        act_seq_lens = input_data.kwargs["act_seq_len"]
        output = input_data.kwargs["output"]
        block = input_data.kwargs["compress_block_size"]
        stride = input_data.kwargs["compress_stride"]
        if input_data.kwargs["act_seq_len_type"] != 0:
            raise ValueError("Only cumulative sequence lengths (type 0) are supported")

        # Preserve the supplied reference's FP32 product/reduction and final cast.
        dtype = source.dtype
        source = source.float()
        weight = weight.unsqueeze(-1).expand(-1, -1, source.shape[2]).float()
        output = output.float()
        token_idx = 0
        for sample_id, seq_len in enumerate(act_seq_lens):
            offset = 0 if sample_id == 0 else act_seq_lens[sample_id - 1]
            seq_len -= offset
            if seq_len < block:
                continue
            for start in range(0, seq_len, stride):
                if start + block > seq_len:
                    break
                start_in_all_samples = start + offset
                output[token_idx] = torch.sum(
                    source[start_in_all_samples : start_in_all_samples + block]
                    * weight,
                    dim=0,
                )
                token_idx += 1
        if token_idx != output.shape[0]:
            raise ValueError(
                "The output shape must equal the sum of complete batch windows"
            )
        return output.to(dtype)


@register("pyaclnn_aclnn_nsa_compress")
class AclnnFunctionApi(AclnnBaseApi):
    def get_cpp_func_signature_type(self):
        return _SIGNATURE

    def init_by_input_data(self, input_data):
        input_args, output_packages = super().init_by_input_data(input_data)
        if len(input_args) != 9 or len(output_packages) != 1:
            raise ValueError("Expected eight explicit ABI arguments and one ATK output")
        # output is already the eighth ABI argument; ATK appends a duplicate.
        input_args.pop()
        output_packages[:] = [input_args[7]]
        return input_args, output_packages
