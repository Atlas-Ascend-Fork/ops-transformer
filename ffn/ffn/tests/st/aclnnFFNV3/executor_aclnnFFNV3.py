# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""FFNV3: CPU single reference and pyaclnn execution for Atlas A2."""

import ctypes

import torch
import torch.nn.functional as F
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclTensor


SIGNATURE = (
    "aclnnStatus aclnnFFNV3GetWorkspaceSize("
    "const aclTensor *x, const aclTensor *weight1, const aclTensor *weight2, "
    "const aclTensor *expertTokensOptional, const aclTensor *bias1Optional, const aclTensor *bias2Optional, "
    "const aclTensor *scaleOptional, const aclTensor *offsetOptional, "
    "const aclTensor *deqScale1Optional, const aclTensor *deqScale2Optional, "
    "const aclTensor *antiquantScale1Optional, const aclTensor *antiquantScale2Optional, "
    "const aclTensor *antiquantOffset1Optional, const aclTensor *antiquantOffset2Optional, "
    "const char *activation, int64_t innerPrecise, bool tokensIndexFlag, "
    "const aclTensor *y, uint64_t *workspaceSize, aclOpExecutor **executor)"
)


def _prepare_inputs(args):
    # Zero-length tensors keep absent optional arguments in their ABI slots.
    for name, value in args.items():
        if name.endswith("Optional") and value is not None and value.numel() == 0:
            args[name] = None

    tokens = args["expertTokensOptional"]
    if tokens is not None:
        # Split flattened tokens deterministically on both nodes, including empty experts when M < E.
        x = args["x"]
        rows = x.numel() // x.shape[-1]
        experts = tokens.numel()
        ends = torch.arange(experts + 1, dtype=torch.int64) * rows // experts
        tokens.copy_(ends[1:] if args["tokensIndexFlag"] else ends.diff())


def _activate(x, activation):
    if activation == "fastgelu":
        return x * torch.sigmoid(1.702 * x)
    if activation in ("geglu", "reglu", "swiglu"):
        value, gate = x.chunk(2, dim=-1)
        fn = {"geglu": F.gelu, "reglu": F.relu, "swiglu": F.silu}[activation]
        return fn(gate) * value
    return {"gelu": F.gelu, "relu": F.relu, "silu": F.silu}[activation](x)


def _ffn(x, args, expert=None):
    def param(name):
        tensor = args[name]
        return tensor if expert is None or tensor is None else tensor[expert]

    def linear(data, layer):
        weight = param(f"weight{layer}").float()
        if args["antiquantScale1Optional"] is not None:
            shift = param(f"antiquantOffset{layer}Optional").float()
            scale = param(f"antiquantScale{layer}Optional").float()
            weight = ((weight + shift) * scale).to(x.dtype).float()
        result = data @ weight
        bias = param(f"bias{layer}Optional")
        if bias is not None:
            result = result + bias.float()
        if x.dtype == torch.int8:
            result = result * param(f"deqScale{layer}Optional").float()
        return result

    hidden = linear(x.float(), 1)
    if x.dtype == torch.float16 and args["innerPrecise"] == 1:
        hidden = hidden.half().float()
    hidden = _activate(hidden, args["activation"])
    if x.dtype == torch.int8:
        hidden = (
            (hidden * param("scaleOptional") + param("offsetOptional"))
            .round()
            .clamp(-128, 127)
        )
        return linear(hidden, 2).half()
    return linear(hidden.to(x.dtype).float(), 2).to(x.dtype)


@register("ffnv3_cpu")
class FFNV3Reference(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        args = input_data.kwargs
        _prepare_inputs(args)
        x = args["x"]
        tokens = args["expertTokensOptional"]
        if tokens is None:
            return _ffn(x, args)
        if args["tokensIndexFlag"]:
            tokens = tokens.diff(prepend=tokens.new_zeros(1))
        chunks = x.reshape(-1, x.shape[-1]).split(tokens.tolist())
        outputs = [_ffn(chunk, args, i) for i, chunk in enumerate(chunks)]
        return torch.cat(outputs).reshape(x.shape)


@register("ffnv3_pyaclnn")
class FFNV3AclnnApi(AclnnBaseApi):
    def get_cpp_func_signature_type(self):
        return SIGNATURE

    def init_by_input_data(self, input_data: InputDataset):
        args = input_data.kwargs
        _prepare_inputs(args)
        inputs, outputs = super().init_by_input_data(input_data)
        for index, value in enumerate(args.values()):
            if value is None:
                inputs[index] = ctypes.POINTER(AclTensor)()
        return inputs, outputs
