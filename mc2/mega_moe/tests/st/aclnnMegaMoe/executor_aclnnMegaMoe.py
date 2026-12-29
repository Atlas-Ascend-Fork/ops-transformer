# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""MegaMoe A2/A3: native ACLNN target and independent distributed FFN references."""

import ctypes

import torch
import torch.distributed as dist
import torch_npu
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import (
    AclTensor,
    AclTensorList,
    AclTensorStruct,
    AclFloatArray,
    AclDataType,
    AclFormat,
    nnopbase,
)


DEFAULT_ACTIVATION_QUANT_TYPE = 0

SIGNATURE = (
    "aclnnStatus aclnnMegaMoeGetWorkspaceSize("
    "const aclTensor* context, const aclTensor* x, const aclTensor* topkIds, const aclTensor* topkWeights, "
    "const aclTensorList* weight1, const aclTensorList* weight2, "
    "const aclTensorList* weightScales1Optional, const aclTensorList* weightScales2Optional, "
    "const aclTensorList* bias1Optional, const aclTensorList* bias2Optional, "
    "const aclTensor* xActiveMaskOptional, const aclTensor* scalesOptional, "
    "const aclTensorList* sharedWeight1Optional, const aclTensorList* sharedWeight2Optional, "
    "const aclTensorList* sharedWeightScales1Optional, const aclTensorList* sharedWeightScales2Optional, "
    "const aclTensorList* sharedBias1Optional, const aclTensorList* sharedBias2Optional, "
    "const aclTensor* maskBufferOptional, int64_t moeExpertNum, int64_t epWorldSize, "
    "int64_t cclBufferSize, int64_t maxRecvTokenNum, int64_t dispatchQuantMode, "
    "int64_t dispatchQuantOutDtype, int64_t sharedExpertQuantOutDtype, int64_t combineQuantMode, "
    "const char* commAlg, int64_t numMaxTokensPerRank, const char* activation, "
    "const aclFloatArray* activationParams, int64_t topoType, int64_t rankNumPerServer, "
    "int64_t topkWeightsType, int64_t combineCommMode, int64_t activationQuantType, "
    "int64_t sharedActivationQuantType, aclTensor* yOut, aclTensor* expertTokenNumsOut, "
    "uint64_t* workspaceSize, aclOpExecutor** executor)"
)


def rank_inputs(kwargs, result):
    values = dict(kwargs)
    int4 = values.pop("packed_int4")
    rank, case_id = result.dist_task_info.rank, int(result.case_config.id)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(20261119 + case_id * 1000003 + rank * 1009)
    x, ids = values["x"], values["topkIds"]
    experts = values["moeExpertNum"]
    order = torch.randperm(x.shape[1], generator=generator)
    values["x"] = x.index_select(1, order.to(x.device))
    permutation = torch.randperm(experts, generator=generator)
    rows = torch.randperm(x.shape[0], generator=generator)
    slots = torch.arange(ids.numel()).reshape(ids.shape) % experts
    values["topkIds"] = permutation[slots][rows].to(device=x.device, dtype=torch.int32)
    # Ranks share the ATK input. Shuffle each layer's input channels so that
    # global experts have distinct weights while output-channel scales stay aligned.
    for name in ("weight1", "weight2"):
        weight = values[name]
        channels = torch.randperm(weight.size(1), generator=generator, device="cpu")
        values[name] = weight.index_select(1, channels.to(weight.device))
    return values, int4


def packed_scale(scale):
    return (
        scale.float().contiguous().view(torch.int32).to(torch.int64).view(torch.uint64)
    )


def quantize(x):
    values = x.float()
    scale = values.abs().amax(dim=-1, keepdim=True) / 127
    codes = torch.round(values / torch.where(scale == 0, torch.ones_like(scale), scale))
    return codes.clamp(-127, 127).to(torch.int8), scale


def quant_mm(x, weight, scale, int4, cpu):
    q, token_scale = quantize(x)
    if cpu:
        return (q.int() @ weight.int()).float() * scale.float() * token_scale
    if int4:
        # INT4's two fixpipe results are rounded independently before reconstruction.
        high = torch.div(q.int(), 16, rounding_mode="floor").to(torch.int8)
        low = (q.int() - high.int() * 16 - 8).to(torch.int8)
        hi = torch_npu.npu_quant_matmul(
            high, weight, packed_scale(scale), output_dtype=torch.float16
        )
        lo = torch_npu.npu_quant_matmul(
            low, weight, packed_scale(scale), output_dtype=torch.float16
        )
        bias = (weight.float() * scale.float()).sum(dim=0) * 8
        return (hi.float() * 16 + lo.float() + bias) * token_scale
    product = torch_npu.npu_quant_matmul(
        q, weight, packed_scale(scale), output_dtype=torch.float16
    )
    return product.float() * token_scale


def expert_ffn(x, w1, w2, s1, s2, quant, int4, cpu):
    if quant:
        projected = quant_mm(x, w1, s1, int4, cpu)
        gate, up = projected.chunk(2, dim=-1)
        activated = torch.nn.functional.silu(gate) * up
        output = quant_mm(activated, w2, s2, int4, cpu)
    else:
        projected = x.float() @ w1.float() if cpu else x @ w1
        gate, up = projected.float().chunk(2, dim=-1)
        activated = torch.nn.functional.silu(gate) * up
        output = activated @ w2.float() if cpu else activated.to(x.dtype) @ w2
    return output if cpu else output.to(x.dtype)


def reference(values, int4, result, cpu):
    world, rank = result.dist_task_info.world_size, result.dist_task_info.rank
    gathered = []
    for name in ("x", "topkIds", "topkWeights"):
        parts = [torch.empty_like(values[name]) for _ in range(world)]
        dist.all_gather(parts, values[name].contiguous())
        gathered.append(torch.cat(parts))
    x, ids, gates = gathered
    local_experts = values["weight1"].shape[0]
    contribution = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    counts = torch.zeros(local_experts, dtype=torch.int32, device=x.device)
    quant = values["dispatchQuantMode"] == 2
    for expert in range(local_experts):
        token, slot = torch.where(ids == rank * local_experts + expert)
        counts[expert] = token.numel()
        if token.numel() == 0:
            continue
        output = expert_ffn(
            x[token],
            values["weight1"][expert],
            values["weight2"][expert],
            values["weightScales1Optional"][expert] if quant else None,
            values["weightScales2Optional"][expert] if quant else None,
            quant,
            int4,
            cpu,
        )
        contribution.index_add_(
            0, token, output.float() * gates[token, slot].float()[:, None]
        )
    dist.all_reduce(contribution)
    bs = values["x"].shape[0]
    output = contribution[rank * bs : (rank + 1) * bs]
    return [output if cpu else output.to(values["x"].dtype), counts]


@register("mega_moe_reference")
class Reference(BaseApi):
    def get_cpp_func_signature_type(self):
        return SIGNATURE

    def __call__(self, input_data, with_output=False):
        values, int4 = rank_inputs(input_data.kwargs, self.task_result)
        return reference(values, int4, self.task_result, self.name == "cpu")


@register("mega_moe_aclnn")
class AclnnExecutor(AclnnBaseApi):
    def get_cpp_func_signature_type(self):
        return SIGNATURE

    def tensor(self, value, int4=False, fmt=AclFormat.ACL_FORMAT_ND):
        if int4:
            # Match the installed C++ MegaMoeWeightList descriptor for packed NZ INT32.
            # ATK's create_int4_acl_tensor instead expects unpacked INT8 codes.
            shape = list(value.shape)
            shape[-1] *= 8
            strides = [1] * len(shape)
            for index in range(len(shape) - 2, -1, -1):
                strides[index] = strides[index + 1] * shape[index + 1]
            dims = (ctypes.c_int64 * len(shape))(*shape)
            stride_data = (ctypes.c_int64 * len(shape))(*strides)
            pointer = ctypes.POINTER(ctypes.c_int64)
            create = nnopbase.bind_function(
                "aclCreateTensor",
                [
                    pointer,
                    ctypes.c_uint64,
                    ctypes.c_int,
                    pointer,
                    ctypes.c_int64,
                    ctypes.c_int,
                    pointer,
                    ctypes.c_uint64,
                    ctypes.c_void_p,
                ],
                ctypes.POINTER(AclTensor),
            )
            desc = create(
                dims,
                len(shape),
                AclDataType.ACL_INT4,
                stride_data,
                value.storage_offset(),
                AclFormat.ACL_FORMAT_FRACTAL_NZ,
                dims,
                len(shape),
                value.untyped_storage().data_ptr(),
            )
            package = AclTensorStruct(
                desc, value.data_ptr(), value, value.numel() * value.element_size()
            )
        else:
            package = self.torch_tensor_to_acl(value, fmt=fmt)
        self.packages.append(package)
        return package

    def tensor_list(self, tensors, int4=False, fmt=AclFormat.ACL_FORMAT_ND):
        packages = [self.tensor(tensor, int4, fmt) for tensor in tensors]
        tensor_ptr = ctypes.POINTER(AclTensor)
        create = nnopbase.bind_function(
            "aclCreateTensorList",
            [ctypes.POINTER(tensor_ptr), ctypes.c_uint64],
            ctypes.POINTER(AclTensorList),
        )
        pointer = create(
            (tensor_ptr * len(packages))(*(package.tensor for package in packages)),
            len(packages),
        )
        self.lists.append(pointer)
        return pointer

    def init_by_input_data(self, input_data):
        from cann_ops_transformer.ops import MoeDistributeBuffer

        torch_npu.npu.config.allow_internal_format = True
        values, int4 = rank_inputs(input_data.kwargs, self.task_result)
        self.packages, self.lists = [], []
        group = dist.group.WORLD
        group._get_backend(torch.device("npu")).get_hccl_comm_name(dist.get_rank())
        self.comm_buffer = MoeDistributeBuffer(group)
        quant = values["dispatchQuantMode"] == 2
        weights, scales, biases = [], [], []
        for layer in (1, 2):
            original = list(values[f"weight{layer}"].unbind())
            scale = (
                list(values[f"weightScales{layer}Optional"].unbind()) if quant else []
            )
            if int4:
                # The ABI carries eight logical INT4 values in each INT32 element.
                packed = []
                for weight in original:
                    # ACL_INT4 uses signed two's-complement nibbles; +8 would change the weights.
                    nibble = (
                        (weight.to(torch.int16) & 15)
                        .to(torch.uint8)
                        .reshape(weight.shape[0], -1, 2)
                    )
                    storage = ((nibble[..., 1] << 4) | nibble[..., 0]).view(torch.int8)
                    packed.append(
                        torch_npu.npu_format_cast(storage, 29).view(torch.int32)
                    )
                weights.append(self.tensor_list(packed, int4=True))
                biases.append(
                    self.tensor_list(
                        [(w.float() * s).sum(0) * 8 for w, s in zip(original, scale)]
                    )
                )
            else:
                weights.append(
                    self.tensor_list(
                        [
                            torch_npu.npu_format_cast(w, 29)
                            if quant
                            else w.contiguous()
                            for w in original
                        ],
                        fmt=AclFormat.ACL_FORMAT_FRACTAL_NZ
                        if quant
                        else AclFormat.ACL_FORMAT_ND,
                    )
                )
                biases.append(ctypes.POINTER(AclTensorList)())
            scales.append(
                self.tensor_list([packed_scale(s) for s in scale])
                if quant
                else ctypes.POINTER(AclTensorList)()
            )
        null = ctypes.POINTER(AclTensor)()
        empty = ctypes.POINTER(AclTensorList)()
        args = [
            self.tensor(self.comm_buffer.context),
            self.tensor(values["x"]),
            self.tensor(values["topkIds"]),
            self.tensor(values["topkWeights"]),
            *weights,
            *scales,
            *biases,
            null,
            null,
            *([empty] * 6),
            null,
        ]
        i64, string = ctypes.c_int64, ctypes.c_char_p
        args += [
            i64(values["moeExpertNum"]),
            i64(values["epWorldSize"]),
            i64(self.comm_buffer.ccl_buffer_size),
            i64(values["maxRecvTokenNum"]),
            i64(values["dispatchQuantMode"]),
            i64(values["dispatchQuantOutDtype"]),
            i64(27),
            i64(values["combineQuantMode"]),
            string(values["commAlg"].encode()),
            i64(values["numMaxTokensPerRank"]),
            string(values["activation"].encode()),
        ]
        create_float_array = nnopbase.bind_function(
            "aclCreateFloatArray",
            [ctypes.POINTER(ctypes.c_float), ctypes.c_uint64],
            ctypes.POINTER(AclFloatArray),
        )
        activation = create_float_array((ctypes.c_float * 1)(3.4028234663852886e38), 1)
        self.lists.append(activation)
        args += [activation, i64(0), i64(0), i64(0), i64(values["combineCommMode"])]
        args += [i64(DEFAULT_ACTIVATION_QUANT_TYPE), i64(DEFAULT_ACTIVATION_QUANT_TYPE)]
        self.outputs = [
            self.tensor(torch.empty_like(values["x"])),
            self.tensor(
                torch.empty(
                    values["weight1"].shape[0],
                    dtype=torch.int32,
                    device=values["x"].device,
                )
            ),
        ]
        return args + self.outputs, self.outputs

    def __call__(self):
        self.backend.aclnn_x_get_workspace_size()
        self.backend.aclnn_x()

    def after_call(self, output_packages):
        return [self.acl_tensor_to_torch(output) for output in self.outputs]
