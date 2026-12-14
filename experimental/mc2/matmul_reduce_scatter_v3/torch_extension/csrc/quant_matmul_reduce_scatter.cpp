// -----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include <set>
#include <tuple>
#include <torch/extension.h>
#include <cstdint>
#include <cstring>
#include <string>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "aclnn_common.h"
#include "hccl_common.h"
#include "apace/core/aiv_comm/collective_comm_context.h"
#include "apace/utils/comm_channel_builder.h"

namespace op_api {
using ApaceCommUbmemContext = Apace::AivComm::CommUbmemContext;
using UbmemCommChannelBuilder = CommChannelBuilder<ChannelMode::UBMEM>;
const int DIM_TWO = 2;
const int DIM_FOUR = 4;
const size_t GROUP_DIM = 3;
const int64_t GROUP_MAX = 65535;
const uint64_t OFFSET_32_BITS = 32;
const uint64_t OFFSET_16_BITS = 16;
const std::set<int> SUPPORT_RANK_SIZE_LIST{2, 4, 8};

/*!
 * \brief 创建 UBMEM 模式 device context 并包装为 at::Tensor 返回
 * 内部流程：
 * 1. 从 group name 获取 HcclComm handle
 * 2. 调用 CommChannelBuilder<UBMEM>::CreateDeviceContext(hostCtx, size, tag, hostCtx) 填充 CommUbmemContext
 * 3. 用 at::from_blob 将返回的 device 指针包装为 at::Tensor
 */
at::Tensor CreateUbmemContext(std::string group, std::string ctxTag)
{
    InitHcclEngineCtxFunctions();

    HcclComm comm = nullptr;
    auto hcclRet = HcomGetCommHandleByGroupFunc(group.c_str(), &comm);
    TORCH_CHECK(hcclRet == HCCL_SUCCESS, "Get HCCL handle failed, group: ", group, ", ret: ", hcclRet);

    UbmemCommChannelBuilder builder(comm);
    ApaceCommUbmemContext hostCtx = {};
    void* devCtx = builder.CreateDeviceContext(&hostCtx, sizeof(ApaceCommUbmemContext), ctxTag.c_str(), &hostCtx);
    TORCH_CHECK(devCtx != nullptr, "CreateDeviceContext failed, ctxTag: ", ctxTag);

    at::Tensor context = at::from_blob(devCtx, {sizeof(ApaceCommUbmemContext) / sizeof(int32_t)}, at::kInt);
    return context;
}

// group_sizes [M, N, K] -> 位打包 int64：空/0 字段由 tiling 层从 scale shape 自动推导
// （三种合法输入：空、显式 [1,1,32]、字段级混合，最终收敛 [1,1,32]）
int64_t CheckAndGetGroupSizeAg(at::IntArrayRef groupSizeList)
{
    if (groupSizeList.empty()) {
        return 0;
    }
    size_t groupDim = groupSizeList.size();
    TORCH_CHECK(groupDim == GROUP_DIM, "group_sizes only supports input with three elements, but got ", groupDim);
    int64_t groupM = static_cast<int64_t>(groupSizeList[0]);
    int64_t groupN = static_cast<int64_t>(groupSizeList[1]);
    int64_t groupK = static_cast<int64_t>(groupSizeList[2]);
    bool invalid_group_param = ((groupM <= GROUP_MAX && groupM >= 0) && (groupN <= GROUP_MAX && groupN >= 0) &&
                                (groupK <= GROUP_MAX && groupK >= 0));
    TORCH_CHECK(invalid_group_param, "group param value must conform to range [0, 65535]");
    return static_cast<int64_t>((static_cast<uint64_t>(groupM) << OFFSET_32_BITS) +
                                (static_cast<uint64_t>(groupN) << OFFSET_16_BITS) + static_cast<uint64_t>(groupK));
}

/*!
 * \brief 获取 group 对应 HCCL 内置 buffer 大小（供 host 侧容量预检）
 */
int64_t GetHcclBufferSizeByGroup(std::string group)
{
    InitHcclEngineCtxFunctions();

    HcclComm comm = nullptr;
    auto hcclRet = HcomGetCommHandleByGroupFunc(group.c_str(), &comm);
    TORCH_CHECK(hcclRet == HCCL_SUCCESS, "Get HCCL handle failed, group: ", group, ", ret: ", hcclRet);

    void* buf = nullptr;
    uint64_t bufSize = 0;
    hcclRet = HcclGetHcclBufferFunc(comm, &buf, &bufSize);
    TORCH_CHECK(hcclRet == HCCL_SUCCESS && buf != nullptr, "HcclGetHcclBuffer failed, ret: ", hcclRet);
    return static_cast<int64_t>(bufSize);
}

// 以 torch 层逻辑 stride 判定 x2 是否为转置（.t()）视图（与 aclnn 入口的判定逻辑一致）。
// 2D tensor 的 strides 为 (1, dim0) 即转置连续；ND 与 NZ 逻辑 view 通用
// （npu_format_cast 产物在 torch 层保留逻辑 2D sizes，stride 同为逻辑口径）。
static bool is_transpose_last_two_dims(const at::Tensor& tensor)
{
    if (tensor.dim() < 2 || tensor.dim() > 6) {
        return false;
    }
    int64_t dim1 = tensor.dim() - 1;
    int64_t dim2 = tensor.dim() - 2;
    if (tensor.stride(dim2) == 1 && tensor.stride(dim1) == tensor.size(dim2)) {
        int64_t tmpNxD = tensor.size(dim1) * tensor.size(dim2);
        for (int64_t batchDim = tensor.dim() - 3; batchDim >= 0; batchDim--) {
            if (tensor.stride(batchDim) != tmpNxD) {
                return false;
            }
            tmpNxD *= tensor.size(batchDim);
        }
        if (tensor.size(dim1) == 1 && tensor.size(dim2) == 1) {
            return false;
        }
        return true;
    }
    return false;
}

// bias/amax_out 为接口占位（bias 非空即拦截；amax_out 为空占位输出，本算子
// 不产出 amax）；返回 (y, amax_out) 二元组。
std::tuple<at::Tensor, at::Tensor> NpuQuantMatmulReduceScatter(
    const at::Tensor& context, const at::Tensor& x1, const at::Tensor& x2, int64_t hcclBufferSize, std::string group,
    int64_t rankSize, const c10::optional<at::Tensor>& biasOptional, const c10::optional<at::Tensor>& x1ScaleOptional,
    const c10::optional<at::Tensor>& x2ScaleOptional, c10::IntArrayRef groupSizes, c10::optional<int64_t> x1Dtype,
    c10::optional<int64_t> x2Dtype, c10::optional<int64_t> x1ScaleDtype, c10::optional<int64_t> x2ScaleDtype,
    c10::optional<int64_t> yDtype, std::string commMode)
{
    TORCH_CHECK(x1.dim() == DIM_TWO,
                "The x1 input of quantmatmulreducescatter is required to be 2D, but the actual x1 input is ", x1.dim(),
                "D.");
    // x1 不能是转置 view：方阵时 shape 校验分不出方向
    TORCH_CHECK(!is_transpose_last_two_dims(x1),
                "The x1 input must be a non-transposed [M, K] tensor (transposed x1 is not supported), but got "
                "strides ",
                x1.strides(), ".");
    TORCH_CHECK(x2.dim() == DIM_TWO || x2.dim() == DIM_FOUR,
                "The x2 input of quantmatmulreducescatter is required to be 2D view [K, N] (FRACTAL_NZ "
                "logical view; transposed B is a .t() view with non-contiguous strides) or 4D (FRACTAL_NZ "
                "storage), but the actual x2 input is ",
                x2.dim(), "D.");
    TORCH_CHECK(SUPPORT_RANK_SIZE_LIST.find(rankSize) != SUPPORT_RANK_SIZE_LIST.end(),
                "The rank_size should be in [2, 4, 8], but the actual value is ", rankSize, ".");
    // x1_scale/x2_scale 在接口层声明为 OPTIONAL，但 MX 量化路径仍必须传入
    TORCH_CHECK(x1ScaleOptional.has_value() && x1ScaleOptional->defined(),
                "x1_scale is required for MX quantization, but got None.");
    TORCH_CHECK(x2ScaleOptional.has_value() && x2ScaleOptional->defined(),
                "x2_scale is required for MX quantization, but got None.");
    const at::Tensor& x1Scale = x1ScaleOptional.value();
    const at::Tensor& x2Scale = x2ScaleOptional.value();
    // bias 当前不支持：非空即报错
    TORCH_CHECK(!biasOptional.has_value() || !biasOptional->defined(),
                "bias not supported in ubmem path of quant_matmul_reduce_scatter");
    // group_sizes 的合法性（空/[1,1,32]/字段级混合）由 CheckAndGetGroupSizeAg 打包 + tiling 层
    // 的自动推导与收敛校验把关
    TORCH_CHECK(commMode == "aiv", "comm_mode only supports 'aiv' in this experimental build, but got '", commMode,
                "'.");
    TORCH_CHECK(hcclBufferSize > 0, "hccl_buffer_size must be positive, but got ", hcclBufferSize, ".");
    const int64_t groupSize = CheckAndGetGroupSizeAg(groupSizes);

    auto x1Size = x1.sizes();
    int64_t m = x1Size[0];
    // x2 的 2D view 恒为 [K,N]，N 直接取 view.dim1；
    // 4D NZ storage 没有 view 方向信息，N 按 x2_scale 形状推导。
    int64_t n = 0;
    if (x2.dim() == DIM_TWO) {
        n = x2.size(1);
    } else {
        const int64_t k = x1Size[1];
        const int64_t kd = (k + 63) / 64;
        const int64_t sD0 = x2Scale.size(0);
        const int64_t sD1 = x2Scale.size(1);
        if (sD0 == kd && sD1 != kd) {
            n = sD1; // 非转置 B：scale=[kd,n,2]，N=scale.dim1
        } else if (sD1 == kd && sD0 != kd) {
            n = sD0; // 转置 B：scale=[n,kd,2]，N=scale.dim0
        } else {
            n = (sD0 == kd) ? sD1 : sD0; // K==N 等歧义，仍按 scale 取 N
        }
    }
    TORCH_CHECK(m % rankSize == 0, "The x1 dim0 should be divisible by rank_size, but got ", m, " % ", rankSize,
                " != 0.");

    at::ScalarType yScalar = at::kBFloat16;
    if (yDtype.has_value()) {
        aclDataType yAcl = GetAclDataType(yDtype.value());
        if (yAcl == ACL_BF16) {
            yScalar = at::kBFloat16;
        } else if (yAcl == ACL_FLOAT16) {
            yScalar = at::kHalf;
        } else {
            TORCH_CHECK(false, "y_dtype only supports 283 (BF16) or 257 (FP16), but got ", yDtype.value(), ".");
        }
    }
    at::Tensor y = at::empty({m / rankSize, n}, x1.options().dtype(yScalar));
    // amax_out 接口占位输出：空张量（与 aclnn 层 CheckOptionalParams 的 [0] 占位契约一致）
    at::Tensor amaxOut = at::empty({0}, x1.options().dtype(at::kFloat));

    std::string groupStr = std::string(group);
    char* groupPtr = const_cast<char*>(groupStr.c_str());
    char* commModePtr = const_cast<char*>(commMode.c_str());

    // x1/x2 原始 dtype 校验：fp8 原生只允许 e4m3，或 uint8（bitcast，搭配 292=e4m3 枚举）。
    // 原生 e5m2 一律拒绝：枚举只是重新解释存储类型，不能把 e5m2 位模式转换成 e4m3。
    TORCH_CHECK(x1.scalar_type() == at::ScalarType::Float8_e4m3fn || x1.scalar_type() == at::kByte,
                "x1 only supports torch.float8_e4m3fn or torch.uint8 "
                "(fp8 bitcast: pass x1_dtype=292); e5m2 x1 is not supported in this version, but got tensor dtype ",
                x1.scalar_type(), ".");
    TORCH_CHECK(x2.scalar_type() == at::ScalarType::Float8_e4m3fn || x2.scalar_type() == at::kByte,
                "x2 only supports torch.float8_e4m3fn or torch.uint8 "
                "(fp8 bitcast: pass x2_dtype=292); e5m2 x2 is not supported in this version, but got tensor dtype ",
                x2.scalar_type(), ".");

    aclDataType x1AclDtype =
        x1Dtype.has_value() ? GetAclDataType(x1Dtype.value()) : ConvertToAclDataType(x1.scalar_type());
    aclDataType x2AclDtype =
        x2Dtype.has_value() ? GetAclDataType(x2Dtype.value()) : ConvertToAclDataType(x2.scalar_type());

    TORCH_CHECK(x1AclDtype != ACL_FLOAT4_E2M1 && x2AclDtype != ACL_FLOAT4_E2M1,
                "fp4 input is not supported in this version (x1_dtype/x2_dtype=296), but got x1 acl dtype ",
                static_cast<int>(x1AclDtype), ", x2 acl dtype ", static_cast<int>(x2AclDtype), ".");
    TORCH_CHECK(x1AclDtype == ACL_FLOAT8_E4M3FN,
                "x1 only supports e4m3 (x1_dtype=292; e5m2 x1 is not supported in this version), "
                "but got x1 acl dtype ",
                static_cast<int>(x1AclDtype), ".");
    TORCH_CHECK(x2AclDtype == ACL_FLOAT8_E4M3FN,
                "x2 only supports e4m3 (x2_dtype=292; e5m2 x2 is not supported in this version), but got x2 acl "
                "dtype ",
                static_cast<int>(x2AclDtype), ".");

    TORCH_CHECK(x1Scale.scalar_type() == at::ScalarType::Float8_e8m0fnu || x1Scale.scalar_type() == at::kByte,
                "x1_scale only supports torch.float8_e8m0fnu or torch.uint8 (packed, pass "
                "x1_scale_dtype=293), but got tensor dtype ",
                x1Scale.scalar_type(), ". Dtype enum cannot override an unsupported storage dtype.");
    TORCH_CHECK(x2Scale.scalar_type() == at::ScalarType::Float8_e8m0fnu || x2Scale.scalar_type() == at::kByte,
                "x2_scale only supports torch.float8_e8m0fnu or torch.uint8 (packed, pass "
                "x2_scale_dtype=293), but got tensor dtype ",
                x2Scale.scalar_type(), ". Dtype enum cannot override an unsupported storage dtype.");

    aclDataType x1ScaleAclDtype =
        x1ScaleDtype.has_value() ? GetAclDataType(x1ScaleDtype.value()) : ConvertToAclDataType(x1Scale.scalar_type());
    aclDataType x2ScaleAclDtype =
        x2ScaleDtype.has_value() ? GetAclDataType(x2ScaleDtype.value()) : ConvertToAclDataType(x2Scale.scalar_type());

    TensorWrapper x1Wrapper = {x1, x1AclDtype};
    TensorWrapper x2Wrapper = {x2, x2AclDtype};
    TensorWrapper x1ScaleWrapper = {x1Scale, x1ScaleAclDtype};
    TensorWrapper x2ScaleWrapper = {x2Scale, x2ScaleAclDtype};

    ACLNN_CMD(aclnnQuantMatmulReduceScatterV3, context, x1Wrapper, x2Wrapper, biasOptional, x1ScaleWrapper,
              x2ScaleWrapper, groupPtr, rankSize, hcclBufferSize, groupSize, commModePtr, y, amaxOut);

    return std::make_tuple(y, amaxOut);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("npu_quant_matmul_reduce_scatter", &NpuQuantMatmulReduceScatter, "npu_quant_matmul_reduce_scatter");
    m.def("create_ubmem_context", &CreateUbmemContext, "create_ubmem_context");
    m.def("get_hccl_buffer_size", &GetHcclBufferSizeByGroup, "get_hccl_buffer_size");
}

} // namespace op_api
