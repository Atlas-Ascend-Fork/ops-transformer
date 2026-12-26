/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "matmul_allto_all_util.h"
#include "securec.h"
#include "acl/acl.h"
#include "common/utils/mc2_op.h"
#include "common/utils/mc2_op_def.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "mc2_log_compat.h"
#include "common/matmul/op_api/matmul_aclnn_util.h"
#include "opdev/platform.h"
#include "op_host/util/op_const_def.h"
#include "common/utils/mc2_hccl_util.h"
#include "../../common/matmul/utils/matmul_comm_utils.h"

// 量化与非量化共用的方法和常量、枚举值
namespace matmul_allto_all_check {
using namespace op;

// 校验AlltoAll和Permute数据交换的方向参数, 可以为空; 取值与调用方相关: matmulalltoall族仅支持{-1,-2},
// alltoallmatmul族仅支持{-2,-1}, 不允许为其他值
bool CheckAlltoAllAxes(const char* opName, const aclIntArray* alltoAllAxesOptional, bool isMatmulAlltoAll)
{
    // alltoAllAxesOptional为空时会兼容性处理，不报错
    if (alltoAllAxesOptional == nullptr) {
        OP_LOGW("The alltoAllAxesOptional is nullptr.");
        return true;
    }
    uint64_t alltoallAxesSize = 0U; // alltoallAxes的大小
    aclGetIntArraySize(alltoAllAxesOptional, &alltoallAxesSize);
    if (alltoallAxesSize != TWO_DIMS) {
        OP_LOGE_FOR_INVALID_VALUE(opName, "alltoAllAxesOptional.size()", std::to_string(alltoallAxesSize).c_str(), "2");
        return false;
    }
    int64_t data1 = (*alltoAllAxesOptional)[0];
    int64_t data2 = (*alltoAllAxesOptional)[1];
    if (isMatmulAlltoAll) {
        OP_API_CHECK((data1 != NEG_ONE), {
            OP_LOGE_FOR_INVALID_VALUE(opName, "alltoAllAxesOptional[0]", std::to_string(data1).c_str(), "-1");
            return false;
        });
        OP_API_CHECK((data2 != NEG_TWO), {
            OP_LOGE_FOR_INVALID_VALUE(opName, "alltoAllAxesOptional[1]", std::to_string(data2).c_str(), "-2");
            return false;
        });
    } else {
        OP_API_CHECK((data1 != NEG_TWO), {
            OP_LOGE_FOR_INVALID_VALUE(opName, "alltoAllAxesOptional[0]", std::to_string(data1).c_str(), "-2");
            return false;
        });
        OP_API_CHECK((data2 != NEG_ONE), {
            OP_LOGE_FOR_INVALID_VALUE(opName, "alltoAllAxesOptional[1]", std::to_string(data2).c_str(), "-1");
            return false;
        });
    }
    return true;
}

// 校验输入的转置配置，x1不允许转置
bool CheckTransposeX1(const char* opName, bool transposeX1)
{
    OP_API_CHECK(transposeX1, {
        OP_LOGE_FOR_INVALID_VALUE(opName, "transposeX1", "true", "false");
        return false;
    });
    return true;
}

// 校验通信域名的字符串长度是否符合要求
bool CheckGroupLength(const char* opName, const char* group)
{
    if (group == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "group");
        return false;
    }
    auto len = strnlen(group, MAX_GROUP_LEN);
    if ((len >= MAX_GROUP_LEN) || (len == ZERO)) {
        OP_LOGE_FOR_INVALID_VALUE(opName, "group.length()", std::to_string(len).c_str(), "in range (0, 128)");
        return false;
    }
    return true;
}

// 校验输入tensor的维度
bool CheckInputDimensions(const char* opName, const aclTensor* x1, const aclTensor* x2, const aclTensor* output,
                          const aclTensor* alltoAllOutOptional = nullptr)
{
    if (x1->GetViewShape().GetDimNum() != TWO_DIMS) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName, "x1",
                                                 (std::to_string(x1->GetViewShape().GetDimNum()) + "D").c_str(),
                                                 "The shape of x1 must be 2D.");
        return false;
    }
    if (x2->GetViewShape().GetDimNum() != TWO_DIMS) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName, "x2",
                                                 (std::to_string(x2->GetViewShape().GetDimNum()) + "D").c_str(),
                                                 "The shape of x2 must be 2D.");
        return false;
    }
    if (output->GetViewShape().GetDimNum() != TWO_DIMS) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName, "output",
                                                 (std::to_string(output->GetViewShape().GetDimNum()) + "D").c_str(),
                                                 "The shape of output must be 2D.");
        return false;
    }
    if (alltoAllOutOptional != nullptr) {
        if (alltoAllOutOptional->GetViewShape().GetDimNum() != TWO_DIMS) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                opName, "alltoAllOutOptional",
                (std::to_string(alltoAllOutOptional->GetViewShape().GetDimNum()) + "D").c_str(),
                "The shape of alltoAllOutOptional must be 2D.");
            return false;
        }
    }
    return true;
}

// 校验bias的维度和shape
bool CheckBiasShape(const char* opName, const aclTensor* biasOptional, int64_t nVal)
{
    if (biasOptional != nullptr) {
        if (biasOptional->GetViewShape().GetDimNum() != ONE_DIM) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                opName, "biasOptional", (std::to_string(biasOptional->GetViewShape().GetDimNum()) + "D").c_str(),
                "The shape of biasOptional must be 1D.");
            return false;
        }
        auto biasDim = biasOptional->GetViewShape().GetDim(0);
        if (biasDim != nVal) {
            OP_LOGE_FOR_INVALID_VALUE(opName, "biasDim", std::to_string(biasDim).c_str(),
                                      ("should equal x2.n-axis " + std::to_string(nVal)).c_str());
            return false;
        }
    }
    return true;
}

// 校验MatmulAlltoAll和QuantMatmulAlltoAll输入属性shape
bool CheckShapeMMAA(const char* opName, const aclTensor* x1, const aclTensor* x2, const aclTensor* biasOptional,
                    bool transposeX2, const aclTensor* output)
{
    if (!CheckInputDimensions(opName, x1, x2, output)) {
        return false;
    }
    auto kdimX1 = x1->GetViewShape().GetDim(1);
    auto kdimX2 = transposeX2 ? x2->GetViewShape().GetDim(1) : x2->GetViewShape().GetDim(0);

    OP_LOGI("The input transposeX2 is: %d, x1 dim0 is: %ld, x1 dim1 is: %ld, x2 dim0 is: %ld, x2 dim1 is: %ld",
            transposeX2, x1->GetViewShape().GetDim(0), x1->GetViewShape().GetDim(1), x2->GetViewShape().GetDim(0),
            x2->GetViewShape().GetDim(1));

    if (kdimX1 != kdimX2) {
        OP_LOGE_FOR_INVALID_VALUE(opName, "kdimX1", std::to_string(kdimX1).c_str(),
                                  ("should equal x2.dimK " + std::to_string(kdimX2)).c_str());
        return false;
    }
    if (kdimX1 < KVALUE_MIN || kdimX1 > KVALUE_MAX) {
        OP_LOGE_FOR_INVALID_VALUE(opName, "kdimX1", std::to_string(kdimX1).c_str(), "in range [1, 65535]");
        return false;
    }
    auto nVal = transposeX2 ? x2->GetViewShape().GetDim(0) : x2->GetViewShape().GetDim(1);
    return CheckBiasShape(opName, biasOptional, nVal);
}

// 校验AlltoAllMatmul和AlltoAllQuantMatmul输入属性shape
bool CheckShapeAAMM(const char* opName, const aclTensor* x1, const aclTensor* x2, const aclTensor* biasOptional,
                    bool transposeX2, const aclTensor* output, const aclTensor* alltoAllOutOptional)
{
    if (!CheckInputDimensions(opName, x1, x2, output, alltoAllOutOptional)) {
        return false;
    }
    auto nVal = transposeX2 ? x2->GetViewShape().GetDim(0) : x2->GetViewShape().GetDim(1);
    return CheckBiasShape(opName, biasOptional, nVal);
}

// 检查tensor是否连续
bool IsTransposeLastTwoDims(const aclTensor* tensor)
{
    // 当输入tensor的shape小于2或者大于6的时候，返回错误
    if (tensor->GetViewShape().GetDimNum() < 2 || tensor->GetViewShape().GetDimNum() > 6) {
        OP_LOGD("The view_shape dim is: %zu", static_cast<size_t>(tensor->GetViewShape().GetDimNum()));
        return false;
    }

    int64_t dim1 = tensor->GetViewShape().GetDimNum() - 1;
    int64_t dim2 = tensor->GetViewShape().GetDimNum() - 2;
    // BMM 场景下，Batch维度的stride需要等于 N, D 的乘积
    if (tensor->GetViewStrides()[dim2] == 1 && tensor->GetViewStrides()[dim1] == tensor->GetViewShape().GetDim(dim2)) {
        if (tensor->GetViewShape().GetDim(dim1) == 1 && tensor->GetViewShape().GetDim(dim2) == 1) {
            OP_LOGI("The input tensor is contiguous.");
            return false;
        }
        OP_LOGI("The input tensor is not contiguous.");
        return true;
    }
    return false;
}

// 检查x2是否合法
aclnnStatus CheckX2Valid(const char* opName, const aclTensor* x2)
{
    if (x2 == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "x2");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (x2->IsEmpty()) {
        OP_LOGE_FOR_INVALID_VALUE(opName, "x2", "empty tensor", "non-empty tensor");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (x2->GetViewShape().GetDimNum() != TWO_DIMS) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName, "x2",
                                                 (std::to_string(x2->GetViewShape().GetDimNum()) + "D").c_str(),
                                                 "The shape of x2 must be 2D.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

// 检查commMode参数是否合法，并获取commMode对应枚举值
aclnnStatus CheckAndHandleCommMode(const char* opName, const char* group, const char* commModeStr,
                                   uint8_t& commModeEnum)
{
    (void)group;
    const size_t maxLength = 7UL;
    // 获取通信引擎参数
    if (GetCurrentPlatformInfo().GetCurNpuArch() == Ops::Base::DAV_3510 ||
        GetCurrentPlatformInfo().GetCurNpuArch() == Ops::Base::DAV_9201 ||
        GetCurrentPlatformInfo().GetCurNpuArch() == Ops::Base::DAV_9202) {
        if (strncmp(commModeStr, "ai_cpu", maxLength) == 0) {
            commModeEnum = Mc2Comm::COMM_MODE_AICPU;
        } else if (strncmp(commModeStr, "ccu", maxLength) == 0) {
            commModeEnum = Mc2Comm::COMM_MODE_CCU;
        } else {
            OP_LOGE_FOR_INVALID_VALUE(opName, "commMode", commModeStr, "\"ccu\" or \"ai_cpu\"");
            return ACLNN_ERR_PARAM_INVALID;
        }
        OP_LOGD("The commMode is [%s].", commModeStr);
    } else if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_93) {
        if (strncmp(commModeStr, "ai_cpu", maxLength) != 0) {
            OP_LOGE_FOR_INVALID_VALUE(opName, "commMode", commModeStr, "\"ai_cpu\"");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910B) {
        if (strncmp(commModeStr, "aiv", maxLength) != 0) {
            OP_LOGE_FOR_INVALID_VALUE(opName, "commMode", commModeStr, "\"aiv\"");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER, "get wrong soc version when check commMode");
        return ACLNN_ERR_INNER;
    }

    return ACLNN_SUCCESS;
}

// 检查是否有alltoallout输出
bool IsAll2AllOut(const char* opName, const aclTensor* alltoAllOut)
{
    if (alltoAllOut == nullptr) {
        return false;
    }
    if (alltoAllOut->IsEmpty() && op::GetCurrentPlatformInfo().GetCurNpuArch() == Ops::Base::DAV_2201) {
        OP_LOGE_FOR_INVALID_VALUE(opName, "alltoAllOutOptional", "empty tensor", "non-empty tensor");
        return false;
    }
    return true;
}

// 处理支持转置的tensor物理排布不连续问题
aclTensor* TransX2Tensor(const aclTensor* x2)
{
    uint64_t storageShapeDimNum = x2->GetStorageShape().GetDimNum();
    std::vector<int64_t> storageDim(storageShapeDimNum);
    for (uint64_t i = 0; i < storageShapeDimNum; i++) {
        storageDim[i] = x2->GetStorageShape().GetDim(i);
    }
    uint64_t viewShapeDimNum = x2->GetViewShape().GetDimNum();
    std::vector<int64_t> viewDim;
    viewDim.resize(viewShapeDimNum);
    for (uint64_t i = 0; i < viewShapeDimNum; i++) {
        viewDim[i] = x2->GetViewShape().GetDim(i);
    }
    // transpose the viewshape last two dimensions
    viewDim[0] = x2->GetViewShape().GetDim(1);
    viewDim[1] = x2->GetViewShape().GetDim(0);
    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
    aclGetDataType(x2, &dataType);
    std::vector<int64_t> stride(viewShapeDimNum);
    auto transStride = x2->GetViewStrides();
    stride = std::vector<int64_t>(transStride.begin(), transStride.end());
    // transpose the two dimensions
    stride[0] = transStride[1];
    stride[1] = transStride[0];
    auto offset = x2->GetViewOffset();
    aclFormat format = aclFormat::ACL_FORMAT_ND;
    return aclCreateTensor(viewDim.data(), viewShapeDimNum, dataType, stride.data(), offset, format, storageDim.data(),
                           storageShapeDimNum, x2->GetTensor()->GetAddr());
}

// 处理x2物理排布不连续：David架构转连续并置transposeX2，非David架构要求连续
aclnnStatus HandleNonContiguousX2(const char* opName, const aclTensor* x2, bool isDavidArch, bool& transposeX2,
                                  const aclTensor*& transX2)
{
    if (isDavidArch) {
        bool notContiguous = IsTransposeLastTwoDims(x2);
        OP_LOGI("The notContiguous is: %d, and transposeX2 is: %d", notContiguous, transposeX2);
        if (notContiguous && transposeX2) {
            OP_LOGE_FOR_INVALID_VALUE(opName, "x2", "non-contiguous and transposed", "contiguous or not transposed");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (notContiguous) {
            transposeX2 = true;
            transX2 = TransX2Tensor(x2);
            if (transX2 == nullptr) {
                return ACLNN_ERR_INNER_NULLPTR;
            }
            OP_LOGD("X2 is a non-contiguous tensor. The original dim0 is %ld, and dim1 is %ld. "
                    "After processing, transX2 dim0 is %ld, and dim1 is %ld.",
                    x2->GetViewShape().GetDim(0), x2->GetViewShape().GetDim(1), transX2->GetViewShape().GetDim(0),
                    transX2->GetViewShape().GetDim(1));
        } else if (!IsContiguousIgnoreSingletonDim(x2)) {
            OP_LOGE_FOR_INVALID_VALUE(opName, "x2", "non-contiguous", "contiguous when not transposed");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else if (!MC2Aclnn::IsTensorContiguous(x2)) {
        OP_LOGE_FOR_INVALID_VALUE(opName, "x2", "non-contiguous", "contiguous");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

// 检查tensor是否连续：跳过长度为1的轴（其stride无关紧要，如[1,16]的dim0可为1或16）
bool IsContiguousIgnoreSingletonDim(const aclTensor* tensor)
{
    if (tensor == nullptr) {
        return false;
    }
    int dimNum = tensor->GetViewShape().GetDimNum();
    if (dimNum <= 0) {
        return false;
    }
    auto strides = tensor->GetViewStrides();
    auto shape = tensor->GetViewShape();
    int64_t expectedStride = 1;
    for (int i = dimNum - 1; i >= 0; i--) {
        if (shape.GetDim(i) == 1) {
            continue;
        }
        if (strides[i] != expectedStride) {
            return false;
        }
        expectedStride *= shape.GetDim(i);
    }
    return true;
}

// 将 strides 格式化为 [d0,d1,...]，供 stride 错误诊断使用
static std::string StridesToString(const std::vector<int64_t>& strides)
{
    std::string result = "[";
    for (size_t i = 0; i < strides.size(); ++i) {
        if (i != 0) {
            result += ",";
        }
        result += std::to_string(strides[i]);
    }
    result += "]";
    return result;
}

// 按行主序计算连续布局的期望 stride；长度为1的轴不影响连续性，此处仅用于诊断展示
static std::string GetContiguousStridesString(const aclTensor* tensor)
{
    const auto& shape = tensor->GetViewShape();
    int64_t dimNum = static_cast<int64_t>(shape.GetDimNum());
    std::vector<int64_t> expectedStrides(static_cast<size_t>(dimNum), 1);
    int64_t stride = 1;
    for (int64_t i = dimNum - 1; i >= 0; --i) {
        expectedStrides[static_cast<size_t>(i)] = stride;
        stride *= shape.GetDim(i);
    }
    return StridesToString(expectedStrides);
}

// 非连续 tensor 属于 stride 参数错误：上报实际 stride 与连续布局的期望 stride（EZ0028）
static void ReportInvalidContiguousTensor(const char* opName, const char* tensorName, const aclTensor* tensor)
{
    if (tensor == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE(opName, tensorName, "nullptr", "non-null tensor");
        return;
    }
    auto viewStrides = tensor->GetViewStrides();
    std::vector<int64_t> actualStrides(viewStrides.begin(), viewStrides.end());
    std::string actualStridesStr = StridesToString(actualStrides);
    std::string expectedStridesStr = GetContiguousStridesString(tensor);
    OP_LOGE_FOR_INVALID_STRIDE(opName, tensorName, actualStridesStr.c_str(), expectedStridesStr.c_str());
}

// x1/output/bias 在所有架构下必须连续，
// 否则内核会按连续布局读写storage，导致静默错值
aclnnStatus CheckContiguousInputOutput(const char* opName, const aclTensor* x1, const aclTensor* biasOptional,
                                       const aclTensor* output)
{
    if (!IsContiguousIgnoreSingletonDim(x1)) {
        ReportInvalidContiguousTensor(opName, "x1", x1);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (biasOptional != nullptr && !IsContiguousIgnoreSingletonDim(biasOptional)) {
        ReportInvalidContiguousTensor(opName, "biasOptional", biasOptional);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!IsContiguousIgnoreSingletonDim(output)) {
        ReportInvalidContiguousTensor(opName, "output", output);
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

// 校验单个tensor必须连续；可选参数为nullptr时直接通过，避免调用方重复判断
aclnnStatus CheckTensorContiguous(const char* opName, const char* tensorName, const aclTensor* tensor)
{
    if (tensor == nullptr) {
        return ACLNN_SUCCESS;
    }
    if (!IsContiguousIgnoreSingletonDim(tensor)) {
        ReportInvalidContiguousTensor(opName, tensorName, tensor);
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}
} // namespace matmul_allto_all_check
