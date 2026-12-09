/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_matmul_reduce_scatter_v3.cpp
 * \brief aclnn API implementation for MatmulReduceScatterV3 (MX-quant FP8, apace ubmem path)
 */

#include "aclnnInner_matmul_reduce_scatter_v3.h"

#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "common/op_api/mc2_aclnn_util.h"
#include "common/op_host/op_api/mc2_3rd_matmul_util.h"
#include "mc2_log_compat.h"
#include "opdev/common_types.h"
#include "opdev/op_log.h"

using namespace op;

namespace {
enum class NnopbaseHcclServerType : uint32_t {
    NNOPBASE_HCCL_SERVER_TYPE_AICPU = 0,
    NNOPBASE_HCCL_SERVER_TYPE_MTE,
    NNOPBASE_HCCL_SERVER_TYPE_CCU,
    NNOPBASE_HCCL_SERVER_TYPE_END
};

constexpr int64_t TWO_DIMS = 2;
constexpr int64_t THREE_DIMS = 3;
constexpr int64_t FOUR_DIMS = 4;
constexpr int64_t SCALE_LAST_DIM = 2;
constexpr int64_t DIM_ZERO = 0;
constexpr int64_t DIM_ONE = 1;
constexpr int64_t DIM_TWO = 2;
constexpr int64_t DIM_THREE = 3;
constexpr int64_t NZ_FRACTAL_ROW = 16;
constexpr int64_t NZ_FRACTAL_COL = 32;

static const aclTensor* TransX2Tensor(const aclTensor* x2)
{
    uint64_t storageDimsNum = x2->GetStorageShape().GetDimNum();
    std::vector<int64_t> storageDims(storageDimsNum);
    for (uint64_t i = 0; i < storageDimsNum; i++) {
        storageDims[i] = x2->GetStorageShape().GetDim(i);
    }

    uint64_t viewDimsNum = x2->GetViewShape().GetDimNum();
    std::vector<int64_t> viewDims(viewDimsNum);
    for (uint64_t i = 0; i < viewDimsNum; i++) {
        viewDims[i] = x2->GetViewShape().GetDim(i);
    }
    viewDims[DIM_ZERO] = x2->GetViewShape().GetDim(DIM_ONE);
    viewDims[DIM_ONE] = x2->GetViewShape().GetDim(DIM_ZERO);

    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
    aclGetDataType(x2, &dataType);
    std::vector<int64_t> stride(viewDimsNum);
    auto transStride = x2->GetViewStrides();
    stride = std::vector<int64_t>(transStride.begin(), transStride.end());
    stride[DIM_ZERO] = transStride[DIM_ONE];
    stride[DIM_ONE] = transStride[DIM_ZERO];
    auto offset = x2->GetViewOffset();
    // format 透传：ND 走 ND，FRACTAL_NZ 走 NZ（分形 storage 不受 view 翻转影响）
    aclFormat format = aclFormat::ACL_FORMAT_ND;
    auto stgFormat = ge::GetPrimaryFormat(x2->GetStorageFormat());
    if (stgFormat == Format::FORMAT_FRACTAL_NZ) {
        format = aclFormat::ACL_FORMAT_FRACTAL_NZ;
    }

    return aclCreateTensor(viewDims.data(), viewDimsNum, dataType, stride.data(), offset, format, storageDims.data(),
                           storageDimsNum, x2->GetTensor()->GetAddr());
}

// x2 为 FRACTAL_NZ 时重建一个保持原始物理存储的 aclTensor（view = 4D 分形 storage），供 inner 侧透传。
// 入口翻 view（TransX2Tensor）后仍需经此转换：inner/tiling/kernel 以 4D 分形 view 消费 NZ，
// 翻转只改变 2D 逻辑 view 与方向 attr（is_trans_b），分形存储方向（ZN/NZ LayoutB）由 attr + 存储共同决定。
static const aclTensor* CopyTensor(const aclTensor* x2)
{
    uint64_t storageDimsNum = x2->GetStorageShape().GetDimNum();
    std::vector<int64_t> storageDims(storageDimsNum);
    for (size_t i = 0; i < storageDimsNum; i++) {
        storageDims[i] = x2->GetStorageShape().GetDim(i);
    }
    OP_LOGD("MatmulReduceScatterV3, CopyTensor storageDimsNum is %lu.", storageDimsNum);
    aclDataType dataType = aclDataType::ACL_DT_UNDEFINED;
    aclGetDataType(x2, &dataType);
    auto stride = x2->GetViewStrides();
    auto offset = x2->GetViewOffset();
    aclFormat format = aclFormat::ACL_FORMAT_UNDEFINED;
    auto stgFormat = ge::GetPrimaryFormat(x2->GetStorageFormat());
    if (stgFormat == Format::FORMAT_ND) {
        OP_LOGD("MatmulReduceScatterV3, CopyTensor format is ACL_FORMAT_ND");
        format = aclFormat::ACL_FORMAT_ND;
    } else if (stgFormat == Format::FORMAT_FRACTAL_NZ) {
        format = aclFormat::ACL_FORMAT_FRACTAL_NZ;
    }
    return aclCreateTensor(storageDims.data(), storageDimsNum, dataType, stride.data(), offset, format,
                           storageDims.data(), storageDimsNum, x2->GetTensor()->GetAddr());
}
} // namespace

static constexpr const char* K_QMMRS_OP_NAME = "aclnnQuantMatmulReduceScatterV3";

// dtype/format 校验：x1 支持 e4m3/e5m2，x2 只支持 e4m3 + NZ，scale 恒为 e8m0/ND
static aclnnStatus CheckDtypeAndFormat(const aclTensor* x1, const aclTensor* x2, const aclTensor* x1Scale,
                                       const aclTensor* x2Scale, const aclTensor* y)
{
    auto isSupportedX1 = [](op::DataType dt) {
        return dt == op::DataType::DT_FLOAT8_E4M3FN || dt == op::DataType::DT_FLOAT8_E5M2;
    };
    if (!isSupportedX1(x1->GetDataType())) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(K_QMMRS_OP_NAME, "x1",
                                              std::to_string(static_cast<int>(x1->GetDataType())),
                                              "expect FP8_E4M3FN or FP8_E5M2 (fp4 is not supported)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (x2->GetDataType() != op::DataType::DT_FLOAT8_E4M3FN) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(K_QMMRS_OP_NAME, "x2",
                                              std::to_string(static_cast<int>(x2->GetDataType())),
                                              "expect FP8_E4M3FN only (fp4 and e5m2 x2 are not supported)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (x1Scale->GetDataType() != op::DataType::DT_FLOAT8_E8M0 ||
        x2Scale->GetDataType() != op::DataType::DT_FLOAT8_E8M0) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(K_QMMRS_OP_NAME, "x1_scale, x2_scale",
                                               (std::to_string(static_cast<int>(x1Scale->GetDataType())) + ", " +
                                                std::to_string(static_cast<int>(x2Scale->GetDataType())))
                                                   .c_str(),
                                               "scale dtype must be FP8_E8M0");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (y->GetDataType() != op::DataType::DT_BF16 && y->GetDataType() != op::DataType::DT_FLOAT16) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(K_QMMRS_OP_NAME, "y", std::to_string(static_cast<int>(y->GetDataType())),
                                              "expect BF16 or FP16");
        return ACLNN_ERR_PARAM_INVALID;
    }
    // x1 恒 ND；x2 只接受 NZ
    if (x1->GetStorageFormat() != op::Format::FORMAT_ND) {
        OP_LOGE_FOR_INVALID_FORMAT(K_QMMRS_OP_NAME, "x1", std::to_string(static_cast<int>(x1->GetStorageFormat())),
                                   "ND");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (x2->GetStorageFormat() != op::Format::FORMAT_FRACTAL_NZ) {
        OP_LOGE_FOR_INVALID_FORMAT(K_QMMRS_OP_NAME, "x2", std::to_string(static_cast<int>(x2->GetStorageFormat())),
                                   "FRACTAL_NZ (ND x2 is not supported)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    // scale 只接受稠密格式；torch_npu 会把 3D 稠密张量标成 NCL，和 ND 等价
    if (ge::GetPrimaryFormat(x1Scale->GetStorageFormat()) != ge::FORMAT_ND &&
        ge::GetPrimaryFormat(x1Scale->GetStorageFormat()) != ge::FORMAT_NCL) {
        OP_LOGE_FOR_INVALID_FORMAT(K_QMMRS_OP_NAME, "x1_scale",
                                   std::to_string(static_cast<int>(x1Scale->GetStorageFormat())), "ND (dense layout)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (ge::GetPrimaryFormat(x2Scale->GetStorageFormat()) != ge::FORMAT_ND &&
        ge::GetPrimaryFormat(x2Scale->GetStorageFormat()) != ge::FORMAT_NCL) {
        OP_LOGE_FOR_INVALID_FORMAT(K_QMMRS_OP_NAME, "x2_scale",
                                   std::to_string(static_cast<int>(x2Scale->GetStorageFormat())), "ND (dense layout)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckAttrs(const char* group, int64_t rankSize, int64_t hcclBufferSize, int64_t groupSize,
                              const char* commMode)
{
    if (group == nullptr) {
        OP_LOGE_WITH_INVALID_ATTR(K_QMMRS_OP_NAME, "group", "nullptr", "non-empty string");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (rankSize <= 0) {
        OP_LOGE_FOR_INVALID_VALUE(K_QMMRS_OP_NAME, "rank_size", std::to_string(rankSize), "positive integer");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (hcclBufferSize <= 0) {
        OP_LOGE_WITH_INVALID_ATTR(K_QMMRS_OP_NAME, "hccl_buffer_size", std::to_string(hcclBufferSize).c_str(),
                                  "positive integer");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (commMode == nullptr || std::string(commMode) != "aiv") {
        OP_LOGE_FOR_INVALID_VALUE(K_QMMRS_OP_NAME, "comm_mode", commMode != nullptr ? commMode : "nullptr", "aiv");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckShape(const aclTensor* x1, const aclTensor* x2, const aclTensor* x1Scale,
                              const aclTensor* x2Scale, const aclTensor* y, bool isTransB, int64_t rankSize)
{
    auto shapeStr = [](const aclTensor* t) {
        std::string s = "[";
        const int64_t dimNum = static_cast<int64_t>(t->GetViewShape().GetDimNum());
        for (int64_t i = 0; i < dimNum; ++i) {
            if (i != 0) {
                s += ",";
            }
            s += std::to_string(t->GetViewShape().GetDim(i));
        }
        s += "]";
        return s;
    };
    if (x1->GetViewShape().GetDimNum() != TWO_DIMS) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(K_QMMRS_OP_NAME, "x1",
                                                 (std::to_string(x1->GetViewShape().GetDimNum()) + "D").c_str(),
                                                 "The shape of x1 must be 2D");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (y->GetViewShape().GetDimNum() != TWO_DIMS) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(K_QMMRS_OP_NAME, "y",
                                                 (std::to_string(y->GetViewShape().GetDimNum()) + "D").c_str(),
                                                 "The shape of y must be 2D");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const bool isX2Nz =
        (static_cast<ge::Format>(ge::GetPrimaryFormat(x2->GetStorageFormat())) == ge::FORMAT_FRACTAL_NZ);
    const int64_t mVal = x1->GetViewShape().GetDim(DIM_ZERO);
    const int64_t kX1Logic = x1->GetViewShape().GetDim(DIM_ONE);
    int64_t nVal = y->GetViewShape().GetDim(DIM_ONE);

    const char* layoutDesc = "x2 view must be [K, N]; transposed B must be a .t() view (non-contiguous strides)";
    const int64_t x2DimNum = x2->GetViewShape().GetDimNum();
    if (x2DimNum == TWO_DIMS) {
        const int64_t kX2Logic = x2->GetViewShape().GetDim(DIM_ZERO);
        nVal = x2->GetViewShape().GetDim(DIM_ONE);
        if (kX1Logic != kX2Logic) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(K_QMMRS_OP_NAME, "x1, x2",
                                                   (shapeStr(x1) + ", " + shapeStr(x2)).c_str(), layoutDesc);
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else if (isX2Nz && x2DimNum == FOUR_DIMS) {
        if (x2->GetViewShape().GetDim(DIM_TWO) != NZ_FRACTAL_ROW ||
            x2->GetViewShape().GetDim(DIM_THREE) != NZ_FRACTAL_COL) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(K_QMMRS_OP_NAME, "x2", shapeStr(x2).c_str(),
                                                  "FRACTAL_NZ storage must be [*, *, 16, 32]");
            return ACLNN_ERR_PARAM_INVALID;
        }
        const int64_t nzD0 = x2->GetViewShape().GetDim(DIM_ZERO);
        const int64_t nzD1 = x2->GetViewShape().GetDim(DIM_ONE);
        const int64_t kt32 = (kX1Logic + NZ_FRACTAL_COL - 1) / NZ_FRACTAL_COL;
        const int64_t kt16 = (kX1Logic + NZ_FRACTAL_ROW - 1) / NZ_FRACTAL_ROW;
        if ((isTransB && nzD0 != kt32) || (!isTransB && nzD1 != kt16)) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                K_QMMRS_OP_NAME, "x1, x2", (shapeStr(x2) + ", K=" + std::to_string(kX1Logic)).c_str(), layoutDesc);
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(K_QMMRS_OP_NAME, "x2", (std::to_string(x2DimNum) + "D").c_str(),
                                                 "2D view [K, N] (ND / NZ logical) or 4D (FRACTAL_NZ storage)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (mVal % rankSize != 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(K_QMMRS_OP_NAME, "M",
                                              (std::to_string(mVal) + " % " + std::to_string(rankSize)).c_str(),
                                              "divisible by rank_size");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (y->GetViewShape().GetDim(DIM_ZERO) != mVal / rankSize) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(K_QMMRS_OP_NAME, "y", shapeStr(y).c_str(), "y must be [M/rank_size, N]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (y->GetViewShape().GetDim(DIM_ONE) != nVal) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(K_QMMRS_OP_NAME, "y", shapeStr(y).c_str(), "y.N must be equal to x2.N");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (x1Scale->GetViewShape().GetDimNum() != THREE_DIMS || x2Scale->GetViewShape().GetDimNum() != THREE_DIMS) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(K_QMMRS_OP_NAME, "x1_scale, x2_scale",
                                               (shapeStr(x1Scale) + ", " + shapeStr(x2Scale)).c_str(),
                                               "scale must be 3D [dim0, kd, 2]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t kd = x1Scale->GetViewShape().GetDim(DIM_ONE);
    if (x1Scale->GetViewShape().GetDim(DIM_ZERO) != mVal || x1Scale->GetViewShape().GetDim(DIM_TWO) != SCALE_LAST_DIM) {
        OP_LOGE_FOR_INVALID_SHAPE(K_QMMRS_OP_NAME, "x1_scale", shapeStr(x1Scale).c_str(),
                                  ("[" + std::to_string(mVal) + "," + std::to_string(kd) + ",2]").c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t x2ScaleDim0 = isTransB ? nVal : kd;
    const int64_t x2ScaleDim1 = isTransB ? kd : nVal;
    if (x2Scale->GetViewShape().GetDim(DIM_ZERO) != x2ScaleDim0 ||
        x2Scale->GetViewShape().GetDim(DIM_ONE) != x2ScaleDim1 ||
        x2Scale->GetViewShape().GetDim(DIM_TWO) != SCALE_LAST_DIM) {
        OP_LOGE_FOR_INVALID_SHAPE(
            K_QMMRS_OP_NAME, "x2_scale", shapeStr(x2Scale).c_str(),
            ("[" + std::to_string(x2ScaleDim0) + "," + std::to_string(x2ScaleDim1) + ",2]").c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckOptionalParams(const aclTensor* biasOptional, const aclTensor* amaxOutOptional)
{
    if (biasOptional != nullptr) {
        OP_LOGE_FOR_INVALID_VALUE(K_QMMRS_OP_NAME, "bias", "non-nullptr", "nullptr (bias is not supported)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (amaxOutOptional == nullptr) {
        return ACLNN_SUCCESS;
    }
    if (amaxOutOptional->GetDataType() != op::DataType::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE(K_QMMRS_OP_NAME, "amax_out",
                                  std::to_string(static_cast<int>(amaxOutOptional->GetDataType())), "FP32");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (amaxOutOptional->GetViewShape().GetDimNum() != 1 || amaxOutOptional->GetViewShape().GetDim(0) != 0 ||
        !amaxOutOptional->IsEmpty()) {
        OP_LOGE_FOR_INVALID_SHAPE(K_QMMRS_OP_NAME, "amax_out", "non-empty", "[0] (empty placeholder)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

extern "C" void __attribute__((weak)) NnopbaseSetHcclServerType(void* executor, NnopbaseHcclServerType sType);

extern "C" aclnnStatus aclnnQuantMatmulReduceScatterV3GetWorkspaceSize(
    const aclTensor* context, const aclTensor* x1, const aclTensor* x2, const aclTensor* biasOptional,
    const aclTensor* x1ScaleOptional, const aclTensor* x2ScaleOptional, const char* group, int64_t rankSize,
    int64_t hcclBufferSize, int64_t groupSize, const char* commMode, const aclTensor* output,
    const aclTensor* amaxOutOptional, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_LOGD("aclnnQuantMatmulReduceScatterV3GetWorkspaceSize start");
    if (context == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(K_QMMRS_OP_NAME, "context");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (x1 == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(K_QMMRS_OP_NAME, "x1");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (x2 == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(K_QMMRS_OP_NAME, "x2");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (x1ScaleOptional == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(K_QMMRS_OP_NAME, "x1_scale");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (x2ScaleOptional == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(K_QMMRS_OP_NAME, "x2_scale");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (output == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(K_QMMRS_OP_NAME, "output");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (workspaceSize == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(K_QMMRS_OP_NAME, "workspaceSize");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (executor == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(K_QMMRS_OP_NAME, "executor");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    aclnnStatus checkRet = CheckDtypeAndFormat(x1, x2, x1ScaleOptional, x2ScaleOptional, output);
    CHECK_RET(checkRet == ACLNN_SUCCESS, checkRet);
    checkRet = CheckAttrs(group, rankSize, hcclBufferSize, groupSize, commMode);
    CHECK_RET(checkRet == ACLNN_SUCCESS, checkRet);
    checkRet = CheckOptionalParams(biasOptional, amaxOutOptional);
    CHECK_RET(checkRet == ACLNN_SUCCESS, checkRet);
    OP_LOGD("aclnnQuantMatmulReduceScatterV3GetWorkspaceSize: x2Format=%d",
            static_cast<int>(ge::GetPrimaryFormat(x2->GetStorageFormat())));
    const bool isX2Nz =
        (static_cast<ge::Format>(ge::GetPrimaryFormat(x2->GetStorageFormat())) == ge::FORMAT_FRACTAL_NZ);

    if (x1->GetViewShape().GetDimNum() != TWO_DIMS) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(K_QMMRS_OP_NAME, "x1",
                                                 (std::to_string(x1->GetViewShape().GetDimNum()) + "D").c_str(),
                                                 "x1 must be 2D before transB inference");
        return ACLNN_ERR_PARAM_INVALID;
    }
    // x1 不能传转置 view：方阵时 shape 校验分不出方向，这里按 stride 判定
    if (Ops::Transformer::IsTransposeLastTwoDims(x1)) {
        OP_LOGE_FOR_INVALID_STRIDE(K_QMMRS_OP_NAME, "x1", op::ToString(x1->GetViewStrides()).GetString(),
                                   "non-transposed [M, K] (transposed x1 is not supported)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (x1ScaleOptional->GetViewShape().GetDimNum() != THREE_DIMS ||
        x2ScaleOptional->GetViewShape().GetDimNum() != THREE_DIMS) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(K_QMMRS_OP_NAME, "x1_scale, x2_scale",
                                                 (std::to_string(x1ScaleOptional->GetViewShape().GetDimNum()) + "D, " +
                                                  std::to_string(x2ScaleOptional->GetViewShape().GetDimNum()) + "D")
                                                     .c_str(),
                                                 "x1_scale/x2_scale must be 3D before transB inference");
        return ACLNN_ERR_PARAM_INVALID;
    }

    const int64_t kd = x1ScaleOptional->GetViewShape().GetDim(DIM_ONE);
    const int64_t kX1 = x1->GetViewShape().GetDim(DIM_ONE);
    const bool scaleIsTransView = MC2Aclnn::IsNeedScaleTrans(x2ScaleOptional);
    const int64_t scaleD0 = x2ScaleOptional->GetViewShape().GetDim(DIM_ZERO);
    const int64_t scaleD1 = x2ScaleOptional->GetViewShape().GetDim(DIM_ONE);
    const bool scaleTrans = scaleIsTransView || (scaleD1 == kd && scaleD0 != kd);
    const bool scaleNonTrans = !scaleIsTransView && (scaleD0 == kd && scaleD1 != kd);

    bool isTransB = false;
    const int64_t x2DimNum = x2->GetViewShape().GetDimNum();
    if (x2DimNum == TWO_DIMS) {
        isTransB = Ops::Transformer::IsTransposeLastTwoDims(x2);
        OP_LOGD("aclnnQuantMatmulReduceScatterV3: x2 is 2D view, isTransB(stride)=%d", static_cast<int>(isTransB));
    } else if (isX2Nz && x2DimNum == FOUR_DIMS) {
        // NZ 4D storage：转置 [N,K] -> (ceil(K/32), ceil(N/16), 16, 32)；
        //                非转置 [K,N] -> (ceil(N/32), ceil(K/16), 16, 32)
        const int64_t nzD0 = x2->GetViewShape().GetDim(DIM_ZERO);
        const int64_t nzD1 = x2->GetViewShape().GetDim(DIM_ONE);
        // 分形块数按逻辑 K 计算，scale 的 kd 只用于 scale 校验。
        const int64_t kt32 = (kX1 + NZ_FRACTAL_COL - 1) / NZ_FRACTAL_COL;
        const int64_t kt16 = (kX1 + NZ_FRACTAL_ROW - 1) / NZ_FRACTAL_ROW;
        const bool matchTrans = (nzD0 == kt32);
        const bool matchNonTrans = (nzD1 == kt16);
        if (matchTrans && matchNonTrans) {
            // K==N 方阵两种分形布局相同，用 x2_scale 方向消歧。
            if (scaleTrans && !scaleNonTrans) {
                isTransB = true;
            } else if (scaleNonTrans && !scaleTrans) {
                isTransB = false;
            } else {
                OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                        "aclnnQuantMatmulReduceScatterV3: 4D FRACTAL_NZ layout is ambiguous for K==N "
                        "(nzD0=%ld, nzD1=%ld) and x2_scale cannot determine transB; pass a 2D logical view [K,N] "
                        "(.t() for transposed B) instead",
                        nzD0, nzD1);
                return ACLNN_ERR_PARAM_INVALID;
            }
        } else if (matchTrans) {
            isTransB = true;
        } else if (matchNonTrans) {
            isTransB = false;
        } else {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "aclnnQuantMatmulReduceScatterV3: 4D FRACTAL_NZ layout does not match logical K=%ld "
                    "(nzD0=%ld, nzD1=%ld, expected kt32=%ld, kt16=%ld)",
                    kX1, nzD0, nzD1, kt32, kt16);
            return ACLNN_ERR_PARAM_INVALID;
        }
        OP_LOGD("aclnnQuantMatmulReduceScatterV3: x2 is 4D NZ storage view, isTransB(fractal)=%d",
                static_cast<int>(isTransB));
    } else {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "aclnnQuantMatmulReduceScatterV3: x2 view must be 2D [K,N] (ND / NZ logical) or 4D FRACTAL_NZ "
                "storage, but got %ldD",
                x2DimNum);
        return ACLNN_ERR_PARAM_INVALID;
    }

    const aclTensor* transX2Scale = x2ScaleOptional;
    if (MC2Aclnn::IsNeedScaleTrans(x2ScaleOptional)) {
        transX2Scale = TransX2Tensor(x2ScaleOptional);
        if (transX2Scale == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "TransX2Tensor failed for x2ScaleOptional.");
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }

    aclnnStatus checkShapeRet = CheckShape(x1, x2, x1ScaleOptional, transX2Scale, output, isTransB, rankSize);
    CHECK_RET(checkShapeRet == ACLNN_SUCCESS, checkShapeRet);

    auto tempX2 = x2;
    const aclTensor* transX2 = nullptr;
    if (isTransB && x2DimNum == TWO_DIMS) {
        transX2 = TransX2Tensor(x2);
        if (transX2 == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "TransX2Tensor failed for x2.");
            return ACLNN_ERR_INNER_NULLPTR;
        }
        tempX2 = transX2;
    }
    if (isX2Nz) {
        // CopyTensor 会新建最终 4D 描述符，中间 2D view 用完即释放。
        tempX2 = CopyTensor(tempX2);
        if (transX2 != nullptr) {
            aclDestroyTensor(const_cast<aclTensor*>(transX2));
            transX2 = nullptr;
        }
        if (tempX2 == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "CopyTensor failed for x2.");
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }

    constexpr char FIXED_REDUCE_OP[] = "sum";
    constexpr bool kIsTransA = false;
    const int64_t outDtype = static_cast<int64_t>(output->GetDataType());
    aclnnStatus ret = aclnnInnerMatmulReduceScatterV3GetWorkspaceSize(
        context, x1, tempX2, biasOptional, x1ScaleOptional, transX2Scale, const_cast<char*>(group),
        const_cast<char*>(FIXED_REDUCE_OP), hcclBufferSize, kIsTransA, isTransB, rankSize, groupSize, outDtype,
        const_cast<char*>(commMode), const_cast<aclTensor*>(output), amaxOutOptional, workspaceSize, executor);
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER, "aclnnInnerMatmulReduceScatterV3GetWorkspaceSize failed, ret=%d", ret);
        return ACLNN_ERR_INNER;
    }
    OP_LOGD("aclnnQuantMatmulReduceScatterV3GetWorkspaceSize end: workspaceSize=%lu", *workspaceSize);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnQuantMatmulReduceScatterV3(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                       const aclrtStream stream)
{
    OP_LOGD("aclnnQuantMatmulReduceScatterV3 start");
    if (executor == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "aclnnQuantMatmulReduceScatterV3: executor is null.");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (NnopbaseSetHcclServerType != nullptr) {
        NnopbaseSetHcclServerType(executor, NnopbaseHcclServerType::NNOPBASE_HCCL_SERVER_TYPE_MTE);
    }
    aclnnStatus ret = aclnnInnerMatmulReduceScatterV3(workspace, workspaceSize, executor, stream);
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER, "aclnnInnerMatmulReduceScatterV3 failed, ret=%d", ret);
        return ACLNN_ERR_INNER;
    }
    OP_LOGD("aclnnQuantMatmulReduceScatterV3 end");
    return ACLNN_SUCCESS;
}
