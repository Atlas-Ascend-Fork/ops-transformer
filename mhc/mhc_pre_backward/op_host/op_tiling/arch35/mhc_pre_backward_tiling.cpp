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
 * \file mhc_pre_backward_tiling.cpp
 * \brief
 */
#include "mhc_pre_backward_tiling.h"
#include "../../../op_kernel/arch35/mhc_pre_backward_tiling_key.h"
#include "../../../op_kernel/arch35/mhc_pre_backward_schedule_constants.h"
#include "op_host/tiling_templates_registry.h"
#include "register/op_def_registry.h"
#include "platform/platform_infos_def.h"
#include "err/ops_err.h"
#include <vector>

namespace optiling {

using namespace Ops::Transformer::OpTiling;
using MhcPreBackward::BS_BLOCK_SIZE;
using MhcPreBackward::MAX_PHI_ACCUMULATION_SLICES;
const constexpr int64_t BSD_DIM_NUM = 3;
const constexpr int64_t BSNN_DIM_NUM = 4;
const constexpr int64_t TD_DIM_NUM = 2;
const constexpr int64_t TN_DIM_NUM = 2;
const constexpr int64_t TNN_DIM_NUM = 3;
const constexpr uint32_t GRAD_H_IN_INDEX = 3;
const constexpr uint32_t GRAD_H_POST_INDEX = 4;
const constexpr uint32_t GRAD_H_RES_INDEX = 5;
const constexpr uint32_t INPUT_X_INDEX = 0;
const constexpr uint32_t PHI_INDEX = 1;
const constexpr uint32_t ALPHA_INDEX = 2;
const constexpr uint32_t INV_RMS_INDEX = 6;
const constexpr uint32_t H_MIX_INDEX = 7;
const constexpr uint32_t H_PRE_INDEX = 8;
const constexpr uint32_t H_POST_INDEX = 9;
const constexpr uint32_t GAMMA_INDEX = 10;
const constexpr uint32_t GRAD_X_POST_INDEX = 11;
const constexpr uint32_t GRAD_X_INDEX = 0;
const constexpr uint32_t GRAD_PHI_INDEX = 1;
const constexpr uint32_t GRAD_ALPHA_INDEX = 2;
const constexpr uint32_t GRAD_BIAS_INDEX = 3;
const constexpr uint32_t GRAD_GAMMA_INDEX = 4;

const constexpr int64_t INDEX_B = 0;
const constexpr int64_t INDEX_S = 1;
const constexpr int64_t INDEX_D = 2;

const constexpr int64_t INDEX_T = 0;
const constexpr int64_t INDEX_N = 1;
const constexpr int64_t INDEX_D_TND = 1;

const constexpr uint32_t MIN_D_LENGTH = 1;
const constexpr uint32_t MAX_D_LENGTH = 16384;
const constexpr uint32_t D_ALIGN = 64;

const constexpr uint32_t DEFAULT_TILING_PRIORITY = 1000;
const constexpr float DEFAULT_HC_EPS = 1e-6f;
const constexpr int64_t IMPL_MODE_FP32 = 0;
const constexpr int64_t IMPL_MODE_HF32 = 1;
const constexpr uint32_t IMPL_MODE_ATTR_INDEX = 1;
const constexpr uint32_t HMIX_LINEAR_TERM = 2U;

const constexpr uint32_t ALPHA_GRAD_CORE_FACTOR = MhcPreBackward::ALPHA_PARTIAL_ELEMENTS;
const constexpr uint64_t SYSTEM_WORKSPACE_SIZE = 40 * 1024 * 1024;
const constexpr int32_t SCHEDULE_MODE = 1;

const constexpr uint32_t C0_SET_SHAPE_N = MhcPreBackward::DIRECT_CV_TILE_COLS;
const constexpr uint32_t C0_TO_V2_ROWS = MhcPreBackward::DIRECT_CV_TILE_ROWS;

constexpr uint32_t WAVE_INPUT_SLOT_BYTES = 16U * 1024U;
constexpr uint32_t WAVE_OUTPUT_SLOT_BYTES = 8U * 1024U;
constexpr uint32_t WAVE_BIAS_STATE_BYTES = 2U * ALPHA_GRAD_CORE_FACTOR * sizeof(float);

const constexpr uint32_t C0_BASE_M = 256U;
const constexpr uint32_t C0_BASE_N = 128U;
const constexpr uint32_t C0_BASE_K = 32U;
const constexpr uint32_t C0_L1_K = 64U;
const constexpr uint32_t C0_DEPTH_A1 = 2U;
const constexpr uint32_t C0_DEPTH_B1 = 2U;
const constexpr uint32_t C0_DB_L0A = 2U;
const constexpr uint32_t C0_DB_L0B = 2U;
const constexpr uint32_t C0_DB_L0C = 2U;

const constexpr uint32_t C1_BASE_M = 128U;
const constexpr uint32_t C1_BASE_N = 128U;
const constexpr uint32_t C1_BASE_K = 64U;
const constexpr uint32_t C1_L1_K = 128U;
const constexpr uint32_t C1_DEPTH_A1 = 2U;
const constexpr uint32_t C1_DEPTH_B1 = 2U;
const constexpr uint32_t C1_DB_L0A = 2U;
const constexpr uint32_t C1_DB_L0B = 2U;
const constexpr uint32_t C1_DB_L0C = 2U;

static constexpr bool IsC0PanelRowsSupported(uint32_t baseM)
{
    return baseM >= C0_TO_V2_ROWS && baseM % C0_TO_V2_ROWS == 0U && BS_BLOCK_SIZE % baseM == 0U;
}

struct DirectCvWorkBytes {
    uint64_t vectorBytes;
    uint64_t rowBytes;
};

static constexpr DirectCvWorkBytes GetDirectCvWorkBytes(uint64_t heads)
{
    const uint64_t preBytes = heads * MhcPreBackward::DIRECT_CV_PRE_BYTES_PER_HEAD;
    return {MhcPreBackward::DIRECT_CV_VECTOR_FIXED_BYTES + preBytes,
            MhcPreBackward::DIRECT_CV_ROW_FIXED_BYTES + preBytes};
}

REGISTER_OPS_TILING_TEMPLATE(MhcPreBackward, MhcPreBackwardTiling, DEFAULT_TILING_PRIORITY);

ge::graphStatus MhcPreBackwardTiling::GetPlatformInfo()
{
    const auto* compileInfo = context_->GetCompileInfo<MhcPreBackwardCompileInfo>();
    OP_CHECK_IF(compileInfo == nullptr, OP_LOGE(context_->GetNodeName(), "get compile info failed"),
                return ge::GRAPH_FAILED);

    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context_->GetNodeName(), "get platform info failed"),
                return ge::GRAPH_FAILED);
    platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);

    uint64_t aicNum = compileInfo->aicNum != 0U ? compileInfo->aicNum : ascendcPlatform.GetCoreNumAic();
    uint64_t aivNum = compileInfo->aivNum != 0U ? compileInfo->aivNum : ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(aicNum == 0U || aivNum == 0U || aicNum > UINT32_MAX || aivNum > UINT32_MAX,
                OP_LOGE(context_->GetNodeName(), "invalid core count, aic=%lu, aiv=%lu", aicNum, aivNum),
                return ge::GRAPH_FAILED);
    blockDim_ = static_cast<uint32_t>(aicNum);
    vecCoreNum_ = static_cast<uint32_t>(aivNum);

    auto getMemorySize = [&ascendcPlatform](uint64_t parsedSize, platform_ascendc::CoreMemType type) {
        if (parsedSize != 0U) {
            return parsedSize;
        }
        uint64_t platformSize = 0U;
        ascendcPlatform.GetCoreMemSize(type, platformSize);
        return platformSize;
    };
    ubSize_ = getMemorySize(compileInfo->ubSize, platform_ascendc::CoreMemType::UB);
    l1Size_ = getMemorySize(compileInfo->l1Size, platform_ascendc::CoreMemType::L1);
    const uint64_t l2Size = getMemorySize(compileInfo->l2Size, platform_ascendc::CoreMemType::L2);
    l0ASize_ = getMemorySize(compileInfo->l0ASize, platform_ascendc::CoreMemType::L0_A);
    l0BSize_ = getMemorySize(compileInfo->l0BSize, platform_ascendc::CoreMemType::L0_B);
    l0CSize_ = getMemorySize(compileInfo->l0CSize, platform_ascendc::CoreMemType::L0_C);
    OP_CHECK_IF(ubSize_ == 0U || l1Size_ == 0U || l0ASize_ == 0U || l0BSize_ == 0U || l0CSize_ == 0U,
                OP_LOGE(context_->GetNodeName(), "invalid platform memory, ub=%lu, l1=%lu, l0a=%lu, l0b=%lu, l0c=%lu",
                        ubSize_, l1Size_, l0ASize_, l0BSize_, l0CSize_),
                return ge::GRAPH_FAILED);
    OP_LOGI(context_->GetNodeName(), "platform info: aic=%u, aiv=%u, ub=%lu, l1=%lu, l2=%lu, l0a=%lu, l0b=%lu, l0c=%lu",
            blockDim_, vecCoreNum_, ubSize_, l1Size_, l2Size, l0ASize_, l0BSize_, l0CSize_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MhcPreBackwardTiling::GetInputTensors(const gert::Tensor*& gradHInTensor,
                                                      const gert::Tensor*& gradHPostTensor,
                                                      const gert::Tensor*& gradHResTensor)
{
    gradHInTensor = context_->GetDynamicInputTensor(GRAD_H_IN_INDEX, 0);
    if (gradHInTensor == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "grad_h_in", "must not be null");
        return ge::GRAPH_FAILED;
    }
    gradHPostTensor = context_->GetDynamicInputTensor(GRAD_H_POST_INDEX, 0);
    if (gradHPostTensor == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "grad_h_post", "must not be null");
        return ge::GRAPH_FAILED;
    }
    gradHResTensor = context_->GetDynamicInputTensor(GRAD_H_RES_INDEX, 0);
    if (gradHResTensor == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "grad_h_res", "must not be null");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MhcPreBackwardTiling::ValidateInputDims(int64_t gradHInDims, int64_t gradHPostDims,
                                                        int64_t gradHResDims)
{
    // Arch35 implements only dense residual layouts. Keep this check before
    // the layout parsers, which read layout-specific dimensions.
    const bool validBSD = gradHInDims == BSD_DIM_NUM && gradHPostDims == BSD_DIM_NUM && gradHResDims == BSNN_DIM_NUM;
    const bool validTND = gradHInDims == TD_DIM_NUM && gradHPostDims == TN_DIM_NUM && gradHResDims == TNN_DIM_NUM;
    if (!validBSD && !validTND) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            context_->GetNodeName(), "grad_h_in/grad_h_post/grad_h_res",
            ("gradHIn=" + std::to_string(gradHInDims) + ", gradHPost=" + std::to_string(gradHPostDims) +
             ", gradHRes=" + std::to_string(gradHResDims))
                .c_str(),
            "arch35 requires BSD dense shapes (3D, 3D, 4D) or TND dense shapes (2D, 2D, 3D)");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MhcPreBackwardTiling::ParseBSDFormat(const gert::Tensor* gradHInTensor,
                                                     const gert::Tensor* gradHPostTensor,
                                                     const gert::Tensor* gradHResTensor)
{
    const auto& gradHInShape = gradHInTensor->GetStorageShape();
    const int64_t batchDim = gradHInShape.GetDim(INDEX_B);
    const int64_t sequenceDim = gradHInShape.GetDim(INDEX_S);
    if (batchDim <= 0 || sequenceDim <= 0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "grad_h_in", "BSD",
                                              "batch and sequence must be positive");
        return ge::GRAPH_FAILED;
    }
    uint64_t batch = static_cast<uint64_t>(batchDim);
    uint64_t sequence = static_cast<uint64_t>(sequenceDim);
    D_ = gradHInTensor->GetStorageShape().GetDim(INDEX_D);
    N_ = gradHPostTensor->GetStorageShape().GetDim(INDEX_D);

    if (gradHPostTensor->GetStorageShape().GetDim(INDEX_B) != batch ||
        gradHPostTensor->GetStorageShape().GetDim(INDEX_S) != sequence) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            context_->GetNodeName(), "grad_h_post",
            ("[B, S] = [" + std::to_string(gradHPostTensor->GetStorageShape().GetDim(INDEX_B)) + ", " +
             std::to_string(gradHPostTensor->GetStorageShape().GetDim(INDEX_S)) + "]")
                .c_str(),
            ("The first two dims of grad_h_post must align with grad_h_in: [B, S] = [" + std::to_string(batch) + ", " +
             std::to_string(sequence) + "]")
                .c_str());
        return ge::GRAPH_FAILED;
    }
    if (gradHResTensor->GetStorageShape().GetDim(0) != batch ||
        gradHResTensor->GetStorageShape().GetDim(1) != sequence || gradHResTensor->GetStorageShape().GetDim(2) != N_ ||
        gradHResTensor->GetStorageShape().GetDim(3) != N_) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            context_->GetNodeName(), "grad_h_res",
            ("[" + std::to_string(gradHResTensor->GetStorageShape().GetDim(0)) + ", " +
             std::to_string(gradHResTensor->GetStorageShape().GetDim(1)) + ", " +
             std::to_string(gradHResTensor->GetStorageShape().GetDim(2)) + ", " +
             std::to_string(gradHResTensor->GetStorageShape().GetDim(3)) + "]")
                .c_str(),
            ("The shape of grad_h_res must be [B, S, N, N] = [" + std::to_string(batch) + ", " +
             std::to_string(sequence) + ", " + std::to_string(N_) + ", " + std::to_string(N_) + "]")
                .c_str());
        return ge::GRAPH_FAILED;
    }
    totalLength_ = batch * sequence;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MhcPreBackwardTiling::ParseTNDFormat(const gert::Tensor* gradHInTensor,
                                                     const gert::Tensor* gradHPostTensor,
                                                     const gert::Tensor* gradHResTensor)
{
    const int64_t tDim = gradHInTensor->GetStorageShape().GetDim(INDEX_T);
    if (tDim <= 0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "grad_h_in", "TND", "T must be positive");
        return ge::GRAPH_FAILED;
    }
    uint64_t t = static_cast<uint64_t>(tDim);
    D_ = gradHInTensor->GetStorageShape().GetDim(INDEX_D_TND);
    N_ = gradHPostTensor->GetStorageShape().GetDim(INDEX_N);

    if (gradHPostTensor->GetStorageShape().GetDim(INDEX_T) != t) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            context_->GetNodeName(), "grad_h_post",
            std::to_string(gradHPostTensor->GetStorageShape().GetDim(INDEX_T)).c_str(),
            ("The dim 0 of grad_h_post must align with grad_h_in: T = " + std::to_string(t)).c_str());
        return ge::GRAPH_FAILED;
    }
    if (gradHResTensor->GetStorageShape().GetDim(0) != t || gradHResTensor->GetStorageShape().GetDim(1) != N_ ||
        gradHResTensor->GetStorageShape().GetDim(2) != N_) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "grad_h_res",
                                              ("[" + std::to_string(gradHResTensor->GetStorageShape().GetDim(0)) +
                                               ", " + std::to_string(gradHResTensor->GetStorageShape().GetDim(1)) +
                                               ", " + std::to_string(gradHResTensor->GetStorageShape().GetDim(2)) + "]")
                                                  .c_str(),
                                              ("The shape of grad_h_res must be [T, N, N] = [" + std::to_string(t) +
                                               ", " + std::to_string(N_) + ", " + std::to_string(N_) + "]")
                                                  .c_str());
        return ge::GRAPH_FAILED;
    }
    totalLength_ = t;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MhcPreBackwardTiling::ValidateShapeParams()
{
    if (N_ != 4U && N_ != 6U && N_ != 8U) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(N_).c_str(),
                                              "N in x shape must be 4, 6 or 8");
        return ge::GRAPH_FAILED;
    }
    if (D_ < MIN_D_LENGTH || D_ > MAX_D_LENGTH || D_ % D_ALIGN != 0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            context_->GetNodeName(), "x", std::to_string(D_).c_str(),
            ("D in x shape must be in [" + std::to_string(MIN_D_LENGTH) + ", " + std::to_string(MAX_D_LENGTH) +
             "] and a multiple of " + std::to_string(D_ALIGN))
                .c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MhcPreBackwardTiling::ValidateAllShapes(bool isTND)
{
    const uint64_t totalLength = totalLength_;
    const uint64_t n = N_;
    const uint64_t d = D_;
    const uint64_t fusionSize = fusionSize_;
    const uint64_t nD = n * d;

    auto checkShape = [&](const auto* shapePtr, const std::vector<int64_t>& expected, const char* name,
                          bool optional) -> bool {
        if (shapePtr == nullptr) {
            if (optional) {
                return true;
            }
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), name, "shape must not be null");
            return false;
        }
        const auto shape = shapePtr->GetStorageShape();
        if (shape.GetDimNum() != expected.size()) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), name,
                                                  std::to_string(shape.GetDimNum()).c_str(),
                                                  ("expected rank " + std::to_string(expected.size())).c_str());
            return false;
        }
        for (size_t i = 0; i < expected.size(); ++i) {
            if (shape.GetDim(i) != expected[i]) {
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    context_->GetNodeName(), name, std::to_string(shape.GetDim(i)).c_str(),
                    ("dimension " + std::to_string(i) + " must be " + std::to_string(expected[i])).c_str());
                return false;
            }
        }
        return true;
    };

    // totalLength_ does not retain B and S separately. Read them from grad_h_in for BSND.
    std::vector<int64_t> expectedX;
    std::vector<int64_t> expectedGradHIn;
    std::vector<int64_t> expectedGradHPost;
    std::vector<int64_t> expectedGradHRes;
    std::vector<int64_t> expectedInvRms;
    std::vector<int64_t> expectedHMix;
    std::vector<int64_t> expectedHPre;
    if (isTND) {
        expectedX = {static_cast<int64_t>(totalLength), static_cast<int64_t>(n), static_cast<int64_t>(d)};
        expectedGradHIn = {static_cast<int64_t>(totalLength), static_cast<int64_t>(d)};
        expectedGradHPost = {static_cast<int64_t>(totalLength), static_cast<int64_t>(n)};
        expectedGradHRes = {static_cast<int64_t>(totalLength), static_cast<int64_t>(n), static_cast<int64_t>(n)};
        expectedInvRms = {static_cast<int64_t>(totalLength)};
        expectedHMix = {static_cast<int64_t>(totalLength), static_cast<int64_t>(fusionSize)};
        expectedHPre = {static_cast<int64_t>(totalLength), static_cast<int64_t>(n)};
    } else {
        const auto* gradHInShape = context_->GetInputShape(GRAD_H_IN_INDEX);
        if (gradHInShape == nullptr || gradHInShape->GetStorageShape().GetDimNum() != BSD_DIM_NUM) {
            OP_LOGE(context_->GetNodeName(), "grad_h_in shape is unavailable for BSND validation");
            return ge::GRAPH_FAILED;
        }
        const uint64_t batch = gradHInShape->GetStorageShape().GetDim(INDEX_B);
        const uint64_t sequence = gradHInShape->GetStorageShape().GetDim(INDEX_S);
        expectedX = {static_cast<int64_t>(batch), static_cast<int64_t>(sequence), static_cast<int64_t>(n),
                     static_cast<int64_t>(d)};
        expectedGradHIn = {static_cast<int64_t>(batch), static_cast<int64_t>(sequence), static_cast<int64_t>(d)};
        expectedGradHPost = {static_cast<int64_t>(batch), static_cast<int64_t>(sequence), static_cast<int64_t>(n)};
        expectedGradHRes = {static_cast<int64_t>(batch), static_cast<int64_t>(sequence), static_cast<int64_t>(n),
                            static_cast<int64_t>(n)};
        expectedInvRms = {static_cast<int64_t>(batch), static_cast<int64_t>(sequence)};
        expectedHMix = {static_cast<int64_t>(batch), static_cast<int64_t>(sequence), static_cast<int64_t>(fusionSize)};
        expectedHPre = {static_cast<int64_t>(batch), static_cast<int64_t>(sequence), static_cast<int64_t>(n)};
    }

    if (!checkShape(context_->GetInputShape(INPUT_X_INDEX), expectedX, "x", false) ||
        !checkShape(context_->GetInputShape(PHI_INDEX), {static_cast<int64_t>(fusionSize), static_cast<int64_t>(nD)},
                    "phi", false) ||
        !checkShape(context_->GetInputShape(ALPHA_INDEX), {3}, "alpha", false) ||
        !checkShape(context_->GetInputShape(GRAD_H_IN_INDEX), expectedGradHIn, "grad_h_in", false) ||
        !checkShape(context_->GetInputShape(GRAD_H_POST_INDEX), expectedGradHPost, "grad_h_post", false) ||
        !checkShape(context_->GetInputShape(GRAD_H_RES_INDEX), expectedGradHRes, "grad_h_res", false) ||
        !checkShape(context_->GetInputShape(INV_RMS_INDEX), expectedInvRms, "inv_rms", false) ||
        !checkShape(context_->GetInputShape(H_MIX_INDEX), expectedHMix, "h_mix", false) ||
        !checkShape(context_->GetInputShape(H_PRE_INDEX), expectedHPre, "h_pre", false) ||
        !checkShape(context_->GetInputShape(H_POST_INDEX), expectedHPre, "h_post", false)) {
        return ge::GRAPH_FAILED;
    }

    const auto* gammaShape = context_->GetInputShape(GAMMA_INDEX);
    const auto* gradXPostShape = context_->GetInputShape(GRAD_X_POST_INDEX);
    if (!checkShape(gammaShape, {static_cast<int64_t>(n), static_cast<int64_t>(d)}, "gamma", true) ||
        !checkShape(gradXPostShape, expectedX, "grad_x_post", true)) {
        return ge::GRAPH_FAILED;
    }

    if (!checkShape(context_->GetOutputShape(GRAD_X_INDEX), expectedX, "grad_x", false) ||
        !checkShape(context_->GetOutputShape(GRAD_PHI_INDEX),
                    {static_cast<int64_t>(fusionSize), static_cast<int64_t>(nD)}, "grad_phi", false) ||
        !checkShape(context_->GetOutputShape(GRAD_ALPHA_INDEX), {3}, "grad_alpha", false) ||
        !checkShape(context_->GetOutputShape(GRAD_BIAS_INDEX), {static_cast<int64_t>(fusionSize)}, "grad_bias",
                    false)) {
        return ge::GRAPH_FAILED;
    }
    const auto* gradGammaShape = context_->GetOutputShape(GRAD_GAMMA_INDEX);
    if (gammaShape != nullptr &&
        (gradGammaShape == nullptr ||
         !checkShape(gradGammaShape, {static_cast<int64_t>(n), static_cast<int64_t>(d)}, "grad_gamma", false))) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "gamma/grad_gamma", "optional",
                                              "grad_gamma is required with gamma and must have shape [N, D]");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

void MhcPreBackwardTiling::SetMmConfig()
{
    constexpr uint64_t elementBytes = sizeof(float);
    constexpr uint64_t fastL1Bytes =
        (C1_DEPTH_A1 + C1_DEPTH_B1) * static_cast<uint64_t>(C1_BASE_M) * C1_L1_K * elementBytes;
    constexpr uint64_t sharedL1Bytes = static_cast<uint64_t>(BS_BLOCK_SIZE) * C1_BASE_N * elementBytes;
    constexpr uint64_t fastL0ABytes = static_cast<uint64_t>(C1_DB_L0A) * C1_BASE_N * C1_BASE_K * elementBytes;
    constexpr uint64_t fastL0BBytes = static_cast<uint64_t>(C1_DB_L0B) * C1_BASE_M * C1_BASE_K * elementBytes;
    constexpr uint64_t fastL0CBytes = static_cast<uint64_t>(C1_DB_L0C) * C1_BASE_M * C1_BASE_N * elementBytes;
    // 保持L1K128的原D范围及精度策略，MMAD粒度由C1_BASE_K决定。
    // C1按逻辑[F, ND]计算；当前baseM/baseN相等，共享L0按最大工作集分配。
    const bool useC1L1K128Workload =
        (implMode_ == IMPL_MODE_HF32 && D_ >= 1024U) || (implMode_ != IMPL_MODE_HF32 && D_ >= 2560U);
    const bool fastC1 = fusionSize_ <= C1_BASE_M && useC1L1K128Workload && fastL1Bytes + sharedL1Bytes <= l1Size_ &&
                        fastL0ABytes <= l0ASize_ && fastL0BBytes <= l0BSize_ && fastL0CBytes <= l0CSize_;
    tilingData_.mmConfigC0.set_baseM(C0_BASE_M);
    tilingData_.mmConfigC0.set_baseN(C0_BASE_N);
    tilingData_.mmConfigC0.set_baseK(C0_BASE_K);
    tilingData_.mmConfigC0.set_l1K(C0_L1_K);
    tilingData_.mmConfigC0.set_depthA1(C0_DEPTH_A1);
    tilingData_.mmConfigC0.set_depthB1(C0_DEPTH_B1);
    tilingData_.mmConfigC0.set_dbL0A(C0_DB_L0A);
    tilingData_.mmConfigC0.set_dbL0B(C0_DB_L0B);
    tilingData_.mmConfigC0.set_dbL0C(C0_DB_L0C);

    tilingData_.mmConfigC1.set_baseM(C1_BASE_M);
    tilingData_.mmConfigC1.set_baseN(C1_BASE_N);
    tilingData_.mmConfigC1.set_baseK(fastC1 ? C1_BASE_K : C0_BASE_K);
    tilingData_.mmConfigC1.set_l1K(fastC1 ? C1_L1_K : C0_L1_K);
    tilingData_.mmConfigC1.set_depthA1(C1_DEPTH_A1);
    tilingData_.mmConfigC1.set_depthB1(C1_DEPTH_B1);
    tilingData_.mmConfigC1.set_dbL0A(C1_DB_L0A);
    tilingData_.mmConfigC1.set_dbL0B(C1_DB_L0B);
    tilingData_.mmConfigC1.set_dbL0C(C1_DB_L0C);
}

ge::graphStatus MhcPreBackwardTiling::ValidateMmConfig()
{
    MMConfig& mmConfigC0_ = tilingData_.mmConfigC0;
    MMConfig& mmConfigC1_ = tilingData_.mmConfigC1;
    constexpr uint64_t elementSize = sizeof(float);

    uint64_t c0A1SingleBufferBytes =
        static_cast<uint64_t>(mmConfigC0_.get_baseM()) * mmConfigC0_.get_l1K() * elementSize;
    uint64_t c0B1SingleBufferBytes =
        static_cast<uint64_t>(mmConfigC0_.get_baseN()) * mmConfigC0_.get_l1K() * elementSize;
    uint64_t c1A1SingleBufferBytes =
        static_cast<uint64_t>(mmConfigC1_.get_baseM()) * mmConfigC1_.get_l1K() * elementSize;
    uint64_t c1B1SingleBufferBytes =
        static_cast<uint64_t>(mmConfigC1_.get_baseN()) * mmConfigC1_.get_l1K() * elementSize;
    uint64_t l1SingleBufferBytes = std::max(std::max(c0A1SingleBufferBytes, c0B1SingleBufferBytes),
                                            std::max(c1A1SingleBufferBytes, c1B1SingleBufferBytes));

    uint64_t c0A2SingleBufferBytes =
        static_cast<uint64_t>(mmConfigC0_.get_baseM()) * mmConfigC0_.get_baseK() * elementSize;
    uint64_t c0B2SingleBufferBytes =
        static_cast<uint64_t>(mmConfigC0_.get_baseN()) * mmConfigC0_.get_baseK() * elementSize;
    uint64_t c1A2SingleBufferBytes =
        static_cast<uint64_t>(mmConfigC1_.get_baseN()) * mmConfigC1_.get_baseK() * elementSize;
    uint64_t c1B2SingleBufferBytes =
        static_cast<uint64_t>(mmConfigC1_.get_baseM()) * mmConfigC1_.get_baseK() * elementSize;
    uint64_t l0ABSingleBufferBytes = std::max(std::max(c0A2SingleBufferBytes, c0B2SingleBufferBytes),
                                              std::max(c1A2SingleBufferBytes, c1B2SingleBufferBytes));

    uint64_t c0L0CSingleBufferBytes =
        static_cast<uint64_t>(mmConfigC0_.get_baseM()) * mmConfigC0_.get_baseN() * elementSize;
    uint64_t c1L0CSingleBufferBytes =
        static_cast<uint64_t>(mmConfigC1_.get_baseM()) * mmConfigC1_.get_baseN() * elementSize;
    uint64_t l0CSingleBufferBytes = std::max(c0L0CSingleBufferBytes, c1L0CSingleBufferBytes);
    uint64_t depthA1 = std::max(mmConfigC0_.get_depthA1(), mmConfigC1_.get_depthA1());
    uint64_t depthB1 = std::max(mmConfigC0_.get_depthB1(), mmConfigC1_.get_depthB1());
    uint64_t dbL0 = std::max(std::max(mmConfigC0_.get_dbL0A(), mmConfigC1_.get_dbL0A()),
                             std::max(mmConfigC0_.get_dbL0B(), mmConfigC1_.get_dbL0B()));
    uint64_t dbL0C = std::max(mmConfigC0_.get_dbL0C(), mmConfigC1_.get_dbL0C());
    uint64_t l1UsedBytes = (depthA1 + depthB1) * l1SingleBufferBytes;
    uint64_t l0ABUsedBytes = dbL0 * l0ABSingleBufferBytes;
    uint64_t l0CUsedBytes = dbL0C * l0CSingleBufferBytes;
    OP_CHECK_IF(l1UsedBytes > l1Size_ || l0ABUsedBytes > l0ASize_ || l0ABUsedBytes > l0BSize_ ||
                    l0CUsedBytes > l0CSize_ || l1UsedBytes > UINT32_MAX || l0ABUsedBytes > UINT32_MAX ||
                    l0CUsedBytes > UINT32_MAX,
                OP_LOGE(context_->GetNodeName(),
                        "MM config exceeds platform memory: L1=%lu/%lu, L0A/B=%lu/%lu/%lu, L0C=%lu/%lu", l1UsedBytes,
                        l1Size_, l0ABUsedBytes, l0ASize_, l0BSize_, l0CUsedBytes, l0CSize_),
                return ge::GRAPH_FAILED);
    const auto directCvWork = GetDirectCvWorkBytes(N_);
    const uint64_t sharedL1Bytes = static_cast<uint64_t>(BS_BLOCK_SIZE) * C1_BASE_N * elementSize;
    const bool directLayout = totalLength_ > 0U && (N_ * D_) % C1_BASE_N == 0U && D_ % D_ALIGN == 0U &&
                              IsC0PanelRowsSupported(mmConfigC0_.get_baseM()) &&
                              mmConfigC0_.get_baseN() == C0_SET_SHAPE_N &&
                              (mmConfigC1_.get_l1K() == C1_L1_K || mmConfigC1_.get_l1K() == C0_L1_K) &&
                              fusionSize_ <= mmConfigC1_.get_baseM();
    OP_CHECK_IF(!directLayout || ubSize_ < MhcPreBackward::DIRECT_CV_UB_BYTES ||
                    directCvWork.vectorBytes > MhcPreBackward::DIRECT_CV_SCRATCH_BYTES ||
                    directCvWork.rowBytes > MhcPreBackward::DIRECT_CV_SCRATCH_BYTES ||
                    l1UsedBytes + sharedL1Bytes > l1Size_,
                OP_LOGE(context_->GetNodeName(),
                        "Direct CV layout exceeds host contract: valid=%d, UB=%lu/%u, work=%lu/%lu, L1=%lu/%lu",
                        directLayout, ubSize_, MhcPreBackward::DIRECT_CV_UB_BYTES, directCvWork.vectorBytes,
                        directCvWork.rowBytes, l1UsedBytes + sharedL1Bytes, l1Size_),
                return ge::GRAPH_FAILED);
    maxBufferDepth_ = static_cast<uint32_t>(std::max(std::max(depthA1, depthB1), std::max(dbL0, dbL0C)));
    l1UsedBytes_ = static_cast<uint32_t>(l1UsedBytes);
    l1SingleBufferElems_ = static_cast<uint32_t>(l1SingleBufferBytes / elementSize);
    l1BOffsetElems_ = static_cast<uint32_t>(depthA1 * l1SingleBufferElems_);
    l0ABUsedBytes_ = static_cast<uint32_t>(l0ABUsedBytes);
    l0ABSingleBufferElems_ = static_cast<uint32_t>(l0ABSingleBufferBytes / elementSize);
    l0CUsedBytes_ = static_cast<uint32_t>(l0CUsedBytes);
    l0CSingleBufferElems_ = static_cast<uint32_t>(l0CSingleBufferBytes / elementSize);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MhcPreBackwardTiling::GetInputShape()
{
    const gert::Tensor* gradHInTensor = nullptr;
    const gert::Tensor* gradHPostTensor = nullptr;
    const gert::Tensor* gradHResTensor = nullptr;

    auto ret = GetInputTensors(gradHInTensor, gradHPostTensor, gradHResTensor);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    auto gradHInDims = gradHInTensor->GetStorageShape().GetDimNum();
    auto gradHPostDims = gradHPostTensor->GetStorageShape().GetDimNum();
    auto gradHResDims = gradHResTensor->GetStorageShape().GetDimNum();

    ret = ValidateInputDims(gradHInDims, gradHPostDims, gradHResDims);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    if (gradHInDims == BSD_DIM_NUM) {
        ret = ParseBSDFormat(gradHInTensor, gradHPostTensor, gradHResTensor);
    } else if (gradHInDims == TD_DIM_NUM) {
        ret = ParseTNDFormat(gradHInTensor, gradHPostTensor, gradHResTensor);
    }
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    ret = ValidateShapeParams();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    fusionSize_ = (HMIX_LINEAR_TERM * N_) + (N_ * N_);
    ret = ValidateAllShapes(gradHInDims == TD_DIM_NUM);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MhcPreBackwardTiling::ParseInputAndAttr()
{
    if (GetInputShape() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto attrs = context_->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGE(context_->GetNodeName(), "get attrs failed");
        return ge::GRAPH_FAILED;
    }
    auto hcEpsPtr = attrs->GetAttrPointer<float>(0);
    hcEps_ = (hcEpsPtr != nullptr) ? *hcEpsPtr : DEFAULT_HC_EPS;

    auto implModePtr = attrs->GetAttrPointer<int64_t>(IMPL_MODE_ATTR_INDEX);
    int64_t implMode = (implModePtr != nullptr) ? *implModePtr : IMPL_MODE_FP32;
    if (implMode != IMPL_MODE_FP32 && implMode != IMPL_MODE_HF32) {
        OP_LOGE(context_->GetNodeName(), "inner_precise must be 0 (FP32) or 1 (HF32), got %ld", implMode);
        return ge::GRAPH_FAILED;
    }
    implMode_ = static_cast<uint32_t>(implMode);

    return ge::GRAPH_SUCCESS;
}

uint32_t MhcPreBackwardTiling::PlanL1WorkingSet(const uint32_t ndColumnsPerCore)
{
    auto& c0 = tilingData_.mmConfigC0;
    auto& c1 = tilingData_.mmConfigC1;
    const uint32_t pitch = static_cast<uint32_t>((fusionSize_ + 15U) / 16U * 16U);
    const uint64_t capacity = l1UsedBytes_ / sizeof(float);
    const uint64_t cacheElems = MhcPreBackward::HMIX_CACHE_SLOT_COUNT * uint64_t(BS_BLOCK_SIZE) * pitch;
    const uint64_t phiElems = uint64_t(c0.get_baseN()) * c0.get_l1K();
    const bool repartition = cacheElems > l1BOffsetElems_ && cacheElems + phiElems <= capacity;
    const uint64_t cacheBOffset = std::max(cacheElems, uint64_t(l1BOffsetElems_));
    uint32_t scratchRows = c0.get_baseM();
    if (cacheBOffset + phiElems + uint64_t(scratchRows) * pitch > capacity) {
        scratchRows = C0_TO_V2_ROWS;
    }
    const uint32_t tailRows = static_cast<uint32_t>(totalLength_ % BS_BLOCK_SIZE);
    const bool hasTail = tailRows != 0U;
    const bool tailFits =
        totalLength_ > BS_BLOCK_SIZE && cacheBOffset + phiElems + uint64_t(scratchRows) * pitch <= capacity;
    const bool panelsSupported = IsC0PanelRowsSupported(c0.get_baseM()) && c1.get_l1K() == C0_TO_V2_ROWS &&
                                 fusionSize_ <= c1.get_baseM() && fusionSize_ <= c0.get_l1K() &&
                                 c0.get_depthA1() == c1.get_depthA1();
    const bool cacheEnabled =
        panelsSupported && (cacheElems <= l1BOffsetElems_ || repartition) && (!hasTail || tailFits);
    const uint32_t bOffset = cacheEnabled && repartition ? static_cast<uint32_t>(cacheElems) : l1BOffsetElems_;
    const uint32_t tiles = (ndColumnsPerCore + c0.get_baseN() - 1U) / c0.get_baseN();
    const uint32_t phiTile = c0.get_baseN() * pitch;
    uint32_t scratchOffset = bOffset + static_cast<uint32_t>(phiElems);
    const bool shortTail = tailRows <= C0_TO_V2_ROWS;
    if (cacheEnabled && hasTail && (shortTail || scratchRows == c0.get_baseM())) {
        const uint64_t phiRequiredEnd = bOffset + uint64_t(tiles) * phiTile;
        // 整组数超过缓存槽数时，BS主序能避免跨ND重复搬入hMixGrad。
        const bool smallerScratchForPhi = implMode_ == IMPL_MODE_HF32 &&
                                          totalLength_ / BS_BLOCK_SIZE > MhcPreBackward::HMIX_CACHE_SLOT_COUNT &&
                                          phiRequiredEnd + uint64_t(scratchRows) * pitch > capacity &&
                                          phiRequiredEnd + uint64_t(C0_TO_V2_ROWS) * pitch <= capacity;
        scratchRows = shortTail || smallerScratchForPhi ? C0_TO_V2_ROWS : scratchRows;
        scratchOffset = static_cast<uint32_t>(capacity - uint64_t(scratchRows) * pitch);
    }
    const uint32_t phiEnd = cacheEnabled && hasTail ? scratchOffset : static_cast<uint32_t>(capacity);
    const uint32_t phiCapacity = phiEnd - bOffset;
    const uint32_t phiSlots =
        fusionSize_ <= c0.get_l1K() && tiles > 0U && tiles <= 64U && uint64_t(tiles) * phiTile <= phiCapacity ? tiles :
                                                                                                                0U;
    tilingData_.set_hmixCachePitch(pitch);
    tilingData_.set_hmixCacheEnabled(cacheEnabled);
    tilingData_.set_hmixPhiOffsetElems(bOffset);
    tilingData_.set_hmixScratchRows(scratchRows);
    tilingData_.set_hmixScratchOffsetElems(scratchOffset);
    tilingData_.set_phiWaveSlots(phiSlots);
    tilingData_.set_phiWaveTileElems(phiTile);
    return phiCapacity;
}

void MhcPreBackwardTiling::PlanV3WorkingSet(const uint32_t outputSlotBytes, const bool withGamma, const bool withPost)
{
    using namespace MhcPreBackward;
    constexpr uint32_t workBytes = sizeof(float);
    const uint64_t vectorRows = MhcPreBackward::V0RowsPerCore(totalLength_, vecCoreNum_, implMode_ == IMPL_MODE_HF32);
    const uint32_t usedVectors =
        static_cast<uint32_t>(std::min(uint64_t(vecCoreNum_), (totalLength_ + vectorRows - 1U) / vectorRows));
    const uint64_t v3Bytes =
        uint64_t(usedVectors) * std::max(fusionSize_, uint64_t(ALPHA_GRAD_CORE_FACTOR)) * workBytes;
    const bool phiPartials = implMode_ == IMPL_MODE_FP32 &&
                             (totalLength_ + tilingData_.mmConfigC1.get_l1K() - 1U) / tilingData_.mmConfigC1.get_l1K() >
                                 MAX_PHI_ACCUMULATION_SLICES;
    const bool allowEarlyBias = totalLength_ == 2U * BS_BLOCK_SIZE || totalLength_ == 4U * BS_BLOCK_SIZE ||
                                (totalLength_ > 4U * BS_BLOCK_SIZE && !phiPartials);
    const bool splitV3 = implMode_ == IMPL_MODE_FP32 && !withGamma && !withPost && allowEarlyBias && blockDim_ > 1U &&
                         vecCoreNum_ == 2U * blockDim_ && usedVectors == vecCoreNum_ && v3Bytes <= outputSlotBytes;
    const uint32_t v3InputElements = usedVectors * (ALPHA_GRAD_CORE_FACTOR + fusionSize_);
    const uint32_t biasScratchBytes = V3BiasScratchBytes(N_, fusionSize_);
    const uint32_t v3InputOffset = (biasScratchBytes + 31U) / 32U * 32U;
    const bool v3FullQueues = v3Bytes > outputSlotBytes;
    // alpha 区按全核分配，全部 AIV 参与时才与 bias 有效数据连续。
    const bool packedV3 = implMode_ == IMPL_MODE_FP32 && !withGamma && !withPost &&
                          totalLength_ == 2U * BS_BLOCK_SIZE && usedVectors == vecCoreNum_ &&
                          v3InputOffset + uint64_t(v3InputElements) * workBytes <= DIRECT_CV_SCRATCH_BYTES;
    tilingData_.set_splitV3(splitV3);
    tilingData_.set_packedV3(packedV3);
    tilingData_.set_v3FullQueues(v3FullQueues);
    tilingData_.set_v3InputOffset(v3InputOffset);
    tilingData_.set_v3InputElements(v3InputElements);
}

void MhcPreBackwardTiling::PlanWaveWorkingSet(const bool withGamma)
{
    using namespace MhcPreBackward;
    constexpr uint32_t workBytes = sizeof(float);
    constexpr uint32_t inputBytes = 2U;
    constexpr uint32_t scratchReserve = 16U * 1024U;
    const uint64_t nD = N_ * D_;
    const uint32_t producerRows = BS_BLOCK_SIZE / vecCoreNum_;
    const uint32_t waveAlphaElements = N_ == 4U ? ALPHA_GRAD_CORE_FACTOR : fusionSize_;
    const uint64_t producerPreInputOffset =
        (producerRows * N_ + 31U) / 32U * 32U * workBytes + (waveAlphaElements * workBytes + 31U) / 32U * 32U;
    const uint64_t producerScratch =
        producerRows * fusionSize_ * workBytes * 4U + producerPreInputOffset + V0_VECTOR_STORE_SLACK_BYTES;
    const uint32_t fullTileColumns = blockDim_ * C0_SET_SHAPE_N;
    const bool evenHalfTiles = nD >= fullTileColumns && blockDim_ % 4U == 0U && nD % (fullTileColumns / 2U) == 0U;
    const bool noGammaWave = !withGamma && D_ % C0_SET_SHAPE_N == 0U && (nD % fullTileColumns == 0U || evenHalfTiles);
    // 非整组复用逐 token 残差分组，保持其核数和长度范围。
    const bool useResidualGroupsForTail = N_ == 4U && vecCoreNum_ == MhcPreBackward::FP32_WAVE_RESIDUAL_CORES &&
                                          totalLength_ >= MhcPreBackward::FP32_WAVE_RESIDUAL_MIN_TOKENS &&
                                          totalLength_ <= MhcPreBackward::FP32_WAVE_RESIDUAL_MAX_TOKENS;
    // N=6/8 使用通用 dual 收尾，尾组复用已有的有效行搬运与空生产者通知。
    const bool waveRowsSupported = N_ != 4U || useResidualGroupsForTail || totalLength_ % BS_BLOCK_SIZE == 0U;
    const bool fullWave = implMode_ == IMPL_MODE_FP32 && totalLength_ > BS_BLOCK_SIZE && waveRowsSupported &&
                          (withGamma || noGammaWave) && producerRows > 0U && BS_BLOCK_SIZE % vecCoreNum_ == 0U &&
                          D_ * inputBytes <= WAVE_INPUT_SLOT_BYTES &&
                          producerRows * fusionSize_ * workBytes <= WAVE_OUTPUT_SLOT_BYTES &&
                          producerScratch <= DIRECT_CV_SCRATCH_BYTES - scratchReserve;
    const auto directCvWork = GetDirectCvWorkBytes(N_);
    const uint64_t packedVectorBytes = directCvWork.vectorBytes + C0_SET_SHAPE_N * workBytes;
    const uint32_t biasScratchBytes = DIRECT_CV_SCRATCH_BYTES - WAVE_BIAS_STATE_BYTES;
    const bool compensateBias = fullWave && N_ == 4U && totalLength_ / BS_BLOCK_SIZE >= 64U &&
                                producerPreInputOffset + nD * inputBytes <= biasScratchBytes &&
                                producerScratch <= biasScratchBytes - scratchReserve &&
                                packedVectorBytes <= biasScratchBytes && directCvWork.rowBytes <= biasScratchBytes;
    uint32_t chunk = N_ > 6U ? 32U : 64U;
    if (fullWave) {
        chunk = 1U;
        while ((chunk * N_ * workBytes) % 32U != 0U) {
            chunk *= 2U;
        }
        if (chunk * 2U <= producerRows) {
            chunk *= 2U;
        }
    }
    const uint64_t rawXOffset = WAVE_BIAS_STATE_BYTES + (chunk * N_ + 31U) / 32U * 32U * workBytes;
    const bool carryBias = fullWave && !withGamma && !compensateBias && chunk == 4U &&
                           rawXOffset + nD * inputBytes <= DIRECT_CV_SCRATCH_BYTES;
    tilingData_.set_fullWaveRoute(fullWave);
    tilingData_.set_compensatePreBias(compensateBias);
    tilingData_.set_vecDealChunk(chunk);
    tilingData_.set_carryWaveBias(carryBias);
}

void MhcPreBackwardTiling::PlanUbWorkingSet(const uint32_t phiCapacityElems, const uint32_t ndColumnsPerCore)
{
    using namespace MhcPreBackward;
    constexpr uint32_t workBytes = sizeof(float);
    constexpr uint32_t inputBytes = 2U;
    const uint32_t coefficientBytes = BS_BLOCK_SIZE * (N_ + 1U) * workBytes;
    const uint32_t coefficientInputSlotBytes = WAVE_INPUT_SLOT_BYTES - coefficientBytes / 2U;
    const bool withGamma = context_->GetOptionalInputDesc(10) != nullptr;
    const bool withPost = context_->GetOptionalInputDesc(11) != nullptr;
    PlanWaveWorkingSet(withGamma);
    const bool fullWave = tilingData_.get_fullWaveRoute() != 0U;
    const bool compensateBias = tilingData_.get_compensatePreBias() != 0U;
    const uint32_t chunk = tilingData_.get_vecDealChunk();
    const uint64_t nD = N_ * D_;
    const bool keepCoefficients = fullWave && !withGamma && !withPost && D_ * inputBytes <= coefficientInputSlotBytes &&
                                  V2_CHUNK_ELEMENTS * inputBytes <= coefficientInputSlotBytes;
    // 普通 ND/BS 主序的系数与 gamma 部分和。
    const uint32_t ordinaryOffset =
        V2CoefficientOffset(C0_SET_SHAPE_N, workBytes) + BS_BLOCK_SIZE * (N_ + 1U) * workBytes;
    const uint64_t ndTiles = (ndColumnsPerCore + C0_SET_SHAPE_N - 1U) / C0_SET_SHAPE_N;
    uint32_t maxTiles = 0U;
    const bool ordinaryPhiLayout =
        tilingData_.get_hmixPhiOffsetElems() == l1BOffsetElems_ || tilingData_.get_phiWaveSlots() != 0U;
    // 整组数超过 hMixGrad 槽数时，重载单块 Phi 比在每个 ND 块重载整组 hMixGrad 更省搬运。
    const bool reuseHmixWithSinglePhi = implMode_ == IMPL_MODE_HF32 && tilingData_.get_phiWaveSlots() == 0U &&
                                        totalLength_ / BS_BLOCK_SIZE > HMIX_CACHE_SLOT_COUNT && ndTiles > 1U &&
                                        phiCapacityElems >= C0_SET_SHAPE_N * tilingData_.mmConfigC0.get_l1K();
    if (!fullWave && totalLength_ > BS_BLOCK_SIZE && tilingData_.get_hmixCacheEnabled() != 0U &&
        (ordinaryPhiLayout || reuseHmixWithSinglePhi) && ordinaryOffset <= DIRECT_CV_SCRATCH_BYTES) {
        const uint32_t phiTiles = reuseHmixWithSinglePhi ? static_cast<uint32_t>(ndTiles) :
                                                           phiCapacityElems / tilingData_.get_phiWaveTileElems();
        maxTiles = std::min(64U, phiTiles);
        // 只有 FP32 在 V2 中为每个 ND 块保留 gamma 部分和。
        if (implMode_ == IMPL_MODE_FP32 && withGamma) {
            maxTiles =
                std::min(maxTiles, (DIRECT_CV_SCRATCH_BYTES - ordinaryOffset) / (2U * C0_SET_SHAPE_N * workBytes));
        }
    }
    const uint32_t scratchBytes = DIRECT_CV_SCRATCH_BYTES - (compensateBias ? WAVE_BIAS_STATE_BYTES : 0U);
    tilingData_.set_keepWaveCoefficients(keepCoefficients);
    tilingData_.set_gammaStateOffset(fullWave ? 0U : ordinaryOffset);
    tilingData_.set_bsMajorMaxTiles(maxTiles);
    tilingData_.set_v2C0ResultBytes(BS_BLOCK_SIZE * (C0_SET_SHAPE_N / 2U) * workBytes);
    const bool keepGammaInput = implMode_ == IMPL_MODE_HF32 && withGamma && !withPost && maxTiles >= ndTiles &&
                                ordinaryOffset + uint64_t(ndColumnsPerCore) * workBytes <= scratchBytes;
    tilingData_.set_hf32GammaInputOffset(keepGammaInput ? ordinaryOffset : 0U);
    // V0/V1 输入输出队列与共同 scratch 容量。
    const uint64_t v0RowBytes = nD * inputBytes;
    // 普通路径进入 V2 时会重建队列，V0/V1 的输出槽只需容纳一批 hMixGrad。
    const uint32_t packedOutputBytes =
        static_cast<uint32_t>(std::max(uint64_t(WAVE_OUTPUT_SLOT_BYTES), uint64_t(chunk) * fusionSize_ * workBytes));
    const bool packHf32V0Row = implMode_ == IMPL_MODE_HF32 && v0RowBytes > UB_MAIN_QUEUE_SLOT_BYTES &&
                               v0RowBytes + packedOutputBytes <= 2U * UB_MAIN_QUEUE_SLOT_BYTES;
    const uint32_t ordinaryXSlotBytes = packHf32V0Row ? static_cast<uint32_t>(v0RowBytes) : UB_MAIN_QUEUE_SLOT_BYTES;
    const uint32_t v0XSlotBytes = fullWave ? WAVE_INPUT_SLOT_BYTES : ordinaryXSlotBytes;
    tilingData_.set_v0XQueueBytes(keepCoefficients ? coefficientInputSlotBytes : v0XSlotBytes);
    tilingData_.set_v0GradQueueBytes(fullWave ? WAVE_OUTPUT_SLOT_BYTES : UB_MAIN_QUEUE_SLOT_BYTES);
    tilingData_.set_v2OutputSlotBytes(fullWave ? WAVE_OUTPUT_SLOT_BYTES :
                                                 (packHf32V0Row ? packedOutputBytes : UB_MAIN_QUEUE_SLOT_BYTES));
    tilingData_.set_v0v1ScratchBytes(scratchBytes);
    // V3 归约的输入布局只在独立规划函数内计算。
    PlanV3WorkingSet(WAVE_OUTPUT_SLOT_BYTES, withGamma, withPost);
}

void MhcPreBackwardTiling::FillTilingData()
{
    tilingData_.set_coreNum(blockDim_);
    tilingData_.set_vecCoreNum(vecCoreNum_);
    tilingData_.set_totalLength(totalLength_);
    tilingData_.set_nD(N_ * D_);
    tilingData_.set_fusionSize(fusionSize_);
    tilingData_.set_N(N_);
    tilingData_.set_D(D_);
    tilingData_.set_dReciprocal(static_cast<uint32_t>(((1ULL << 32U) + D_ - 1U) / D_));
    tilingData_.set_hcEps(hcEps_);
    tilingData_.set_implMode(implMode_);
    tilingData_.set_maxBufferDepth(maxBufferDepth_);
    tilingData_.set_l1UsedBytes(l1UsedBytes_);
    tilingData_.set_l1BOffsetElems(l1BOffsetElems_);
    tilingData_.set_l1SingleBufferElems(l1SingleBufferElems_);
    tilingData_.set_l0ABUsedBytes(l0ABUsedBytes_);
    tilingData_.set_l0ABSingleBufferElems(l0ABSingleBufferElems_);
    tilingData_.set_l0CUsedBytes(l0CUsedBytes_);
    tilingData_.set_l0CSingleBufferElems(l0CSingleBufferElems_);
    tilingData_.set_c0MBlock(BS_BLOCK_SIZE);
    tilingData_.set_c0NBlock(C0_SET_SHAPE_N);
    tilingData_.set_c1KBlock(BS_BLOCK_SIZE);
    tilingData_.set_c0ToV2Rows(C0_TO_V2_ROWS);
    tilingData_.set_v2ToC1Rows(BS_BLOCK_SIZE);
    const uint32_t ndColumnsPerCore = MhcPreBackward::NdColumnsPerCore(static_cast<uint32_t>(N_ * D_), blockDim_);
    const uint32_t phiCapacityElems = PlanL1WorkingSet(ndColumnsPerCore);
    PlanUbWorkingSet(phiCapacityElems, ndColumnsPerCore);
}

uint64_t MhcPreBackwardTiling::CalculateWorkspaceSize(uint64_t totalLength, uint64_t fusionSize, uint64_t vecCoreNum,
                                                      uint64_t elementSize)
{
    const uint64_t totalElements = MhcPreBackward::WorkspaceBaseElements(totalLength, fusionSize, vecCoreNum) +
                                   MhcPreBackward::WORKSPACE_RESERVE_ELEMENTS;
    return totalElements * elementSize;
}

ge::graphStatus MhcPreBackwardTiling::TilingProcess()
{
    size_t userWorkspaceSize = CalculateWorkspaceSize(totalLength_, fusionSize_, vecCoreNum_, sizeof(float));
    size_t systemWorkspaceSize = SYSTEM_WORKSPACE_SIZE;
    if (implMode_ != IMPL_MODE_HF32) {
        userWorkspaceSize += 2U * N_ * D_ * sizeof(float);
        const uint64_t planes =
            (totalLength_ + tilingData_.mmConfigC1.get_l1K() - 1U) / tilingData_.mmConfigC1.get_l1K();
        if (planes > MAX_PHI_ACCUMULATION_SLICES) {
            // 累加链超过阈值时改为独立部分和，避免超长序列的原子加舍入误差。
            userWorkspaceSize += planes * fusionSize_ * N_ * D_ * sizeof(float);
        }
    }
    workspaceSize_ = userWorkspaceSize + systemWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MhcPreBackwardTiling::DoOpTiling()
{
    auto inputXDesc = context_->GetInputDesc(0);
    if (inputXDesc == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "x", "must not be null");
        return ge::GRAPH_FAILED;
    }

    if (ParseInputAndAttr() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    SetMmConfig();
    if (ValidateMmConfig() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (TilingProcess() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    FillTilingData();

    PrintTilingData();

    return ge::GRAPH_SUCCESS;
}

void MhcPreBackwardTiling::PrintTilingData()
{
    OP_LOGD(context_->GetNodeName(), "tilingKey: [%lu], useHf32: [%u]", GetTilingKey(),
            static_cast<uint32_t>(implMode_ == IMPL_MODE_HF32));
    OP_LOGD(context_->GetNodeName(), "blockDim: [%u]", tilingData_.get_coreNum());
    OP_LOGD(context_->GetNodeName(), "totalLength: [%lu]", tilingData_.get_totalLength());
    OP_LOGD(context_->GetNodeName(), "nD: [%lu]", tilingData_.get_nD());
    OP_LOGD(context_->GetNodeName(), "fusionSize: [%lu]", tilingData_.get_fusionSize());
    OP_LOGD(context_->GetNodeName(), "hcEps: [%f]", tilingData_.get_hcEps());
    OP_LOGD(context_->GetNodeName(), "implMode: [%u]", tilingData_.get_implMode());
    OP_LOGD(context_->GetNodeName(),
            "mmConfig: C0=[%u,%u,%u,L1K=%u], C1=[%u,%u,%u,L1K=%u], depth=[%u,%u,%u,%u,%u], "
            "block=[%u,%u,%u], sync=[%u,%u]",
            tilingData_.mmConfigC0.get_baseM(), tilingData_.mmConfigC0.get_baseN(), tilingData_.mmConfigC0.get_baseK(),
            tilingData_.mmConfigC0.get_l1K(), tilingData_.mmConfigC1.get_baseM(), tilingData_.mmConfigC1.get_baseN(),
            tilingData_.mmConfigC1.get_baseK(), tilingData_.mmConfigC1.get_l1K(), tilingData_.mmConfigC0.get_depthA1(),
            tilingData_.mmConfigC0.get_depthB1(), tilingData_.mmConfigC0.get_dbL0A(),
            tilingData_.mmConfigC0.get_dbL0B(), tilingData_.mmConfigC0.get_dbL0C(), tilingData_.get_c0MBlock(),
            tilingData_.get_c0NBlock(), tilingData_.get_c1KBlock(), tilingData_.get_c0ToV2Rows(),
            tilingData_.get_v2ToC1Rows());
}

uint64_t MhcPreBackwardTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(implMode_ == IMPL_MODE_HF32);
}

ge::graphStatus MhcPreBackwardTiling::PostTiling()
{
    OP_CHECK_IF(
        tilingData_.GetDataSize() % sizeof(uint64_t) != 0,
        OP_LOGE(context_->GetNodeName(), "tiling data size[%zu] is not aligned to 8", tilingData_.GetDataSize()),
        return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData());
    const auto capacity = context_->GetRawTilingData()->GetCapacity();
    OP_CHECK_IF(tilingData_.GetDataSize() > capacity,
                OP_LOGE(context_->GetNodeName(), "tiling data size[%zu] exceeds capacity[%zu]",
                        tilingData_.GetDataSize(), capacity),
                return ge::GRAPH_FAILED);
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    context_->SetBlockDim(tilingData_.get_coreNum());
    context_->SetScheduleMode(SCHEDULE_MODE);

    size_t* workspaces = context_->GetWorkspaceSizes(1); // 设置 workspace
    OP_CHECK_IF(workspaces == nullptr, OPS_REPORT_CUBE_INNER_ERR(context_->GetNodeName(), "workspaces is null"),
                return ge::GRAPH_FAILED);

    workspaces[0] = workspaceSize_;
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
