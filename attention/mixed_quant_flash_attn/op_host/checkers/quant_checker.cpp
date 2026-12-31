/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <vector>
#include "log/log.h"
#include "../mqfa_fa_tiling_info.h"
#include "mqfa_quant_checker.h"
#include "common/include/op_host/op_const_def_transformer.h"

namespace optiling {
namespace mixed_quant_flash_attn {
using namespace ge;
using namespace arch35FA;
using namespace Ops::Base;

namespace {
struct DescaleDimRule {
    FaLayout kvLayout;
    FaQuantMode quantMode;
    uint32_t dimNum;
};

constexpr DescaleDimRule DESCALE_DIM_RULES[] = {
    {FaLayout::PA_NZ, FaQuantMode::A16C4_KV_MXFP4_SOFTMAX_FP32, DIM_NUM_6},
    {FaLayout::PA_NZ, FaQuantMode::A16C4_KV_HIF4_SOFTMAX_FP32, DIM_NUM_5},
    {FaLayout::PA_BNBD, FaQuantMode::A16C4_KV_MXFP4_SOFTMAX_FP32, DIM_NUM_4},
    {FaLayout::PA_BNBD, FaQuantMode::A16C4_KV_HIF4_SOFTMAX_FP32, DIM_NUM_4},
    {FaLayout::PA_BBND, FaQuantMode::A16C4_KV_MXFP4_SOFTMAX_FP32, DIM_NUM_4},
    {FaLayout::PA_BBND, FaQuantMode::A16C4_KV_HIF4_SOFTMAX_FP32, DIM_NUM_4},
};

uint32_t GetDescaleExpectedDimNum(const FaTilingInfo& faInfo)
{
    for (const auto& rule : DESCALE_DIM_RULES) {
        if (rule.kvLayout == faInfo.kvLayout && rule.quantMode == faInfo.faQuantMode) {
            return rule.dimNum;
        }
    }
    return 0;
}
} // namespace

ge::graphStatus QuantChecker::CheckSinglePara(const FaTilingInfo& faInfo)
{
    const std::vector<int64_t> supportedQuantModes = {QUANT_MODE_A16C4_KV_MXFP4_SOFTMAX_FP32,
                                                      QUANT_MODE_A16C4_KV_HIF4_SOFTMAX_FP32};
    OP_CHECK_IF(ge::GRAPH_SUCCESS != CheckValueSupport(static_cast<int64_t>(faInfo.faQuantMode), supportedQuantModes),
                OP_LOGE_FOR_INVALID_VALUE(faInfo.opName, "quant_mode",
                                          std::to_string(static_cast<int64_t>(faInfo.faQuantMode)).c_str(), "1 or 2"),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        faInfo.kDescaleType != ge::DT_FLOAT8_E8M0 && faInfo.kDescaleType != Ops::Transformer::DT_HIFLOAT4_SCALE,
        OP_LOGE_FOR_INVALID_DTYPE(faInfo.opName, "k_descale", DataTypeToSerialString(faInfo.kDescaleType).c_str(),
                                  "FLOAT8_E8M0 or HIFLOAT4_SCALE"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        faInfo.vDescaleType != ge::DT_FLOAT8_E8M0 && faInfo.vDescaleType != Ops::Transformer::DT_HIFLOAT4_SCALE,
        OP_LOGE_FOR_INVALID_DTYPE(faInfo.opName, "v_descale", DataTypeToSerialString(faInfo.vDescaleType).c_str(),
                                  "FLOAT8_E8M0 or HIFLOAT4_SCALE"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(faInfo.inputKvType != ge::DT_FLOAT4_E2M1 && faInfo.inputKvType != Ops::Transformer::DT_HIFLOAT4,
                OP_LOGE_FOR_INVALID_DTYPE(faInfo.opName, "k/v", DataTypeToSerialString(faInfo.inputKvType).c_str(),
                                          "FLOAT4_E2M1 or HIFLOAT4"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantChecker::CheckParaExistence(const FaTilingInfo& faInfo)
{
    OP_CHECK_IF(faInfo.opParamInfo.quantComputeMode == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(faInfo.opName, "quant_mode", "quant_mode cannot be empty"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(faInfo.opParamInfo.kDescale.desc == nullptr || faInfo.opParamInfo.kDescale.shape == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(faInfo.opName, "k_descale"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(faInfo.opParamInfo.vDescale.desc == nullptr || faInfo.opParamInfo.vDescale.shape == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(faInfo.opName, "v_descale"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantChecker::CheckDtypeByQuantMode(const FaTilingInfo& faInfo, const gert::CompileTimeTensorDesc* desc,
                                                    const std::string& name, ge::DataType expectedDtype) const
{
    if (desc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(desc->GetDataType() != expectedDtype,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    faInfo.opName, name.c_str(), DataTypeToSerialString(desc->GetDataType()).c_str(),
                    ("The dtype of " + name + " must be " + DataTypeToSerialString(expectedDtype) +
                     " when quant_mode is " + std::to_string(static_cast<uint32_t>(faInfo.faQuantMode)))
                        .c_str()),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantChecker::CheckMultiPara(const FaTilingInfo& faInfo)
{
    const auto& kDescaleShape = faInfo.opParamInfo.kDescale.shape->GetStorageShape();
    const auto& vDescaleShape = faInfo.opParamInfo.vDescale.shape->GetStorageShape();
    const uint32_t expectedDescaleDimNum = GetDescaleExpectedDimNum(faInfo);
    OP_CHECK_IF(expectedDescaleDimNum != 0 && kDescaleShape.GetDimNum() != expectedDescaleDimNum,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    faInfo.opName, "k_descale", (std::to_string(kDescaleShape.GetDimNum()) + "D").c_str(),
                    ("When layout_kv is " + LayoutToSerialString(faInfo.kvLayout) + " and quant_mode is " +
                     std::to_string(static_cast<int64_t>(faInfo.faQuantMode)) +
                     ", the shape dim of k_descale must be " + std::to_string(expectedDescaleDimNum) + "D")
                        .c_str()),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(expectedDescaleDimNum != 0 && vDescaleShape.GetDimNum() != expectedDescaleDimNum,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    faInfo.opName, "v_descale", (std::to_string(vDescaleShape.GetDimNum()) + "D").c_str(),
                    ("When layout_kv is " + LayoutToSerialString(faInfo.kvLayout) + " and quant_mode is " +
                     std::to_string(static_cast<int64_t>(faInfo.faQuantMode)) +
                     ", the shape dim of v_descale must be " + std::to_string(expectedDescaleDimNum) + "D")
                        .c_str()),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(faInfo.kDescaleType != faInfo.vDescaleType,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(faInfo.opName, "v_descale",
                                                      DataTypeToSerialString(faInfo.vDescaleType).c_str(),
                                                      ("The dtype of v_descale must be the same as dtype(" +
                                                       DataTypeToSerialString(faInfo.kDescaleType) + ") of k_descale")
                                                          .c_str()),
                return ge::GRAPH_FAILED);

    const bool isMxfp4 = faInfo.faQuantMode == FaQuantMode::A16C4_KV_MXFP4_SOFTMAX_FP32;
    const ge::DataType kvDtype = isMxfp4 ? ge::DT_FLOAT4_E2M1 : Ops::Transformer::DT_HIFLOAT4;
    const ge::DataType descaleDtype = isMxfp4 ? ge::DT_FLOAT8_E8M0 : Ops::Transformer::DT_HIFLOAT4_SCALE;
    const auto& params = faInfo.opParamInfo;
    if (CheckDtypeByQuantMode(faInfo, params.key.desc, KEY_NAME, kvDtype) != ge::GRAPH_SUCCESS ||
        CheckDtypeByQuantMode(faInfo, params.value.desc, VALUE_NAME, kvDtype) != ge::GRAPH_SUCCESS ||
        CheckDtypeByQuantMode(faInfo, params.kDescale.desc, K_DESCALE_NAME, descaleDtype) != ge::GRAPH_SUCCESS ||
        CheckDtypeByQuantMode(faInfo, params.vDescale.desc, V_DESCALE_NAME, descaleDtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (faInfo.kvLayout == FaLayout::PA_NZ) {
        if (faInfo.faQuantMode == FaQuantMode::A16C4_KV_MXFP4_SOFTMAX_FP32) {
            // k_descale: (num_blocks, KV_N, block_size/16, ceil(D/64), 16, 2)
            // v_descale: (num_blocks, KV_N, D/16, ceil(block_size/64), 16, 2)
            uint32_t n2Size = faInfo.n2Size;
            uint32_t blockSize = faInfo.blockSize;
            uint32_t headDim = faInfo.qkHeadDim;
            uint32_t ceilD64 = (headDim + 63) / 64;
            uint32_t ceilBs64 = (blockSize + 63) / 64;

            // k_descale: (num_blocks, KV_N, block_size/16, ceil(D/64), 16, 2)
            OP_CHECK_IF(kDescaleShape.GetDim(DIM_0) != faInfo.totalBlockNum,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                            ("When layout_kv is PA_NZ and quant_mode is 1, the size of the 0th axis of k_descale must "
                             "be equal to the size (" +
                             std::to_string(faInfo.totalBlockNum) + ") of the 0th axis (num blocks) of k")
                                .c_str()),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(kDescaleShape.GetDim(DIM_1) != n2Size,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                            ("When layout_kv is PA_NZ and quant_mode is 1, the size of the 1st axis of k_descale must "
                             "be equal to the size (" +
                             std::to_string(n2Size) + ") of the 1st axis (num heads) of k")
                                .c_str()),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(kDescaleShape.GetDim(DIM_2) != blockSize / 16,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                            ("When layout_kv is PA_NZ and quant_mode is 1, the size of the 2nd axis of k_descale must "
                             "be equal to the size (" +
                             std::to_string(blockSize) + ") of the 3rd axis (block size) of k divided by 16")
                                .c_str()),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(kDescaleShape.GetDim(DIM_3) != ceilD64,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                            ("When layout_kv is PA_NZ and quant_mode is 1, the size of the 3rd axis of k_descale must "
                             "be equal to the size (" +
                             std::to_string(headDim) + ") of the tail axis (head dimension) of q ceil-divided by 64")
                                .c_str()),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(kDescaleShape.GetDim(DIM_4) != 16,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                            "When layout_kv is PA_NZ and quant_mode is 1, the size of the 4th axis of k_descale must "
                            "be 16"),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(kDescaleShape.GetDim(DIM_5) != 2,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                            "When layout_kv is PA_NZ and quant_mode is 1, the size of the 5th axis of k_descale must "
                            "be 2"),
                        return ge::GRAPH_FAILED);

            // v_descale: (num_blocks, KV_N, D/16, ceil(block_size/64), 16, 2)
            OP_CHECK_IF(vDescaleShape.GetDim(DIM_0) != faInfo.totalBlockNum,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                            ("When layout_kv is PA_NZ and quant_mode is 1, the size of the 0th axis of v_descale must "
                             "be equal to the size (" +
                             std::to_string(faInfo.totalBlockNum) + ") of the 0th axis (num blocks) of k")
                                .c_str()),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(vDescaleShape.GetDim(DIM_1) != n2Size,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                            ("When layout_kv is PA_NZ and quant_mode is 1, the size of the 1st axis of v_descale must "
                             "be equal to the size (" +
                             std::to_string(n2Size) + ") of the 1st axis (num heads) of k")
                                .c_str()),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(vDescaleShape.GetDim(DIM_2) != headDim / 16,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                            ("When layout_kv is PA_NZ and quant_mode is 1, the size of the 2nd axis of v_descale must "
                             "be equal to the size (" +
                             std::to_string(headDim) + ") of the tail axis (head dimension) of q divided by 16")
                                .c_str()),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(vDescaleShape.GetDim(DIM_3) != ceilBs64,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                            ("When layout_kv is PA_NZ and quant_mode is 1, the size of the 3rd axis of v_descale must "
                             "be equal to the size (" +
                             std::to_string(blockSize) + ") of the 3rd axis (block size) of k ceil-divided by 64")
                                .c_str()),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(vDescaleShape.GetDim(DIM_4) != 16,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                            "When layout_kv is PA_NZ and quant_mode is 1, the size of the 4th axis of v_descale must "
                            "be 16"),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(vDescaleShape.GetDim(DIM_5) != 2,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                            "When layout_kv is PA_NZ and quant_mode is 1, the size of the 5th axis of v_descale must "
                            "be 2"),
                        return ge::GRAPH_FAILED);
        } else if (faInfo.faQuantMode == FaQuantMode::A16C4_KV_HIF4_SOFTMAX_FP32) {
            // k_descale: (num_blocks, KV_N, block_size/16, ceil(D/64), 16)
            // v_descale: (num_blocks, KV_N, D/16, ceil(block_size/64), 16)
            uint32_t n2Size = faInfo.n2Size;
            uint32_t blockSize = faInfo.blockSize;
            uint32_t headDim = faInfo.qkHeadDim;
            uint32_t ceilD64 = (headDim + 63) / 64;
            uint32_t ceilBs64 = (blockSize + 63) / 64;

            // k_descale: (num_blocks, KV_N, block_size/16, ceil(D/64), 16)
            OP_CHECK_IF(kDescaleShape.GetDim(DIM_0) != faInfo.totalBlockNum,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                            ("When layout_kv is PA_NZ and quant_mode is 2, the size of the 0th axis of k_descale must "
                             "be equal to the size (" +
                             std::to_string(faInfo.totalBlockNum) + ") of the 0th axis (num blocks) of k")
                                .c_str()),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(kDescaleShape.GetDim(DIM_1) != n2Size,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                            ("When layout_kv is PA_NZ and quant_mode is 2, the size of the 1st axis of k_descale must "
                             "be equal to the size (" +
                             std::to_string(n2Size) + ") of the 1st axis (num heads) of k")
                                .c_str()),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(kDescaleShape.GetDim(DIM_2) != blockSize / 16,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                            ("When layout_kv is PA_NZ and quant_mode is 2, the size of the 2nd axis of k_descale must "
                             "be equal to the size (" +
                             std::to_string(blockSize) + ") of the 3rd axis (block size) of k divided by 16")
                                .c_str()),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(kDescaleShape.GetDim(DIM_3) != ceilD64,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                            ("When layout_kv is PA_NZ and quant_mode is 2, the size of the 3rd axis of k_descale must "
                             "be equal to the size (" +
                             std::to_string(headDim) + ") of the tail axis (head dimension) of q ceil-divided by 64")
                                .c_str()),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(kDescaleShape.GetDim(DIM_4) != 16,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                            "When layout_kv is PA_NZ and quant_mode is 2, the size of the 4th axis of k_descale must "
                            "be 16"),
                        return ge::GRAPH_FAILED);

            // v_descale: (num_blocks, KV_N, D/16, ceil(block_size/64), 16)
            OP_CHECK_IF(vDescaleShape.GetDim(DIM_0) != faInfo.totalBlockNum,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                            ("When layout_kv is PA_NZ and quant_mode is 2, the size of the 0th axis of v_descale must "
                             "be equal to the size (" +
                             std::to_string(faInfo.totalBlockNum) + ") of the 0th axis (num blocks) of k")
                                .c_str()),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(vDescaleShape.GetDim(DIM_1) != n2Size,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                            ("When layout_kv is PA_NZ and quant_mode is 2, the size of the 1st axis of v_descale must "
                             "be equal to the size (" +
                             std::to_string(n2Size) + ") of the 1st axis (num heads) of k")
                                .c_str()),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(vDescaleShape.GetDim(DIM_2) != headDim / 16,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                            ("When layout_kv is PA_NZ and quant_mode is 2, the size of the 2nd axis of v_descale must "
                             "be equal to the size (" +
                             std::to_string(headDim) + ") of the tail axis (head dimension) of q divided by 16")
                                .c_str()),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(vDescaleShape.GetDim(DIM_3) != ceilBs64,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                            ("When layout_kv is PA_NZ and quant_mode is 2, the size of the 3rd axis of v_descale must "
                             "be equal to the size (" +
                             std::to_string(blockSize) + ") of the 3rd axis (block size) of k ceil-divided by 64")
                                .c_str()),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(vDescaleShape.GetDim(DIM_4) != 16,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                            "When layout_kv is PA_NZ and quant_mode is 2, the size of the 4th axis of v_descale must "
                            "be 16"),
                        return ge::GRAPH_FAILED);
        }
    }
    if (faInfo.kvLayout == FaLayout::PA_BNBD) {
        if (faInfo.faQuantMode == FaQuantMode::A16C4_KV_MXFP4_SOFTMAX_FP32) {
            // k_descale: (num_blocks, KV_N, block_size, ceil(D/32))
            // v_descale: (num_blocks, KV_N, D, ceil(block_size/32))
            uint32_t n2Size = faInfo.n2Size;
            uint32_t blockSize = faInfo.blockSize;
            uint32_t headDim = faInfo.qkHeadDim;
            uint32_t ceilD32 = (headDim + 31) / 32;
            uint32_t ceilBs32 = (blockSize + 31) / 32;

            // k_descale: (num_blocks, KV_N, block_size, ceil(D/32))
            OP_CHECK_IF(
                kDescaleShape.GetDim(DIM_0) != faInfo.totalBlockNum,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                    ("When layout_kv is PA_BNBD and quant_mode is 1, the size of the 0th axis of k_descale must "
                     "be equal to the size (" +
                     std::to_string(faInfo.totalBlockNum) + ") of the 0th axis (num blocks) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                kDescaleShape.GetDim(DIM_1) != n2Size,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                    ("When layout_kv is PA_BNBD and quant_mode is 1, the size of the 1st axis of k_descale must "
                     "be equal to the size (" +
                     std::to_string(n2Size) + ") of the 1st axis (num heads) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                kDescaleShape.GetDim(DIM_2) != blockSize,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                    ("When layout_kv is PA_BNBD and quant_mode is 1, the size of the 2nd axis of k_descale must "
                     "be equal to the size (" +
                     std::to_string(blockSize) + ") of the 2nd axis (block size) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                kDescaleShape.GetDim(DIM_3) != ceilD32,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                    ("When layout_kv is PA_BNBD and quant_mode is 1, the size of the 3rd axis of k_descale must "
                     "be equal to the size (" +
                     std::to_string(headDim) + ") of the tail axis (head dimension) of q ceil-divided by 32")
                        .c_str()),
                return ge::GRAPH_FAILED);

            // v_descale: (num_blocks, KV_N, D, ceil(block_size/32))
            OP_CHECK_IF(
                vDescaleShape.GetDim(DIM_0) != faInfo.totalBlockNum,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                    ("When layout_kv is PA_BNBD and quant_mode is 1, the size of the 0th axis of v_descale must "
                     "be equal to the size (" +
                     std::to_string(faInfo.totalBlockNum) + ") of the 0th axis (num blocks) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                vDescaleShape.GetDim(DIM_1) != n2Size,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                    ("When layout_kv is PA_BNBD and quant_mode is 1, the size of the 1st axis of v_descale must "
                     "be equal to the size (" +
                     std::to_string(n2Size) + ") of the 1st axis (num heads) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                vDescaleShape.GetDim(DIM_2) != headDim,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                    ("When layout_kv is PA_BNBD and quant_mode is 1, the size of the 2nd axis of v_descale must "
                     "be equal to the size (" +
                     std::to_string(headDim) + ") of the tail axis (head dimension) of q")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                vDescaleShape.GetDim(DIM_3) != ceilBs32,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                    ("When layout_kv is PA_BNBD and quant_mode is 1, the size of the 3rd axis of v_descale must "
                     "be equal to the size (" +
                     std::to_string(blockSize) + ") of the 2nd axis (block size) of k ceil-divided by 32")
                        .c_str()),
                return ge::GRAPH_FAILED);
        } else if (faInfo.faQuantMode == FaQuantMode::A16C4_KV_HIF4_SOFTMAX_FP32) {
            // k_descale: (num_blocks, KV_N, block_size, ceil(D/64))
            // v_descale: (num_blocks, KV_N, D, ceil(block_size/64))
            uint32_t n2Size = faInfo.n2Size;
            uint32_t blockSize = faInfo.blockSize;
            uint32_t headDim = faInfo.qkHeadDim;
            uint32_t ceilD64 = (headDim + 63) / 64;
            uint32_t ceilBs64 = (blockSize + 63) / 64;

            // k_descale: (num_blocks, KV_N, block_size, ceil(D/64))
            OP_CHECK_IF(
                kDescaleShape.GetDim(DIM_0) != faInfo.totalBlockNum,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                    ("When layout_kv is PA_BNBD and quant_mode is 2, the size of the 0th axis of k_descale must "
                     "be equal to the size (" +
                     std::to_string(faInfo.totalBlockNum) + ") of the 0th axis (num blocks) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                kDescaleShape.GetDim(DIM_1) != n2Size,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                    ("When layout_kv is PA_BNBD and quant_mode is 2, the size of the 1st axis of k_descale must "
                     "be equal to the size (" +
                     std::to_string(n2Size) + ") of the 1st axis (num heads) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                kDescaleShape.GetDim(DIM_2) != blockSize,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                    ("When layout_kv is PA_BNBD and quant_mode is 2, the size of the 2nd axis of k_descale must "
                     "be equal to the size (" +
                     std::to_string(blockSize) + ") of the 2nd axis (block size) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                kDescaleShape.GetDim(DIM_3) != ceilD64,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                    ("When layout_kv is PA_BNBD and quant_mode is 2, the size of the 3rd axis of k_descale must "
                     "be equal to the size (" +
                     std::to_string(headDim) + ") of the tail axis (head dimension) of q ceil-divided by 64")
                        .c_str()),
                return ge::GRAPH_FAILED);

            // v_descale: (num_blocks, KV_N, D, ceil(block_size/64))
            OP_CHECK_IF(
                vDescaleShape.GetDim(DIM_0) != faInfo.totalBlockNum,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                    ("When layout_kv is PA_BNBD and quant_mode is 2, the size of the 0th axis of v_descale must "
                     "be equal to the size (" +
                     std::to_string(faInfo.totalBlockNum) + ") of the 0th axis (num blocks) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                vDescaleShape.GetDim(DIM_1) != n2Size,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                    ("When layout_kv is PA_BNBD and quant_mode is 2, the size of the 1st axis of v_descale must "
                     "be equal to the size (" +
                     std::to_string(n2Size) + ") of the 1st axis (num heads) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                vDescaleShape.GetDim(DIM_2) != headDim,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                    ("When layout_kv is PA_BNBD and quant_mode is 2, the size of the 2nd axis of v_descale must "
                     "be equal to the size (" +
                     std::to_string(headDim) + ") of the tail axis (head dimension) of q")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                vDescaleShape.GetDim(DIM_3) != ceilBs64,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                    ("When layout_kv is PA_BNBD and quant_mode is 2, the size of the 3rd axis of v_descale must "
                     "be equal to the size (" +
                     std::to_string(blockSize) + ") of the 2nd axis (block size) of k ceil-divided by 64")
                        .c_str()),
                return ge::GRAPH_FAILED);
        }
    }
    if (faInfo.kvLayout == FaLayout::PA_BBND) {
        if (faInfo.faQuantMode == FaQuantMode::A16C4_KV_MXFP4_SOFTMAX_FP32) {
            // k_descale: (num_blocks, block_size, KV_N, ceil(D/32))
            // v_descale: (num_blocks, KV_N, D, ceil(block_size/32))
            uint32_t n2Size = faInfo.n2Size;
            uint32_t blockSize = faInfo.blockSize;
            uint32_t headDim = faInfo.qkHeadDim;
            uint32_t ceilD32 = (headDim + 31) / 32;
            uint32_t ceilBs32 = (blockSize + 31) / 32;

            // k_descale: (num_blocks, block_size, KV_N, ceil(D/32))
            OP_CHECK_IF(
                kDescaleShape.GetDim(DIM_0) != faInfo.totalBlockNum,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                    ("When layout_kv is PA_BBND and quant_mode is 1, the size of the 0th axis of k_descale must "
                     "be equal to the size (" +
                     std::to_string(faInfo.totalBlockNum) + ") of the 0th axis (num blocks) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                kDescaleShape.GetDim(DIM_1) != blockSize,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                    ("When layout_kv is PA_BBND and quant_mode is 1, the size of the 1st axis of k_descale must "
                     "be equal to the size (" +
                     std::to_string(blockSize) + ") of the 1st axis (block size) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                kDescaleShape.GetDim(DIM_2) != n2Size,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                    ("When layout_kv is PA_BBND and quant_mode is 1, the size of the 2nd axis of k_descale must "
                     "be equal to the size (" +
                     std::to_string(n2Size) + ") of the 2nd axis (num heads) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                kDescaleShape.GetDim(DIM_3) != ceilD32,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                    ("When layout_kv is PA_BBND and quant_mode is 1, the size of the 3rd axis of k_descale must "
                     "be equal to the size (" +
                     std::to_string(headDim) + ") of the tail axis (head dimension) of q ceil-divided by 32")
                        .c_str()),
                return ge::GRAPH_FAILED);

            // v_descale: (num_blocks, KV_N, D, ceil(block_size/32))
            OP_CHECK_IF(
                vDescaleShape.GetDim(DIM_0) != faInfo.totalBlockNum,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                    ("When layout_kv is PA_BBND and quant_mode is 1, the size of the 0th axis of v_descale must "
                     "be equal to the size (" +
                     std::to_string(faInfo.totalBlockNum) + ") of the 0th axis (num blocks) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                vDescaleShape.GetDim(DIM_1) != n2Size,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                    ("When layout_kv is PA_BBND and quant_mode is 1, the size of the 1st axis of v_descale must "
                     "be equal to the size (" +
                     std::to_string(n2Size) + ") of the 1st axis (num heads) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                vDescaleShape.GetDim(DIM_2) != headDim,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                    ("When layout_kv is PA_BBND and quant_mode is 1, the size of the 2nd axis of v_descale must "
                     "be equal to the size (" +
                     std::to_string(headDim) + ") of the tail axis (head dimension) of q")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                vDescaleShape.GetDim(DIM_3) != ceilBs32,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                    ("When layout_kv is PA_BBND and quant_mode is 1, the size of the 3rd axis of v_descale must "
                     "be equal to the size (" +
                     std::to_string(blockSize) + ") of the 1st axis (block size) of k ceil-divided by 32")
                        .c_str()),
                return ge::GRAPH_FAILED);
        } else if (faInfo.faQuantMode == FaQuantMode::A16C4_KV_HIF4_SOFTMAX_FP32) {
            // k_descale: (num_blocks, block_size, KV_N, ceil(D/64))
            // v_descale: (num_blocks, KV_N, D, ceil(block_size/64))
            uint32_t n2Size = faInfo.n2Size;
            uint32_t blockSize = faInfo.blockSize;
            uint32_t headDim = faInfo.qkHeadDim;
            uint32_t ceilD64 = (headDim + 63) / 64;
            uint32_t ceilBs64 = (blockSize + 63) / 64;

            // k_descale: (num_blocks, block_size, KV_N, ceil(D/64))
            OP_CHECK_IF(
                kDescaleShape.GetDim(DIM_0) != faInfo.totalBlockNum,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                    ("When layout_kv is PA_BBND and quant_mode is 2, the size of the 0th axis of k_descale must "
                     "be equal to the size (" +
                     std::to_string(faInfo.totalBlockNum) + ") of the 0th axis (num blocks) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                kDescaleShape.GetDim(DIM_1) != blockSize,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                    ("When layout_kv is PA_BBND and quant_mode is 2, the size of the 1st axis of k_descale must "
                     "be equal to the size (" +
                     std::to_string(blockSize) + ") of the 1st axis (block size) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                kDescaleShape.GetDim(DIM_2) != n2Size,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                    ("When layout_kv is PA_BBND and quant_mode is 2, the size of the 2nd axis of k_descale must "
                     "be equal to the size (" +
                     std::to_string(n2Size) + ") of the 2nd axis (num heads) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                kDescaleShape.GetDim(DIM_3) != ceilD64,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "k_descale", ToString(kDescaleShape).c_str(),
                    ("When layout_kv is PA_BBND and quant_mode is 2, the size of the 3rd axis of k_descale must "
                     "be equal to the size (" +
                     std::to_string(headDim) + ") of the tail axis (head dimension) of q ceil-divided by 64")
                        .c_str()),
                return ge::GRAPH_FAILED);

            // v_descale: (num_blocks, KV_N, D, ceil(block_size/64))
            OP_CHECK_IF(
                vDescaleShape.GetDim(DIM_0) != faInfo.totalBlockNum,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                    ("When layout_kv is PA_BBND and quant_mode is 2, the size of the 0th axis of v_descale must "
                     "be equal to the size (" +
                     std::to_string(faInfo.totalBlockNum) + ") of the 0th axis (num blocks) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                vDescaleShape.GetDim(DIM_1) != n2Size,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                    ("When layout_kv is PA_BBND and quant_mode is 2, the size of the 1st axis of v_descale must "
                     "be equal to the size (" +
                     std::to_string(n2Size) + ") of the 1st axis (num heads) of k")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                vDescaleShape.GetDim(DIM_2) != headDim,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                    ("When layout_kv is PA_BBND and quant_mode is 2, the size of the 2nd axis of v_descale must "
                     "be equal to the size (" +
                     std::to_string(headDim) + ") of the tail axis (head dimension) of q")
                        .c_str()),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                vDescaleShape.GetDim(DIM_3) != ceilBs64,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    faInfo.opName, "v_descale", ToString(vDescaleShape).c_str(),
                    ("When layout_kv is PA_BBND and quant_mode is 2, the size of the 3rd axis of v_descale must "
                     "be equal to the size (" +
                     std::to_string(blockSize) + ") of the 1st axis (block size) of k ceil-divided by 64")
                        .c_str()),
                return ge::GRAPH_FAILED);
        }
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace mixed_quant_flash_attn
} // namespace optiling
