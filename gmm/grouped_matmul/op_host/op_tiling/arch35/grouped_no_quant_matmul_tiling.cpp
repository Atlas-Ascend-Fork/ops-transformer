/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_no_quant_matmul_tiling.cpp
 * \brief
 */
#include "grouped_no_quant_matmul_tiling.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "../../../op_kernel/arch35/non_quant/grouped_matmul_tiling_key.h"
#include "gmm/common/op_host/log_format_util.h"
#include "securec.h"

enum class GmmTrans {
    NoTrans = 0,
    ATrans = 1,
    BTrans = 2,
    ABTrans = 3
};
namespace optiling {
namespace {
namespace Activation = GroupedMatmulActivationNoQuantParams;

// The existing transpose argument occupies two bits in the Activation TilingKey.
constexpr uint64_t ND_ACTIVATION_TILING_KEY_BASE = 1ULL << 2;

constexpr uint64_t SWIGLU_FEATURE_ALIGNMENT = 128; // K and N alignment in elements.
constexpr uint64_t SWIGLU_BRANCH_COUNT = 2;
// Each BF16/FP16 branch is copied to its own 32-byte-aligned slice in L1.
constexpr uint64_t SWIGLU_TILE_N_ALIGNMENT = SWIGLU_BRANCH_COUNT * BASIC_BLOCK_SIZE_16;
constexpr uint64_t SWIGLU_UB_OUTPUT_ALIGNMENT = 64;
// Match MAX_SINGLE_MN in the epilogue. SetupUbLayout reserves two FP32 panels (128 KiB) before the output.
constexpr uint64_t SWIGLU_MIN_BRANCH_ELEMENTS = 64UL * 256UL;
// Leave 14 KiB of the nominal 384 KiB outside the single-AIV tiling budget. Honor smaller platform limits.
constexpr uint64_t SWIGLU_SINGLE_AIV_UB_BYTES = 370UL * 1024UL;
constexpr uint64_t SWIGLU_SHORT_K = 128;
constexpr uint64_t SWIGLU_TAIL_WAVE_DIVISOR = 4;
constexpr int64_t SPLIT_SWIGLU_MODE = 2;
constexpr int64_t COMPAT_DEQUANT_MODE = 2;

bool IsNdTensor(const gert::CompileTimeTensorDesc* desc, ge::DataType dtype)
{
    return desc != nullptr && desc->GetDataType() == dtype &&
           ge::GetPrimaryFormat(desc->GetFormat().GetStorageFormat()) == ge::FORMAT_ND;
}

// The ACLNN adapter supplies typed empty placeholders. Dynamic lists may also have no instance.
bool IsEmptySlot(const gert::TilingContext* context, uint32_t index, ge::DataType dtype)
{
    const auto* instances = context->GetIrInputInstanceInfo(index);
    if (instances == nullptr) {
        return false;
    }
    if (instances->GetInstanceNum() == 0) {
        return index != Activation::X_SCALE_INDEX;
    }
    if (instances->GetInstanceNum() != 1 || !IsNdTensor(context->GetDynamicInputDesc(index, 0), dtype)) {
        return false;
    }
    const auto* shape = context->GetDynamicInputShape(index, 0);
    if (shape == nullptr) {
        return false;
    }
    const auto& dims = shape->GetOriginShape();
    bool empty = false;
    for (size_t i = 0; i < dims.GetDimNum(); ++i) {
        if (dims.GetDim(i) < 0) {
            return false;
        }
        empty = empty || dims.GetDim(i) == 0;
    }
    return empty;
}

// Two AIVs split the rows and each uses the fixed input reservation. One AIV receives the entire tile,
// so its output starts at max(128 KiB, tile input bytes). Both the input and the padded output must fit.
uint64_t SwigluMaxRowsInUb(uint64_t ubSize, uint64_t cubeN, bool splitM)
{
    constexpr uint64_t minInputBytes = SWIGLU_BRANCH_COUNT * SWIGLU_MIN_BRANCH_ELEMENTS * sizeof(float);
    if (!splitM) {
        ubSize = std::min(ubSize, SWIGLU_SINGLE_AIV_UB_BYTES);
    }
    if (ubSize <= minInputBytes || cubeN == 0 || cubeN % SWIGLU_TILE_N_ALIGNMENT != 0) {
        return 0;
    }
    // The epilogue pads its output row to 64 elements even for narrower paired tiles.
    const uint64_t inputRowBytes = cubeN * sizeof(float);
    const uint64_t outputRowBytes =
        GroupedMatmul::CeilAlign(cubeN / SWIGLU_BRANCH_COUNT, SWIGLU_UB_OUTPUT_ALIGNMENT) * sizeof(uint16_t);
    const uint64_t outputRows = (ubSize - minInputBytes) / outputRowBytes;
    const uint64_t inputRows = splitM ? minInputBytes / inputRowBytes : ubSize / (inputRowBytes + outputRowBytes);
    return (splitM ? NUM_TWO : 1U) * std::min(inputRows, outputRows);
}

} // namespace

bool GroupedNoQuantMatmulTiling::ReadSwigluAttrs(const gert::TilingContext* context, SwigluTilingData& data)
{
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "attrs", "must be present");
        return false;
    }
    const auto* trans = attrs->GetBool(Activation::ATTR_INDEX_TRANSPOSE_WEIGHT);
    const auto* dequantMode = attrs->GetAttrPointer<int64_t>(Activation::ATTR_INDEX_DEQUANT_MODE);
    const auto* dequantDtype = attrs->GetAttrPointer<int64_t>(Activation::ATTR_INDEX_DEQUANT_DTYPE);
    const auto* actType = attrs->GetAttrPointer<char>(Activation::ATTR_INDEX_ACT_TYPE);
    const auto* groupListType = attrs->GetAttrPointer<int64_t>(Activation::ATTR_INDEX_GROUP_LIST_TYPE);
    const auto* tuningConfig = attrs->GetListInt(Activation::ATTR_INDEX_TUNING_CONFIG);
    const auto* swigluMode = attrs->GetAttrPointer<int64_t>(Activation::ATTR_INDEX_SWIGLU_MODE);
    const auto* clampLimit = attrs->GetAttrPointer<float>(Activation::ATTR_INDEX_CLAMP_LIMIT);
    const auto* gluAlpha = attrs->GetAttrPointer<float>(Activation::ATTR_INDEX_GLU_ALPHA);
    const auto* gluBias = attrs->GetAttrPointer<float>(Activation::ATTR_INDEX_GLU_BIAS);
    if (trans == nullptr || dequantMode == nullptr || *dequantMode != COMPAT_DEQUANT_MODE || dequantDtype == nullptr ||
        *dequantDtype != 0 || actType == nullptr || std::strcmp(actType, "swiglu") != 0 || groupListType == nullptr ||
        (*groupListType != 0 && *groupListType != 1) || (tuningConfig != nullptr && tuningConfig->GetSize() != 0) ||
        swigluMode == nullptr || *swigluMode != SPLIT_SWIGLU_MODE || clampLimit == nullptr ||
        !std::isfinite(*clampLimit) || *clampLimit <= 0.0F || gluAlpha == nullptr || !std::isfinite(*gluAlpha) ||
        gluBias == nullptr || !std::isfinite(*gluBias)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "attrs",
            "expected split SwiGLU, group_list_type 0 or 1, finite parameters and a positive clamp");
        return false;
    }
    transposeWeight_ = *trans;
    groupListType_ = *groupListType;
    data.swigluMode = static_cast<uint32_t>(*swigluMode);
    data.clampLimit = *clampLimit;
    data.gluAlpha = *gluAlpha;
    data.gluBias = *gluBias;
    return true;
}

bool GroupedNoQuantMatmulTiling::InitSwiglu(const gert::TilingContext* context)
{
    const auto* xDesc = context->GetInputDesc(Activation::X_INDEX);
    OP_CHECK_IF(xDesc == nullptr, OP_LOGE(context->GetNodeName(), "Missing x descriptor"), return false);
    const auto dtype = xDesc->GetDataType();
    const auto* x = context->GetInputShape(Activation::X_INDEX);
    const auto* groupList = context->GetInputShape(groupListIndex_);
    const auto* weight = context->GetDynamicInputShape(Activation::WEIGHT_INDEX, 0);
    const auto* y = context->GetOutputShape(Activation::Y_INDEX);
    const auto* weights = context->GetIrInputInstanceInfo(Activation::WEIGHT_INDEX);
    if (x == nullptr || groupList == nullptr || weight == nullptr || y == nullptr || weights == nullptr ||
        weights->GetInstanceNum() != 1 || (dtype != ge::DT_BF16 && dtype != ge::DT_FLOAT16) ||
        !IsNdTensor(xDesc, dtype) || !IsNdTensor(context->GetDynamicInputDesc(Activation::WEIGHT_INDEX, 0), dtype) ||
        !IsNdTensor(context->GetInputDesc(groupListIndex_), ge::DT_INT64) ||
        !IsNdTensor(context->GetOutputDesc(Activation::Y_INDEX), dtype)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "inputs and output",
            "expected same-type FP16/BF16 ND x, weight, y and INT64 ND group_list");
        return false;
    }
    if (!IsEmptySlot(context, Activation::X_SCALE_INDEX, ge::DT_FLOAT8_E8M0) ||
        !IsEmptySlot(context, Activation::WEIGHT_SCALE_INDEX, ge::DT_FLOAT8_E8M0) ||
        !IsEmptySlot(context, Activation::BIAS_INDEX, ge::DT_BF16)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "scale and bias slots",
                                                 "expected empty E8M0 scales and BF16 bias in ND format");
        return false;
    }
    const auto& xShape = x->GetOriginShape();
    const auto& wShape = weight->GetOriginShape();
    const auto& groupShape = groupList->GetOriginShape();
    const auto& yShape = y->GetOriginShape();
    if (xShape.GetDimNum() != DIM_TWO || wShape.GetDimNum() != DIM_THREE || groupShape.GetDimNum() != DIM_ONE ||
        yShape.GetDimNum() != DIM_TWO) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "input and output ranks",
                                                 "expected x[2D], weight[3D], group_list[1D] and y[2D]");
        return false;
    }
    xKDim_ = DIM_ONE;
    weightNDim_ = transposeWeight_ ? DIM_ONE : DIM_TWO;
    const int64_t experts = groupShape.GetDim(0);
    // The shared single-weight parser narrows E but keeps M, N and K in 64 bits.
    if (experts < 1 || experts > MAX_TENSOR || wShape.GetDim(0) != experts ||
        wShape.GetDim(transposeWeight_ ? DIM_TWO : DIM_ONE) != xShape.GetDim(xKDim_)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "shape",
                                                 "expected matching K and 1 to 1024 experts");
        return false;
    }
    if (xShape.GetDim(0) <= 0 || xShape.GetDim(xKDim_) <= 0 || wShape.GetDim(weightNDim_) <= 0) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "shape", "M, N and K must be positive");
        return false;
    }
    if (!SplitMSingleXSingleWeightSingleY(xShape, wShape)) {
        return false;
    }
    // Check the full N (before SwiGLU halves it) and M/K against INT32_MAX before computing the tiling.
    if (!CheckMKN(context)) {
        return false;
    }
    if (n_ % SWIGLU_FEATURE_ALIGNMENT != 0 || k_ % SWIGLU_FEATURE_ALIGNMENT != 0 ||
        groupNum_ > std::numeric_limits<int64_t>::max() / k_ / n_ || yShape.GetDim(0) != static_cast<int64_t>(m_) ||
        yShape.GetDim(1) != static_cast<int64_t>(n_ / SWIGLU_BRANCH_COUNT)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "shape",
                                                 "expected aligned K and N, addressable weight[E,K,N] and y[M,N/2]");
        return false;
    }
    xDType_ = dtype;
    weightDtype_ = dtype;
    groupType_ = SPLIT_M;
    weightNoL2Cache_ = false;
    return true;
}

ge::graphStatus GroupedNoQuantMatmulTiling::SetSwigluTiling(gert::TilingContext* context, const GMMCompileInfo& info)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetNodeName());
    const bool singleAiv = info.npuArch == NpuArch::DAV_9201 || info.npuArch == NpuArch::DAV_9202;
    OP_CHECK_IF(
        info.npuArch != NpuArch::DAV_3510 && !singleAiv,
        OP_LOGE(context->GetNodeName(), "ND SwiGLU requires DAV_3510, DAV_9201 or DAV_9202, got architecture %u.",
                static_cast<unsigned>(info.npuArch)),
        return ge::GRAPH_FAILED);
    const uint64_t aivPerAic = singleAiv ? 1U : NUM_TWO;
    OP_CHECK_IF(
        info.aicNum == 0 || info.aivNum != aivPerAic * info.aicNum,
        OP_LOGE(context->GetNodeName(), "Expected a positive AIC count and %lu AIVs per AIC, got AIC=%lu and AIV=%lu.",
                aivPerAic, static_cast<unsigned long>(info.aicNum), static_cast<unsigned long>(info.aivNum)),
        return ge::GRAPH_FAILED);
    splitM_ = singleAiv ? 0U : 1U;
    // CalL1Tiling reserves PARTA_L1_SIZE and uses the remainder for the other operand.
    OP_CHECK_IF(info.l1Size <= PARTA_L1_SIZE,
                OP_LOGE(context->GetNodeName(), "ND SwiGLU requires L1 greater than %lu bytes, got %lu bytes.",
                        static_cast<unsigned long>(PARTA_L1_SIZE), static_cast<unsigned long>(info.l1Size)),
                return ge::GRAPH_FAILED);
    SwigluTilingData data{};
    isSwiglu_ = true;
    groupListIndex_ = Activation::GROUP_LIST_INDEX;
    if (!ReadSwigluAttrs(context, data) || !InitSwiglu(context)) {
        return ge::GRAPH_FAILED;
    }
    usedCoreNum_ = info.aicNum;
    if (!CalMatMulTiling(context, &info)) {
        return ge::GRAPH_FAILED;
    }
    SetGMMTiling();
    SetMatMulTiling();
    PrintTilingResult(context);
    data.gmmTilingData = tilingData_;
    return SaveSwigluTilingData(context, data);
}

ge::graphStatus GroupedNoQuantMatmulTiling::SaveSwigluTilingData(gert::TilingContext* context,
                                                                 const SwigluTilingData& data) const
{
    auto* raw = context->GetRawTilingData();
    auto* workspaceSizes = context->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetData() == nullptr || workspaceSizes == nullptr || raw->GetCapacity() < sizeof(data) ||
        memcpy_s(raw->GetData(), raw->GetCapacity(), &data, sizeof(data)) != 0) {
        OP_LOGE(context->GetNodeName(), "Failed to save non-quantized tiling data");
        return ge::GRAPH_FAILED;
    }
    raw->SetDataSize(sizeof(data));
    workspaceSizes[0] = GroupedMatmul::SYS_WORKSPACE_SIZE;
    const auto key = ND_ACTIVATION_TILING_KEY_BASE | static_cast<uint64_t>(transposeWeight_);
    if (context->SetTilingKey(key) != ge::GRAPH_SUCCESS || context->SetBlockDim(usedCoreNum_) != ge::GRAPH_SUCCESS ||
        context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Failed to set non-quantized tiling key, block dimension or schedule mode");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static bool IsSingleAivGelu(int64_t activeType, const GMMCompileInfo& compileInfo)
{
    return activeType == ACT_TYPE_GELU_TANH &&
           (compileInfo.npuArch == NpuArch::DAV_9201 || compileInfo.npuArch == NpuArch::DAV_9202);
}

bool GroupedNoQuantMatmulTiling::SetTiling(gert::TilingContext* context)
{
    auto compileInfoPtr = context->GetCompileInfo<GMMCompileInfo>();
    OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context->GetNodeName(), "compileInfoPtr is nullptr."), return false);
    usedCoreNum_ = compileInfoPtr->aicNum;
    OP_CHECK_IF(!Init(context), OP_LOGE(context->GetNodeName(), "Init failed"), return false);
    if (activeType_ != ACT_TYPE_NONE) {
        auto yDesc = context->GetOutputDesc(INDEX_Y);
        OP_CHECK_IF(yDesc == nullptr, OP_LOGE(context->GetNodeName(), "yDesc is nullptr."), return false);
        const ge::DataType yDtype = yDesc->GetDataType();
        // Keep the same dtype contract as the aclnn layer: activation is only fused for FP16/BF16 output.
        OP_CHECK_IF(yDtype != ge::DT_FLOAT16 && yDtype != ge::DT_BF16,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        context->GetNodeName(), "y", ge::TypeUtils::DataTypeToSerialString(yDtype).c_str(),
                        "In no quant groupedMatmul, activation is only supported with FLOAT16 or BF16 output"),
                    return false);
    }
    OP_CHECK_IF(activeType_ == ACT_TYPE_GELU_TANH &&
                    (compileInfoPtr->aicNum == 0U || compileInfoPtr->aivNum < compileInfoPtr->aicNum),
                OP_LOGE(context->GetNodeName(), "GMM GELU requires AIC > 0 and AIV >= AIC, but got AIC=%u, AIV=%u.",
                        compileInfoPtr->aicNum, compileInfoPtr->aivNum),
                return false);
    const bool hasTwoAivsPerAic =
        static_cast<uint64_t>(compileInfoPtr->aivNum) == static_cast<uint64_t>(compileInfoPtr->aicNum) * NUM_TWO;
    // DAV_3510 GELU requires both AIVs to split the tile across their local UBs.
    OP_CHECK_IF(activeType_ == ACT_TYPE_GELU_TANH && compileInfoPtr->npuArch == NpuArch::DAV_3510 && !hasTwoAivsPerAic,
                OP_LOGE(context->GetNodeName(),
                        "GMM GELU requires an AIC:AIV ratio of 1:2 on DAV_3510, "
                        "but got aicNum=%u, aivNum=%u.",
                        compileInfoPtr->aicNum, compileInfoPtr->aivNum),
                return false);
    // The 920x GELU task is MIX_AIC_1_1 even if the platform reports additional vector cores.
    const bool enableSplitM =
        !IsSingleAivGelu(activeType_, *compileInfoPtr) && compileInfoPtr->aicNum != 0U && hasTwoAivsPerAic;
    splitM_ = enableSplitM ? 1U : 0U;
    OP_CHECK_IF(!CalMatMulTiling(context, compileInfoPtr),
                OP_LOGE(context->GetNodeName(), "Unable to calculate matmul-tiling"), return false);
    SetGMMTiling();
    SetMatMulTiling();
    SetTilingKey(context);
    OP_CHECK_IF(!SaveTilingData(context, tilingData_), OP_LOGE(context->GetNodeName(), "Unable to set custom param"),
                return false);
    PrintTilingResult(context);
    return true;
}

uint64_t GroupedNoQuantMatmulTiling::GetBiasReserveSize() const
{
    return hasBias_ ? BIAS_TABLE_NUM * DATA_SIZE_FP32 : 0UL;
}

// Keep N pairs intact and spread short K work over one or two waves of Cube cores.
void GroupedNoQuantMatmulTiling::BalanceSwigluRows(uint64_t cores)
{
    if (splitM_ == 0 || groupNum_ <= 1 || k_ != SWIGLU_SHORT_K || baseM_ == 0 || baseN_ == 0 ||
        n_ > baseN_ + baseN_ / NUM_TWO || m_ < groupNum_ * baseM_) {
        return;
    }
    // Group lengths are device inputs. Each additional group can add one partial row tile per column.
    const uint64_t columns = GroupedMatmul::CeilDiv(n_, baseN_);
    const uint64_t tasks = GroupedMatmul::CeilDiv(m_, baseM_) * columns;
    // Only rebalance half to two waves of work. Limit the extra tiles at group boundaries to a quarter
    // of a wave so the shorter M tiles do not create an excessive tail.
    if (tasks * NUM_TWO < cores || tasks > NUM_TWO * cores ||
        (groupNum_ - 1UL) * columns > cores / SWIGLU_TAIL_WAVE_DIVISOR) {
        return;
    }
    const uint64_t target = tasks < cores ? cores : NUM_TWO * cores;
    const uint64_t rows = GroupedMatmul::CeilAlign(GroupedMatmul::CeilDiv(m_, target / columns), BASIC_BLOCK_SIZE_16);
    baseM_ = std::min(baseM_, rows);
}

bool GroupedNoQuantMatmulTiling::CalBaseMMTiling(const gert::TilingContext* context,
                                                 const GMMCompileInfo* compileInfoPtr)
{
    // according to the double buffer enabled L0B, compute baseK
    baseK_ = (compileInfoPtr->l0BSize / DB_SIZE) / (baseN_ * GetSizeByDataType(xDType_));
    baseK_ = baseK_ & ~ALIGN_DOWN_16; // 16 bytes down-align
    OP_CHECK_IF(baseK_ == 0, OP_LOGE(context->GetNodeName(), "baseK_ cannot be 0."), return false);
    // according to the double buffer enabled L0A/L0C, compute baseM(cube)
    uint32_t maxBaseM = static_cast<uint32_t>(compileInfoPtr->l0CSize / (baseN_ * FP32_DTYPE_SIZE));
    baseM_ = std::min<uint32_t>((compileInfoPtr->l0ASize / DB_SIZE) / (baseK_ * GetSizeByDataType(xDType_)), maxBaseM);
    if (baseM_ > BASE_M_DEFAULT) {
        baseM_ = BASE_M_DEFAULT;
    }
    if (isSwiglu_) {
        // Constrain the full paired tile before the common L1 calculation and any L0C split.
        baseM_ = std::min(baseM_, SwigluMaxRowsInUb(compileInfoPtr->ubSize, baseN_, splitM_ != 0));
        baseM_ = GroupedMatmul::FloorAlign(baseM_, BASIC_BLOCK_SIZE_16);
        BalanceSwigluRows(compileInfoPtr->aicNum);
    }
    OP_CHECK_IF(baseM_ == 0, OP_LOGE(context->GetNodeName(), "baseM_ cannot be 0."), return false);
    return CalL1Tiling(context, compileInfoPtr);
}

bool GroupedNoQuantMatmulTiling::CalL1Tiling(const gert::TilingContext* context, const GMMCompileInfo* compileInfoPtr)
{
    uint64_t reserveBTSize = hasBias_ ? BIAS_TABLE_NUM * DATA_SIZE_FP32 : 0UL;
    uint64_t totalL1Size = hasBias_ ? compileInfoPtr->l1Size - reserveBTSize : compileInfoPtr->l1Size;
    uint64_t l1ASize = baseM_ > baseN_ ? PARTA_L1_SIZE : totalL1Size - PARTA_L1_SIZE;
    uint64_t l1BSize = totalL1Size - l1ASize;
    stepKa_ = l1ASize / NUM_TWO / baseM_ / baseK_ / GetSizeByDataType(xDType_);      // 2: half of l1
    stepKb_ = l1BSize / NUM_TWO / baseN_ / baseK_ / GetSizeByDataType(weightDtype_); // 2: half of l1

    OP_CHECK_IF(
        stepKa_ == 0 || stepKb_ == 0,
        OP_LOGE(context->GetNodeName(), "stepKa and stepKb must be positive. Actual values: stepKa=%lu, stepKb=%lu.",
                static_cast<unsigned long>(stepKa_), static_cast<unsigned long>(stepKb_)),
        return false);
    if (stepKa_ >= stepKb_) {
        stepKa_ = stepKa_ / stepKb_ * stepKb_;
    } else {
        stepKb_ = stepKb_ / stepKa_ * stepKa_;
    }
    depthA1_ = stepKa_ * DB_SIZE;
    depthB1_ = stepKb_ * DB_SIZE;
    return true;
}

/** @brief weight 双页表准入条件已下沉至 GroupedNoQuantTilingBase::SetDisableL2Cache（与 GMM_ADD 共用，
 *  保证 host 条件与 m分组一致）：适用 split M s-s-s/s-m-s 与 split K s-s-s。
 */

bool GroupedNoQuantMatmulTiling::Init(const gert::TilingContext* context)
{
    OP_CHECK_IF(!GetAttrs(context), OP_LOGE(context->GetNodeName(), "Unable to calculate matmul-tiling"), return false);

    auto xTensor = context->GetDynamicInputTensor(INDEX_X, 0);
    OP_CHECK_IF(xTensor == nullptr, OP_LOGE(context->GetNodeName(), "xTensor is nullptr."), return false);
    gert::Shape xShape = xTensor->GetStorageShape();
    xDimNum_ = static_cast<uint32_t>(xShape.GetDimNum());

    auto wTensor = context->GetDynamicInputTensor(INDEX_WEIGHT, 0);
    OP_CHECK_IF(wTensor == nullptr, OP_LOGE(context->GetNodeName(), "wTensor is nullptr."), return false);
    gert::Shape wShape = wTensor->GetOriginShape();
    uint32_t wDimNum = static_cast<uint32_t>(wShape.GetDimNum());

    OP_CHECK_IF(
        wDimNum < MIN_DIM || xDimNum_ < MIN_DIM,
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            context->GetNodeName(), "x, weight",
            Ops::Transformer::Gmm::FormatString("%u, %u", xDimNum_, wDimNum).c_str(),
            Ops::Transformer::Gmm::FormatString("The shape dims of %s must be at least %d", "x, weight", 2).c_str()),
        return false);
    xKDim_ = transposeX_ ? 0U : xDimNum_ - 1U;
    weightNDim_ = transposeWeight_ ? wDimNum - DIM_TWO : wDimNum - DIM_ONE;

    auto biasPtr = context->GetDynamicInputTensor(INDEX_BIAS, 0); // 0: obtain the first tensor of the tensorList
    hasBias_ = !(biasPtr == nullptr || biasPtr->GetStorageShape().GetShapeSize() == 0);

    isSingleWeight_ = (context->GetDynamicInputTensor(INDEX_WEIGHT, 1) == nullptr);
    isSingleX_ = (context->GetDynamicInputTensor(INDEX_X, 1) == nullptr);
    isSingleY_ = (splitItem_ == 2 || splitItem_ == 3); // 2&3: output tensor is single
    // Under SPLIT_M, a single weight requires a one-element weight list holding a 3-D tensor; a 2-D weight
    // is handled as the multi-tensor case (the E=1 special case of WeightNz single x/single y).
    // A legal single weight for SPLIT_K is 2-D and is not subject to this constraint.
    if (groupType_ == SPLIT_M) {
        isSingleWeight_ = (isSingleWeight_ && wDimNum == DIM_THREE);
    }

    if (weightNzFlag_) {
        uint64_t c0 = BLOCK_SIZE / std::max(1, GetSizeByDataType(weightDtype_));
        if (wDimNum > NZ_DIM_NUM) {
            weightNDim_ = transposeWeight_ ? wDimNum - DIM_THREE : wDimNum - DIM_FOUR;
            nzFactor_ = transposeWeight_ ? BASIC_BLOCK_SIZE_16 : static_cast<int64_t>(c0);
        }
        OP_CHECK_IF(!CheckWeightNZShape(context, static_cast<int64_t>(c0)),
                    OP_LOGE(context->GetNodeName(), "The shape of nz weight is invalid."), return false);
    }

    if (!HandleGroupTypeDispatch(context, xShape, wShape, wDimNum)) {
        return false;
    }
    OP_CHECK_IF(!CheckMKN(context), OP_LOGE(context->GetNodeName(), "GMM CheckMKN failed."), return false);
    return CheckGroupListLen(context);
}

/**
 * @brief Validates the groupList length consistency (common to all split scenarios).
 * groupNum_ is determined by the shape parsing of each split path (a single 3-D weight takes E; a multi-tensor
 * weight list takes the tensor count; a single 2-D weight takes 1), so whenever groupList is present, its
 * length must equal groupNum_.
 * Otherwise the kernel would compute with groupNum_ and silently ignore the extra groups in groupList.
 */
bool GroupedNoQuantMatmulTiling::CheckGroupListLen(const gert::TilingContext* context) const
{
    auto groupListTensor = context->GetDynamicInputTensor(INDEX_GROUPLIST, 0);
    if (groupListTensor == nullptr) {
        return true; // Whether groupList is mandatory is decided by each split path; this check only validates length
                     // consistency.
    }
    int64_t groupListLen = groupListTensor->GetStorageShape().GetDim(0);
    OP_CHECK_IF(
        groupListLen != static_cast<int64_t>(groupNum_),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "groupList length",
            Ops::Transformer::Gmm::FormatString("%ld", groupListLen).c_str(),
            Ops::Transformer::Gmm::FormatString("The value of groupList length must be equal to groupNum %u", groupNum_)
                .c_str()),
        return false);
    return true;
}

bool GroupedNoQuantMatmulTiling::HandleGroupTypeDispatch(const gert::TilingContext* context, const gert::Shape& xShape,
                                                         const gert::Shape& wShape, uint32_t wDimNum)
{
    if (groupType_ == SPLIT_K) {
        return GMMGetTensorShapeSplitK(context, xShape, wShape);
    }
    if (groupType_ == SPLIT_M) {
        return GMMGetTensorShapeSplitM(context, xShape, wShape);
    }
    if (groupType_ == NO_SPLIT) {              // not split any axis
        if (isSingleWeight_ && wDimNum > 2U) { // 2: dim of splited weight tensor
            return SeparatedXSingleWeight(context, wShape);
        }
        return SeparatedXSeparatedWeight(context);
    }
    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
        context->GetNodeName(), "groupType", Ops::Transformer::Gmm::FormatString("%ld", groupType_).c_str(),
        Ops::Transformer::Gmm::FormatString("The value of %s must be in %s", "groupType", "{-1, 0, 2}").c_str());
    return false;
}

bool GroupedNoQuantMatmulTiling::CheckWeightNZShape(const gert::TilingContext* context, int64_t numInOneBlk) const
{
    OP_CHECK_IF(numInOneBlk <= 0,
                OP_LOGE(context->GetNodeName(),
                        "The value of numInOneBlk is invalid, current value is %ld, "
                        "it must be a positive number.",
                        numInOneBlk),
                return false);
    uint32_t i = 0;
    while (true) {
        auto wTensor = context->GetDynamicInputTensor(INDEX_WEIGHT, i++);
        if (wTensor == nullptr) {
            break;
        }
        auto wShape = wTensor->GetOriginShape();
        size_t kValue = wShape.GetDim(wShape.GetDimNum() - (transposeWeight_ ? 1 : 2));
        size_t nValue = wShape.GetDim(wShape.GetDimNum() - (transposeWeight_ ? 2 : 1));
        OP_CHECK_IF((kValue % numInOneBlk != 0 || nValue % numInOneBlk != 0),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        context->GetNodeName(), "weight", Ops::Base::ToString(wShape).c_str(),
                        Ops::Transformer::Gmm::FormatString(
                            "When the format of %s is %s, %s of %s must be exactly divisible by %s", "weight",
                            "FRACTAL_NZ", "n-axis and k-axis", "weight", "32B")
                            .c_str()),
                    return false);
    }
    return true;
}

bool GroupedNoQuantMatmulTiling::GetAttrs(const gert::TilingContext* context)
{
    auto attr = context->GetAttrs();
    OP_CHECK_IF(attr == nullptr, OP_LOGE(context->GetNodeName(), "attr is nullptr."),
                return false); // check attr is not null
    const bool* transposeWeightPtr = attr->GetAttrPointer<bool>(ATTR_IDX_TRANS_W);
    const bool* transposeXPtr = attr->GetAttrPointer<bool>(ATTR_IDX_TRANS_X);
    const int64_t* groupTypePtr = attr->GetAttrPointer<int64_t>(ATTR_IDX_GROUPTYPE);
    const int64_t* splitItemPtr = attr->GetAttrPointer<int64_t>(ATTR_IDX_SPLIT_ITEM);
    const int64_t* groupListTypePtr = attr->GetAttrPointer<int64_t>(ATTR_IDX_GROUP_LIST_TYPE);
    const int64_t* activeTypePtr = attr->GetAttrPointer<int64_t>(ATTR_IDX_ACT_TYPE);
    transposeWeight_ = transposeWeightPtr != nullptr ? *transposeWeightPtr : false;
    transposeX_ = transposeXPtr != nullptr ? *transposeXPtr : false;
    groupType_ = groupTypePtr != nullptr ? *groupTypePtr : NO_SPLIT;
    splitItem_ = splitItemPtr != nullptr ? *splitItemPtr : 0;
    groupListType_ = groupListTypePtr != nullptr ? *groupListTypePtr : 0;
    activeType_ = activeTypePtr != nullptr ? *activeTypePtr : ACT_TYPE_NONE;
    OP_CHECK_IF(activeType_ != ACT_TYPE_NONE && activeType_ != ACT_TYPE_RELU && activeType_ != ACT_TYPE_GELU_TANH,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "actType", Ops::Transformer::Gmm::FormatString("%ld", activeType_).c_str(),
                    Ops::Transformer::Gmm::FormatString("In %s case, the value of %s must be in %s", "no-quant",
                                                        "actType", "{0, 1, 2}")
                        .c_str()),
                return false);

    auto xDesc = context->GetDynamicInputDesc(INDEX_X, 0);
    OP_CHECK_IF(xDesc == nullptr, OP_LOGE(context->GetNodeName(), "xDesc is nullptr."), return false);
    xDType_ = xDesc->GetDataType();

    auto w0Desc = context->GetDynamicInputDesc(INDEX_WEIGHT, 0);
    OP_CHECK_IF(w0Desc == nullptr, OP_LOGE(context->GetNodeName(), "w0Desc is nullptr."), return false);
    weightDtype_ = w0Desc->GetDataType();
    auto wFormat0 = static_cast<ge::Format>(ge::GetPrimaryFormat(w0Desc->GetStorageFormat()));
    weightNzFlag_ = wFormat0 == ge::FORMAT_FRACTAL_NZ;
    if (!CheckNoQuantGroupList(context)) {
        return false;
    }
    OP_CHECK_IF(activeType_ != ACT_TYPE_NONE && groupType_ == SPLIT_K,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "groupType", Ops::Transformer::Gmm::FormatString("%ld", groupType_).c_str(),
                    Ops::Transformer::Gmm::FormatString("In %s case with %s enabled, the value of %s must be in %s",
                                                        "no-quant", "activation", "groupType", "{-1, 0}")
                        .c_str()),
                return false);
    return true;
}

bool GroupedNoQuantMatmulTiling::CheckNoQuantGroupList(const gert::TilingContext* context) const
{
    OP_CHECK_IF(
        groupListType_ != GroupedMatmul::GROUPLIST_TYPE_CUMSUM &&
            groupListType_ != GroupedMatmul::GROUPLIST_TYPE_COUNT &&
            groupListType_ != GroupedMatmul::GROUPLIST_TYPE_SPARSE_M,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "groupListType", Ops::Transformer::Gmm::FormatString("%u", groupListType_).c_str(),
            Ops::Transformer::Gmm::FormatString("In %s case, the value of %s must be in %s", "no-quant",
                                                "groupListType", "{0, 1, 2}")
                .c_str()),
        return false);
    // Sparse groupList ([E, 2], non-zero groups front-loaded) only splits the M axis.
    OP_CHECK_IF(
        groupListType_ == GroupedMatmul::GROUPLIST_TYPE_SPARSE_M && groupType_ != SPLIT_M,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "groupListType", Ops::Transformer::Gmm::FormatString("%u", groupListType_).c_str(),
            Ops::Transformer::Gmm::FormatString("In %s case, %s %s only supports %s %s", "no-quant", "groupListType",
                                                "2(sparse)", "groupType", "0(split-M)")
                .c_str()),
        return false);
    auto groupListTensor = context->GetDynamicInputTensor(INDEX_GROUPLIST, 0);
    if (groupListTensor == nullptr) {
        return true; // The optional groupList presence is enforced later by the split paths and the kernel.
    }
    gert::Shape groupListShape = groupListTensor->GetStorageShape();
    size_t groupListDimNum = groupListShape.GetDimNum();
    // groupListType 0(cumsum)/1(count): groupList is 1D; groupListType 2(sparse): groupList is 2D [E, 2].
    if (groupListType_ == GroupedMatmul::GROUPLIST_TYPE_SPARSE_M) {
        OP_CHECK_IF(
            groupListDimNum != DIM_TWO,
            OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "groupList",
                                         Ops::Transformer::Gmm::FormatString("%zu", groupListDimNum).c_str(), "2"),
            return false);
        OP_CHECK_IF(
            groupListShape.GetDim(1) != DIM_TWO,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                context->GetNodeName(), "groupList", Ops::Base::ToString(groupListShape).c_str(),
                Ops::Transformer::Gmm::FormatString("The %s of %s must be equal to %s when %s is %s", "2nd dimension",
                                                    "groupList", "2", "groupListType", "2(sparse)")
                    .c_str()),
            return false);
    } else {
        OP_CHECK_IF(
            groupListDimNum != DIM_ONE,
            OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "groupList",
                                         Ops::Transformer::Gmm::FormatString("%zu", groupListDimNum).c_str(), "1"),
            return false);
    }
    return true;
}

bool GroupedNoQuantMatmulTiling::CalMatMulTiling(const gert::TilingContext* context,
                                                 const GMMCompileInfo* compileInfoPtr)
{
    if (groupNum_ < 1U || groupNum_ > MAX_TENSOR) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "groupNum", Ops::Transformer::Gmm::FormatString("%u", groupNum_).c_str(),
            Ops::Transformer::Gmm::FormatString("The value of %s must be within the range [%u, %u]", "groupNum", 1U,
                                                MAX_TENSOR)
                .c_str());
        return false;
    }
    OP_CHECK_IF(
        kZero_,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "K-axis of x", Ops::Transformer::Gmm::FormatString("%s", "0").c_str(),
            Ops::Transformer::Gmm::FormatString("The value of %s must be a positive number", "K-axis of x").c_str()),
        return false);
    OP_CHECK_IF(!CalBaseMMTiling(context, compileInfoPtr),
                OP_LOGE(context->GetNodeName(), "Unable to calculate BaseMMTiling."), return false);
    if (groupNum_ == 1U) {
        // Keep a full SwiGLU grid intact. The generic tail split can cut through an aligned N pair.
        const uint64_t tiles = GroupedMatmul::CeilDiv(m_, baseM_) * GroupedMatmul::CeilDiv(n_, baseN_);
        if (!isSwiglu_ || tiles < compileInfoPtr->aicNum) {
            const uint64_t nAlignment = isSwiglu_ ? SWIGLU_TILE_N_ALIGNMENT : BASIC_BLOCK_SIZE_16;
            OP_CHECK_IF(!CalSplitKBasicBlockTiling(context, compileInfoPtr, nAlignment),
                        OP_LOGE(context->GetNodeName(), "Unable to calculate SplitKBasicBlockTiling."), return false);
            OP_CHECK_IF(
                isSwiglu_ && baseM_ > SwigluMaxRowsInUb(compileInfoPtr->ubSize, baseN_, splitM_ != 0),
                OP_LOGE(context->GetNodeName(),
                        "SwiGLU baseM=%lu exceeds the limit of %lu rows for UB capacity %lu bytes.",
                        static_cast<unsigned long>(baseM_),
                        static_cast<unsigned long>(SwigluMaxRowsInUb(compileInfoPtr->ubSize, baseN_, splitM_ != 0)),
                        static_cast<unsigned long>(compileInfoPtr->ubSize)),
                return false);
        }
    }
    if (groupNum_ == 1U || groupType_ == SPLIT_M || groupType_ == NO_SPLIT) {
        if (!isSwiglu_) {
            SetDisableL2Cache(context, compileInfoPtr);
        }
        SetL0cDbTiling(compileInfoPtr);
        return true;
    } else if (groupType_ == SPLIT_K) {
        OP_CHECK_IF(!CalSplitKBasicBlockTiling(context, compileInfoPtr),
                    OP_LOGE(context->GetNodeName(), "Unable to calculate SplitKBasicBlockTiling."), return false);
        // k分组 s-s-s：host 条件与 m分组一致，经 SetDisableL2Cache 统一准入后使能 weight 双页表
        SetDisableL2Cache(context, compileInfoPtr);
        SetL0cDbTiling(
            compileInfoPtr); // m/n fixed per group in the K-split case; the host decides L0C double buffering directly.
        return true;
    }
    return false;
}

void GroupedNoQuantMatmulTiling::SetGMMTiling()
{
    tilingData_.gmmNoQuantParam.groupNum = groupNum_;
    tilingData_.gmmNoQuantParam.hasBias = static_cast<uint32_t>(hasBias_);
    tilingData_.gmmNoQuantParam.groupType = groupType_;
    tilingData_.gmmNoQuantParam.groupListType = groupListType_;
    tilingData_.gmmNoQuantParam.singleWeight = static_cast<uint32_t>(isSingleWeight_);
    tilingData_.gmmNoQuantParam.singleX = static_cast<uint32_t>(isSingleX_);
    tilingData_.gmmNoQuantParam.singleY = static_cast<uint32_t>(isSingleY_);
    tilingData_.gmmNoQuantParam.coreNum = usedCoreNum_;
    tilingData_.gmmNoQuantParam.mTailCnt = static_cast<uint32_t>(mTailCnt_);
    tilingData_.gmmNoQuantParam.nTailCnt = static_cast<uint32_t>(nTailCnt_);
    tilingData_.gmmNoQuantParam.weightNoL2Cache = weightNoL2Cache_;
    tilingData_.gmmNoQuantParam.activeType = static_cast<uint32_t>(activeType_);
    tilingData_.gmmNoQuantParam.splitM = static_cast<uint32_t>(splitM_);
}

void GroupedNoQuantMatmulTiling::SetMatMulTiling()
{
    FillMmTilingData(tilingData_.mmTilingData);
}

void GroupedNoQuantMatmulTiling::SetTilingKey(gert::TilingContext* context)
{
    tilingKeyBuilder_.gmmTrans = static_cast<uint8_t>(transposeX_) | (static_cast<uint8_t>(transposeWeight_) << 1);
    // NO_QUANT_ACT reuses the aclnn actType value: 0=NONE, 1=RELU, 2=GELU_TANH.
    tilingKeyBuilder_.act = static_cast<uint8_t>(activeType_);
    context->SetTilingKey(tilingKeyBuilder_.GenTilingKey());
}

bool GroupedNoQuantMatmulTiling::GMMGetTensorShapeSplitM(const gert::TilingContext* context, const gert::Shape xShape,
                                                         const gert::Shape wShape)
{
    if (!isSingleX_ && !isSingleWeight_ && isSingleY_) { // split M, m-m-s
        return SeparatedXSeparatedWeight(context);
    }
    if (isSingleX_ && !isSingleWeight_ && !isSingleY_) { // splitM, s-m-m
        return SplitMSingleXSeparatedWeight(context, xShape);
    }
    if (isSingleX_ && !isSingleWeight_ && isSingleY_) { // split M, s-m-s
        return SplitMSingleXSeparatedWeight(context, xShape);
    }
    if (!isSingleX_ && !isSingleWeight_ && !isSingleY_) { // split M, m-m-m
        return SeparatedXSeparatedWeight(context);
    }
    if (!isSingleX_ && isSingleWeight_) { // split M, m-s-m/m-s-s
        return SeparatedXSingleWeight(context, wShape);
    }
    if (isSingleX_ && isSingleWeight_ && isSingleY_) { // split M, s-s-s
        return SplitMSingleXSingleWeightSingleY(xShape, wShape);
    }
    OP_LOGE_FOR_INVALID_TENSORNUMS_WITH_REASON(
        context->GetNodeName(), "x, weight, out",
        Ops::Transformer::Gmm::FormatString("%s, %s, %s", isSingleX_ ? "single" : "multi",
                                            isSingleWeight_ ? "single" : "multi", isSingleY_ ? "single" : "multi")
            .c_str(),
        Ops::Transformer::Gmm::FormatString(
            "Under SPLIT_M scene, x, weight, out only support 7 combinations: "
            "multi-multi-multi, single-single-single, multi-multi-single, single-multi-multi, "
            "single-multi-single, multi-single-multi, multi-single-single, "
            "but current x is %s tensor, weight is %s tensor, out is %s tensor, "
            "this combination is not supported",
            isSingleX_ ? "single" : "multi", isSingleWeight_ ? "single" : "multi", isSingleY_ ? "single" : "multi")
            .c_str());
    return false;
}

bool GroupedNoQuantMatmulTiling::GMMGetTensorShapeSplitK(const gert::TilingContext* context, const gert::Shape xShape,
                                                         const gert::Shape wShape)
{
    if (isSingleX_ && !isSingleWeight_ && !isSingleY_) { // splitK, s-m-m
        return SplitKSingleXSeparatedWeight(context, xShape);
    }
    if (!isSingleX_ && isSingleWeight_) { // splitK, m-s-m/m-s-s
        return SeparatedXSingleWeight(context, wShape);
    }
    if (isSingleX_ && isSingleWeight_ && isSingleY_) { // splitK, s-s-s
        return SplitKSingleXSingleWeightSingleY(context, xShape, wShape);
    }
    OP_LOGE_FOR_INVALID_TENSORNUMS_WITH_REASON(
        context->GetNodeName(), "x, weight, out",
        Ops::Transformer::Gmm::FormatString("%s, %s, %s", isSingleX_ ? "single" : "multi",
                                            isSingleWeight_ ? "single" : "multi", isSingleY_ ? "single" : "multi")
            .c_str(),
        Ops::Transformer::Gmm::FormatString(
            "Under SPLIT_K scene, x, weight, out only support 4 combinations: "
            "single-multi-multi, multi-single-multi, multi-single-single, single-single-single, "
            "but current x is %s tensor, weight is %s tensor, out is %s tensor, "
            "this combination is not supported",
            isSingleX_ ? "single" : "multi", isSingleWeight_ ? "single" : "multi", isSingleY_ ? "single" : "multi")
            .c_str());
    return false;
}

void GroupedNoQuantMatmulTiling::PrintTilingResult(const gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(),
            "GMM Tiling result: groupNum: %u, singleX: %u, singleWeight: %u, singleY: %u, "
            "groupType: %d, groupListType: %u, hasBias: %u, mTailCnt: %u, nTailCnt: %u, weightNoL2Cache: %u, "
            "activeType: %u, splitM: %u",
            tilingData_.gmmNoQuantParam.groupNum, tilingData_.gmmNoQuantParam.singleX,
            tilingData_.gmmNoQuantParam.singleWeight, tilingData_.gmmNoQuantParam.singleY,
            tilingData_.gmmNoQuantParam.groupType, tilingData_.gmmNoQuantParam.groupListType,
            tilingData_.gmmNoQuantParam.hasBias, tilingData_.gmmNoQuantParam.mTailCnt,
            tilingData_.gmmNoQuantParam.nTailCnt, tilingData_.gmmNoQuantParam.weightNoL2Cache,
            tilingData_.gmmNoQuantParam.activeType, tilingData_.gmmNoQuantParam.splitM);

    OP_LOGD(context->GetNodeName(),
            "GMM MatMul Tiling result: M: %d, N: %d, Ka: %d, mL1: %d, nL1: %d, kL1: %d, baseM: %d, baseN: %d,"
            " baseK: %d, stepKa: %d, stepKb: %d, dbL0C: %d",
            tilingData_.mmTilingData.M, tilingData_.mmTilingData.N, tilingData_.mmTilingData.Ka,
            tilingData_.mmTilingData.mL1, tilingData_.mmTilingData.nL1, tilingData_.mmTilingData.kL1,
            tilingData_.mmTilingData.baseM, tilingData_.mmTilingData.baseN, tilingData_.mmTilingData.baseK,
            tilingData_.mmTilingData.stepKa, tilingData_.mmTilingData.stepKb, tilingData_.mmTilingData.dbL0C);
}

uint64_t TilingKeyBuilder::GenTilingKey() const
{
    uint64_t transInfo = static_cast<uint64_t>(this->gmmTrans);
    bool atrans_ = (transInfo == static_cast<uint64_t>(GmmTrans::ATrans)) ||
                   (transInfo == static_cast<uint64_t>(GmmTrans::ABTrans));
    bool btrans_ = (transInfo == static_cast<uint64_t>(GmmTrans::BTrans)) ||
                   (transInfo == static_cast<uint64_t>(GmmTrans::ABTrans));
    return GET_TPL_TILING_KEY(static_cast<uint64_t>(btrans_), static_cast<uint64_t>(atrans_),
                              static_cast<uint64_t>(this->act));
}
} // namespace optiling
