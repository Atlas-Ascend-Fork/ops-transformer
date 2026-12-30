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
 * \file grouped_quant_basic_api_matmul_tiling.cpp
 * \brief
 */
#include "common/include/op_host/op_const_def_transformer.h"
#include <algorithm>
#include <limits>
#include "acl/acl_rt.h"
#include "err/ops_err.h"
#include "grouped_quant_basic_api_matmul_tiling.h"
#include "../../grouped_matmul_host_util.h"
#include "../../../op_kernel/arch35/quant_adaptive_sliding_window_templates/gqmm_tiling_key.h"
using namespace Ops::Transformer::OpTiling;
using namespace GroupedMatmul;
using namespace optiling::GmmConstant;
using GMMQuantBasicApiTilingData = GroupedMatmulTilingData::GMMQuantBasicApiTilingData;
namespace {
constexpr uint64_t THREE_BUFFER_MIN_LOAD_SIZE = MTE2_MIN_LOAD_SIZE_V120 * 3UL / 4UL; // 48 KiB
}

namespace optiling {

GroupedQmmBasicApiTiling::GroupedQmmBasicApiTiling(gert::TilingContext* context)
    : GroupedQmmTiling(context)
{
    Reset();
}

bool GroupedQmmBasicApiTiling::IsCubeBasicApi() const
{
    const bool isInt8 = inputParams_.aDtype == ge::DT_INT8 && inputParams_.bDtype == ge::DT_INT8;
    // Match KernelGroupedMmadFixpipeQuant's input type assertions.
    const bool isHiFloat8 = inputParams_.aDtype == ge::DT_HIFLOAT8 && inputParams_.bDtype == ge::DT_HIFLOAT8;
    const auto isFp8 = [](ge::DataType dtype) { return dtype == ge::DT_FLOAT8_E4M3FN || dtype == ge::DT_FLOAT8_E5M2; };
    const bool outputSupported =
        inputParams_.cDtype == ge::DT_FLOAT16 || inputParams_.cDtype == ge::DT_BF16 ||
        (isInt8 ? (inputParams_.cDtype == ge::DT_INT8 || inputParams_.cDtype == ge::DT_INT32) :
                  (inputParams_.cDtype == ge::DT_FLOAT || (isHiFloat8 && inputParams_.cDtype == ge::DT_HIFLOAT8)));
    const bool scaleSupported = inputParams_.cDtype == ge::DT_INT32 || inputParams_.scaleDtype == ge::DT_UINT64 ||
                                inputParams_.scaleDtype == ge::DT_INT64 || inputParams_.scaleDtype == ge::DT_BF16 ||
                                inputParams_.scaleDtype == ge::DT_FLOAT;
    const bool biasSupported =
        !inputParams_.hasBias || inputParams_.biasDtype == (isInt8 ? ge::DT_INT32 : ge::DT_FLOAT);
    const bool supportedInput = !IsMicroScaling() && !inputParams_.transA &&
                                inputParams_.kernelType == GMM_DEQUANT_FIXP &&
                                (isInt8 || isHiFloat8 || (isFp8(inputParams_.aDtype) && isFp8(inputParams_.bDtype))) &&
                                biasSupported && outputSupported && scaleSupported;
    if (!supportedInput) {
        return false;
    }
    char packageName[] = "asc-devkit";
    int32_t version = 0;
    if (aclsysGetVersionNum(packageName, &version) != ACL_SUCCESS || version <= 0) {
        return false;
    }
    // Version encoding: major * 10000000 + minor * 100000 + patch * 1000 + suffix.
    // Match the existing kernel IS_BLAZE predicate, including the 10.0 exclusion.
    constexpr int32_t majorUnit = 10000000;
    constexpr int32_t minorUnit = 100000;
    const int32_t major = version / majorUnit;
    const int32_t minor = version % majorUnit / minorUnit;
    constexpr int32_t minBlazeMajorVersion = 9;
    const bool supportsCubeBasicApi = major >= minBlazeMajorVersion && minor > 0;
    if (inputParams_.cDtype == ge::DT_HIFLOAT8) {
        const auto* scaleStorageShape = context_->GetDynamicInputShape(SCALE_INDEX, 0);
        if (scaleStorageShape == nullptr) {
            return false;
        }
        const auto& scaleShape = scaleStorageShape->GetStorageShape();
        const auto scaleRank = scaleShape.GetDimNum();
        const bool isExpertScale = (scaleRank == 1UL || (scaleRank == MIN_ND_DIM && scaleShape.GetDim(1UL) == 1L)) &&
                                   static_cast<uint64_t>(scaleShape.GetDim(0UL)) == inputParams_.groupNum;
        const auto* xScale = context_->GetOptionalInputShape(PER_TOKEN_SCALE_INDEX);
        const auto* offset = context_->GetDynamicInputShape(OFFSET_INDEX, 0);
        return supportsCubeBasicApi && !inputParams_.hasBias && inputParams_.groupType == GroupedMatmul::SPLIT_M &&
               inputParams_.isSingleX && inputParams_.isSingleW && inputParams_.isSingleY &&
               (offset == nullptr || offset->GetStorageShape().GetShapeSize() == 0L) &&
               context_->GetDynamicInputDesc(SCALE_INDEX, 1) == nullptr && isExpertScale &&
               (xScale == nullptr || xScale->GetStorageShape().GetShapeSize() == 0L) &&
               inputParams_.aQuantMode == optiling::QuantMode::DEFAULT &&
               inputParams_.bQuantMode == optiling::QuantMode::PERTENSOR_MODE &&
               inputParams_.scaleDtype == ge::DT_FLOAT;
    }
    return supportsCubeBasicApi;
}

ge::graphStatus GroupedQmmBasicApiTiling::CalCubeL1Tiling()
{
    // Validate before divisions and narrowing to the uint32_t wire format.
    constexpr uint64_t maxDim = std::numeric_limits<uint32_t>::max();
    OP_CHECK_IF(inputParams_.mSize == 0 || inputParams_.nSize == 0 || inputParams_.kSize == 0 ||
                    inputParams_.mSize > maxDim || inputParams_.nSize > maxDim || inputParams_.kSize > maxDim,
                OP_LOGE(inputParams_.opName,
                        "Cube basic API requires positive uint32 dimensions, current mSize is %lu, "
                        "nSize is %lu, kSize is %lu.",
                        inputParams_.mSize, inputParams_.nSize, inputParams_.kSize),
                return ge::GRAPH_FAILED);
    CalBasicBlock();
    InitCommonL1TilingFields();
    // Match BlockMmad::GetAL1Bytes/GetBL1Bytes for the supported 8-bit input types.
    const uint64_t aBytes = ge::GetSizeByDataType(inputParams_.aDtype);
    const uint64_t bBytes = ge::GetSizeByDataType(inputParams_.bDtype);
    const uint64_t c0 = GetShapeWithDataType(CUBE_REDUCE_BLOCK, inputParams_.aDtype);
    const auto aSize = [this, c0, aBytes](uint64_t k) {
        return CeilAlign(basicTiling_.baseM, CUBE_BLOCK) * CeilAlign(k, c0) * aBytes;
    };
    const auto bSize = [this, c0, bBytes](uint64_t k) {
        return inputParams_.transB ? CeilAlign(k, c0) * CeilAlign(basicTiling_.baseN, CUBE_BLOCK) * bBytes :
                                     CeilAlign(k, CUBE_BLOCK) * CeilAlign(basicTiling_.baseN, c0) * bBytes;
    };
    // BlockMmad alternates L0A/L0B at half-L0A offsets.
    const uint64_t halfL0 = aicoreParams_.l0aSize / DB_SIZE;
    OP_CHECK_IF(aicoreParams_.l0bSize < aicoreParams_.l0aSize,
                OP_LOGE(inputParams_.opName,
                        "Cube requires L0B (%lu bytes) to accommodate both L0A-sized stages, but L0A is %lu bytes.",
                        aicoreParams_.l0bSize, aicoreParams_.l0aSize),
                return ge::GRAPH_FAILED);
    while ((aSize(basicTiling_.baseK) > halfL0 || bSize(basicTiling_.baseK) > halfL0) && basicTiling_.baseK > c0) {
        basicTiling_.baseK = CeilAlign(CeilDiv(basicTiling_.baseK, POWER_OF_TWO), c0);
    }
    const uint64_t cSize = basicTiling_.baseM * basicTiling_.baseN * DATA_SIZE_L0C;
    OP_CHECK_IF(
        aSize(basicTiling_.baseK) > halfL0 || bSize(basicTiling_.baseK) > halfL0 || cSize > aicoreParams_.l0cSize,
        OP_LOGE(inputParams_.opName,
                "Cube basic block exceeds L0 capacity (bytes): L0A=%lu, L0B=%lu (limit %lu), L0C=%lu (limit %lu).",
                aSize(basicTiling_.baseK), bSize(basicTiling_.baseK), halfL0, cSize, aicoreParams_.l0cSize),
        return ge::GRAPH_FAILED);
    // The grouped fixpipe block reserves scale and bias separately in EACH half of L1.
    const uint64_t scaleBytes =
        inputParams_.bQuantMode == QuantMode::PERCHANNEL_MODE || inputParams_.bQuantMode == QuantMode::PERGROUP_MODE ?
            CeilAlign(basicTiling_.baseN * sizeof(uint64_t), L1_ALIGN_SIZE) :
            0UL;
    const uint64_t biasBytes =
        inputParams_.hasBias ? CeilAlign(basicTiling_.baseN * sizeof(uint32_t), L1_ALIGN_SIZE) : 0UL;
    const uint64_t halfL1 = aicoreParams_.l1Size / DB_SIZE;
    OP_CHECK_IF(
        aSize(basicTiling_.baseK) + bSize(basicTiling_.baseK) + scaleBytes + biasBytes > halfL1,
        OP_LOGE(inputParams_.opName, "Minimum Cube stage exceeds half of L1, required=%lu bytes, limit=%lu bytes.",
                aSize(basicTiling_.baseK) + bSize(basicTiling_.baseK) + scaleBytes + biasBytes, halfL1),
        return ge::GRAPH_FAILED);
    basicTiling_.depthA1 = GetDepthWithHighBW(std::min(inputParams_.mSize, basicTiling_.baseM));
    basicTiling_.depthB1 = GetDepthWithHighBW(std::min(inputParams_.nSize, basicTiling_.baseN));
    while (true) {
        CalStepKs();
        const uint64_t aStage = aSize(basicTiling_.stepKa * basicTiling_.baseK);
        const uint64_t bStage = bSize(basicTiling_.stepKb * basicTiling_.baseK);
        if (aStage + bStage + scaleBytes + biasBytes <= halfL1) {
            break;
        }
        if (basicTiling_.stepKa > 1 && (aStage >= bStage || basicTiling_.stepKb == 1)) {
            basicTiling_.depthA1 = std::max(1UL, basicTiling_.stepKa / POWER_OF_TWO) * DB_SIZE;
        } else {
            basicTiling_.depthB1 = std::max(1UL, basicTiling_.stepKb / POWER_OF_TWO) * DB_SIZE;
        }
    }
    const uint64_t kAL1 = basicTiling_.stepKa * basicTiling_.baseK;
    const uint64_t kBL1 = basicTiling_.stepKb * basicTiling_.baseK;
    OP_CHECK_IF(kAL1 > maxDim || kBL1 > maxDim,
                OP_LOGE(inputParams_.opName, "Cube L1 K exceeds uint32 tiling range, kAL1=%lu, kBL1=%lu, max=%lu.",
                        kAL1, kBL1, maxDim),
                return ge::GRAPH_FAILED);
    auto& mm = cubeTilingData_.mmTilingData;
    mm.m = static_cast<uint32_t>(inputParams_.mSize);
    mm.n = static_cast<uint32_t>(inputParams_.nSize);
    mm.k = static_cast<uint32_t>(inputParams_.kSize);
    mm.baseM = static_cast<uint32_t>(basicTiling_.baseM);
    mm.baseN = static_cast<uint32_t>(basicTiling_.baseN);
    mm.baseK = static_cast<uint32_t>(basicTiling_.baseK);
    mm.kAL1 = static_cast<uint32_t>(kAL1);
    mm.kBL1 = static_cast<uint32_t>(kBL1);
    mm.isBias = static_cast<uint8_t>(inputParams_.hasBias);
    mm.dbL0C = static_cast<uint8_t>(basicTiling_.dbL0c);
    mm.l1BufferStage = DB_SIZE;
    return ge::GRAPH_SUCCESS;
}

bool GroupedQmmBasicApiTiling::IsCapable()
{
    useCubeBasicApi_ = IsCubeBasicApi();
    if (useCubeBasicApi_) {
        return true;
    }
    // MX 量化：scale 为 FLOAT8_E8M0（IsMicroScaling）；支持 mxfp8, hifloat4 与 mxfp4
    if (!IsMicroScaling() && inputParams_.scaleDtype != Ops::Transformer::DT_HIFLOAT4_SCALE) {
        return false;
    }
    const bool isMxFp8 = inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN || inputParams_.aDtype == ge::DT_FLOAT8_E5M2;
    const bool isMxFp4 = inputParams_.aDtype == ge::DT_FLOAT4_E2M1 || inputParams_.aDtype == ge::DT_FLOAT4_E1M2;
    const bool isHifp4 = inputParams_.aDtype == Ops::Transformer::DT_HIFLOAT4;
    return isMxFp8 || isMxFp4 || isHifp4;
}

void GroupedQmmBasicApiTiling::Reset()
{
    useCubeBasicApi_ = false;
    resplitMode_ = ResplitMode::DEFAULT;
    cubeTilingData_ = GroupedMatmulTilingData::GMMQuantCubeBasicApiTilingData();
    tilingData_ = GMMQuantBasicApiTilingData();
}

ge::graphStatus GroupedQmmBasicApiTiling::GetShapeAttrsInfo()
{
    inputParams_.Reset();
    return GroupedQmmTiling::GetShapeAttrsInfo();
}

ge::graphStatus GroupedQmmBasicApiTiling::DoOpTiling()
{
    tilingData_.gmmQuantParams.groupNum = inputParams_.groupNum;
    tilingData_.gmmQuantParams.activeType = inputParams_.actType;
    tilingData_.gmmQuantParams.aQuantMode = static_cast<uint32_t>(inputParams_.aQuantMode);
    tilingData_.gmmQuantParams.bQuantMode = static_cast<uint32_t>(inputParams_.bQuantMode);
    tilingData_.gmmQuantParams.singleX = static_cast<uint8_t>(inputParams_.isSingleX);
    tilingData_.gmmQuantParams.singleW = static_cast<uint8_t>(inputParams_.isSingleW);
    tilingData_.gmmQuantParams.singleY = static_cast<uint8_t>(inputParams_.isSingleY);
    tilingData_.gmmQuantParams.groupType = static_cast<int8_t>(inputParams_.groupType);
    tilingData_.gmmQuantParams.groupListType = static_cast<uint8_t>(inputParams_.groupListType);
    tilingData_.gmmQuantParams.hasBias = static_cast<uint8_t>(inputParams_.hasBias);
    if (useCubeBasicApi_) {
        cubeTilingData_.gmmQuantParams = tilingData_.gmmQuantParams;
        return FillGmmArray(cubeTilingData_.gmmArray);
    }
    OP_LOGD(inputParams_.opName, "%ld", LogQuantParams(tilingData_.gmmQuantParams));
    return ge::GRAPH_SUCCESS;
}

GroupedQmmBasicApiTiling::GmmTilingPolicy GroupedQmmBasicApiTiling::BuildTilingPolicy(TilingEntry entry) const
{
    GmmTilingPolicy policy;
    // 其他平台沿用原三缓冲准入，是否实际开启仍取决于数据类型、转置方向和 L1 容量。
    if (npuArch_ != NpuArch::DAV_9201 && npuArch_ != NpuArch::DAV_9202) {
        policy.allowThreeBuffer = true;
        return policy;
    }
    // 融合算子也可能使用相同的 MX 类型，只有普通 GMM 的同位宽 MX 入口启用 Arch92 优化。
    if (entry == TilingEntry::SHARED || useCubeBasicApi_ || !IsSameWidthMxGmm()) {
        return policy;
    }
    // A 转置时沿用原先的计算顺序。非转置时按原宽规划 K 深度，再重切 N，避免缩窄 N 改变供数节奏。
    policy.resplitMode = inputParams_.transA ? ResplitMode::MX_BEFORE_L1 : ResplitMode::MX_AFTER_L1;
    policy.allowThreeBuffer = !inputParams_.transA;
    policy.allowGroupHalfN = !inputParams_.transA && IsMxfp4();
    return policy;
}

ge::graphStatus GroupedQmmBasicApiTiling::DoLibApiTiling()
{
    const auto policy = BuildTilingPolicy(TilingEntry::GROUPED_MATMUL);
    resplitMode_ = policy.resplitMode;
    if (useCubeBasicApi_) {
        return CalCubeL1Tiling();
    }

    GroupedQmmTiling::CalBasicBlock();
    OP_CHECK_IF(CalL1TilingImpl(policy) != ge::GRAPH_SUCCESS, OP_LOGE(context_->GetNodeName(), "CalL1Tiling failed"),
                return ge::GRAPH_FAILED);
    AdjustBaseNAfterL1();
    SetBasicApiTilingData(policy);
    return ge::GRAPH_SUCCESS;
}

void GroupedQmmBasicApiTiling::AdjustBaseNAfterL1()
{
    if (resplitMode_ != ResplitMode::MX_AFTER_L1 || !EnableResplitBaseN()) {
        return;
    }
    // 按权重转置方向对齐重切后的 N，刷新单核尺寸和 L0C 槽数，保留已确定的 K 深度和 scale 窗口。
    ReSplitBaseN();
    const uint64_t nAlign = inputParams_.transB ? CUBE_BLOCK : MXFP_BASEK_FACTOR;
    basicTiling_.baseN = CeilAlign(basicTiling_.baseN, nAlign);
    InitCommonL1TilingFields();
}

void GroupedQmmBasicApiTiling::SetBasicApiTilingData(const GmmTilingPolicy& policy)
{
    auto& mm = tilingData_.mmTilingData;
    mm.m = inputParams_.mSize;
    mm.n = inputParams_.nSize;
    mm.k = inputParams_.kSize;
    mm.baseM = basicTiling_.baseM;
    mm.baseN = basicTiling_.baseN;
    mm.baseK = basicTiling_.baseK;
    mm.kAL1 = basicTiling_.stepKa * basicTiling_.baseK;
    mm.kBL1 = basicTiling_.stepKb * basicTiling_.baseK;
    mm.isBias = inputParams_.hasBias ? 1 : 0;
    mm.dbL0C = basicTiling_.dbL0c;
    if (IsMxScaleMode()) {
        mm.scaleKAL1 = GetScaleKL1();
        mm.scaleKBL1 = mm.scaleKAL1;
    }
    // 按最终宽度分别验算三槽容量和逐组半宽门槛，条件不满足时保留双槽或原宽。
    mm.l1BufferStage = static_cast<uint8_t>(policy.allowThreeBuffer && CanEnableThreeL1Buffer() ? TB_SIZE : DB_SIZE);
    mm.minGroupMForHalfN = policy.allowGroupHalfN ? GetMinGroupMForHalfN() : 0;
}

uint32_t GroupedQmmBasicApiTiling::GetMinGroupMForHalfN() const
{
    // 把组间负载均衡的目标换算成 kernel 可直接比较的行数门槛。这里的面积是筛选重组的近似量，不含跨组核偏移。
    // 组长偏斜时，沿 N 拆分重组可将计算分给更多核；小组沿用原宽，避免增加块数和 A 的重复读取。
    // Host 看不到真实组长，只下发候选组的最小行数。返回 0 表示关闭逐组减半。
    if (inputParams_.hasBias || !inputParams_.isSingleX || inputParams_.groupType != GroupedMatmul::SPLIT_M ||
        inputParams_.groupNum <= 1 || inputParams_.groupListType == GroupedMatmul::GROUPLIST_TYPE_SPARSE_M) {
        return 0;
    }
    const uint64_t wideN = basicTiling_.baseN;
    const uint64_t halfN = wideN / POWER_OF_TWO;
    const uint64_t alignN = inputParams_.transB ? CUBE_BLOCK : MXFP_BASEK_FACTOR;
    // 用最终下发的原宽计算半宽。半宽须满足下限和权重方向的对齐要求，原宽整除 N 可保证两种宽度均无 N 尾块。
    // 半宽下的一行 M 块须能在一轮排完；kernel 再按真实组长和 M 块数判断整组能否在一轮排完。
    if (halfN < GmmConstant::BASIC_BLOCK_SIZE_128 || wideN % (POWER_OF_TWO * alignN) != 0 ||
        inputParams_.nSize % wideN != 0 || inputParams_.nSize / halfN > aicoreParams_.aicNum) {
        return 0;
    }
    // 以平均组按原宽计算的面积为参考，筛选满足 Align16(groupM) * halfN >= Align16(meanM) * wideN 的组。
    // N 减半后，对齐组高至少为 2 * Align16(meanM)。M 向上对齐到 16，达到该高度的最小原始组长比它小 15。
    const uint64_t meanM = CeilDiv(inputParams_.mSize, inputParams_.groupNum);
    const uint64_t minM = POWER_OF_TWO * CeilAlign(meanM, CUBE_BLOCK) - (CUBE_BLOCK - 1);
    return minM <= std::numeric_limits<uint32_t>::max() ? static_cast<uint32_t>(minM) : 0;
}

ge::graphStatus GroupedQmmBasicApiTiling::PostTiling()
{
    if (useCubeBasicApi_) {
        return SaveTilingDataToContext(cubeTilingData_);
    }
    return SaveTilingDataToContext(tilingData_);
}

bool GroupedQmmBasicApiTiling::IsMxScaleMode() const
{
    return inputParams_.bQuantMode == optiling::QuantMode::MX_PERGROUP_MODE ||
           inputParams_.bQuantMode == optiling::QuantMode::HIF4_PERGROUP_MODE;
}

uint64_t GroupedQmmBasicApiTiling::GetScaleKL1() const
{
    // 两侧共用较长的 scale 窗口，最大不超过实际 K。候选深度会改变步长，验容与下发均按当前值计算。
    const auto scaleStepA = basicTiling_.scaleFactorA * basicTiling_.stepKa;
    const auto scaleStepB = basicTiling_.scaleFactorB * basicTiling_.stepKb;
    return std::min(std::max(scaleStepA, scaleStepB) * basicTiling_.baseK, inputParams_.kSize);
}

ge::graphStatus GroupedQmmBasicApiTiling::CalL1Tiling()
{
    // 融合算子直接复用 L1 规划，按当前平台的默认策略计算。
    return CalL1TilingImpl(BuildTilingPolicy(TilingEntry::SHARED));
}

ge::graphStatus GroupedQmmBasicApiTiling::CalL1TilingImpl(const GmmTilingPolicy& policy)
{
    InitCommonL1TilingFields();
    // Empty reductions need no L1 payload. Kernels handle the result: GMM writes
    // zero while inplace-add preserves yRef. Keep zero baseK out of depth sizing.
    if (inputParams_.kSize == 0) {
        return ge::GRAPH_SUCCESS;
    }
    uint64_t leftL1Size = 0;
    OP_CHECK_IF(CalcLeftL1Size(leftL1Size) != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "CalcLeftL1Size failed"), return ge::GRAPH_FAILED);
    return CalL1Depth(leftL1Size, policy);
}

ge::graphStatus GroupedQmmBasicApiTiling::CalL1Depth(uint64_t leftL1Size, const GmmTilingPolicy& policy)
{
    uint64_t baseASize = GetSizeWithDataType(basicTiling_.baseM * basicTiling_.baseK, inputParams_.aDtype);
    uint64_t baseBSize = GetSizeWithDataType(basicTiling_.baseN * basicTiling_.baseK, inputParams_.bDtype);

    uint64_t baseScaleASize = 0;
    uint64_t baseScaleBSize = 0;
    if (IsMxScaleMode()) {
        CalcAlignedMxBaseScaleSize(baseScaleASize, baseScaleBSize);
    }
    uint64_t baseL1Size = baseASize + baseBSize + baseScaleASize + baseScaleBSize;
    OP_CHECK_IF(leftL1Size < baseL1Size,
                OP_LOGE(context_->GetNodeName(), "L1 space overflow. available=%lu bytes, required=%lu bytes",
                        leftL1Size, baseL1Size),
                return ge::GRAPH_FAILED);
    uint64_t depthInit = GetDepthA1B1(leftL1Size, baseL1Size, 1UL); // 求A+B和的平均depth
    // 根据一条指令带宽要求的数据量求取A,B各自的depth
    basicTiling_.depthA1 = GetDepthWithHighBW(std::min(inputParams_.mSize, basicTiling_.baseM));
    basicTiling_.depthB1 = GetDepthWithHighBW(std::min(inputParams_.nSize, basicTiling_.baseN));
    // 如果按照满足带宽的L1数据量超过了L1Size，进行下调整到平均depth;适配mx低阶api scaleKAL1=scaleKBL1的约束
    if (basicTiling_.depthA1 * baseASize + basicTiling_.depthB1 * baseBSize +
            std::max(basicTiling_.depthA1, basicTiling_.depthB1) * (baseScaleASize + baseScaleBSize) >
        leftL1Size) {
        basicTiling_.depthA1 = depthInit;
        basicTiling_.depthB1 = depthInit;
    }
    // 仅对支持三缓冲的 NZ 路径搜索替代深度。其余路径按原深度修正非对齐搬运，再确定 stepK 和 scale 窗口。
    if (!policy.allowThreeBuffer || inputParams_.bFormat != ge::FORMAT_FRACTAL_NZ) {
        ModifyDepthForUnalign(leftL1Size, baseASize, baseBSize, baseScaleASize + baseScaleBSize);
        return FinalizeStepAndScale();
    }

    const uint64_t initialDepthA1 = basicTiling_.depthA1;
    const uint64_t initialDepthB1 = basicTiling_.depthB1;

    // 先使用初始 stepK 判断是否可以开启3-buffer。初始值不满足时，搜索 depthA1 和 depthB1 的缩小组合
    OP_CHECK_IF(FinalizeStepAndScale() != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "Finalize initial stepK and scale factor failed"),
                return ge::GRAPH_FAILED);
    if (!CanEnableThreeL1Buffer()) {
        L1SearchResult result;
        if (SearchReducedThreeBufferTiling(initialDepthA1, initialDepthB1, baseASize, baseBSize, result)) {
            ApplyThreeBufferSearchResult(result);
            return ge::GRAPH_SUCCESS;
        }
        basicTiling_.depthA1 = initialDepthA1;
        basicTiling_.depthB1 = initialDepthB1;
        ModifyDepthForUnalign(leftL1Size, baseASize, baseBSize, baseScaleASize + baseScaleBSize);
        return FinalizeStepAndScale();
    }

    basicTiling_.depthA1 = initialDepthA1;
    basicTiling_.depthB1 = initialDepthB1;
    ModifyDepthForUnalign(leftL1Size, baseASize, baseBSize, baseScaleASize + baseScaleBSize);
    const uint64_t maxDepthA1 = std::max(basicTiling_.depthA1, initialDepthA1);
    const uint64_t maxDepthB1 = std::max(basicTiling_.depthB1, initialDepthB1);
    L1SearchResult result;
    SearchExpandedThreeBufferTiling(initialDepthA1, initialDepthB1, maxDepthA1, maxDepthB1, baseASize, baseBSize,
                                    result);
    ApplyThreeBufferSearchResult(result);
    return ge::GRAPH_SUCCESS;
}

bool GroupedQmmBasicApiTiling::CanEnableThreeL1Buffer() const
{
    if (!IsMicroScaling() || inputParams_.transA) {
        return false;
    }

    const uint64_t kAL1 = basicTiling_.stepKa * basicTiling_.baseK;
    const uint64_t kBL1 = basicTiling_.stepKb * basicTiling_.baseK;
    const uint64_t scaleKL1 = GetScaleKL1();
    if (kAL1 == 0UL || kBL1 == 0UL || scaleKL1 == 0UL) {
        return false;
    }

    const uint64_t aL1Size =
        GetSizeWithDataType(basicTiling_.baseM * CeilAlign(kAL1, MX_GROUP_SIZE), inputParams_.aDtype);
    const uint64_t bL1Size =
        GetSizeWithDataType(basicTiling_.baseN * CeilAlign(kBL1, MX_GROUP_SIZE), inputParams_.bDtype);
    const uint64_t scaleKSize = CeilDiv(scaleKL1, MXFP_BASEK_FACTOR) * MXFP_MULTI_BASE_SIZE;
    const uint64_t scaleAL1Size = GetSizeWithDataType(basicTiling_.baseM * scaleKSize, inputParams_.perTokenScaleDtype);
    const uint64_t scaleBL1Size = GetSizeWithDataType(basicTiling_.baseN * scaleKSize, inputParams_.scaleDtype);
    const uint64_t biasL1Size =
        inputParams_.hasBias ? basicTiling_.baseN * ge::GetSizeByDataType(inputParams_.biasDtype) : 0UL;

    const uint64_t commonL1Size = aL1Size + bL1Size + scaleAL1Size + scaleBL1Size + biasL1Size;
    const uint64_t halfL1Size = aicoreParams_.l1Size / NUM_HALF;
    return commonL1Size + aL1Size <= halfL1Size && commonL1Size + bL1Size <= halfL1Size;
}

bool GroupedQmmBasicApiTiling::SearchReducedThreeBufferTiling(uint64_t initialDepthA1, uint64_t initialDepthB1,
                                                              uint64_t baseASize, uint64_t baseBSize,
                                                              L1SearchResult& result)
{
    if (!IsMicroScaling() || inputParams_.transA) {
        return false;
    }

    uint64_t candidateDepthA1 = initialDepthA1;
    while (true) {
        uint64_t candidateDepthB1 = initialDepthB1;
        while (true) {
            TryUpdateThreeBufferCandidate(candidateDepthA1, candidateDepthB1, baseASize, baseBSize, true, result);
            if (candidateDepthB1 <= DB_SIZE) {
                break;
            }
            candidateDepthB1 = std::max(candidateDepthB1 / POWER_OF_TWO, static_cast<uint64_t>(DB_SIZE));
        }

        if (candidateDepthA1 <= DB_SIZE) {
            break;
        }
        candidateDepthA1 = std::max(candidateDepthA1 / POWER_OF_TWO, static_cast<uint64_t>(DB_SIZE));
    }

    return result.found;
}

void GroupedQmmBasicApiTiling::SearchExpandedThreeBufferTiling(uint64_t initialDepthA1, uint64_t initialDepthB1,
                                                               uint64_t maxDepthA1, uint64_t maxDepthB1,
                                                               uint64_t baseASize, uint64_t baseBSize,
                                                               L1SearchResult& result)
{
    uint64_t candidateDepthA1 = initialDepthA1;
    while (true) {
        uint64_t candidateDepthB1 = initialDepthB1;
        while (true) {
            TryUpdateThreeBufferCandidate(candidateDepthA1, candidateDepthB1, baseASize, baseBSize, false, result);
            if (candidateDepthB1 >= maxDepthB1) {
                break;
            }
            candidateDepthB1 = std::min(candidateDepthB1 * POWER_OF_TWO, maxDepthB1);
        }

        if (candidateDepthA1 >= maxDepthA1) {
            break;
        }
        candidateDepthA1 = std::min(candidateDepthA1 * POWER_OF_TWO, maxDepthA1);
    }
}

void GroupedQmmBasicApiTiling::TryUpdateThreeBufferCandidate(uint64_t candidateDepthA1, uint64_t candidateDepthB1,
                                                             uint64_t baseASize, uint64_t baseBSize,
                                                             bool requireMinLoadSize, L1SearchResult& result)
{
    basicTiling_.depthA1 = candidateDepthA1;
    basicTiling_.depthB1 = candidateDepthB1;
    if (FinalizeStepAndScale() != ge::GRAPH_SUCCESS) {
        return;
    }
    if (!CanEnableThreeL1Buffer()) {
        return;
    }

    const uint64_t aPayload = basicTiling_.stepKa * baseASize;
    const uint64_t bPayload = basicTiling_.stepKb * baseBSize;
    // 缩小 depth 以开启 3-buffer 时，避免过小的单次 GM->L1 搬运导致带宽下降。
    if (requireMinLoadSize && (aPayload < THREE_BUFFER_MIN_LOAD_SIZE || bPayload < THREE_BUFFER_MIN_LOAD_SIZE)) {
        return;
    }
    const uint64_t highBwPayload = std::min(aPayload, static_cast<uint64_t>(MTE2_MIN_LOAD_SIZE_V120)) +
                                   std::min(bPayload, static_cast<uint64_t>(MTE2_MIN_LOAD_SIZE_V120));
    const uint64_t totalPayload = aPayload + bPayload;
    if (!IsBetterThreeBufferCandidate(highBwPayload, totalPayload, result)) {
        return;
    }

    result.depthA1 = basicTiling_.depthA1;
    result.depthB1 = basicTiling_.depthB1;
    result.stepKa = basicTiling_.stepKa;
    result.stepKb = basicTiling_.stepKb;
    result.scaleFactorA = basicTiling_.scaleFactorA;
    result.scaleFactorB = basicTiling_.scaleFactorB;
    result.highBwPayload = highBwPayload;
    result.totalPayload = totalPayload;
    result.found = true;
}

bool GroupedQmmBasicApiTiling::IsBetterThreeBufferCandidate(uint64_t highBwPayload, uint64_t totalPayload,
                                                            const L1SearchResult& result) const
{
    return !result.found || highBwPayload > result.highBwPayload ||
           (highBwPayload == result.highBwPayload && totalPayload > result.totalPayload);
}

void GroupedQmmBasicApiTiling::ApplyThreeBufferSearchResult(const L1SearchResult& result)
{
    basicTiling_.depthA1 = result.depthA1;
    basicTiling_.depthB1 = result.depthB1;
    basicTiling_.stepKa = result.stepKa;
    basicTiling_.stepKb = result.stepKb;
    basicTiling_.scaleFactorA = result.scaleFactorA;
    basicTiling_.scaleFactorB = result.scaleFactorB;
}

ge::graphStatus GroupedQmmBasicApiTiling::FinalizeStepAndScale()
{
    CalStepKs();
    if (IsMxScaleMode()) {
        return CalScaleFactors();
    }
    return ge::GRAPH_SUCCESS;
}

uint64_t GroupedQmmBasicApiTiling::GetDepthWithHighBW(uint64_t mnL1) const
{
    // 只需要满足读GM数据大于64KB即可获得较高的带宽，不一定要把L1用满，同时减少MTE2头开销
    uint64_t baseKSize = GetSizeWithDataType(basicTiling_.baseK, inputParams_.aDtype);
    uint64_t depth =
        CeilAlign(CeilDiv(MTE2_MIN_LOAD_SIZE_V120, mnL1), static_cast<uint64_t>(GmmConstant::BASIC_BLOCK_SIZE_256)) /
        baseKSize * DB_SIZE;
    uint64_t pow2Depth = POWER_OF_TWO;
    while (pow2Depth < depth) {
        pow2Depth *= POWER_OF_TWO;
    }
    // 对齐2次幂或者实际最大depth大小
    return std::min(pow2Depth, CeilDiv(inputParams_.kSize, basicTiling_.baseK) * DB_SIZE);
}

void GroupedQmmBasicApiTiling::ModifyDepthForUnalign(uint64_t leftL1Size, uint64_t baseASize, uint64_t baseBSize,
                                                     uint64_t baseScaleABSize)
{
    // 只调整K轴非对齐场景
    if (inputParams_.kSize % GmmConstant::BASIC_BLOCK_SIZE_128 == 0) {
        return;
    }
    // m，n在内轴且ND时，修改stepk无法改变ND2NZ小包数量
    if (inputParams_.transA && (!inputParams_.transB || inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ)) {
        return;
    }
    if (!inputParams_.transA) {
        if (basicTiling_.depthA1 <= basicTiling_.depthB1) {
            uint64_t leftASize = leftL1Size - basicTiling_.depthB1 * baseBSize - basicTiling_.depthB1 * baseScaleABSize;
            while (basicTiling_.depthA1 * POWER_OF_TWO * baseASize <= leftASize) {
                basicTiling_.depthA1 *= POWER_OF_TWO;
            }
            if (basicTiling_.depthA1 * baseASize + basicTiling_.depthB1 * baseBSize +
                    std::max(basicTiling_.depthA1, basicTiling_.depthB1) * baseScaleABSize >
                leftL1Size) {
                basicTiling_.depthA1 = basicTiling_.depthB1;
            }
        } else if (inputParams_.transB && inputParams_.bFormat == ge::FORMAT_ND) {
            uint64_t leftBSize = leftL1Size - basicTiling_.depthA1 * baseASize - basicTiling_.depthA1 * baseScaleABSize;
            while (basicTiling_.depthB1 * POWER_OF_TWO * baseBSize <= leftBSize) {
                basicTiling_.depthB1 *= POWER_OF_TWO;
            }
            if (basicTiling_.depthA1 * baseASize + basicTiling_.depthB1 * baseBSize +
                    std::max(basicTiling_.depthA1, basicTiling_.depthB1) * baseScaleABSize >
                leftL1Size) {
                basicTiling_.depthB1 = basicTiling_.depthA1;
            }
        }
    } else { // transA = true, transB = true, 仅考虑B depth
        while ((basicTiling_.depthA1 * baseASize -
                std::max(basicTiling_.depthA1, basicTiling_.depthB1 * POWER_OF_TWO) * baseScaleABSize) < leftL1Size) {
            basicTiling_.depthB1 *= POWER_OF_TWO;
        }
    }
}

ge::graphStatus GroupedQmmBasicApiTiling::CalScaleFactors()
{
    uint64_t baseASize = GetSizeWithDataType(basicTiling_.baseM * basicTiling_.baseK, inputParams_.aDtype);
    uint64_t baseBSize = GetSizeWithDataType(basicTiling_.baseN * basicTiling_.baseK, inputParams_.bDtype);
    uint64_t scaleGroupSize = inputParams_.bQuantMode == optiling::QuantMode::HIF4_PERGROUP_MODE ?
                                  GmmConstant::HIF4_BASEK_FACTOR :
                                  GmmConstant::MX_GROUP_SIZE;
    uint64_t baseScaleASize = GetSizeWithDataType(CeilDiv(basicTiling_.baseK, scaleGroupSize) * basicTiling_.baseM,
                                                  inputParams_.perTokenScaleDtype);
    uint64_t baseScaleBSize =
        GetSizeWithDataType(CeilDiv(basicTiling_.baseK, scaleGroupSize) * basicTiling_.baseN, inputParams_.scaleDtype);
    uint64_t biasDtypeSize = ge::GetSizeByDataType(inputParams_.biasDtype);
    uint64_t baseBiasSize = inputParams_.hasBias ? basicTiling_.baseN * biasDtypeSize : 0;
    uint64_t leftL1Size =
        aicoreParams_.l1Size - (basicTiling_.depthA1 * baseASize + basicTiling_.depthB1 * baseBSize + baseBiasSize);
    uint32_t scaleInit = static_cast<uint32_t>(
        leftL1Size / (std::max(basicTiling_.depthA1, basicTiling_.depthB1) * (baseScaleASize + baseScaleBSize)));
    OP_CHECK_IF(
        scaleInit == 0,
        OP_LOGE(
            context_->GetNodeName(),
            "When m(%lu)/n(%lu)/k(%lu)/groupNum(%lu) in mx or hif4 quant mode, scaleFactor should not be equal to 0.",
            inputParams_.mSize, inputParams_.nSize, inputParams_.kSize, inputParams_.groupNum),
        return ge::GRAPH_FAILED);
    // 计算scaleFactorA, scaleFactorB
    // 来自K轴的约束
    uint32_t scaleFactorAMax =
        std::min(static_cast<uint32_t>(MTE2_MIN_LOAD_SIZE_V120 / baseScaleASize), SCALER_FACTOR_MAX);
    uint32_t scaleFactorBMax =
        std::min(static_cast<uint32_t>(MTE2_MIN_LOAD_SIZE_V120 / baseScaleBSize), SCALER_FACTOR_MAX);
    uint32_t scaleFactorA =
        static_cast<uint32_t>(CeilDiv(inputParams_.kSize, basicTiling_.stepKa * basicTiling_.baseK));
    uint32_t scaleFactorB =
        static_cast<uint32_t>(CeilDiv(inputParams_.kSize, basicTiling_.stepKb * basicTiling_.baseK));
    basicTiling_.scaleFactorA = std::max(SCALER_FACTOR_MIN, scaleFactorA);
    basicTiling_.scaleFactorB = std::max(SCALER_FACTOR_MIN, scaleFactorB);
    basicTiling_.scaleFactorA = std::min(scaleFactorAMax, basicTiling_.scaleFactorA);
    basicTiling_.scaleFactorB = std::min(scaleFactorBMax, basicTiling_.scaleFactorB);

    // 来自L1 size 的约束
    if (basicTiling_.scaleFactorA > scaleInit && basicTiling_.scaleFactorB > scaleInit) { // 非scalek全载，ka/kb倍数
        if (basicTiling_.depthA1 >= basicTiling_.depthB1) {
            basicTiling_.scaleFactorA = scaleInit;
            basicTiling_.scaleFactorB = scaleInit * basicTiling_.depthA1 / basicTiling_.depthB1;
        } else {
            basicTiling_.scaleFactorA = scaleInit * basicTiling_.depthB1 / basicTiling_.depthA1;
            basicTiling_.scaleFactorB = scaleInit;
        }
    }
    return ge::GRAPH_SUCCESS;
}

// S4S4 for ARCH35
using namespace GroupedMatmul;

namespace {
constexpr uint32_t DB_SIZE = 2U;
constexpr uint64_t CUBE_BLOCK = 16UL;
constexpr uint64_t INT8_NZ_C0 = 32UL;
constexpr uint32_t DATA_SIZE_L0C = 4U;
constexpr uint64_t GMM_MAX_GROUP_LIST_SIZE = 1024UL;
constexpr size_t LAST_FIRST_DIM_INDEX = 1U;
constexpr size_t LAST_SECOND_DIM_INDEX = 2U;
constexpr float EFFECTIVE_TASK_RATIO = 0.95f;

inline uint64_t CeilDiv(uint64_t a, uint64_t b)
{
    return (a + b - 1UL) / b;
}
inline uint64_t CeilAlign(uint64_t a, uint64_t b)
{
    return CeilDiv(a, b) * b;
}
inline uint64_t GetSizeWithDataType(uint64_t shapeSize, ge::DataType dtype)
{
    return shapeSize * static_cast<uint64_t>(ge::GetSizeByDataType(dtype));
}
// AlignUp in grouped_matmul_tiling.cpp is `static inline` (internal linkage), invisible here; mirror it locally.
template <typename T>
static inline auto AlignUp(T num1, T num2) -> T
{
    if (num2 == 0) {
        return 0;
    }
    if (num1 < 0) {
        return -(-num1 / num2) * num2;
    }
    return (num1 + num2 - 1) / num2 * num2;
}
} // namespace

GroupedS4S4IntQuantTiling::GroupedS4S4IntQuantTiling(gert::TilingContext* context)
    : GroupedQmmBasicApiTiling(context)
{}

void GroupedS4S4IntQuantTiling::Reset()
{
    s4s4Tiling_ = S4S4BasicTiling{};
    int8WeightWs_ = 0UL;
    int8XWs_ = 0UL;
    mmOutWs_ = 0UL;
    perTokenScaleFillWs_ = 0UL;
    weightNzC032_ = false;
}

bool GroupedS4S4IntQuantTiling::IsCapable()
{
    return inputParams_.aDtype == ge::DT_INT4 && inputParams_.bDtype == ge::DT_INT4;
}

ge::graphStatus GroupedS4S4IntQuantTiling::GetPlatformInfo()
{
    OP_CHECK_IF(GroupedQmmBasicApiTiling::GetPlatformInfo() != ge::GRAPH_SUCCESS,
                OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "S4S4 base GetPlatformInfo failed."),
                return ge::GRAPH_FAILED);
    auto compileInfoPtr = context_->GetCompileInfo<GMMCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfoPtr);
    // AiCoreParams (TilingBaseClass) has no aivNum field; read aivNum from compileInfo directly.
    uint32_t aivNum = compileInfoPtr->aivNum;
    OP_CHECK_IF(aicoreParams_.aicNum == 0 || aivNum != S4S4_AIV_PER_AIC * aicoreParams_.aicNum,
                OP_LOGE(context_->GetNodeName(), "S4S4 mix-core needs aic:aiv=1:2, got aic=%lu aiv=%u",
                        aicoreParams_.aicNum, aivNum),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(aicoreParams_.ubSize == 0,
                OP_LOGE(context_->GetNodeName(), "UB capacity must be positive, but is 0 bytes."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedS4S4IntQuantTiling::GetShapeAttrsInfo()
{
    if (context_ == nullptr) {
        OP_LOGE("GroupedS4S4IntQuantTiling", "context_ is nullptr.");
        return ge::GRAPH_FAILED;
    }
    auto xDesc = context_->GetDynamicInputDesc(X_INDEX, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    inputParams_.aDtype = xDesc->GetDataType();
    auto wDesc = context_->GetDynamicInputDesc(WEIGHT_INDEX, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, wDesc);
    inputParams_.bDtype = wDesc->GetDataType();
    auto yDesc = context_->GetOutputDesc(Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yDesc);
    inputParams_.cDtype = yDesc->GetDataType();
    auto scaleDesc = context_->GetDynamicInputDesc(SCALE_INDEX, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, scaleDesc);
    inputParams_.scaleDtype = scaleDesc->GetDataType();
    auto perTokenScaleDesc = context_->GetOptionalInputDesc(PER_TOKEN_SCALE_INDEX);
    inputParams_.aQuantMode = (perTokenScaleDesc != nullptr) ? QuantMode::PERTOKEN_MODE : QuantMode::DEFAULT;
    if (inputParams_.aQuantMode == QuantMode::PERTOKEN_MODE) {
        inputParams_.perTokenScaleDtype = perTokenScaleDesc->GetDataType();
    }
    inputParams_.bFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(wDesc->GetStorageFormat()));
    auto attrs = context_->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGE(context_->GetNodeName(), "S4S4: attrs is nullptr.");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(attrs->GetAttrNum() < ATTR_INDEX_ACT_TYPE + 1,
                OP_LOGE(context_->GetNodeName(), "S4S4: attr num < %lu, got %zu.", ATTR_INDEX_ACT_TYPE + 1,
                        attrs->GetAttrNum()),
                return ge::GRAPH_FAILED);
    const bool* transposeWeightPtr = attrs->GetAttrPointer<bool>(ATTR_INDEX_TRANS_W);
    const bool* transposeXPtr = attrs->GetAttrPointer<bool>(ATTR_INDEX_TRANS_X);
    const int64_t* groupTypePtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_GROUPTYPE);
    const int64_t* groupListTypePtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_GROUP_LIST_TYPE);
    const int64_t* actTypePtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_ACT_TYPE);
    inputParams_.transB = (transposeWeightPtr != nullptr) && *transposeWeightPtr;
    inputParams_.transA = (transposeXPtr != nullptr) && *transposeXPtr;
    inputParams_.groupType = (groupTypePtr != nullptr) ? static_cast<int8_t>(*groupTypePtr) : inputParams_.groupType;
    inputParams_.groupListType =
        (groupListTypePtr != nullptr) ? static_cast<uint8_t>(*groupListTypePtr) : inputParams_.groupListType;
    int64_t actTypeVal = (actTypePtr != nullptr) ? *actTypePtr : 0L;
    OP_CHECK_IF(actTypeVal != 0L, OP_LOGE(context_->GetNodeName(), "S4S4: actType must be 0, got %ld.", actTypeVal),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(inputParams_.groupType != GroupedMatmul::SPLIT_M,
                OP_LOGE(context_->GetNodeName(), "S4S4: groupType must be 0(SPLIT_M), got %d.",
                        static_cast<int32_t>(inputParams_.groupType)),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(inputParams_.transA, OP_LOGE(context_->GetNodeName(), "S4S4: transA not supported."),
                return ge::GRAPH_FAILED);
    inputParams_.isSingleX = (context_->GetDynamicInputDesc(X_INDEX, 1) == nullptr);
    inputParams_.isSingleW = (context_->GetDynamicInputDesc(WEIGHT_INDEX, 1) == nullptr);
    inputParams_.isSingleY = (context_->GetOutputDesc(1) == nullptr);
    auto xShapePtr = context_->GetDynamicInputShape(X_INDEX, 0);
    auto wShapePtr = context_->GetDynamicInputShape(WEIGHT_INDEX, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, wShapePtr);
    const auto& weightStorageShape = wShapePtr->GetStorageShape();
    weightNzC032_ = inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ && weightStorageShape.GetDimNum() > 0U &&
                    weightStorageShape.GetDim(weightStorageShape.GetDimNum() - 1U) == INT8_NZ_C0;
    OP_CHECK_IF(!SetMKNForS4S4(xShapePtr->GetOriginShape(), wShapePtr->GetOriginShape()),
                OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "S4S4 SetMKN failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!SetGroupNumForS4S4(GROUPLIST_INDEX),
                OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "S4S4 SetGroupNum failed."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!AnalyzeS4S4(), OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "S4S4 AnalyzeS4S4 failed."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckS4S4Params(),
                OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "S4S4 CheckS4S4Params failed."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool GroupedS4S4IntQuantTiling::SetMKNForS4S4(const gert::Shape& xShape, const gert::Shape& wShape)
{
    uint32_t xDimNum = static_cast<uint32_t>(xShape.GetDimNum());
    uint32_t wDimNum = static_cast<uint32_t>(wShape.GetDimNum());
    OP_CHECK_IF(
        xDimNum < MIN_ND_DIM || wDimNum < MIN_ND_DIM,
        OP_LOGE(context_->GetNodeName(), "S4S4: x/weight dim must be >= 2, got xDim=%u wDim=%u.", xDimNum, wDimNum),
        return false);
    OP_CHECK_IF(!GroupedQmmBasicApiTiling::SetMKN(xShape, wShape),
                OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "S4S4 base SetMKN failed."), return false);
    s4s4Tiling_.m = inputParams_.mSize;
    s4s4Tiling_.n = inputParams_.nSize;
    s4s4Tiling_.k = inputParams_.kSize;
    s4s4Tiling_.groupType = inputParams_.groupType;
    s4s4Tiling_.groupListType = inputParams_.groupListType;
    return true;
}

bool GroupedS4S4IntQuantTiling::SetGroupNumForS4S4(uint32_t groupListIndex)
{
    OP_CHECK_IF(!GroupedQmmBasicApiTiling::SetGroupNum(groupListIndex),
                OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "S4S4 base SetGroupNum failed."), return false);
    s4s4Tiling_.groupNum = static_cast<uint32_t>(inputParams_.groupNum);
    return true;
}

bool GroupedS4S4IntQuantTiling::SetMKNListForS4S4()
{
    // Base's mList_/kList_/nList_ is private (inaccessible to derived).
    // Write to our own shadow arrays (mimic base GroupedQmmTiling::SetMKNList).
    if (inputParams_.groupType == GroupedMatmul::SPLIT_M) {
        mList_[0] = -1; // M 动态
        kList_[0] = static_cast<int32_t>(inputParams_.kSize);
        nList_[0] = static_cast<int32_t>(inputParams_.nSize);
    } else {
        mList_[0] = static_cast<int32_t>(inputParams_.mSize);
        kList_[0] = -1;
        nList_[0] = static_cast<int32_t>(inputParams_.nSize);
    }
    return true;
}

bool GroupedS4S4IntQuantTiling::AnalyzeS4S4()
{
    auto scaleShapePtr = context_->GetDynamicInputShape(SCALE_INDEX, 0);
    OP_CHECK_IF(scaleShapePtr == nullptr, OP_LOGE(context_->GetNodeName(), "S4S4: scale shape is nullptr."),
                return false);
    uint32_t scaleDimNum = static_cast<uint32_t>(scaleShapePtr->GetStorageShape().GetDimNum());
    if (scaleDimNum == S4S4_PER_GROUP_SCALE_DIM) {
        inputParams_.bQuantMode = QuantMode::PERGROUP_MODE;
        uint64_t g = static_cast<uint64_t>(scaleShapePtr->GetStorageShape().GetDim(1));
        OP_CHECK_IF(g == 0 || inputParams_.kSize % g != 0,
                    OP_LOGE(context_->GetNodeName(), "S4S4 pergroup: k(%lu) must be divisible by G(%lu).",
                            inputParams_.kSize, g),
                    return false);
        OP_CHECK_IF((inputParams_.kSize / g) % S4S4_QUANT_GROUP_SIZE != 0,
                    OP_LOGE(context_->GetNodeName(), "S4S4 pergroup: k/G(%lu) must be even (multiple of 2).",
                            inputParams_.kSize / g),
                    return false);
        s4s4Tiling_.quantGroupNum = static_cast<uint32_t>(g);
    } else if (scaleDimNum == S4S4_PER_CHANNEL_SCALE_DIM) {
        inputParams_.bQuantMode = QuantMode::PERCHANNEL_MODE;
        s4s4Tiling_.quantGroupNum = 1U;
    } else {
        OP_LOGE(context_->GetNodeName(), "S4S4: scale dim should be 2 or 3, got %u.", scaleDimNum);
        return false;
    }
    s4s4Tiling_.isPerTokenQuant = (inputParams_.aQuantMode == QuantMode::PERTOKEN_MODE) ? 1U : 0U;
    return true;
}

bool GroupedS4S4IntQuantTiling::CheckS4S4Params() const
{
    OP_CHECK_IF(inputParams_.aDtype != ge::DT_INT4 || inputParams_.bDtype != ge::DT_INT4,
                OP_LOGE(context_->GetNodeName(), "S4S4: x/weight must be INT4, got x=%s weight=%s.",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str()),
                return false);
    OP_CHECK_IF(inputParams_.scaleDtype != ge::DT_UINT64,
                OP_LOGE(context_->GetNodeName(), "S4S4: scale must be UINT64, got %s.",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str()),
                return false);
    OP_CHECK_IF(inputParams_.aQuantMode == QuantMode::PERTOKEN_MODE && inputParams_.perTokenScaleDtype != ge::DT_FLOAT,
                OP_LOGE(context_->GetNodeName(), "S4S4: perTokenScale must be FLOAT, got %s.",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.perTokenScaleDtype).c_str()),
                return false);
    OP_CHECK_IF(inputParams_.cDtype != ge::DT_FLOAT16 && inputParams_.cDtype != ge::DT_BF16,
                OP_LOGE(context_->GetNodeName(), "S4S4: y must be FP16/BF16, got %s.",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str()),
                return false);
    OP_CHECK_IF(inputParams_.nSize % S4S4_N_ALIGN != 0,
                OP_LOGE(context_->GetNodeName(), "S4S4: n(%lu) must be multiple of 8.", inputParams_.nSize),
                return false);
    OP_CHECK_IF(!inputParams_.isSingleX, OP_LOGE(context_->GetNodeName(), "S4S4 only supports single x."),
                return false);
    OP_CHECK_IF(!inputParams_.isSingleW, OP_LOGE(context_->GetNodeName(), "S4S4 only supports single weight."),
                return false);
    OP_CHECK_IF(!inputParams_.isSingleY, OP_LOGE(context_->GetNodeName(), "S4S4 only supports single y."),
                return false);
    return true;
}

uint32_t GroupedS4S4IntQuantTiling::FindBestSingleN() const
{
    if (s4s4Tiling_.quantGroupNum != 1U || inputParams_.groupType != GroupedMatmul::SPLIT_M) {
        return s4s4Tiling_.baseN;
    }
    if (!inputParams_.isSingleX || !inputParams_.isSingleW) {
        return s4s4Tiling_.baseN;
    }
    uint64_t totalM = s4s4Tiling_.m;
    if (totalM < static_cast<uint64_t>(s4s4Tiling_.baseM)) {
        return s4s4Tiling_.baseN;
    }
    int32_t mDim = static_cast<int32_t>(CeilDiv(totalM, static_cast<uint64_t>(s4s4Tiling_.baseM)));
    int32_t nDim = static_cast<int32_t>(CeilDiv(inputParams_.nSize, static_cast<uint64_t>(s4s4Tiling_.baseN)));
    int64_t taskNum = static_cast<int64_t>(mDim) * nDim * static_cast<int64_t>(s4s4Tiling_.groupNum);
    int64_t usedCore = static_cast<int64_t>(aicoreParams_.aicNum);
    int64_t taskNumPerCore = CeilDiv(taskNum, usedCore);
    if (taskNumPerCore <= 1) {
        return s4s4Tiling_.baseN;
    }
    for (uint32_t i = 1U; i <= static_cast<uint32_t>(usedCore); ++i) {
        uint32_t candidate = static_cast<uint32_t>(CeilDiv(inputParams_.nSize, static_cast<uint64_t>(i)));
        if (candidate % s4s4Tiling_.baseN != 0) {
            continue;
        }
        int32_t curNDim = static_cast<int32_t>(CeilDiv(inputParams_.nSize, static_cast<uint64_t>(candidate)));
        int64_t curTaskNum = static_cast<int64_t>(mDim) * curNDim * static_cast<int64_t>(s4s4Tiling_.groupNum);
        float ratio = static_cast<float>(curTaskNum) / static_cast<float>(AlignUp(curTaskNum, usedCore));
        if (ratio >= EFFECTIVE_TASK_RATIO) {
            return candidate;
        }
    }
    return s4s4Tiling_.baseN;
}

ge::graphStatus GroupedS4S4IntQuantTiling::DoOpTiling()
{
    CalBasicBlockS4S4();
    OP_CHECK_IF(CalUbDivideS4S4() != ge::GRAPH_SUCCESS,
                OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "CalUbDivideS4S4 failed."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!SetMKNListForS4S4(), OP_LOGE(context_->GetNodeName(), "SetMKNList failed."), return ge::GRAPH_FAILED);
    s4s4Tiling_.singleN = FindBestSingleN();
    return ge::GRAPH_SUCCESS;
}

void GroupedS4S4IntQuantTiling::CalBasicBlockS4S4()
{
    // The fixed tile fits the Atlas A5 L0 budgets. The kernel masks M/N tails, including M < baseM.
    s4s4Tiling_.baseM = S4S4_BASE_M_950;
    s4s4Tiling_.baseN = S4S4_BASE_N_950;
    if (inputParams_.bQuantMode == QuantMode::PERGROUP_MODE) {
        s4s4Tiling_.baseK = S4S4_BASE_K_950;
    } else {
        s4s4Tiling_.baseK = std::min(static_cast<uint32_t>(inputParams_.kSize), S4S4_BASE_K_950);
    }
    s4s4Tiling_.usedCoreNum = static_cast<uint32_t>(aicoreParams_.aicNum);
}

ge::graphStatus GroupedS4S4IntQuantTiling::CalUbDivideS4S4()
{
    uint32_t ubSize = static_cast<uint32_t>(aicoreParams_.ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context_->GetNodeName(), "UB capacity must be positive, but is 0 bytes."),
                return ge::GRAPH_FAILED);

    uint32_t alignBaseN = AlignUp(s4s4Tiling_.baseN, S4S4_N_ALIGN);
    uint32_t ubCalSize = S4S4_VEC_BASE_M_950 * alignBaseN;
    s4s4Tiling_.ubCalSize = ubCalSize;

    uint32_t epilogueBytes = S4S4_EPILOGUE_UB_COEFF * ubCalSize + S4S4_PER_TOKEN_QUEUE_BYTES_PER_M * s4s4Tiling_.baseM;
    OP_CHECK_IF(epilogueBytes >= ubSize,
                OP_LOGE(context_->GetNodeName(),
                        "S4S4 epilogue requires %lu bytes, which must be less than the UB capacity of %lu bytes.",
                        static_cast<unsigned long>(epilogueBytes), static_cast<unsigned long>(ubSize)),
                return ge::GRAPH_FAILED);

    // ubRestBytes 给 prologue（32B 对齐）
    uint32_t ubRestBytes = ubSize - epilogueBytes;                       // 154624
    ubRestBytes = ubRestBytes / UB_BLOCK_UNIT_SIZE * UB_BLOCK_UNIT_SIZE; // 154592（32B 对齐）
    OP_CHECK_IF(ubRestBytes < PROLOGUE_MIN_BYTES_950,
                OP_LOGE(context_->GetNodeName(),
                        "S4S4 UB not enough for prologue: ubRestBytes=%u < %u. Consider smaller baseN.", ubRestBytes,
                        PROLOGUE_MIN_BYTES_950),
                return ge::GRAPH_FAILED);
    s4s4Tiling_.ubRestBytes = ubRestBytes;
    return ge::GRAPH_SUCCESS;
}

void GroupedS4S4IntQuantTiling::InitS4S4CommonL1TilingFields()
{
    s4s4Tiling_.stepM = 1UL;
    s4s4Tiling_.stepN = 1UL;
    s4s4Tiling_.singleCoreM = std::min(inputParams_.mSize, static_cast<uint64_t>(s4s4Tiling_.baseM));
    s4s4Tiling_.singleCoreN = std::min(inputParams_.nSize, static_cast<uint64_t>(s4s4Tiling_.baseN));
    s4s4Tiling_.singleCoreK = inputParams_.kSize;
    s4s4Tiling_.iterateOrder = 0U;
    s4s4Tiling_.dbL0c = (static_cast<uint64_t>(s4s4Tiling_.baseM) * s4s4Tiling_.baseN * DATA_SIZE_L0C * DB_SIZE <=
                         aicoreParams_.l0cSize) ?
                            DB_SIZE :
                            1U;
}

ge::graphStatus GroupedS4S4IntQuantTiling::CalcS4S4LeftL1Size(uint64_t& leftL1Size) const
{
    leftL1Size = aicoreParams_.l1Size;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedS4S4IntQuantTiling::CalL1Tiling()
{
    InitS4S4CommonL1TilingFields();
    if (inputParams_.kSize == 0UL) {
        return ge::GRAPH_SUCCESS;
    }
    uint64_t leftL1Size = 0UL;
    OP_CHECK_IF(CalcS4S4LeftL1Size(leftL1Size) != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "CalcS4S4LeftL1Size failed."), return ge::GRAPH_FAILED);
    return CalL1Depth(leftL1Size);
}

ge::graphStatus GroupedS4S4IntQuantTiling::CalL1Depth(uint64_t leftL1Size)
{
    // Validate the double-buffered L0 footprint before deriving the L1 depth.
    OP_CHECK_IF(static_cast<uint64_t>(s4s4Tiling_.baseM) * s4s4Tiling_.baseK * DB_SIZE > aicoreParams_.l0aSize,
                OP_LOGE(context_->GetNodeName(), "S4S4 L0A overflow: required=%lu bytes, capacity=%lu bytes.",
                        static_cast<uint64_t>(s4s4Tiling_.baseM) * s4s4Tiling_.baseK * DB_SIZE, aicoreParams_.l0aSize),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(static_cast<uint64_t>(s4s4Tiling_.baseN) * s4s4Tiling_.baseK * DB_SIZE > aicoreParams_.l0bSize,
                OP_LOGE(context_->GetNodeName(), "S4S4 L0B overflow: required=%lu bytes, capacity=%lu bytes.",
                        static_cast<uint64_t>(s4s4Tiling_.baseN) * s4s4Tiling_.baseK * DB_SIZE, aicoreParams_.l0bSize),
                return ge::GRAPH_FAILED);

    // Each half of L1 stores one aligned A/B/scale stage. kAL1 and kBL1 are the K-element counts of one stage.
    constexpr uint64_t INT8_C0 = 32UL;
    constexpr uint64_t DATA_BLOCK_BYTES = 32UL;
    constexpr uint64_t L1_BUFFER_NUM = DB_SIZE;
    constexpr uint64_t elemBytes = 1UL;
    constexpr uint64_t scaleElemBytes = sizeof(uint64_t);
    auto AlignUpL = [](uint64_t v, uint64_t a) -> uint64_t { return (v + a - 1UL) / a * a; };
    auto GetAL1Bytes = [this, &AlignUpL](uint64_t kAL1) -> uint64_t {
        return AlignUpL(s4s4Tiling_.baseM, CUBE_BLOCK) * AlignUpL(kAL1, INT8_C0) * elemBytes;
    };
    auto GetBL1Bytes = [this, &AlignUpL](uint64_t kBL1) -> uint64_t {
        return AlignUpL(kBL1, INT8_C0) * AlignUpL(s4s4Tiling_.baseN, CUBE_BLOCK) * elemBytes;
    };
    auto GetScaleL1Bytes = [this, &AlignUpL]() -> uint64_t {
        return AlignUpL(s4s4Tiling_.baseN * scaleElemBytes, DATA_BLOCK_BYTES);
    };
    auto GetL1StageBytes = [this, &AlignUpL, &GetAL1Bytes, &GetBL1Bytes, &GetScaleL1Bytes](uint64_t kAL1,
                                                                                           uint64_t kBL1) -> uint64_t {
        return AlignUpL(GetAL1Bytes(kAL1), DATA_BLOCK_BYTES) + AlignUpL(GetBL1Bytes(kBL1), DATA_BLOCK_BYTES) +
               GetScaleL1Bytes();
    };

    const uint64_t halfL1 = leftL1Size / L1_BUFFER_NUM;
    const uint64_t baseAPhys = GetAL1Bytes(s4s4Tiling_.baseK);
    const uint64_t baseBPhys = GetBL1Bytes(s4s4Tiling_.baseK);
    auto floorEven = [](uint64_t v) -> uint64_t {
        return v / static_cast<uint64_t>(DB_SIZE) * static_cast<uint64_t>(DB_SIZE);
    };
    uint64_t depthA1 = floorEven(halfL1 / baseAPhys);
    uint64_t depthB1 = floorEven(halfL1 / baseBPhys);
    while (depthA1 >= DB_SIZE && depthB1 >= DB_SIZE) {
        uint64_t stepKa = depthA1 / DB_SIZE;
        uint64_t stepKb = depthB1 / DB_SIZE;
        if (GetL1StageBytes(stepKa * s4s4Tiling_.baseK, stepKb * s4s4Tiling_.baseK) <= halfL1) {
            break;
        }
        if (baseAPhys * depthA1 >= baseBPhys * depthB1) {
            depthA1 -= DB_SIZE;
        } else {
            depthB1 -= DB_SIZE;
        }
    }
    OP_CHECK_IF(depthA1 < DB_SIZE || depthB1 < DB_SIZE,
                OP_LOGE(context_->GetNodeName(),
                        "S4S4 L1 overflow: cannot fit one fixed-tile stage. baseM=%u baseN=%u baseK=%u halfL1=%lu "
                        "bytes. depthA1=%lu and depthB1=%lu must each be at least %lu.",
                        s4s4Tiling_.baseM, s4s4Tiling_.baseN, s4s4Tiling_.baseK, halfL1, depthA1, depthB1,
                        static_cast<unsigned long>(DB_SIZE)),
                return ge::GRAPH_FAILED);
    s4s4Tiling_.depthA1 = depthA1;
    s4s4Tiling_.depthB1 = depthB1;
    s4s4Tiling_.stepKa = depthA1 / DB_SIZE;
    s4s4Tiling_.stepKb = depthB1 / DB_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedS4S4IntQuantTiling::DoLibApiTiling()
{
    OP_CHECK_IF(CalL1Tiling() != ge::GRAPH_SUCCESS, OP_LOGE(context_->GetNodeName(), "CalL1Tiling failed."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedS4S4IntQuantTiling::CalWorkspaceS4S4()
{
    // int4->int8 预转换：weight 与 x 均落 workspace（体积翻倍 int4 0.5B -> int8 1B）
    // NZ INT4 uses C0=64, while the expanded INT8 NZ workspace uses C0=32.
    // Therefore its physical [K,N] size must include K/16 and N/32 padding;
    // using logical K*N makes the following X workspace overlap the weight tail.
    const bool weightIsNz = inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ;
    const uint64_t weightK = weightIsNz ? CeilAlign(s4s4Tiling_.k, CUBE_BLOCK) : s4s4Tiling_.k;
    const uint64_t weightN = weightIsNz ? CeilAlign(s4s4Tiling_.n, INT8_NZ_C0) : s4s4Tiling_.n;
    int8WeightWs_ = static_cast<uint64_t>(s4s4Tiling_.groupNum) * weightK * weightN * sizeof(int8_t);
    int8XWs_ = static_cast<uint64_t>(s4s4Tiling_.m) * s4s4Tiling_.k * sizeof(int8_t); // m=totalM (single x)
    mmOutWs_ = static_cast<uint64_t>(S4S4_MMOUT_PIPELINE) * s4s4Tiling_.baseM * s4s4Tiling_.baseN *
               s4s4Tiling_.usedCoreNum * sizeof(uint16_t);
    // F3: perTokenScale 可选兜底。isPerTokenQuant=0 (无 perTokenScale 输入) 时构造全 1 段 (totalM·float),
    //     epilogue 正常 mul (乘 1 等价跳过), 保持 S8S4 epilogue 逐字同步不改。
    perTokenScaleFillWs_ =
        (s4s4Tiling_.isPerTokenQuant == 0U) ? static_cast<uint64_t>(s4s4Tiling_.m) * sizeof(float) : 0UL;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedS4S4IntQuantTiling::GetWorkspaceSize()
{
    OP_CHECK_IF(CalWorkspaceS4S4() != ge::GRAPH_SUCCESS,
                OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "CalWorkspaceS4S4 failed."),
                return ge::GRAPH_FAILED);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    // 布局: [sys 16MB][int8WeightWs][int8XWs][mmOutWs][perTokenScaleFillWs?]  (?=isPerTokenQuant=0)
    workspaces[0] = SYS_WORKSPACE_SIZE + int8WeightWs_ + int8XWs_ + mmOutWs_ + perTokenScaleFillWs_;
    OP_LOGI(context_->GetNodeName(),
            "S4S4 workspace (bytes): int8Weight=%lu int8X=%lu mmOut=%lu perTokenFill=%lu total=%lu", int8WeightWs_,
            int8XWs_, mmOutWs_, perTokenScaleFillWs_, workspaces[0]);
    return ge::GRAPH_SUCCESS;
}

uint64_t GroupedS4S4IntQuantTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(static_cast<uint64_t>(inputParams_.transB ? 1 : 0), 0UL, S4S4_KERNEL_TYPE_MIX);
}

void GroupedS4S4IntQuantTiling::SetS4S4Params()
{
    using namespace GroupedMatmulTilingData;
    auto& p = tilingData_.gmmS4S4Params;
    p.m = static_cast<uint32_t>(s4s4Tiling_.m);
    p.n = static_cast<uint32_t>(s4s4Tiling_.n);
    p.k = static_cast<uint32_t>(s4s4Tiling_.k);
    p.groupNum = s4s4Tiling_.groupNum;
    p.coreNum = s4s4Tiling_.usedCoreNum;
    p.baseM = s4s4Tiling_.baseM;
    p.baseN = s4s4Tiling_.baseN;
    p.baseK = s4s4Tiling_.baseK;
    p.ubCalSize = s4s4Tiling_.ubCalSize;
    p.ubRestBytes = s4s4Tiling_.ubRestBytes;
    p.quantGroupNum = s4s4Tiling_.quantGroupNum;
    p.singleN = s4s4Tiling_.singleN;
    p.isPerTokenQuant = s4s4Tiling_.isPerTokenQuant;
    p.isS4S4Optimize = s4s4Tiling_.isS4S4Optimize;
    p.groupType = s4s4Tiling_.groupType;
    p.groupListType = s4s4Tiling_.groupListType;
    p.reserved = ((inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ) ? S4S4_WEIGHT_NZ_FLAG : 0ULL) |
                 (inputParams_.transB ? S4S4_TRANSPOSE_WEIGHT_FLAG : 0ULL) |
                 (weightNzC032_ ? S4S4_WEIGHT_NZ_C0_32_FLAG : 0ULL);
}

ge::graphStatus GroupedS4S4IntQuantTiling::SetArrayParams()
{
    errno_t retM = memcpy_s(tilingData_.gmmArray.mList, sizeof(tilingData_.gmmArray.mList), mList_, sizeof(mList_));
    OP_CHECK_IF(retM != EOK, OP_LOGE(context_->GetNodeName(), "memcpy_s mList failed, ret=%d", retM),
                return ge::GRAPH_FAILED);
    errno_t retK = memcpy_s(tilingData_.gmmArray.kList, sizeof(tilingData_.gmmArray.kList), kList_, sizeof(kList_));
    OP_CHECK_IF(retK != EOK, OP_LOGE(context_->GetNodeName(), "memcpy_s kList failed, ret=%d", retK),
                return ge::GRAPH_FAILED);
    errno_t retN = memcpy_s(tilingData_.gmmArray.nList, sizeof(tilingData_.gmmArray.nList), nList_, sizeof(nList_));
    OP_CHECK_IF(retN != EOK, OP_LOGE(context_->GetNodeName(), "memcpy_s nList failed, ret=%d", retN),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void GroupedS4S4IntQuantTiling::SetMmTilingData()
{
    // mmTilingData(TCubeTiling)
    auto& mm = tilingData_.mmTilingData;
    mm.M = inputParams_.mSize;
    mm.N = inputParams_.nSize;
    mm.Ka = inputParams_.kSize;
    mm.Kb = inputParams_.kSize;
    mm.usedCoreNum = aicoreParams_.aicNum;
    mm.baseM = s4s4Tiling_.baseM;
    mm.baseN = s4s4Tiling_.baseN;
    mm.baseK = s4s4Tiling_.baseK;
    mm.singleCoreM = s4s4Tiling_.singleCoreM;
    mm.singleCoreN = s4s4Tiling_.singleCoreN;
    mm.singleCoreK = s4s4Tiling_.singleCoreK;
    mm.depthA1 = s4s4Tiling_.depthA1;
    mm.depthB1 = s4s4Tiling_.depthB1;
    mm.stepM = s4s4Tiling_.stepM;
    mm.stepN = s4s4Tiling_.stepN;
    mm.stepKa = s4s4Tiling_.stepKa;
    mm.stepKb = s4s4Tiling_.stepKb;
    mm.isBias = 0;
    mm.iterateOrder = s4s4Tiling_.iterateOrder;
    mm.dbL0A = DB_SIZE;
    mm.dbL0B = DB_SIZE;
    mm.dbL0C = s4s4Tiling_.dbL0c;
}

ge::graphStatus GroupedS4S4IntQuantTiling::PostTiling()
{
    SetS4S4Params();
    if (SetArrayParams() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    SetMmTilingData();
    auto& p = tilingData_.gmmS4S4Params;
    OP_LOGI(context_->GetNodeName(),
            "S4S4 tiling: baseM=%u baseN=%u baseK=%u ubCalSize=%u elements ubRestBytes=%u bytes quantGroupNum=%u "
            "isPerToken=%u "
            "depthA1=%lu depthB1=%lu",
            p.baseM, p.baseN, p.baseK, p.ubCalSize, p.ubRestBytes, p.quantGroupNum, p.isPerTokenQuant,
            s4s4Tiling_.depthA1, s4s4Tiling_.depthB1);
    // Int4->Int8 preprocess synchronizes all vector cores, so all participating cores must be resident.
    context_->SetScheduleMode(1);
    return SaveTilingDataToContext(tilingData_);
}

} // namespace optiling
