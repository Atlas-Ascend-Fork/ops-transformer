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
 * \file grouped_weight_quant_matmul_asw_tiling.cpp
 * \brief
 */

#include "grouped_weight_quant_matmul_asw_tiling.h"
#include <limits>
#include <string>
#include "../../../op_kernel/arch35/weight_quant_asw/weight_quant_asw_tiling_key.h"

namespace GmmTilingTool = optiling::GMMWeightQuantTilingTool;
namespace GmmConstants = optiling::GMMWeightQuantConstants;
using GmmTilingTool::AntiQuantMode;
using GmmTilingTool::GetShapeWithDataType;
using GmmTilingTool::IsA16MxFp4;
using GmmTilingTool::IsA16W8;
using GmmTilingTool::IsA16W4;
using GmmTilingTool::IsA16MxHiF4;
using GmmTilingTool::IsMxA8HiF4;
using GmmTilingTool::IsMxA8W4;
using GroupedMatmul::CeilAlign;
using GroupedMatmul::CeilDiv;

namespace optiling {
namespace {
constexpr uint64_t MX_DOUBLE_BUFFER_COUNT = 2UL;
constexpr uint8_t MX_TRIPLE_BUFFER_COUNT = 3;
constexpr uint64_t MX_STEP_K_2 = 2UL;
constexpr uint64_t MX_NARROW_N_SIZE = 2048UL;
constexpr uint64_t MX_FP4_ELEMENTS_PER_BYTE = 2UL;
// 与 grouped_matmul_asw_basic_block_config.h 中两条混合 MX 数据流的 scale 窗口保持一致。
constexpr uint64_t MX_FP4_SCALE_K_L1 = 4096UL;
constexpr uint64_t MX_HIF4_SCALE_K_L1 = 2048UL;

void RefineA16AntiquantBaseN(const GmmTilingTool::GMMWeightQuantInputInfo& input, uint64_t cores,
                             GmmTilingTool::GMMWeightQuantBasicTiling& block)
{
    // 仅调整 Arch92 单张量、沿 M 分组的转置 ND W8/W4。非转置 VF 的 N 内轴固定，保留原块宽。
    if (!input.isDav920x || !input.transWeight || input.transX || input.isWeightNz || !input.isSingleX ||
        !input.isSingleW || !input.isSingleY || input.groupType != GmmConstants::SPLIT_M || input.groupNum == 0 ||
        input.mSize == 0 || input.nSize == 0 || input.kSize == 0 || cores == 0) {
        return;
    }
    // Host 看不到实际组长，填充行和空组会使均分 M 高估并行度。按每个 M 块独立分核，
    // 将 N 除以 AIC 数后向上取整，再对齐到 16 列，保证各块起点满足 Cube 对齐要求。
    // 转置 INT4 沿 K 打包，N 与 W8 同按逻辑列计算。初选以一段 VF 的 128 列为下限，限制 A 的重复读取。
    // 原块宽已按 N 对齐且不超过 256，取较小值可保留小 N 的原块宽及大 N 的缓冲容量限制。
    const uint64_t targetN = CeilAlign(CeilDiv(input.nSize, cores), GmmConstants::CUBE_BLOCK);
    block.baseN = std::min(block.baseN, std::max(GmmConstants::BASIC_BLOCK_SIZE_128, targetN));

    // 按每组一个 M 块估算，N 尾块也计入任务数。核数右移一位后除以组数，避免计算总任务数时乘积溢出。
    // 预计至多占半核时，将块宽减半并向上对齐到 16 列，否则保留初选宽度，避免增加 A 的重复读取。
    // 实际任务数还取决于空组、组内 M 分块和末组尾拆。
    const uint64_t nBlocks = CeilDiv(input.nSize, block.baseN);
    if (nBlocks <= (cores >> 1) / input.groupNum) {
        block.baseN = CeilAlign(block.baseN >> 1, GmmConstants::CUBE_BLOCK);
    }
}

bool IsMxA8L1BufferFit(const GmmTilingTool::GMMWeightQuantInputInfo& input,
                       const GmmTilingTool::GMMWeightQuantBasicTiling& block, uint64_t stepKa, uint64_t stepKb,
                       uint64_t l1Size)
{
    // 按 kernel 的完整槽位验容，短 K 和尾块也不缩小分配。A 为 FP8，B 的两种 4 位格式均按半字节存储。
    constexpr uint64_t kAlign = GmmConstants::MX_GROUP_SIZE_64;
    const uint64_t aBytes = block.baseM * CeilAlign(block.baseK * stepKa, kAlign);
    const uint64_t bBytes = block.baseN * CeilAlign(block.baseK * stepKb, kAlign) / MX_FP4_ELEMENTS_PER_BYTE;
    // 每 64 个 K 对应两个 E8M0，HiF4 权重则对应一个 32 位 scale。
    const bool isHiF4 = IsMxA8HiF4(input);
    const uint64_t scaleGroups = CeilDiv(isHiF4 ? MX_HIF4_SCALE_K_L1 : MX_FP4_SCALE_K_L1, kAlign);
    const uint64_t scaleABytes = block.baseM * scaleGroups * GmmConstants::MX_SCALE_LAST_DIM_2;
    const uint64_t scaleBBytes =
        block.baseN * scaleGroups * (isHiF4 ? sizeof(uint32_t) : GmmConstants::MX_SCALE_LAST_DIM_2);
    const uint64_t biasBytes = input.hasBias ? block.baseN * ge::GetSizeByDataType(input.biasDtype) : 0;

    // 每个 L1 半区各放一套数据、scale 和 bias，第三份 A 和 B 分居两个半区，只看总量可能漏掉单侧越界。
    const uint64_t commonBytes = aBytes + bBytes + scaleABytes + scaleBBytes + biasBytes;
    return commonBytes + std::max(aBytes, bBytes) <= l1Size / MX_DOUBLE_BUFFER_COUNT;
}
} // namespace

bool GroupedWeightQuantMatmulAswTiling::SetTiling(gert::TilingContext* context)
{
    context_ = context;
    inputParams_.opName = context_->GetNodeType();
    OP_CHECK_IF(!GetPlatformInfo(), OP_LOGE(inputParams_.opName, "Failed to GetPlatformInfo."), return false);
    OP_CHECK_IF(!AnalyzeInputs(), OP_LOGE(inputParams_.opName, "Failed to AnalyzeInputs."), return false);
    DoLibApiTiling();
    DoOpTiling();
    OP_CHECK_IF(!GetWorkspaceSize(), OP_LOGE(inputParams_.opName, "Failed to GetWorkspaceSize."), return false);
    OP_CHECK_IF(!PostTiling(), OP_LOGE(inputParams_.opName, "Failed to PostTiling."), return false);
    PrintTilingData();
    OP_CHECK_IF(!SetTilingKey(), OP_LOGE(inputParams_.opName, "Failed to SetTilingKey."), return false);
    return true;
}

bool GroupedWeightQuantMatmulAswTiling::GetPlatformInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        auto compileInfoPtr = context_->GetCompileInfo<GMMCompileInfo>();
        OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(inputParams_.opName, "CompileInfoPtr is null."), return false);

        inputParams_.isDav920x =
            compileInfoPtr->npuArch == NpuArch::DAV_9201 || compileInfoPtr->npuArch == NpuArch::DAV_9202;
        inputParams_.isDav9xDT = compileInfoPtr->npuArch == NpuArch::DAV_9201;
        aicoreParams_.aicNum = compileInfoPtr->aicNum;
        aicoreParams_.l1Size = compileInfoPtr->l1Size;
        aicoreParams_.l0cSize = compileInfoPtr->l0CSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        inputParams_.isDav920x = ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_9201 ||
                                 ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_9202;
        aicoreParams_.aicNum = ascendcPlatform.GetCoreNumAic();
        inputParams_.isDav9xDT = ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_9201;
        // 仅 Arch92 的混合 MX 三 buffer 规划需要额外查询 L1 容量。
        if (inputParams_.isDav920x) {
            ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, aicoreParams_.l1Size);
        }
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, aicoreParams_.l0cSize);
    }

    OP_LOGI(inputParams_.opName, "Platform info: aicNum [%llu] l0cSize [%llu bytes].", aicoreParams_.aicNum,
            aicoreParams_.l0cSize);
    return true;
}

bool GroupedWeightQuantMatmulAswTiling::AnalyzeInputs()
{
    OP_CHECK_IF(!GmmTilingTool::AnalyzeInputs(context_, inputParams_, inputNum_),
                OP_LOGE(inputParams_.opName, "Failed to AnalyzeInputs."), return false);
    if (IsMxA8W4(inputParams_) && inputParams_.isWeightNz && inputParams_.groupType == GmmConstants::SPLIT_M) {
        const auto* weightShape = context_->GetDynamicInputShape(GmmConstants::WEIGHT_INDEX, 0);
        if (weightShape != nullptr && weightShape->GetOriginShape().GetDimNum() == GmmConstants::DIM_NUM_2) {
            inputParams_.isSingleW = false;
        }
    }
    // 入参校验，之后调用GetDynamicInputShape不再需要校验空指针
    OP_CHECK_IF(!GMMWeightQuantTilingChecker(context_, inputParams_, inputNum_).CheckGroupedMatmulWeightQuant(),
                OP_LOGE(inputParams_.opName, "Failed to check grouped_matmul inputs."), return false);

    SetGroupSize();
    return SetMKN();
}

bool GroupedWeightQuantMatmulAswTiling::SetMKN()
{
    auto xShapePtr = context_->GetDynamicInputShape(GmmConstants::X_INDEX, 0);
    const gert::Shape& xShape = xShapePtr->GetOriginShape();
    size_t xDimNum = xShape.GetDimNum();
    OP_CHECK_IF(xDimNum < GmmConstants::LAST_SECOND_DIM_INDEX,
                OP_LOGE(inputParams_.opName, "Invalid x origin dimension, expect >= 2, actual [%zu].", xDimNum),
                return false);

    auto wShapePtr = context_->GetDynamicInputShape(GmmConstants::WEIGHT_INDEX, 0);
    const gert::Shape& wShape = wShapePtr->GetOriginShape();
    size_t wDimNum = wShape.GetDimNum();

    OP_CHECK_IF(wDimNum < GmmConstants::LAST_SECOND_DIM_INDEX,
                OP_LOGE(inputParams_.opName, "Invalid weight origin dimension, expect >= 2, actual [%zu].", wDimNum),
                return false);

    inputParams_.mSize = inputParams_.transX ? xShape.GetDim(xDimNum - GmmConstants::LAST_FIRST_DIM_INDEX) :
                                               xShape.GetDim(xDimNum - GmmConstants::LAST_SECOND_DIM_INDEX);
    inputParams_.kSize = inputParams_.transX ? xShape.GetDim(xDimNum - GmmConstants::LAST_SECOND_DIM_INDEX) :
                                               xShape.GetDim(xDimNum - GmmConstants::LAST_FIRST_DIM_INDEX);
    inputParams_.nSize = inputParams_.transWeight ? wShape.GetDim(wDimNum - GmmConstants::LAST_SECOND_DIM_INDEX) :
                                                    wShape.GetDim(wDimNum - GmmConstants::LAST_FIRST_DIM_INDEX);
    if (IsA16W4(inputParams_) && inputParams_.groupType == GmmConstants::NO_SPLIT) {
        // Allocate common tiles for the largest group. The kernel reads each group's logical shape.
        for (size_t i = 1; i < inputNum_.numX; ++i) {
            const auto& x = context_->GetDynamicInputShape(GmmConstants::X_INDEX, i)->GetOriginShape();
            const auto& w = context_->GetDynamicInputShape(GmmConstants::WEIGHT_INDEX, i)->GetOriginShape();
            inputParams_.mSize =
                std::max(inputParams_.mSize,
                         static_cast<uint64_t>(x.GetDim(x.GetDimNum() - GmmConstants::LAST_SECOND_DIM_INDEX)));
            inputParams_.kSize =
                std::max(inputParams_.kSize,
                         static_cast<uint64_t>(x.GetDim(x.GetDimNum() - GmmConstants::LAST_FIRST_DIM_INDEX)));
            const size_t nIndex = w.GetDimNum() - (inputParams_.transWeight ? GmmConstants::LAST_SECOND_DIM_INDEX :
                                                                              GmmConstants::LAST_FIRST_DIM_INDEX);
            inputParams_.nSize = std::max(inputParams_.nSize, static_cast<uint64_t>(w.GetDim(nIndex)));
        }
    }
    constexpr uint64_t maxDim = std::numeric_limits<int32_t>::max();
    OP_CHECK_IF(inputParams_.mSize > maxDim || inputParams_.nSize > maxDim || inputParams_.kSize > maxDim,
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(inputParams_.opName, "M, N, K",
                                                       std::to_string(inputParams_.mSize) + ", " +
                                                           std::to_string(inputParams_.nSize) + ", " +
                                                           std::to_string(inputParams_.kSize),
                                                       "M, N and K must be in [0, INT32_MAX]."),
                return false);
    return true;
}

void GroupedWeightQuantMatmulAswTiling::SetGroupSize()
{
    if (IsMxA8W4(inputParams_) || IsA16MxFp4(inputParams_)) {
        inputParams_.groupSize = GmmConstants::MX_GROUP_SIZE_32;
    } else if (IsMxA8HiF4(inputParams_) || IsA16MxHiF4(inputParams_)) {
        inputParams_.groupSize = GmmConstants::MX_GROUP_SIZE_64;
    }
}

void GroupedWeightQuantMatmulAswTiling::DoOpTiling()
{
    tilingData_.gmmWeightQuantAswParams.groupNum = inputParams_.groupNum;
    tilingData_.gmmWeightQuantAswParams.l0cSize = aicoreParams_.l0cSize / GmmConstants::KB_UNIT;
    tilingData_.gmmWeightQuantAswParams.singleX = static_cast<uint8_t>(inputParams_.isSingleX);
    tilingData_.gmmWeightQuantAswParams.singleW = static_cast<uint8_t>(inputParams_.isSingleW);
    tilingData_.gmmWeightQuantAswParams.singleY = static_cast<uint8_t>(inputParams_.isSingleY);
    tilingData_.gmmWeightQuantAswParams.groupType = inputParams_.groupType;
    tilingData_.gmmWeightQuantAswParams.groupListType = inputParams_.groupListType;
    tilingData_.gmmWeightQuantAswParams.hasBias = static_cast<uint8_t>(inputParams_.hasBias);
    tilingData_.gmmWeightQuantAswParams.groupSize = inputParams_.groupSize;
}

void GroupedWeightQuantMatmulAswTiling::DoLibApiTiling()
{
    CalBasicBlock();
    // 先保留原基本块和 step4；仅两条 A6 原生混合 MX 数据流进入固定块/三槽规划。
    tilingData_.mmTilingData.stepKa = GmmConstants::STEP_K_4;
    tilingData_.mmTilingData.stepKb = GmmConstants::STEP_K_4;
    tilingData_.gmmWeightQuantAswParams.l1BufferStage = MX_DOUBLE_BUFFER_COUNT;
    CalMxA8Tiling();
    tilingData_.mmTilingData.M = static_cast<int32_t>(inputParams_.mSize);
    tilingData_.mmTilingData.N = static_cast<int32_t>(inputParams_.nSize);
    tilingData_.mmTilingData.Ka = static_cast<int32_t>(inputParams_.kSize);
    tilingData_.mmTilingData.Kb = static_cast<int32_t>(inputParams_.kSize);
    tilingData_.mmTilingData.usedCoreNum = aicoreParams_.aicNum;
    tilingData_.mmTilingData.baseM = basicTiling_.baseM;
    tilingData_.mmTilingData.baseN = basicTiling_.baseN;
    tilingData_.mmTilingData.baseK = basicTiling_.baseK;
    tilingData_.mmTilingData.isBias = inputParams_.hasBias ? 1 : 0;
}

void GroupedWeightQuantMatmulAswTiling::CalMxA8Tiling()
{
    // 仅对 Arch92 非空的 MxA8W4 和 MxA8HiF4 启用三buffer，其他路径保留原基本块和双buffer配置。
    if (!inputParams_.isDav9xDT || !(IsMxA8W4(inputParams_) || IsMxA8HiF4(inputParams_)) || inputParams_.mSize == 0 ||
        inputParams_.nSize == 0 || inputParams_.kSize == 0) {
        return;
    }
    // 先在局部计算候选，验容失败时完整保留 CalBasicBlock 的基本块、原步长和双 buffer。
    auto candidate = basicTiling_;
    const bool multiGroup = inputParams_.groupNum > 1;
    if (multiGroup) {
        // 多组固定 M128/K256，仅当 N256 的估计任务数不足半核或N<=2048时收窄 N。
        // 用除法等价判断 ceil(N/256)*groupNum < coreNum/2，避免大组数相乘溢出；等于半核时保留 N256。
        const uint64_t nBlocks = CeilDiv(inputParams_.nSize, GmmConstants::BASIC_BLOCK_SIZE_256);
        const uint64_t halfCores = aicoreParams_.aicNum / MX_DOUBLE_BUFFER_COUNT;
        const bool narrowN = (halfCores > 0 && inputParams_.groupNum <= (halfCores - 1) / nBlocks) ||
                             inputParams_.nSize <= MX_NARROW_N_SIZE;
        candidate.baseM = GmmConstants::BASIC_BLOCK_SIZE_128;
        candidate.baseN = narrowN ? GmmConstants::BASIC_BLOCK_SIZE_128 : GmmConstants::BASIC_BLOCK_SIZE_256;
        candidate.baseK = GmmConstants::BASIC_BLOCK_SIZE_256;
    }
    // 多组的 baseK 为 256，A/B 均取两步以覆盖 K512。单组保留原基本块，B 仍取四步，
    // A 缩至两步，为 M256 的第三个 A 槽留出空间。
    const uint64_t stepKa = MX_STEP_K_2;
    const uint64_t stepKb = multiGroup ? MX_STEP_K_2 : GmmConstants::STEP_K_4;
    if (!IsMxA8L1BufferFit(inputParams_, candidate, stepKa, stepKb, aicoreParams_.l1Size)) {
        return;
    }
    basicTiling_ = candidate;
    tilingData_.mmTilingData.stepKa = stepKa;
    tilingData_.mmTilingData.stepKb = stepKb;
    tilingData_.gmmWeightQuantAswParams.l1BufferStage = MX_TRIPLE_BUFFER_COUNT;
}

void GroupedWeightQuantMatmulAswTiling::CalBasicBlock()
{
    // K_L0=64 keeps two 32 KiB slots in each L0A/L0B at M=N=256.
    // K_L1=64*4 fills 512 KiB L1; M=240 reserves space for both bias slots.
    if (IsA16W8(inputParams_) || IsA16W4(inputParams_)) {
        basicTiling_.baseM =
            inputParams_.hasBias ? GmmConstants::BASIC_BLOCK_SIZE_240 : GmmConstants::BASIC_BLOCK_SIZE_256;
        basicTiling_.baseN =
            CeilAlign(std::max(uint64_t{1}, std::min(inputParams_.nSize, GmmConstants::BASIC_BLOCK_SIZE_256)),
                      GmmConstants::CUBE_BLOCK);
        basicTiling_.baseK =
            CeilAlign(std::max(uint64_t{1}, std::min(inputParams_.kSize, GmmConstants::BASIC_BLOCK_SIZE_64)),
                      GmmConstants::CUBE_BLOCK);
        RefineA16AntiquantBaseN(inputParams_, aicoreParams_.aicNum, basicTiling_);
        return;
    }
    basicTiling_.baseM = GmmConstants::BASIC_BLOCK_SIZE_256;
    if (IsMxA8W4(inputParams_) && inputParams_.hasBias) {
        basicTiling_.baseM = GmmConstants::BASIC_BLOCK_SIZE_240;
    } else if (IsA16MxFp4(inputParams_)) {
        basicTiling_.baseM = GmmConstants::BASIC_BLOCK_SIZE_128;
    } else if (IsA16MxHiF4(inputParams_)) {
        basicTiling_.baseM =
            inputParams_.hasBias ? GmmConstants::BASIC_BLOCK_SIZE_112 : GmmConstants::BASIC_BLOCK_SIZE_128;
    }

    basicTiling_.baseN = std::min(inputParams_.nSize, GmmConstants::BASIC_BLOCK_SIZE_256);
    basicTiling_.baseN =
        inputParams_.transWeight ?
            CeilAlign(basicTiling_.baseN, GmmConstants::CUBE_BLOCK) :
            CeilAlign(basicTiling_.baseN, GetShapeWithDataType(GmmConstants::L1_ALIGN_SIZE, inputParams_.weightDtype));

    const uint64_t kAlignment = IsMxShapeGeneralization(inputParams_) ?
                                    static_cast<uint64_t>(GmmConstants::MX_GROUP_SIZE_64) :
                                    GetShapeWithDataType(GmmConstants::CUBE_REDUCE_BLOCK, inputParams_.xDtype);
    basicTiling_.baseK = CeilAlign(std::min(GmmConstants::BASIC_BLOCK_SIZE_128, inputParams_.kSize), kAlignment);
}

bool GroupedWeightQuantMatmulAswTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspaces == nullptr, OP_LOGE(inputParams_.opName, "workspaces is nullptr."), return false);
    workspaces[0] = GroupedMatmul::SYS_WORKSPACE_SIZE;
    return true;
}

bool GroupedWeightQuantMatmulAswTiling::PostTiling()
{
    context_->SetBlockDim(aicoreParams_.aicNum);
    OP_CHECK_IF(
        sizeof(tilingData_) % sizeof(uint64_t) != 0,
        OP_LOGE(inputParams_.opName, "Tiling data size of %zu bytes must be aligned to 8 bytes.", sizeof(tilingData_)),
        return false);
    OP_CHECK_IF(context_->GetRawTilingData() == nullptr, OP_LOGE(inputParams_.opName, "RawTilingData is nullptr."),
                return false);
    errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                           &tilingData_, sizeof(tilingData_));
    if (ret != EOK) {
        OP_LOGE(inputParams_.opName, "memcpy_s failed, ret = %d", ret);
        return false;
    }
    context_->GetRawTilingData()->SetDataSize(sizeof(tilingData_));
    return true;
}

bool GroupedWeightQuantMatmulAswTiling::SetTilingKey()
{
    tilingKeyConfig_.algorithmCategory =
        (IsA16W8(inputParams_) || IsA16W4(inputParams_)) ? WQGMM_VECTOR_ANTIQUANT : WQGMM_CUBE_ANTIQUANT;
    tilingKeyConfig_.algorithmSubCategory = 1;
    tilingKeyConfig_.templateCustom = 0;
    tilingKeyConfig_.transA = static_cast<uint8_t>(inputParams_.transX);
    tilingKeyConfig_.transB = static_cast<uint8_t>(inputParams_.transWeight);
    tilingKeyConfig_.antiquantType = static_cast<uint8_t>(inputParams_.weightQuantMode);
    tilingKeyConfig_.quantType = 0;
    tilingKeyConfig_.optionInputSituation = static_cast<uint8_t>(inputParams_.hasAntiquantOffset) << 1;
    tilingKeyConfig_.weightFormat = static_cast<uint8_t>(inputParams_.isWeightNz);

    uint64_t tilingKey = tilingKeyConfig_.GenTilingKey();
    OP_LOGI(inputParams_.opName, "TilingKey: %llu", tilingKey);

    ge::graphStatus ret = context_->SetTilingKey(tilingKey);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(inputParams_.opName, "SetTilingKey failed."), return false);
    return true;
}

void GroupedWeightQuantMatmulAswTiling::PrintTilingData()
{
    GroupedMatmulTilingData::GMMWeightQuantAswParams& params = tilingData_.gmmWeightQuantAswParams;
    std::ostringstream oss;
    oss << "GMMWeightQuantAswParams: {groupNum: " << params.groupNum << ", l0cSize: " << params.l0cSize
        << ", singleX: " << static_cast<int32_t>(params.singleX)
        << ", singleW: " << static_cast<int32_t>(params.singleW)
        << ", singleY: " << static_cast<int32_t>(params.singleY)
        << ", groupType: " << static_cast<int32_t>(params.groupType)
        << ", groupListType: " << static_cast<uint32_t>(params.groupListType)
        << ", hasBias: " << static_cast<int32_t>(params.hasBias)
        << ", groupSize: " << static_cast<int32_t>(params.groupSize)
        << ", l1BufferStage: " << static_cast<uint32_t>(params.l1BufferStage)
        << "}, TCubeTiling : {M: " << tilingData_.mmTilingData.M << ", N: " << tilingData_.mmTilingData.N
        << ", Ka: " << tilingData_.mmTilingData.Ka << ", usedCoreNum: " << tilingData_.mmTilingData.usedCoreNum
        << ", baseM: " << tilingData_.mmTilingData.baseM << ", baseN: " << tilingData_.mmTilingData.baseN
        << ", baseK: " << tilingData_.mmTilingData.baseK << ", stepKa: " << tilingData_.mmTilingData.stepKa
        << ", stepKb: " << tilingData_.mmTilingData.stepKb
        << ", isBias: " << static_cast<int32_t>(tilingData_.mmTilingData.isBias) << "}";
    OP_LOGI(inputParams_.opName, "%s", oss.str().c_str());
}

uint64_t AswTilingKeyConfigure::GenMxC032Key(bool isSingleMultiSingle)
{
    return GET_TPL_TILING_KEY(WQGMM_FRACTAL_NZ, WQGMM_ANTIQUANT_OFFSET_NOT_EXIST, WQGMM_NONE, WQGMM_MX, WQGMM_TRANS,
                              WQGMM_NO_TRANS, WQGMM_MTE2_INNER_SIZE_DYNAMIC_BUF_NUM_4,
                              static_cast<uint64_t>(isSingleMultiSingle), WQGMM_N_FIRST_TAIL_RESPLIT,
                              WQGMM_VECTOR_ANTIQUANT);
}

uint64_t AswTilingKeyConfigure::GenTilingKey() const
{
    PrintTilingKeyLog();
    return GET_TPL_TILING_KEY(
        static_cast<uint64_t>(this->weightFormat), static_cast<uint64_t>(this->optionInputSituation),
        static_cast<uint64_t>(this->quantType), static_cast<uint64_t>(this->antiquantType),
        static_cast<uint64_t>(this->transB), static_cast<uint64_t>(this->transA),
        static_cast<uint64_t>(this->templateCustom), static_cast<uint64_t>(WQGMM_NOT_SINGLE_MULTI_SINGLE),
        static_cast<uint64_t>(this->algorithmSubCategory), static_cast<uint64_t>(this->algorithmCategory));
}

} // namespace optiling
