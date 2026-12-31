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
 * \file sparse_flash_attention_grad_tiling_bs1_regbase.cpp
 * \brief
 */

#include <set>
#include "sparse_flash_attention_grad_tiling_bs1_regbase.h"
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_type.h"

namespace optiling {
namespace sfag::arch35 {
constexpr uint32_t WORKSPACE_BASE_CAL = 32 * 1024 * 1024; // 100MB系统预留
constexpr uint32_t BLOCK = 32;                            // 32B
constexpr uint32_t B32 = 4;                               // 4B
constexpr uint32_t B16 = 2;
constexpr uint32_t BASE_LEN_256 = 256;
constexpr int64_t GM_ALIGN = 512;
constexpr uint32_t PING_PONG_BUFFER = 2;
constexpr uint32_t D_SIZE = 512;

ge::graphStatus SparseFlashAttentionGradBs1Regbase::GetShapeAttrsInfo()
{
    /*
    Get all shape info and attr
    */
    OP_CHECK_IF(context_ == nullptr, ReportTilingError("SparseFlashAttentionGrad", "Tiling context is null."),
                return ge::GRAPH_FAILED);
    opName = context_->GetNodeName();
    OP_CHECK_IF(context_->GetAttrs() == nullptr, ReportTilingError(opName, "GetAttrs is nullptr."),
                return ge::GRAPH_FAILED);

    auto status = GetBaseShapeInfo();
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    OP_LOGI(context_, "SparseFlashAttentionGrad with shape b[%ld] n2[%ld] g[%ld] s1[%ld] s2[%ld] d[%ld] d1[%ld]!",
            baseParams_->get_b(), baseParams_->get_n2(), baseParams_->get_g(), baseParams_->get_s1(),
            baseParams_->get_s2(), baseParams_->get_d(), baseParams_->get_d1());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SparseFlashAttentionGradBs1Regbase::GetPlatformInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    uint64_t l2CacheSize;
    if (platformInfoPtr == nullptr) {
        auto compileInfoPtr = reinterpret_cast<const SparseFlashAttentionGradCompileInfo*>(context_->GetCompileInfo());
        OP_CHECK_IF(compileInfoPtr == nullptr, ReportTilingError(opName, "compile_info is null."),
                    return ge::GRAPH_FAILED);
        aicoreParams_.numBlocks = compileInfoPtr->aivNum;
        aicoreParams_.aicNum = compileInfoPtr->aicNum;
        aicoreParams_.ubSize = compileInfoPtr->ubSize;
        aicoreParams_.l1Size = compileInfoPtr->l1Size;
        aicoreParams_.l0aSize = compileInfoPtr->l0aSize;
        aicoreParams_.l0bSize = compileInfoPtr->l0bSize;
        aicoreParams_.l0cSize = compileInfoPtr->l0cSize;
        l2CacheSize = compileInfoPtr->l2CacheSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        aicoreParams_.numBlocks = ascendcPlatform.GetCoreNumAiv();
        aicoreParams_.aicNum = ascendcPlatform.GetCoreNumAic();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, aicoreParams_.ubSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, aicoreParams_.l1Size);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, l2CacheSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, aicoreParams_.l0aSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, aicoreParams_.l0bSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, aicoreParams_.l0cSize);
    }

    OP_CHECK_IF((aicoreParams_.numBlocks == 0) || (aicoreParams_.aicNum == 0),
                ReportTilingError(opName, "Invalid core counts: AIV=" + std::to_string(aicoreParams_.numBlocks) +
                                              ", AIC=" + std::to_string(aicoreParams_.aicNum)),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(aicoreParams_.ubSize <= 0 || l2CacheSize <= 0,
                ReportTilingError(opName, "Invalid memory sizes: UB=" + std::to_string(aicoreParams_.ubSize) +
                                              ", L2=" + std::to_string(l2CacheSize)),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

bool SparseFlashAttentionGradBs1Regbase::IsCapable()
{
    OP_LOGI(context_, "SparseFlashAttentionGrad basic template hit.");
    return true;
}

ge::graphStatus SparseFlashAttentionGradBs1Regbase::DoOpTiling()
{
    OP_LOGI(context_, "SparseFlashAttentionGrad DoTiling start");

    // Init
    tmpData.singleM = 128; // G方向上的固定切分大小
    tmpData.singleN = 128; // s2方向上的固定切分大小

    auto status = DoBlockTiling();
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    status = DoCastTiling();
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SparseFlashAttentionGradBs1Regbase::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SparseFlashAttentionGradBs1Regbase::GetWorkspaceSize()
{
    int64_t coreNum = aicoreParams_.aicNum;
    int64_t launchBlockDims = aicoreParams_.numBlocks;

    // Tiling传递的内存大小、起始地址，统一为字节数，单位为B
    auto blockdim = CalcTschBlockDim(launchBlockDims, aicoreParams_.aicNum, aicoreParams_.numBlocks);
    OP_CHECK_IF(
        blockdim == 0,
        ReportTilingError(opName, "Calculated block dimension is zero: AIC=" + std::to_string(aicoreParams_.aicNum) +
                                      ", AIV=" + std::to_string(aicoreParams_.numBlocks)),
        return ge::GRAPH_FAILED);
    context_->SetBlockDim(blockdim);

    // kernel 使用 CrossCoreSetFlag/CrossCoreWaitFlag 做全核 rendezvous（deterministic scatter 的
    // flag11/flag12），必须 batch mode 让所有核同时启动，否则多流下会卡死
    context_->SetScheduleMode(1);

    // 系统预留
    int64_t sysLen = WORKSPACE_BASE_CAL;

    // Gather/Scatter
    int64_t selectedKWorkspaceLen = 128 * tmpData.d * B16;

    selectedKWorkspaceLen = AlignData(selectedKWorkspaceLen, GM_ALIGN) * 3;
    // selectedKWorkspaceLen = AlignData(selectedKWorkspaceLen, GM_ALIGN) * PING_PONG_BUFFER;

    const bool useN96Kernel =
        tmpData.queryType == ge::DT_BF16 && tmpData.layout == static_cast<uint32_t>(InputLayout::BSND) &&
        tmpData.ropeEnable && !tmpData.hasSinks && !tmpData.kvMerge && tmpData.b == 1 && tmpData.n2 == 1 &&
        tmpData.g == 96 && tmpData.d == 576 && tmpData.d1 == 512 && tmpData.selected_block_size == 1 &&
        tmpData.selected_block_count == 2048 && tmpData.s1 == tmpData.s2 && coreNum == 32 && launchBlockDims == 64 &&
        baseParams_->get_usedCoreNum() == 32 && baseParams_->get_sparseMode() == 3 &&
        (tmpData.s2 == 4096 || tmpData.s2 == 8192 || tmpData.s2 == 16384);
    OP_CHECK_IF(tmpData.g == 96 && !useN96Kernel,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    opName, "query",
                    "96 heads require BF16 BSND with B=N2=1, equal 4K/8K/16K sequences, 512+64 RoPE, separate dV, "
                    "no sinks, causal top-k 2048 with block size 1, and 32 AIC / 64 AIV"),
                return ge::GRAPH_FAILED);
    if (useN96Kernel) {
        baseParams_->set_isHeadNLe64(1);
    }
    int64_t scatterWsRows =
        tmpData.deterministic ?
            std::min<int64_t>(tmpData.selected_block_count, CeilCommon(tmpData.s2, tmpData.selected_block_size)) *
                tmpData.selected_block_size :
            static_cast<int64_t>(tmpData.singleN);
    if (useN96Kernel)
        scatterWsRows = 192;
    baseParams_->set_scatterWsRows(scatterWsRows);

    int64_t mm4WorkspaceLen = scatterWsRows * tmpData.d * B32;
    int64_t mm5WorkspaceLen = scatterWsRows * tmpData.d1 * B32;
    mm4WorkspaceLen = AlignData(mm4WorkspaceLen, GM_ALIGN) * PING_PONG_BUFFER;
    mm5WorkspaceLen = AlignData(mm5WorkspaceLen, GM_ALIGN) * PING_PONG_BUFFER;

    if (useN96Kernel) {
        selectedKWorkspaceLen = 0;
        mm4WorkspaceLen = 0;
        mm5WorkspaceLen = 0;
    }

    int64_t dqWorkspaceLen =
        useN96Kernel ? static_cast<int64_t>(tmpData.s1) * tmpData.g * 64 * sizeof(float) : tmpData.dqWorkspaceLen;
    int64_t dkWorkspaceLen = tmpData.dkWorkspaceLen;
    int64_t dvWorkspaceLen = tmpData.dvWorkspaceLen;
    if (useN96Kernel) {
        const uint32_t gradPlanes = tmpData.deterministic ? (tmpData.s2 == 16384 ? 2 : 4) : 1;
        dkWorkspaceLen *= gradPlanes;
        dvWorkspaceLen *= gradPlanes;
    }

    size_t* workspaces = context_->GetWorkspaceSizes(1);
    workspaces[0] = sysLen;
    workspaces[0] += selectedKWorkspaceLen * coreNum;
    workspaces[0] += (mm4WorkspaceLen + mm5WorkspaceLen) * coreNum;
    workspaces[0] += dqWorkspaceLen + dkWorkspaceLen + dvWorkspaceLen;

    // dSink 跨核 reduce 中间 workspace：仅确定性 + HAS_SINKS 时分配（每 AIC 1 slot=MAX_N1×FP32=512B，无 DB）
    // 非 deter 走 AtomicAdd 直写 dSinksGm，无需中间 workspace（len=0）
    int64_t usedCoreNum = baseParams_->get_usedCoreNum();
    tmpData.dSinkWorkSpaceLen = 0;
    if (tmpData.hasSinks && tmpData.deterministic) {
        tmpData.dSinkWorkSpaceLen = AlignData(usedCoreNum * MAX_N1 * B32, GM_ALIGN);
    }
    workspaces[0] += tmpData.dSinkWorkSpaceLen;
    if (useN96Kernel)
        workspaces[0] +=
            (tmpData.s1 * (2048 + 136) + (tmpData.s1 / 32) * 40 + 64 * 16 + tmpData.s1 * 96) * sizeof(int32_t);

    baseParams_->set_selectedKWorkSpaceOffset(0);
    int64_t workspaceOffsets = selectedKWorkspaceLen * coreNum;
    baseParams_->set_mm4ResWorkSpaceOffset(workspaceOffsets);
    workspaceOffsets += mm4WorkspaceLen * coreNum;
    baseParams_->set_mm5ResWorkSpaceOffset(workspaceOffsets);
    workspaceOffsets += mm5WorkspaceLen * coreNum;
    postTilingData_->set_dqWorkSpaceOffset(workspaceOffsets);
    workspaceOffsets = workspaceOffsets + dqWorkspaceLen;
    postTilingData_->set_dkWorkSpaceOffset(workspaceOffsets);
    workspaceOffsets = workspaceOffsets + dkWorkspaceLen;
    postTilingData_->set_dvWorkSpaceOffset(workspaceOffsets);
    workspaceOffsets = workspaceOffsets + dvWorkspaceLen;
    // dSinkWorkSpace 紧跟 dv 区之后（对齐 dq/dk/dv 偏移模式）
    postTilingData_->set_dSinkWorkSpaceOffset(workspaceOffsets);

    return ge::GRAPH_SUCCESS;
}

uint64_t SparseFlashAttentionGradBs1Regbase::GetTilingKey() const
{
    int64_t inputDtypeSize = tmpData.queryType == ge::DT_FLOAT16 ? 0 : 1;
    int64_t isTnd = tmpData.layout == static_cast<uint32_t>(InputLayout::TND) ? 1 : 0;
    uint64_t tilingKey = 0;

    OP_LOGI(context_,
            "SparseFlashAttentionGrad get tilingkey, InputDType[%ld], IsTnd[%ld], GTemplateNum[%ld], "
            "S2TemplateNum[%ld], DTemplateNum[%ld], IsRope[%d], Deterministic[%d], KvMerge[%d], HasSinks[%d]",
            inputDtypeSize, isTnd, tmpData.singleM, tmpData.singleN, tmpData.d,
            static_cast<uint8_t>(tmpData.ropeEnable), static_cast<uint8_t>(tmpData.deterministic),
            static_cast<uint8_t>(tmpData.kvMerge), static_cast<uint8_t>(tmpData.hasSinks));
    // tmpData.singleM 为G方向上固定切分大小 tmpData.singleN为S2方向上固定切分大小
    tilingKey = GET_TPL_TILING_KEY(static_cast<uint8_t>(inputDtypeSize), static_cast<uint8_t>(isTnd),
                                   static_cast<uint16_t>(tmpData.singleM), static_cast<uint16_t>(tmpData.singleN),
                                   static_cast<uint16_t>(tmpData.d), static_cast<uint8_t>(tmpData.ropeEnable),
                                   static_cast<uint8_t>(tmpData.deterministic), static_cast<uint8_t>(tmpData.kvMerge),
                                   static_cast<uint8_t>(tmpData.hasSinks));

    OP_LOGI(context_,
            "SparseFlashAttentionGrad DoTiling success, tilingkey is"
            " %lu.",
            tilingKey);
    return tilingKey;
}

ge::graphStatus SparseFlashAttentionGradBs1Regbase::DoBlockTiling()
{
    /*
     * 分核策略
     */
    int32_t nNums = tmpData.layout == static_cast<uint32_t>(InputLayout::TND) ? tmpData.t1 : tmpData.b * tmpData.s1;
    int32_t aicNum = aicoreParams_.aicNum;
    int32_t usedCoreNum = nNums < aicNum ? nNums : aicNum;
    int64_t formerCoreProcessNNums = CeilCommon(nNums, aicNum);
    int64_t remainCoreNum = formerCoreProcessNNums * aicNum - nNums;

    // 使用总核数
    baseParams_->set_totalSize(nNums);
    baseParams_->set_usedCoreNum(usedCoreNum);
    baseParams_->set_formerCoreNum(aicNum - remainCoreNum);
    baseParams_->set_formerCoreProcessNNum(formerCoreProcessNNums);
    baseParams_->set_remainCoreProcessNNum(formerCoreProcessNNums - 1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SparseFlashAttentionGradBs1Regbase::PostTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SparseFlashAttentionGradBs1Regbase::DoCastTiling()
{
    int64_t dAlign = (baseParams_->get_d() + 15) / 16 * 16;
    int64_t d1Align = (baseParams_->get_d1() + 15) / 16 * 16;
    // query
    int64_t allNumQuery =
        baseParams_->get_b() * baseParams_->get_n2() * baseParams_->get_g() * baseParams_->get_s1() * dAlign;
    // TND时候要按照真实的query的num数计算
    if (baseParams_->get_layout() == static_cast<uint32_t>(InputLayout::TND)) {
        allNumQuery = tmpData.t1 * baseParams_->get_n2() * baseParams_->get_g() * dAlign;
    }

    // key
    int64_t allNumKey = baseParams_->get_b() * baseParams_->get_n2() * baseParams_->get_s2() * dAlign;
    // TND时候要按照真实的key的num数计算
    if (baseParams_->get_layout() == static_cast<uint32_t>(InputLayout::TND)) {
        allNumKey = tmpData.t2 * baseParams_->get_n2() * 1 * dAlign;
    }

    // Value
    int64_t allNumValue = baseParams_->get_b() * baseParams_->get_n2() * baseParams_->get_s2() * d1Align;
    // TND时候要按照真实的value的num数计算
    if (baseParams_->get_layout() == static_cast<uint32_t>(InputLayout::TND)) {
        allNumValue = tmpData.t2 * baseParams_->get_n2() * 1 * baseParams_->get_d1();
    }

    uint32_t typeSize = B16;
    uint32_t usedCoreNum = aicoreParams_.numBlocks;
    constexpr uint32_t postNzCoexNode = 12;

    uint32_t postUbBaseSize = 0;
    uint32_t qPostBaseNum = 0;
    int64_t nzReservedSize = 0;
    int64_t curPostCoexNode = postNzCoexNode;
    postUbBaseSize = (aicoreParams_.ubSize - 2 * nzReservedSize) / curPostCoexNode / // 开DB预留2份nzReservedSize
                     BASE_LEN_256 * BASE_LEN_256;
    OP_LOGI(context_, "DoCastTiling postUbBaseSize: %ld.", postUbBaseSize);
    qPostBaseNum = postUbBaseSize / typeSize / dAlign * (baseParams_->get_d());
    OP_LOGI(context_, "DoCastTiling qPostBaseNum: %ld.", qPostBaseNum);

    OP_CHECK_IF(qPostBaseNum == 0, ReportTilingError(opName, "qPostBaseNum is 0."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(usedCoreNum == 0, ReportTilingError(opName, "castUsedCoreNum is 0."), return ge::GRAPH_FAILED);

    int64_t qPreBlockFactor = (allNumQuery + usedCoreNum - 1) / usedCoreNum;
    int64_t qPreBlockTotal = qPreBlockFactor == 0 ? 0 : (allNumQuery + qPreBlockFactor - 1) / qPreBlockFactor;
    int64_t qPreBlockTailTmp = qPreBlockFactor == 0 ? 0 : allNumQuery % qPreBlockFactor;
    int64_t qPreBlockTail = qPreBlockTailTmp == 0 ? qPreBlockFactor : qPreBlockTailTmp;

    int64_t kPreBlockFactor = (allNumKey + usedCoreNum - 1) / usedCoreNum;
    ;
    int64_t kPreBlockTotal = (allNumKey + kPreBlockFactor - 1) / kPreBlockFactor;
    int64_t kPreBlockTailTmp = allNumKey % kPreBlockFactor;
    int64_t kPreBlockTail = kPreBlockTailTmp == 0 ? kPreBlockFactor : kPreBlockTailTmp;

    int64_t vPreBlockFactor = (allNumValue + usedCoreNum - 1) / usedCoreNum;
    int64_t vPreBlockTotal = (allNumValue + vPreBlockFactor - 1) / vPreBlockFactor;
    int64_t vPreBlockTailTmp = allNumValue % vPreBlockFactor;
    int64_t vPreBlockTail = vPreBlockTailTmp == 0 ? vPreBlockFactor : vPreBlockTailTmp;

    preTilingData_->set_qPreBlockFactor(qPreBlockFactor);
    preTilingData_->set_qPreBlockTotal(qPreBlockTotal);
    preTilingData_->set_qPreBlockTail(qPreBlockTail);
    preTilingData_->set_kPreBlockFactor(kPreBlockFactor);
    preTilingData_->set_kPreBlockTotal(kPreBlockTotal);
    preTilingData_->set_kPreBlockTail(kPreBlockTail);
    preTilingData_->set_vPreBlockFactor(vPreBlockFactor);
    preTilingData_->set_vPreBlockTotal(vPreBlockTotal);
    preTilingData_->set_vPreBlockTail(vPreBlockTail);

    int64_t qPostBlockTotal = allNumQuery / dAlign * (baseParams_->get_d());
    int64_t qPostTailNumTmp = qPostBlockTotal % qPostBaseNum;
    int64_t qPostTailNum = qPostTailNumTmp == 0 ? qPostBaseNum : qPostTailNumTmp;
    int64_t qPostBlockOuterTotal = (qPostBlockTotal + qPostBaseNum - 1) / qPostBaseNum;
    int64_t qPostBlockFactor = (qPostBlockOuterTotal + usedCoreNum - 1) / usedCoreNum;

    int64_t kPostBaseNum = qPostBaseNum;
    OP_CHECK_IF(kPostBaseNum == 0, ReportTilingError(opName, "kPostBaseNum is 0."), return ge::GRAPH_FAILED);
    int64_t kPostBlockTotal = allNumKey / dAlign * (baseParams_->get_d());
    int64_t kPostTailNumTmp = kPostBlockTotal % kPostBaseNum;
    int64_t kPostTailNum = kPostTailNumTmp == 0 ? kPostBaseNum : kPostTailNumTmp;
    int64_t kPostBlockOuterTotal = (kPostBlockTotal + kPostBaseNum - 1) / kPostBaseNum;
    int64_t kPostBlockFactor = (kPostBlockOuterTotal + usedCoreNum - 1) / usedCoreNum;

    int64_t vPostBaseNum = postUbBaseSize / typeSize / d1Align * baseParams_->get_d1();
    OP_CHECK_IF(vPostBaseNum == 0, ReportTilingError(opName, "vPostBaseNum is 0."), return ge::GRAPH_FAILED);
    int64_t vPostBlockTotal = allNumValue / d1Align * baseParams_->get_d1();
    int64_t vPostTailNumTmp = vPostBlockTotal % vPostBaseNum;
    int64_t vPostTailNum = vPostTailNumTmp == 0 ? vPostBaseNum : vPostTailNumTmp;
    int64_t vPostBlockOuterTotal = (vPostBlockTotal + vPostBaseNum - 1) / vPostBaseNum;
    int64_t vPostBlockFactor = (vPostBlockOuterTotal + usedCoreNum - 1) / usedCoreNum;

    postTilingData_->set_postUbBaseSize(postUbBaseSize);

    postTilingData_->set_qPostBlockFactor(qPostBlockFactor);
    postTilingData_->set_qPostBlockTotal(qPostBlockTotal);
    postTilingData_->set_qPostBaseNum(qPostBaseNum);
    postTilingData_->set_qPostTailNum(qPostTailNum);

    postTilingData_->set_kPostBlockFactor(kPostBlockFactor);
    postTilingData_->set_kPostBlockTotal(kPostBlockTotal);
    postTilingData_->set_kPostBaseNum(kPostBaseNum);
    postTilingData_->set_kPostTailNum(kPostTailNum);

    postTilingData_->set_vPostBlockFactor(vPostBlockFactor);
    postTilingData_->set_vPostBlockTotal(vPostBlockTotal);
    postTilingData_->set_vPostBaseNum(vPostBaseNum);
    postTilingData_->set_vPostTailNum(vPostTailNum);

    tmpData.dqWorkspaceLen = (allNumQuery * B32 + GM_ALIGN - 1) / GM_ALIGN * GM_ALIGN;
    tmpData.dkWorkspaceLen = (allNumKey * B32 + GM_ALIGN - 1) / GM_ALIGN * GM_ALIGN;
    tmpData.dvWorkspaceLen = (allNumValue * B32 + GM_ALIGN - 1) / GM_ALIGN * GM_ALIGN;

    return ge::GRAPH_SUCCESS;
}

namespace {
constexpr int64_t DROPE_SIZE = 64;

ge::graphStatus CheckRopeShape(gert::TilingContext* context, const gert::Shape& ropeShape,
                               const gert::Shape& inputShape, const char* name)
{
    const size_t rank = inputShape.GetDimNum();
    OP_CHECK_IF(rank == 0 || ropeShape.GetDimNum() != rank,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), name,
                                                         "RoPE rank must match the corresponding query or key."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        ropeShape.GetDim(rank - 1) != DROPE_SIZE,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), name, Ops::Base::ToString(ropeShape).c_str(),
                                              "The RoPE head_dim must be 64"),
        return ge::GRAPH_FAILED);
    for (size_t i = 0; i + 1 < rank; ++i) {
        OP_CHECK_IF(ropeShape.GetDim(i) <= 0 || ropeShape.GetDim(i) != inputShape.GetDim(i),
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), name,
                                                             "RoPE dimensions before headDim must match query or key."),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckAttentionGradShape(gert::TilingContext* context)
{
    auto gradShape = context->GetInputShape(static_cast<size_t>(InputIndex::ATTENTION_OUT_GRAD));
    auto outShape = context->GetInputShape(static_cast<size_t>(InputIndex::ATTENTION_OUT));
    OP_CHECK_IF(!IsSameShape(gradShape, outShape),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "d_out, out",
                                                         "d_out shape must match out shape."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckRope(gert::TilingContext* context, int64_t& ropeDim)
{
    auto queryRope = context->GetOptionalInputTensor(static_cast<size_t>(InputIndex::Q_ROPE));
    auto keyRope = context->GetOptionalInputTensor(static_cast<size_t>(InputIndex::K_ROPE));
    OP_CHECK_IF((queryRope == nullptr) != (keyRope == nullptr),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "query_rope, key_rope",
                                                         "query_rope and key_rope must be provided together."),
                return ge::GRAPH_FAILED);
    if (queryRope == nullptr) {
        ropeDim = 0;
        return ge::GRAPH_SUCCESS;
    }

    const auto& queryShape = context->GetInputShape(static_cast<size_t>(InputIndex::QUERY))->GetStorageShape();
    const auto& keyShape = context->GetInputShape(static_cast<size_t>(InputIndex::KEY))->GetStorageShape();
    const auto& queryRopeShape = queryRope->GetStorageShape();
    const auto& keyRopeShape = keyRope->GetStorageShape();
    if (CheckRopeShape(context, queryRopeShape, queryShape, "query_rope") != ge::GRAPH_SUCCESS ||
        CheckRopeShape(context, keyRopeShape, keyShape, "key_rope") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto queryType = context->GetInputDesc(static_cast<size_t>(InputIndex::QUERY))->GetDataType();
    auto keyType = context->GetInputDesc(static_cast<size_t>(InputIndex::KEY))->GetDataType();
    auto queryRopeType = queryRope->GetDataType();
    auto keyRopeType = keyRope->GetDataType();
    OP_CHECK_IF((queryRopeType != ge::DT_FLOAT16 && queryRopeType != ge::DT_BF16) || queryRopeType != queryType,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "query_rope",
                                                         "query_rope must have the same FP16 or BF16 dtype as query."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF((keyRopeType != ge::DT_FLOAT16 && keyRopeType != ge::DT_BF16) || keyRopeType != keyType,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "key_rope",
                                                         "key_rope must have the same FP16 or BF16 dtype as key."),
                return ge::GRAPH_FAILED);

    auto dqRope = context->GetOutputShape(DIM_3);
    auto dkRope = context->GetOutputShape(DIM_4);
    OP_CHECK_IF(dqRope == nullptr || dqRope->GetStorageShape() != queryRopeShape,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "d_query_rope",
                                                         "d_query_rope shape must match query_rope shape."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dkRope == nullptr || dkRope->GetStorageShape() != keyRopeShape,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "d_key_rope",
                                                         "d_key_rope shape must match key_rope shape."),
                return ge::GRAPH_FAILED);
    ropeDim = DROPE_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckActualSeqLength(gert::TilingContext* context, const gert::Tensor* seq, const char* name,
                                     int64_t expectedBatch)
{
    if (seq == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(seq->GetDataType() != ge::DT_INT32,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), name, Ops::Base::ToString(seq->GetDataType()).c_str(),
                                          "INT32"),
                return ge::GRAPH_FAILED);
    const auto& shape = seq->GetStorageShape();
    if (shape.GetDimNum() != 1 || shape.GetDim(DIM_0) <= 0 ||
        (expectedBatch >= 0 && shape.GetDim(DIM_0) != expectedBatch)) {
        const auto reason = expectedBatch >= 0 ? "Expected a 1D tensor of length " + std::to_string(expectedBatch) :
                                                 "Expected a nonempty 1D tensor";
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), name, Ops::Base::ToString(shape).c_str(),
                                              reason.c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckActualSeqLengths(gert::TilingContext* context, bool isTnd, int64_t& batchSize)
{
    auto querySeq = context->GetOptionalInputTensor(static_cast<size_t>(InputIndex::ACTUAL_SEQ_Q_LEN));
    auto kvSeq = context->GetOptionalInputTensor(static_cast<size_t>(InputIndex::ACTUAL_SEQ_KV_LEN));
    if (isTnd && (querySeq == nullptr || kvSeq == nullptr)) {
        const char* missing = querySeq == nullptr ? "actual_seq_lengths_query" : "actual_seq_lengths_kv";
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), missing,
                                                 "Both sequence length tensors are required for TND");
        return ge::GRAPH_FAILED;
    }
    if (CheckActualSeqLength(context, querySeq, "actual_seq_lengths_query", isTnd ? -1 : batchSize) !=
        ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (isTnd) {
        batchSize = querySeq->GetStorageShape().GetDim(DIM_0);
    }
    return CheckActualSeqLength(context, kvSeq, "actual_seq_lengths_kv", batchSize);
}

} // namespace

ge::graphStatus SparseFlashAttentionGradBs1Regbase::GetBaseShapeInfo()
{
    const auto* query = context_->GetInputShape(static_cast<size_t>(InputIndex::QUERY));
    const auto* key = context_->GetInputShape(static_cast<size_t>(InputIndex::KEY));
    OP_CHECK_IF(query == nullptr || key == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(opName, query == nullptr ? "query" : "key"), return ge::GRAPH_FAILED);
    // input
    // TND: query [t1, n1, d]   k [t2, n2, d]  v [t2, n2, d1]   dy/attentionIn [t1, n1, d1]
    // BSND: query [b, s1, n1, d]   k [b, s2, n2, d]  v [b, s2, n2, d1]   dy/attentionIn [b, s1, n1, d1]
    const gert::Shape& queryShape = query->GetStorageShape();
    const gert::Shape& keyShape = key->GetStorageShape();
    const gert::StorageShape* valueStorageShape =
        context_->GetOptionalInputShape(static_cast<size_t>(InputIndex::VALUE));
    tmpData.kvMerge = (valueStorageShape == nullptr);
    const gert::Shape& valueShape = tmpData.kvMerge ? keyShape : valueStorageShape->GetStorageShape();
    const auto* indices = context_->GetInputShape(static_cast<size_t>(InputIndex::TOPK_INDICES));
    OP_CHECK_IF(indices == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "sparse_indices"), return ge::GRAPH_FAILED);
    const gert::Shape& indicesShape = indices->GetStorageShape();
    // sinks 输入（OPTIONAL, FP32, [N1]）：判空只在这一处，编入 tiling key bit35 HasSinks
    // 空 tensor（shape [0]）与 nullptr 等价，均视为无 sink（对应文档"为空时 sink 路径编译期消除"），
    // 否则空 sinks 会因 shape [0] != [N1] 在校验处被拒。仅用于支持无 sink 性能/执行路径。
    auto sinksTensor = context_->GetOptionalInputTensor(static_cast<size_t>(InputIndex::SINKS));
    bool sinksEmpty = false;
    if (sinksTensor != nullptr) {
        const gert::Shape& sinksShape = sinksTensor->GetStorageShape();
        sinksEmpty = (sinksShape.GetDimNum() == 1 && sinksShape.GetDim(0) == 0);
    }
    tmpData.hasSinks = (sinksTensor != nullptr) && !sinksEmpty;
    const gert::Shape& dqShape = context_->GetOutputShape(static_cast<size_t>(OutputIndex::DQ))->GetStorageShape();
    const gert::Shape& dkShape = context_->GetOutputShape(static_cast<size_t>(OutputIndex::DK))->GetStorageShape();
    auto dvOutputShape = context_->GetOutputShape(static_cast<size_t>(OutputIndex::DV));
    tmpData.deterministic = (context_->GetDeterministic() == 1);
    uint32_t dimSize = queryShape.GetDimNum();
    // attrs
    const char* inputLayout = context_->GetAttrs()->GetAttrPointer<char>(static_cast<size_t>(AttrIndex::INPUT_LAYOUT));
    if (inputLayout == nullptr || (strcmp(inputLayout, TND_STR) != 0 && strcmp(inputLayout, BSND_STR) != 0)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "layout", inputLayout == nullptr ? "null" : inputLayout,
                                              "Supported layouts are TND and BSND");
        return ge::GRAPH_FAILED;
    }
    const size_t expectedRank = strlen(inputLayout);
    if (!MatchesLayoutRank(opName, "query", queryShape, expectedRank) ||
        !MatchesLayoutRank(opName, "key", keyShape, expectedRank) ||
        !MatchesLayoutRank(opName, "sparse_indices", indicesShape, expectedRank) ||
        (!tmpData.kvMerge && !MatchesLayoutRank(opName, "value", valueShape, expectedRank))) {
        return ge::GRAPH_FAILED;
    }
    int64_t dimDq = queryShape.GetDim(dimSize - 1);
    int64_t dimDk = keyShape.GetDim(dimSize - 1);
    int64_t dimDv = valueShape.GetDim(dimSize - 1);

    auto selected_block_count = indicesShape.GetDim(dimSize - 1);
    if (selected_block_count % 1024 != 0 || selected_block_count < 1024 || selected_block_count > 8192) {
        const auto reason = "The selected block count must be a multiple of 1024 in [1024, 8192], but got " +
                            std::to_string(selected_block_count);
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "sparse_indices", Ops::Base::ToString(indicesShape).c_str(),
                                              reason.c_str());
        return ge::GRAPH_FAILED;
    }
    auto selected_block_size =
        *context_->GetAttrs()->GetAttrPointer<int64_t>(static_cast<size_t>(AttrIndex::SELECTED_BLOCK_SIZE));
    std::set<int64_t> blockSizeSupportList = {1, 8, 16, 32, 64};
    if (!blockSizeSupportList.count(selected_block_size)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "sparse_block_size", std::to_string(selected_block_size).c_str(),
                                              "Supported block sizes are 1, 8, 16, 32 and 64");
        return ge::GRAPH_FAILED;
    }

    auto sparse_mode = *context_->GetAttrs()->GetAttrPointer<int64_t>(static_cast<size_t>(AttrIndex::SPARSE_MODE));
    if (sparse_mode == 3 || sparse_mode == 0) {
        OP_LOGI(context_, "SparseFlashAttentionGrad AttenMask enable.");
        tmpData.attenEnable = true;
    } else {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "sparse_mode", std::to_string(sparse_mode).c_str(),
                                              "Supported sparse modes are 0 and 3");
        return ge::GRAPH_FAILED;
    }
    if (dimDq != D_SIZE || dimDk != D_SIZE || dimDq != dimDk) {
        const auto shapes = Ops::Base::ToString(queryShape) + " and " + Ops::Base::ToString(keyShape);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName, "query, key", shapes.c_str(),
                                               "The head_dim of query and key must both be 512");
        return ge::GRAPH_FAILED;
    }
    if (dimDq < dimDv) {
        const auto shapes = Ops::Base::ToString(queryShape) + " and " + Ops::Base::ToString(valueShape);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName, "query, value", shapes.c_str(),
                                               "The head_dim of value must not exceed the head_dim of query");
        return ge::GRAPH_FAILED;
    }
    // 对输入shape进行校验
    auto status = CheckGradOutputShape(opName, queryShape, "query", dqShape);
    if (status == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    status = CheckGradOutputShape(opName, keyShape, "key", dkShape);
    if (status == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    if (!tmpData.kvMerge) {
        if (CheckValueDtype(context_) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        OP_CHECK_IF(dvOutputShape == nullptr, ReportTilingError(opName, "OutputShape of dv is nullptr."),
                    return ge::GRAPH_FAILED);
        const gert::Shape& dvShape = dvOutputShape->GetStorageShape();
        status = CheckGradOutputShape(opName, valueShape, "value", dvShape);
        if (status == ge::GRAPH_FAILED) {
            return ge::GRAPH_FAILED;
        }
    } else if (dvOutputShape != nullptr) {
        const gert::Shape& dvShape = dvOutputShape->GetStorageShape();
        int64_t dvSize = dvShape.GetDimNum() == 0 ? 0 : 1;
        for (size_t i = 0; i < dvShape.GetDimNum(); ++i) {
            dvSize *= dvShape.GetDim(i);
        }
        if (dvShape.GetDimNum() > 0 && dvSize > 0) {
            const auto reason = "When value is omitted for KV merge, d_value must be omitted or empty, but got shape " +
                                Ops::Base::ToString(dvShape);
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName, "d_value", reason.c_str());
            return ge::GRAPH_FAILED;
        }
    }
    if (CheckAttentionGradShape(context_) != ge::GRAPH_SUCCESS ||
        CheckRope(context_, tmpData.ropeDim) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    tmpData.ropeEnable = tmpData.ropeDim != 0;

    const bool isTnd = strcmp(inputLayout, TND_STR) == 0;
    tmpData.b = isTnd ? 0 : queryShape.GetDim(DIM_0);
    if (CheckActualSeqLengths(context_, isTnd, tmpData.b) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (isTnd) {
        tmpData.t1 = queryShape.GetDim(DIM_0);
        tmpData.t2 = keyShape.GetDim(DIM_0);
        tmpData.s1 = tmpData.t1;
        tmpData.s2 = tmpData.t2;
        tmpData.n2 = keyShape.GetDim(DIM_1);
        OP_CHECK_IF(tmpData.n2 == 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "key", Ops::Base::ToString(keyShape).c_str(),
                                                          "The number of key heads must be nonzero for TND layout"),
                    return ge::GRAPH_FAILED);
        tmpData.g = queryShape.GetDim(DIM_1) / tmpData.n2;
        tmpData.layout = static_cast<uint32_t>(InputLayout::TND);
    } else { // BSND
        if (CheckAttentionInShape(context_) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        tmpData.s1 = queryShape.GetDim(DIM_1);
        tmpData.s2 = keyShape.GetDim(DIM_1);
        tmpData.n2 = keyShape.GetDim(DIM_2);
        OP_CHECK_IF(tmpData.n2 == 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "key", Ops::Base::ToString(keyShape).c_str(),
                                                          "The number of key heads must be nonzero for BSND layout"),
                    return ge::GRAPH_FAILED);
        tmpData.g = queryShape.GetDim(DIM_2) / tmpData.n2;
        tmpData.layout = static_cast<uint32_t>(InputLayout::BSND);
    }

    if (tmpData.g <= 0) {
        const auto shapes = Ops::Base::ToString(queryShape) + " and " + Ops::Base::ToString(keyShape);
        const auto reason = "The ratio of query heads to key heads must yield a positive group count, but got " +
                            std::to_string(tmpData.g);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName, "query, key", shapes.c_str(), reason.c_str());
        return ge::GRAPH_FAILED;
    }

    int64_t n1 = tmpData.n2 * tmpData.g;
    std::set<uint32_t> gSizeSupportList = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128};
    if (n1 == 96 && dimDv != D_SIZE) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "value", Ops::Base::ToString(valueShape).c_str(),
                                              "96 query heads require a value head dimension of 512");
        return ge::GRAPH_FAILED;
    }
    if (tmpData.n2 != 1 || n1 > 128 || !gSizeSupportList.count(n1)) {
        const auto shapes = Ops::Base::ToString(queryShape) + " and " + Ops::Base::ToString(keyShape);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            opName, "query, key", shapes.c_str(),
            "Key must have one head and query must have 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96 or 128 heads");
        return ge::GRAPH_FAILED;
    }

    // sinks 校验：shape 必须为 [N1]（n1 = n2*g）、dtype 必须为 FP32
    if (tmpData.hasSinks) {
        const gert::Shape& sinksShape = sinksTensor->GetStorageShape();
        if (sinksShape.GetDimNum() != 1 || sinksShape.GetDim(0) != n1) {
            const auto expectedShape = "[" + std::to_string(n1) + "]";
            OP_LOGE_FOR_INVALID_SHAPE(opName, "sinks", Ops::Base::ToString(sinksShape).c_str(), expectedShape.c_str());
            return ge::GRAPH_FAILED;
        }
        auto sinksDtype = context_->GetOptionalInputDesc(static_cast<size_t>(InputIndex::SINKS))->GetDataType();
        if (sinksDtype != ge::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_DTYPE(opName, "sinks", Ops::Base::ToString(sinksDtype).c_str(), "FLOAT");
            return ge::GRAPH_FAILED;
        }
    }

    baseParams_->set_b(tmpData.b);
    baseParams_->set_g(tmpData.g);
    baseParams_->set_isHeadNLe64(tmpData.g <= SFAG_HEAD_N_L1_RESIDENT ? 1 : 0);
    baseParams_->set_n2(tmpData.n2);
    baseParams_->set_s1(tmpData.s1);
    baseParams_->set_s2(tmpData.s2);
    // d=576 dq+drope /  d1=512 dq
    baseParams_->set_d(dimDq + tmpData.ropeDim);
    baseParams_->set_d1(dimDq);
    baseParams_->set_selectedBlockCount(selected_block_count);
    baseParams_->set_selectedBlockSize(selected_block_size);
    baseParams_->set_layout(tmpData.layout);
    baseParams_->set_sparseMode(sparse_mode);
    baseParams_->set_scaleValue(
        *context_->GetAttrs()->GetAttrPointer<float>(static_cast<size_t>(AttrIndex::SCALE_VALUE)));

    tmpData.d = baseParams_->get_d();
    tmpData.d1 = baseParams_->get_d1();
    tmpData.dataTypeSize = B32;
    tmpData.queryType =
        static_cast<uint32_t>(context_->GetInputDesc(static_cast<size_t>(InputIndex::QUERY))->GetDataType());
    tmpData.selected_block_count = static_cast<uint32_t>(selected_block_count);
    tmpData.selected_block_size = static_cast<uint32_t>(selected_block_size);

    auto ret = CheckDtypeValid(context_);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    if (tmpData.layout == static_cast<uint32_t>(InputLayout::TND)) {
        return CheckTndShapeValid(context_, tmpData.t1, tmpData.n2 * tmpData.g, tmpData.d, tmpData.d1, tmpData.n2);
    }
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE_WITH_ARCH(SparseFlashAttentionGrad, SparseFlashAttentionGradBs1Regbase,
                                   static_cast<int32_t>(Ops::Base::DAV_3510), 1);
} // namespace sfag::arch35
} // namespace optiling
