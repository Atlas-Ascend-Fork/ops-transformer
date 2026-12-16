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
 * \file mixed_quant_flash_mla_tiling_arch35.cpp
 * \brief MixedQuantFlashMla arch35 tiling implementation
 */

#include "mixed_quant_flash_mla_tiling_arch35.h"
#include <vector>
#include <algorithm>
#include <string>
#include <platform/platform_info.h>
#include <graph/utils/type_utils.h>
#include "log/log.h"
#include "../../../../../attention/common/op_host/fia_tiling_templates_registry.h"

using namespace ge;
using namespace AscendC;
namespace optiling {
namespace mixed_quant_flash_mla {

void MixedQuantFlashMlaTilingA16C4Impl::InitTilingInfo(TilingInfo* tilingInfo)
{
    qfmlaInfo_ = static_cast<QfmlaTilingInfo*>(tilingInfo);
}

bool MixedQuantFlashMlaTilingA16C4Impl::IsCapable()
{
    return qfmlaInfo_ != nullptr && IsA16C4(qfmlaInfo_->quantMode);
}

void MixedQuantFlashMlaTilingA16C4Impl::CalcScheduleMode()
{
    scheduleMode_ = ScheduleMode::BATCH_MODE;
    OP_LOGI(qfmlaInfo_->opName, "MixedQuantFlashMla(A16C4) schedule mode: %u.", static_cast<uint32_t>(scheduleMode_));
}

ge::graphStatus MixedQuantFlashMlaTilingA16C4Impl::DoOpTiling()
{
    OP_CHECK_IF(SetPlatMemoryInfo() != ge::GRAPH_SUCCESS, OP_LOGE(qfmlaInfo_->opName, "Set plat memory info fail."),
                return ge::GRAPH_FAILED);

    InitImplParam();
    FillTiling();
    CalcScheduleMode();
    CalcWorkspaceSize();
    GenTilingKey();

    if ((SetNumBlocks(numBlocks_) != ge::GRAPH_SUCCESS) || (SetTilingKey(tilingKey_) != ge::GRAPH_SUCCESS) ||
        (SetWorkspaceSize(workspaceSize_) != ge::GRAPH_SUCCESS) || (SetTilingData(tilingData_) != ge::GRAPH_SUCCESS) ||
        (SetScheduleMode(scheduleMode_) != ge::GRAPH_SUCCESS)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MixedQuantFlashMlaTilingA16C4Impl::SetPlatMemoryInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, OP_LOGE(qfmlaInfo_->opName, "The platformInfoPtr is null!"),
                return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    platformInfo_.aivNum = ascendcPlatform.GetCoreNumAiv();
    platformInfo_.aicNum = ascendcPlatform.GetCoreNumAic();
    OP_CHECK_IF(platformInfo_.aicNum == 0, OP_LOGE(qfmlaInfo_->opName, "AIC count is zero"), return ge::GRAPH_FAILED);
    platformInfo_.cvRatio = platformInfo_.aivNum / platformInfo_.aicNum;
    platformInfo_.coreNum = platformInfo_.aivNum;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, platformInfo_.ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, platformInfo_.l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, platformInfo_.l0cSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, platformInfo_.l0aSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, platformInfo_.l0bSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, platformInfo_.l2Size);

    if (IsA16C4(qfmlaInfo_->quantMode)) {
        OP_CHECK_IF(
            ascendcPlatform.GetCurNpuArch() != NpuArch::DAV_3510 ||
                platformInfo_.aivNum != qfmla_a16c4::kCvRatio * platformInfo_.aicNum ||
                platformInfo_.l1Size < qfmla_a16c4::kRequiredL1Bytes ||
                platformInfo_.ubSize < qfmla_a16c4::kRequiredUbBytes ||
                platformInfo_.l0aSize < qfmla_a16c4::kL0aBytes || platformInfo_.l0bSize < qfmla_a16c4::kL0bBytes ||
                platformInfo_.l0cSize < qfmla_a16c4::kL0cBytes,
            OP_LOGE(qfmlaInfo_->opName, "A16C4 requires arch35 CV=2, L1 >= %u B, UB >= %u B and supported L0 sizes",
                    qfmla_a16c4::kRequiredL1Bytes, qfmla_a16c4::kRequiredUbBytes),
            return ge::GRAPH_FAILED);
    }
    platformInfo_.defaultSysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    OP_LOGI(qfmlaInfo_->opName, "MLA AIV:%u AIC:%u L0A:%lu L0B:%lu L0C:%lu UB:%lu L1:%lu L2:%lu", platformInfo_.aivNum,
            platformInfo_.aicNum, platformInfo_.l0aSize, platformInfo_.l0bSize, platformInfo_.l0cSize,
            platformInfo_.ubSize, platformInfo_.l1Size, platformInfo_.l2Size);

    return ge::GRAPH_SUCCESS;
}

void MixedQuantFlashMlaTilingA16C4Impl::InitImplParam()
{
    if (IsA16C4(qfmlaInfo_->quantMode)) {
        tilingData_ = {}; // A16C4 ABI includes zeroed unused fields.
    }
    // Online static compilation provides input shapes without runtime tensor data.
    const auto* cuSeqLenQShape = qfmlaInfo_->opParamInfo.cuSeqlensQ.shape;
    cuSeqLenQFlag_ = cuSeqLenQShape != nullptr && cuSeqLenQShape->GetStorageShape().GetShapeSize() > 0;
    const auto* seqUsedQShape = qfmlaInfo_->opParamInfo.sequsedQ.shape;
    seqUsedQFlag_ = seqUsedQShape != nullptr && seqUsedQShape->GetStorageShape().GetShapeSize() > 0;

    CalcNumBlocks(platformInfo_.aicNum);
}

uint32_t MixedQuantFlashMlaTilingA16C4Impl::CalcA16C4WorkCoreNum(uint32_t aicNum) const
{
    const uint64_t m = static_cast<uint64_t>(qfmlaInfo_->s1Size) * qfmlaInfo_->gSize;
    return qfmla_a16c4::CalcSchedule(qfmlaInfo_->bSize, m, qfmlaInfo_->s2Size, aicNum,
                                     qfmla_a16c4::IsFiaM12Profile(qfmlaInfo_->bSize, qfmlaInfo_->s1Size,
                                                                  qfmlaInfo_->gSize, qfmlaInfo_->s2Size))
        .aic;
}

bool MixedQuantFlashMlaTilingA16C4Impl::UseA16C4SplitM32(uint32_t aicNum) const
{
    constexpr auto history = qfmla_a16c4::kMaxTilesWithoutFd * qfmla_a16c4::kKvTileRows;
    const auto& q = *qfmlaInfo_;
    const bool threePages =
        qfmla_a16c4::ThreePageQuerySplit(q.bSize, static_cast<uint64_t>(q.maxSeqQ) * q.gSize, q.maxSeqKv);
    if (q.npuArch != NpuArch::DAV_3510 || !IsA16C4(q.quantMode) ||
        q.opParamInfo.query.desc->GetDataType() != ge::DT_BF16 || q.layoutQ != QfmlaLayout::TND ||
        q.layoutOut != QfmlaOutLayout::TND || q.bSize <= 0 || static_cast<uint64_t>(q.bSize) > aicNum ||
        q.n2Size != 1 || seqUsedQFlag_ || !cuSeqLenQFlag_ || q.qTSize <= 0 ||
        static_cast<uint64_t>(q.qTSize) != static_cast<uint64_t>(q.bSize) * q.maxSeqQ ||
        q.blockSize != qfmla_a16c4::kKvTileRows ||
        q.maxBlockNumPerBatch != qfmla_a16c4::kMaxTilesWithoutFd + static_cast<uint32_t>(threePages) ||
        q.maxSeqKv <= qfmla_a16c4::kKvTileRows || (!threePages && q.maxSeqKv > history) || q.s2Size != q.maxSeqKv) {
        return false;
    }
    const auto m = static_cast<uint64_t>(q.maxSeqQ) * q.gSize;
    // Split a logical M64 into two equal, 8-row aligned slices. A single
    // hardware half (M <= 32) has no second serial Q/PV half to remove.
    constexpr uint32_t rowGranularity = 16;
    if (q.bSize > 1 && m > rowGranularity) {
        return false;
    }
    const bool twoCompact = m > rowGranularity && m <= qfmla_a16c4::kCubeHalfRows && m % (rowGranularity / 2) == 0;
    if (m > rowGranularity && !twoCompact && (m <= qfmla_a16c4::kCubeHalfRows || m % rowGranularity != 0)) {
        return false;
    }
    const auto physicalAic = m <= rowGranularity ?
                                 static_cast<uint32_t>(q.bSize) :
                                 qfmla_a16c4::CeilDiv(m, qfmla_a16c4::kMRows) * qfmla_a16c4::kCubeHalves;
    // Dense, complete tiles already provide substantial natural parallelism;
    // replicating preparation beyond half of the available AICs costs more
    // than removing the second query half. Tail tiles retain the split path.
    if (m % qfmla_a16c4::kMRows == 0 && physicalAic > aicNum / 2U) {
        return false;
    }
    return physicalAic <= aicNum && physicalAic * qfmla_a16c4::kCvRatio <= platformInfo_.aivNum;
}

void MixedQuantFlashMlaTilingA16C4Impl::CalcNumBlocks(uint32_t aicNum)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    uint32_t blockAic = aicNum;
    if (IsA16C4(qfmlaInfo_->quantMode)) {
        blockAic = CalcA16C4WorkCoreNum(aicNum);
        if (UseA16C4SplitM32(aicNum) && static_cast<uint64_t>(qfmlaInfo_->maxSeqQ) * qfmlaInfo_->gSize > 16U) {
            blockAic *= qfmla_a16c4::kCubeHalves;
        }
    }
    auto aivNum = blockAic * platformInfo_.cvRatio;

    numBlocks_ = ascendcPlatform.CalcTschBlockDim(aivNum, blockAic, aivNum);
    OP_LOGI(qfmlaInfo_->opName, "MLA MixedQuantFlashMla block dim: %u (workAic %u) aiv Num: %u aic Num: %u.",
            numBlocks_, blockAic, aivNum, aicNum);
}

void MixedQuantFlashMlaTilingA16C4Impl::UpdateTilingKeyLayout()
{
    tilingKeyInfo_.inputLayout = InOutLayoutType_TND_TND;
}

void MixedQuantFlashMlaTilingA16C4Impl::UpdateTilingKeyConfig()
{
    const auto& q = *qfmlaInfo_;
    if (qfmla_a16c4::IsFiaM12Profile(q.bSize, q.s1Size, q.gSize, q.s2Size)) {
        tilingKeyInfo_.config = QFMLA_A16C4_CONFIG_FIA_M12;
        return;
    }
    tilingKeyInfo_.config =
        UseA16C4SplitM32(platformInfo_.aicNum) ? QFMLA_A16C4_CONFIG_SPLIT_M32 : QFMLA_A16C4_CONFIG_M64;
}

void MixedQuantFlashMlaTilingA16C4Impl::UpdateTilingKeyKvLayout()
{
    tilingKeyInfo_.kvLayoutType = KvLayoutType_PA_BNBD;
}

void MixedQuantFlashMlaTilingA16C4Impl::UpdateTilingKeyQuantMode()
{
    // tiling key 的 QuantMode 与 quant_mode 属性一致（本算子 A16C4: quant_mode=3）。
    tilingKeyInfo_.quantMode = static_cast<uint64_t>(qfmlaInfo_->quantMode);
}

void MixedQuantFlashMlaTilingA16C4Impl::UpdateTilingKeyInfo()
{
    UpdateTilingKeyLayout();
    UpdateTilingKeyConfig();
    UpdateTilingKeyQuantMode();
    tilingKeyInfo_.hasAttenMask = qfmlaInfo_->attnMaskFlag;
    UpdateTilingKeyKvLayout();
    // MLA 分核由 metadata 算子完成。FlashDecode（FD，分片归约路径）能力在编译期常开
    // （IsFd=true），运行时是否实际执行 FD 由 kernel 读取 metadata 决定。
    tilingKeyInfo_.isFd = true;
}

void MixedQuantFlashMlaTilingA16C4Impl::GenTilingKey()
{
    UpdateTilingKeyInfo();
    tilingKey_ = GET_TPL_TILING_KEY(tilingKeyInfo_.inputLayout, tilingKeyInfo_.config, tilingKeyInfo_.quantMode,
                                    tilingKeyInfo_.hasAttenMask, tilingKeyInfo_.kvLayoutType, tilingKeyInfo_.isFd);

    OP_LOGI(qfmlaInfo_->opName, "MLA The tilingkey is %llu.", tilingKey_);
    OP_LOGI(qfmlaInfo_->opName,
            "MLA The tilingkey param is inOutLayoutType: %llu, config: %llu, quantMode: %llu, "
            "hasAttenMask: %u, kvLayoutType: %llu, isFd: %u.",
            tilingKeyInfo_.inputLayout, tilingKeyInfo_.config, tilingKeyInfo_.quantMode, tilingKeyInfo_.hasAttenMask,
            tilingKeyInfo_.kvLayoutType, tilingKeyInfo_.isFd);
}

void MixedQuantFlashMlaTilingA16C4Impl::CalcWorkspaceSize()
{
    size_t sysWorkspaceSize = platformInfo_.defaultSysWorkspaceSize;
    workspaceSize_ = sysWorkspaceSize;

    // 每个 AIC 固定产出两个 64 行的 FlashDecode（FD）partial（分片部分和）；
    // A16C4 不需要在此之外额外的 preload/accum 区域。
    const uint32_t partialRows = platformInfo_.aicNum * qfmla_a16c4::kMaxPartialsWrittenPerAic * qfmla_a16c4::kMRows;
    tilingData_.workspaceParams.accumOutSize = partialRows * qfmla_a16c4::kValueDim;
    tilingData_.workspaceParams.logSumExpSize = partialRows * qfmla_a16c4::kFp32BlockElements;
    workspaceSize_ += (static_cast<uint64_t>(tilingData_.workspaceParams.accumOutSize) +
                       qfmla_a16c4::kFdStatCount * tilingData_.workspaceParams.logSumExpSize) *
                      sizeof(float);
}

void MixedQuantFlashMlaTilingA16C4Impl::FillTiling()
{
    ComputeTilingData();
    SetQfmlaTilingData();
    PrintAllTilingData();
}

void MixedQuantFlashMlaTilingA16C4Impl::ComputeTilingData()
{
    tilingData_.attenMaskParams.maskMode = static_cast<uint8_t>(qfmlaInfo_->maskMode);

    if (qfmlaInfo_->attnMaskFlag) {
        tilingData_.attenMaskParams.attenMaskS1Size = static_cast<uint32_t>(qfmlaInfo_->attenMaskS1Size);
        tilingData_.attenMaskParams.attenMaskS2Size = static_cast<uint32_t>(qfmlaInfo_->attenMaskS2Size);
    } else {
        tilingData_.attenMaskParams.attenMaskS1Size = 0;
        tilingData_.attenMaskParams.attenMaskS2Size = 0;
    }

    // A16C4 仅支持 PA_BBND / PA_BNBD 两种 paged KV 布局
    tilingData_.pageAttentionParams.paLayoutType = (qfmlaInfo_->layoutKv == QfmlaKvLayout::PA_BBND) ? 0U : 1U;
}

void MixedQuantFlashMlaTilingA16C4Impl::SetQfmlaTilingData()
{
    tilingData_.baseParams.bSize = static_cast<uint32_t>(qfmlaInfo_->bSize);
    tilingData_.baseParams.t1Size = static_cast<uint32_t>(qfmlaInfo_->qTSize);
    tilingData_.baseParams.t2Size = static_cast<uint32_t>(qfmlaInfo_->t2Size);
    tilingData_.baseParams.n1Size = static_cast<uint32_t>(qfmlaInfo_->n1Size);
    tilingData_.baseParams.n2Size = static_cast<uint32_t>(qfmlaInfo_->n2Size);
    tilingData_.baseParams.gSize = static_cast<uint32_t>(qfmlaInfo_->gSize);
    tilingData_.baseParams.s1Size = static_cast<uint32_t>(qfmlaInfo_->s1Size);
    tilingData_.baseParams.s2Size = static_cast<uint32_t>(qfmlaInfo_->s2Size);
    tilingData_.baseParams.dSize = static_cast<uint32_t>(qfmlaInfo_->headDimQk);
    tilingData_.baseParams.dSizeV = static_cast<uint32_t>(qfmlaInfo_->headDimV);
    tilingData_.baseParams.scaleValue = qfmlaInfo_->softmaxScale;
    // act_seq分裂: cu_seqlens_q（TND时必传）与seqused_q（可选）
    tilingData_.baseParams.cuSeqLensQSize = cuSeqLenQFlag_ ? static_cast<uint32_t>(qfmlaInfo_->bSize + 1) : 0;
    tilingData_.baseParams.seqUsedQSize = seqUsedQFlag_ ? static_cast<uint32_t>(qfmlaInfo_->bSize) : 0;
    tilingData_.baseParams.isSoftMaxLseEnable = qfmlaInfo_->returnSoftmaxLse;
    tilingData_.baseParams.isMetadataEnable = qfmlaInfo_->metadataFlag;
    // A16C4 uses the work-based grid (numBlocks_ == capped AIC count) so the kernel
    // core guard, launched block dim and metadata core arrays stay consistent.
    tilingData_.baseParams.coreNum = numBlocks_;
    tilingData_.baseParams.outputLayout = static_cast<uint32_t>(qfmlaInfo_->layoutOut);

    tilingData_.baseParams.keyStrides = {};

    tilingData_.pageAttentionParams.blockSize = static_cast<uint32_t>(qfmlaInfo_->blockSize);
    tilingData_.pageAttentionParams.maxBlockNumPerBatch = static_cast<uint32_t>(qfmlaInfo_->maxBlockNumPerBatch);

    const int64_t outSize = qfmlaInfo_->qTSize * qfmlaInfo_->n1Size * qfmla_a16c4::kValueDim;
    const int64_t lseSize = qfmlaInfo_->returnSoftmaxLse ? qfmlaInfo_->qTSize * qfmlaInfo_->n1Size : 0;
    uint32_t singleCoreSize = (outSize + platformInfo_.aivNum - 1) / (platformInfo_.aivNum);
    tilingData_.emptyTensorParams.singleCoreSize = singleCoreSize;
    tilingData_.emptyTensorParams.totalOutputSize = static_cast<uint64_t>(std::max(outSize, static_cast<int64_t>(0)));
    tilingData_.emptyTensorParams.totalSoftMaxLseOutputSize =
        static_cast<uint64_t>(std::max(lseSize, static_cast<int64_t>(0)));
    tilingData_.emptyTensorParams.needInit = CheckNeedInitOutput();
}

bool MixedQuantFlashMlaTilingA16C4Impl::CheckNeedInitOutput() const
{
    // seqused_q存在时，可能存在无效行，需要init输出
    if (seqUsedQFlag_) {
        return true;
    }
    if (qfmlaInfo_->maskMode == QFMLA_MASK_MODE_NO_MASK) {
        return false;
    }
    if (qfmlaInfo_->maskMode == QFMLA_MASK_MODE_CAUSAL) {
        return qfmlaInfo_->s1Size > qfmlaInfo_->s2Size;
    }
    return false;
}

ge::graphStatus MixedQuantFlashMlaTilingA16C4Impl::SetTilingData(MixedQuantFlashMlaTilingData& tilingData)
{
    MixedQuantFlashMlaTilingData* tiling = context_->GetTilingData<MixedQuantFlashMlaTilingData>();
    OP_CHECK_IF(tiling == nullptr, OP_LOGE(qfmlaInfo_->opName, "The tiling data is nullptr"), return ge::GRAPH_FAILED);
    *tiling = tilingData;
    return ge::GRAPH_SUCCESS;
}

void MixedQuantFlashMlaTilingA16C4Impl::PrintAllTilingData()
{
    MixedQuantFlashMlaBaseParams& params = tilingData_.baseParams;
    MixedQuantFlashMlaAttenMaskParams& maskParams = tilingData_.attenMaskParams;
    MixedQuantFlashMlaPageAttentionParams& paParams = tilingData_.pageAttentionParams;
    MixedQuantFlashMlaWorkspaceParams& wsParams = tilingData_.workspaceParams;

    OP_LOGD(qfmlaInfo_->opName, "MLA bSize:%d", params.bSize);
    OP_LOGD(qfmlaInfo_->opName, "MLA t1Size:%d", params.t1Size);
    OP_LOGD(qfmlaInfo_->opName, "MLA t2Size:%d", params.t2Size);
    OP_LOGD(qfmlaInfo_->opName, "MLA n1Size:%d", params.n1Size);
    OP_LOGD(qfmlaInfo_->opName, "MLA n2Size:%d", params.n2Size);
    OP_LOGD(qfmlaInfo_->opName, "MLA gSize:%d", params.gSize);
    OP_LOGD(qfmlaInfo_->opName, "MLA s1Size:%d", params.s1Size);
    OP_LOGD(qfmlaInfo_->opName, "MLA s2Size:%d", params.s2Size);
    OP_LOGD(qfmlaInfo_->opName, "MLA dSize:%d", params.dSize);
    OP_LOGD(qfmlaInfo_->opName, "MLA dSizeV:%d", params.dSizeV);
    OP_LOGD(qfmlaInfo_->opName, "MLA cuSeqLensQSize:%d", params.cuSeqLensQSize);
    OP_LOGD(qfmlaInfo_->opName, "MLA seqUsedQSize:%d", params.seqUsedQSize);
    OP_LOGD(qfmlaInfo_->opName, "MLA scaleValue:%f", params.scaleValue);
    OP_LOGD(qfmlaInfo_->opName, "MLA isSoftMaxLseEnable:%d", params.isSoftMaxLseEnable);
    OP_LOGD(qfmlaInfo_->opName, "MLA isMetadataEnable:%d", params.isMetadataEnable);
    OP_LOGD(qfmlaInfo_->opName, "MLA coreNum:%d", params.coreNum);
    OP_LOGD(qfmlaInfo_->opName, "MLA outputLayout:%d", params.outputLayout);

    OP_LOGD(qfmlaInfo_->opName, "MLA maskMode:%d", maskParams.maskMode);
    OP_LOGD(qfmlaInfo_->opName, "MLA attenMaskS1Size:%d", maskParams.attenMaskS1Size);
    OP_LOGD(qfmlaInfo_->opName, "MLA attenMaskS2Size:%d", maskParams.attenMaskS2Size);

    OP_LOGD(qfmlaInfo_->opName, "MLA paLayoutType:%d", paParams.paLayoutType);
    OP_LOGD(qfmlaInfo_->opName, "MLA blockSize:%d", paParams.blockSize);
    OP_LOGD(qfmlaInfo_->opName, "MLA maxBlockNumPerBatch:%d", paParams.maxBlockNumPerBatch);

    OP_LOGD(qfmlaInfo_->opName, "MLA accumOutSize:%d", wsParams.accumOutSize);
    OP_LOGD(qfmlaInfo_->opName, "MLA logSumExpSize:%d", wsParams.logSumExpSize);

    OP_LOGD(qfmlaInfo_->opName, "MLA needInit:%d", tilingData_.emptyTensorParams.needInit);

    OP_LOGD(qfmlaInfo_->opName, "MLA tilingKey:%llu", tilingKey_);
}

} // namespace mixed_quant_flash_mla

using mixed_quant_flash_mla::MixedQuantFlashMlaTilingA16C4Impl;

REGISTER_TILING_TEMPLATE_FIA(MixedQuantFlashMla, MixedQuantFlashMlaTilingA16C4Impl,
                             std::vector<int32_t>({static_cast<int32_t>(NpuArch::DAV_3510)}), 200);
} // namespace optiling
