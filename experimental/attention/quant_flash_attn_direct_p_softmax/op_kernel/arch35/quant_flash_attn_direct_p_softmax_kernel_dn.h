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
 * \file quant_flash_attn_direct_p_softmax_kernel_dn.h
 * \brief
 */

#ifndef QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_QUANT_FLASH_ATTN_DIRECT_P_SOFTMAX_KERNEL_DN_H_
#define QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_QUANT_FLASH_ATTN_DIRECT_P_SOFTMAX_KERNEL_DN_H_

#ifndef CRA_PIPELINE_QK_LOOKAHEAD
#define CRA_PIPELINE_QK_LOOKAHEAD 1
#endif
#if CRA_PIPELINE_QK_LOOKAHEAD != 0 && CRA_PIPELINE_QK_LOOKAHEAD != 1
#error "CRA_PIPELINE_QK_LOOKAHEAD must be 0 or 1"
#endif

#ifndef CRA_GMAX_EARLY
#define CRA_GMAX_EARLY 0
#endif
#if CRA_GMAX_EARLY != 0 && CRA_GMAX_EARLY != 1
#error "CRA_GMAX_EARLY must be 0 or 1"
#endif

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_vec_intf.h"
#include "kernel_cube_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "quant_flash_attn_direct_p_softmax_template_tiling_key.h"
#include "quant_flash_attn_direct_p_softmax_common_def.h"
#include "cra_config.h"
#include "cra_small_fd_policy.h"
#if CRA_ENTRY_METADATA_PREFETCH_ENABLE
#include "c_api/cache_ctrl/cache_ctrl.h"
#endif
#if CRA_QROW64_HYBRID_ENABLE
#include "cra_scalar_fallback_message.h"
#endif
#if CRA_QROW64_V20_ENABLE
#include "cra_qrow64_v20_executor.h"
#endif
#if CRA_TILE_READY_EXECUTOR_ENABLE
#include "cra_tile_ready_executor.h"
#endif
#if CRA_KV_PARTIAL_PV_STREAM_ENABLE
#include "cra_kv_partial_pv_executor.h"
#endif
#if CRA_KV_PARTIAL_PV_S3_STREAM_ENABLE
#include "cra_kv_partial_pv_s3_executor.h"
#endif
#if CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE
#include "cra_kv_partial_pv_dense_s3_executor.h"
#endif
#include "../../common/op_kernel/const_def.h"

using namespace optiling;
using namespace AscendC;
using namespace AttentionCommon;

namespace QFA_DIRECT_P_SOFTMAX_KERNEL {

template <typename QFAT, typename CubeBlock, typename VectorBlock>
class QuantFlashAttnDirectPSoftmaxKernelDn {
public:
    using QUANT_T = typename QFAT::quantType;
    using SCALE_T = typename QFAT::scaleType;
    using OUT_T = typename QFAT::outputType;
    using SEQLEN_T = uint32_t;
    static constexpr bool SOFTMAX_DN = true;
    static constexpr bool PAGE_ATTENTION = QFAT::pageAttention;
    static constexpr bool HAS_MASK = QFAT::hasMask;
    static constexpr QFA_DIRECT_P_SOFTMAX_LAYOUT LAYOUT_Q = QFAT::qLayout;
    static constexpr QFA_DIRECT_P_SOFTMAX_LAYOUT LAYOUT_KV = QFAT::kvLayout;
    static constexpr QFA_DIRECT_P_SOFTMAX_LAYOUT LAYOUT_OUT = QFAT::outLayout;

    static constexpr uint32_t mBaseSize = 128;
    static constexpr uint32_t s2BaseSize = 256;
    static constexpr uint32_t dBaseSize = 128;
    static constexpr uint32_t dVBaseSize = 128;

    static constexpr uint8_t SYNC_MODE_2 = 2;
    static constexpr uint8_t SYNC_MODE_4 = 4;
    static constexpr uint16_t CROSS_CORE_SYNC_V1_C1[2] = {9, 10};
    static constexpr uint16_t CROSS_CORE_SYNC_BUF0_GMAX_UB_TO_L1 = 5;
    static constexpr uint16_t CROSS_CORE_SYNC_BUF1_GMAX_UB_TO_L1 = 6;
    static constexpr uint16_t CROSS_CORE_SYNC_BUF0_GMAX_L1_TO_UB = 7;
    static constexpr uint16_t CROSS_CORE_SYNC_BUF1_GMAX_L1_TO_UB = 8;
    static constexpr uint16_t CROSS_CORE_SYNC_PSCALE_C2_0 = 3;
    static constexpr uint16_t CROSS_CORE_SYNC_PSCALE_C2_1 = 4;
    static constexpr uint16_t CROSS_CORE_SYNC_C2_V2 = 2;
    static constexpr uint16_t CROSS_CORE_SYNC_V2_C2 = 1;
    static_assert(SYNC_MODE_4 == CRA_OUTPUT_ACK_SYNC_MODE && CROSS_CORE_SYNC_V2_C2 == CRA_OUTPUT_ACK_FLAG,
                  "Output ACK mapping mismatch");
    static constexpr uint16_t CROSS_CORE_SYNC_UB_L1 = 0;

    // P is held in 20 physical L1 slots.  The scheduler therefore uses that
    // storage capacity as an explicit task queue, but it does not impose a
    // fixed delayed-task distance.  A PV task is retired as soon as its
    // group's scale is ready and its P slot has been consumed.
    static constexpr uint32_t GROUP_TILE_COUNT = 16;
    static constexpr uint32_t P_RING_SLOT_COUNT = 20;
    // Keep one descriptor beyond the physical P ring.  It lets a turn retire
    // P_{i-20} and issue QK_i without overwriting the descriptor that is still
    // being consumed by the PV stage.
    static constexpr uint32_t TASK_QUEUE_CAPACITY = P_RING_SLOT_COUNT + 1;
    // Do not retire P before the producer has crossed the complete physical
    // ring.  This is a buffer-ownership bound, rather than a heuristic delay.
    static constexpr uint32_t P_RING_OWNERSHIP_WINDOW = P_RING_SLOT_COUNT;
    static constexpr uint32_t SUB_S2_BASE_SIZE = s2BaseSize / 2;

    ConstInfo constInfo;
    const FlashAttnTilingData* __restrict tilingData;

    // metadata
    GlobalTensor<uint32_t> faMetaDataGm;
    GlobalTensor<uint32_t> fdMetaDataGm;
    uint32_t sectionNum_ = 0;
    bool useSmallFdReschedule_ = false;
    // fa metadata
    uint32_t bN2Start_ = 0;
    uint32_t bN2End_ = 0;
    uint32_t gS1OStart_ = 0;
    uint32_t gS1OEnd_ = 0;
    uint32_t s2OStart_ = 0;
    uint32_t s2OEnd_ = 0;
    uint32_t coreFirstTmpOutWsPos_ = 0;
    uint32_t s2FirstStartVecCore = 0;
    uint32_t tileLoopIdx = 1;
    uint32_t tileMaxIdx = 3;
    uint32_t updateScaleNum = 3;
    // fd metadata
    FDparams fdParams_;

    // schduler params
    uint64_t actSeqLensKv = 0;
    uint64_t actSeqLensQ = 0;
    uint32_t curS2Start = 0;
    uint32_t curS2End = 0;
    uint32_t prevBIdx = 0;
    uint32_t prevBN2Idx = 0;
    uint32_t prevGS1Idx = 0;
    uint32_t mloop = 0;
    uint32_t pscaleNum = 0;
    uint32_t nextScaleTask = 0;
    uint32_t nextPvTask = 0;
    uint32_t readyPvTaskCount = 0;
#if CRA_TILE_STREAM_ENABLE
    static constexpr uint32_t NO_BOOTSTRAP_TAIL = 0xffffffffU;
    uint32_t pendingBootstrapTail = NO_BOOTSTRAP_TAIL;
    uint32_t readyPrefix = 0;
#endif
    bool headS2Split = false;
    bool tailS2Split = false;

    SeqLensTool<LAYOUT_Q, SEQLEN_T> qSeqLensTool;
    SeqLensTool<LAYOUT_KV, SEQLEN_T> kvSeqLensTool;

#if CRA_QK_ORIENTATION_ENABLE
    bool useOrientedQK_ = false;

    __aicore__ inline bool EligibleForQkOrientation(__gm__ uint8_t* seqUsedKv)
    {
        if constexpr (HAS_MASK || PAGE_ATTENTION ||
                      (LAYOUT_Q != QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD &&
                       LAYOUT_Q != QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) ||
                      (LAYOUT_KV != QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD &&
                       LAYOUT_KV != QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) ||
                      (!CRA_PV_L0AB_ALIAS_ENABLE && !CRA_KV_OVERLAP_ENABLE)) {
            return false;
        } else {
            if (constInfo.dSize != 128 || constInfo.dSizeV != 128 || constInfo.bSize == 0 || constInfo.n2Size == 0 ||
                constInfo.gSize == 0 || constInfo.coreNum == 0 || constInfo.kvSeqUsedSize > 1 ||
                (constInfo.kvSeqUsedSize == 1 && seqUsedKv == nullptr)) {
                return false;
            }
            const uint64_t length = kvSeqLensTool.GetActualSeqLength(0);
            bool lengthSupported = length % s2BaseSize == 0;
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
            // Only the checked D128/G1, nonmask/nonpage Q64 path gains tail
            // support. Other legacy generic shapes retain their old choice.
            lengthSupported = lengthSupported || constInfo.gSize == 1U;
#endif
            return length > 0 && length <= constInfo.s2Size && lengthSupported;
        }
    }
#endif

    CubeBlock cubeBlock;
    VectorBlock vectorBlock;
#if CRA_TILE_READY_EXECUTOR_ENABLE
    bool useTileReadyExecutor_ = false;
#endif
#if CRA_KV_PARTIAL_PV_STREAM_ENABLE
    bool usePartialPvExecutor_ = false;
#endif
#if CRA_KV_PARTIAL_PV_S3_STREAM_ENABLE
    bool usePartialPvS3Executor_ = false;
#endif
#if CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE
    bool usePartialPvDenseS3Executor_ = false;
#endif

    __aicore__ inline QuantFlashAttnDirectPSoftmaxKernelDn()
        : cubeBlock(constInfo, qSeqLensTool, kvSeqLensTool),
          vectorBlock(constInfo, qSeqLensTool, kvSeqLensTool){};
    __aicore__ inline void Init(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                __gm__ uint8_t* dequantScaleQuery, __gm__ uint8_t* dequantScaleKey,
                                __gm__ uint8_t* dequantScaleValue, __gm__ uint8_t* blockTable,
                                __gm__ uint8_t* cuSeqlensQ, __gm__ uint8_t* cuSeqlensKv, __gm__ uint8_t* seqUsedQ,
                                __gm__ uint8_t* seqUsedKv, __gm__ uint8_t* attenMask, __gm__ uint8_t* learnableSink,
                                __gm__ uint8_t* softmaxLse, __gm__ uint8_t* attentionOut, __gm__ uint8_t* workspace,
                                __gm__ uint8_t* fiaMetaData, const FlashAttnTilingData* __restrict tiling)
    {
        this->tilingData = tiling;
#if CRA_ENTRY_METADATA_PREFETCH_ENABLE
        // These are the same read-only lines consumed by admission below.
        // Issue hints before waiting for the metadata header / InitConstInfo;
        // no UB storage, data changes, or extra synchronization is involved.
        if ((reinterpret_cast<uint64_t>(fiaMetaData) & 63U) == 0U) {
            asc_datacache_preload(reinterpret_cast<__gm__ uint64_t*>(fiaMetaData), int64_t(0));
            asc_datacache_preload(reinterpret_cast<__gm__ uint64_t*>(fiaMetaData), int64_t(FA_METADATA_HEADER_OFFSET));
        }
        if (seqUsedQ != nullptr && (reinterpret_cast<uint64_t>(seqUsedQ) & 63U) == 0U) {
            asc_datacache_preload(reinterpret_cast<__gm__ uint64_t*>(seqUsedQ), int64_t(0));
        }
        if (seqUsedKv != nullptr && (reinterpret_cast<uint64_t>(seqUsedKv) & 63U) == 0U) {
            asc_datacache_preload(reinterpret_cast<__gm__ uint64_t*>(seqUsedKv), int64_t(0));
        }
#endif

        sectionNum_ = ((__gm__ uint32_t*)fiaMetaData)[0];

        faMetaDataGm.SetGlobalBuffer((__gm__ uint32_t*)(fiaMetaData + FA_METADATA_HEADER_OFFSET),
                                     FA_AIC_CORE_NUM * 16U * sectionNum_);
        fdMetaDataGm.SetGlobalBuffer(
            (__gm__ uint32_t*)(fiaMetaData + FA_METADATA_HEADER_OFFSET +
                               FLASH_ATTN_METADATA_SIZE * FA_AIC_CORE_NUM * sectionNum_ * sizeof(uint32_t)),
            FA_AIV_CORE_NUM * 16U * sectionNum_);

        InitConstInfo();
        useSmallFdReschedule_ = CraSmallFdEligible < !HAS_MASK && !PAGE_ATTENTION &&
                                LAYOUT_Q == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD &&
                                LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD &&
                                LAYOUT_OUT == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD > (fiaMetaData, *tiling, learnableSink);
        // All physical AIVs still enter ClearOutput's SyncAll. Only the first
        // cube and its two vector subcores compute the complete KV range.
        if (useSmallFdReschedule_)
            constInfo.coreNum = 1U;

        qSeqLensTool.Init(cuSeqlensQ, constInfo.qCuSeqLensSize, seqUsedQ, constInfo.qSeqUsedSize, constInfo.maxSeqlenQ);
        kvSeqLensTool.Init(cuSeqlensKv, constInfo.kvCuSeqLensSize, seqUsedKv, constInfo.kvSeqUsedSize,
                           constInfo.maxSeqlenKv);
#if CRA_QK_ORIENTATION_ENABLE
        useOrientedQK_ = EligibleForQkOrientation(seqUsedKv);
#endif
#if CRA_TILE_READY_EXECUTOR_ENABLE
        useTileReadyExecutor_ = EligibleForTileReadyExecutor();
#if CRA_KV_PARTIAL_PV_STREAM_ENABLE
        usePartialPvExecutor_ = EligibleForPartialPvExecutor();
#if CRA_KV_PARTIAL_PV_S3_STREAM_ENABLE
        usePartialPvS3Executor_ = usePartialPvExecutor_;
#if CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE
        usePartialPvDenseS3Executor_ = usePartialPvS3Executor_;
#endif
#endif
#endif
#if CRA_KV_OVERLAP_ENABLE
        // The alias=0 orientation exception belongs only to this executor.
        // Ineligible invocations retain the original non-oriented fallback.
        if (!useTileReadyExecutor_) {
            useOrientedQK_ = false;
        }
#endif
#endif

        if ASCEND_IS_AIC {
            cubeBlock.InitInput(query, key, value, dequantScaleQuery, dequantScaleKey, dequantScaleValue, blockTable);
#if CRA_QROW64_CUBE_RESCALE_ENABLE
            cubeBlock.Q64V20InitRescaleOutput(attentionOut);
#endif
        } else {
            vectorBlock.InitInput(attentionOut);
#if CRA_STAGE_DEBUG_CAPTURE
            vectorBlock.SetStageDebugCapture(workspace);
#endif
#if CRA_QROW64_V20_ENABLE && CRA_QROW64_UB_CLEAN_ENABLE && CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE
            vectorBlock.UseCompactQuery64Ub(usePartialPvDenseS3Executor_);
#endif
            vectorBlock.ClearOutput();
        }
    }

    __aicore__ inline void InitConstInfo()
    {
        if ASCEND_IS_AIC {
            constInfo.aicIdx = GetBlockIdx();
        } else {
            constInfo.aivIdx = GetBlockIdx();
            constInfo.aicIdx = GetBlockIdx() / GetSubBlockNum();
            constInfo.subBlockIdx = GetSubBlockIdx();
        }

        auto fiaBaseParams = this->tilingData->flashAttnBaseParams;
        auto fiaAttenMaskParams = this->tilingData->flashAttnAttenMaskParams;
        auto fiaPageAttentionParams = this->tilingData->flashAttnPageAttentionParams;
        auto fiaWorkspaceParams = this->tilingData->flashAttnWorkspaceParams;
        auto fiaEmptyTensorParams = this->tilingData->flashAttnEmptyTensorParams;

        constInfo.bSize = fiaBaseParams.bSize;
        constInfo.t1Size = fiaBaseParams.t1Size;
        constInfo.t2Size = fiaBaseParams.t2Size;
        constInfo.n2Size = fiaBaseParams.n2Size;
        constInfo.gSize = fiaBaseParams.gSize;
        constInfo.s1Size = fiaBaseParams.s1Size;
        constInfo.s2Size = fiaBaseParams.s2Size;
        constInfo.dSize = fiaBaseParams.dSize;
        constInfo.dSizeV = fiaBaseParams.dSizeV;
        constInfo.qCuSeqLensSize = fiaBaseParams.qCuSeqLensSize;
        constInfo.kvCuSeqLensSize = fiaBaseParams.kvCuSeqLensSize;
        constInfo.qSeqUsedSize = fiaBaseParams.qSeqUsedSize;
        constInfo.kvSeqUsedSize = fiaBaseParams.kvSeqUsedSize;

        constInfo.maxSeqlenQ =
            (fiaBaseParams.maxSeqlenQ >= 0) ? static_cast<uint64_t>(fiaBaseParams.maxSeqlenQ) : constInfo.s1Size;
        constInfo.maxSeqlenKv =
            (fiaBaseParams.maxSeqlenKv >= 0) ? static_cast<uint64_t>(fiaBaseParams.maxSeqlenKv) : constInfo.s2Size;
        constInfo.scaleValue = static_cast<float>(fiaBaseParams.scaleValue);
        constInfo.coreNum = fiaBaseParams.coreNum;

        constInfo.sparseMode = fiaAttenMaskParams.sparseMode;
        constInfo.preTokens = fiaAttenMaskParams.winLefts;
        constInfo.nextTokens = fiaAttenMaskParams.winRights;
        constInfo.attenMaskS1Size = fiaAttenMaskParams.attenMaskS1Size;
        constInfo.attenMaskS2Size = fiaAttenMaskParams.attenMaskS2Size;

        constInfo.accumOutSize = fiaWorkspaceParams.accumOutSize;
        constInfo.logSumExpSize = fiaWorkspaceParams.logSumExpSize;
        // pageAttention
        if constexpr (PAGE_ATTENTION) {
            constInfo.maxBlockNumPerBatch = fiaPageAttentionParams.maxBlockNumPerBatch;
            constInfo.blockSize = fiaPageAttentionParams.blockSize;
            constInfo.paLayoutType = fiaPageAttentionParams.paLayoutType;
        }
        // LSE
        constInfo.isSoftmaxLseEnable = fiaBaseParams.isSoftMaxLseEnable;
    }

    __aicore__ inline uint32_t ReadFaMetadata(uint32_t index)
    {
        if (useSmallFdReschedule_) {
            return index == FLASH_ATTN_BN2_END_INDEX ? 1U : 0U;
        }
        return faMetaDataGm.GetValue(index);
    }

    __aicore__ inline uint32_t GetFAMetaDataIndex(uint32_t coreIdx, uint32_t metaIdx, uint32_t sectionIdx)
    {
        // AICPU metadata format: 16 fields per AIC core, 0-indexed (no leading CORE_ENABLE).
        // Kernel field constants ( FLASH_ATTN_BN2_START_INDEX=1, etc.) are 1-based, so subtract 1.
        return FLASH_ATTN_METADATA_SIZE * FA_AIC_CORE_NUM * sectionIdx + 16U * coreIdx + metaIdx;
    }

    __aicore__ inline uint32_t GetFDMetaDataIndex(uint32_t coreIdx, uint32_t metaIdx, uint32_t sectionIdx)
    {
        return FA_FD_METADATA_SIZE * FA_AIV_CORE_NUM * sectionIdx + FA_FD_METADATA_SIZE * coreIdx + metaIdx;
    }

#if CRA_NEXT_K_STAGE_ENABLE && CRA_TILE_STREAM_ENABLE && CRA_QK_ORIENTATION_ENABLE && CRA_PIPELINE_QK_LOOKAHEAD
    // Only a same-Q descriptor is previewed, through the original creation
    // path once. The physical P slot is not written by creation or K staging.
    __aicore__ inline bool CanStageNextTurn(uint64_t issueLoop, uint32_t createdTaskCount, uint32_t validTaskCount,
                                            uint32_t bN2Cur, uint32_t gS1Cur, uint32_t s2Cur,
                                            const RunInfo taskRunInfo[TASK_QUEUE_CAPACITY])
    {
        if (createdTaskCount != issueLoop + 1 || validTaskCount >= TASK_QUEUE_CAPACITY ||
            readyPrefix <= nextPvTask + 1 || issueLoop <= nextPvTask || issueLoop - nextPvTask < 4 ||
            issueLoop - nextPvTask >= P_RING_SLOT_COUNT) {
            return false;
        }
        const RunInfo& qk = taskRunInfo[issueLoop % TASK_QUEUE_CAPACITY];
        const RunInfo& pv = taskRunInfo[nextPvTask % TASK_QUEUE_CAPACITY];
        const RunInfo& nextPv = taskRunInfo[(nextPvTask + 1) % TASK_QUEUE_CAPACITY];
        if (!qk.isValid || !pv.isValid || !nextPv.isValid || qk.mloop != pv.mloop || qk.mloop != nextPv.mloop ||
            qk.curS2LoopIdx < 2 || pv.isFirstS2Loop || pv.isLastS2Loop || nextPv.isFirstS2Loop || nextPv.isLastS2Loop ||
            qk.actMSize != mBaseSize || pv.actMSize != mBaseSize) {
            return false;
        }
        // UpdateAxisInfo has already advanced these axes past current QK.
        // Do not preview a first/last QK or mutate the next query's metadata.
        return bN2Cur / constInfo.n2Size == qk.bIdx && bN2Cur % constInfo.n2Size == qk.n2Idx &&
               gS1Cur * mBaseSize == qk.gS1Idx && s2Cur * s2BaseSize == qk.s2Idx + s2BaseSize && s2Cur > curS2Start &&
               s2Cur + 1 < curS2End;
    }
#endif

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void FlashAttention(uint32_t sectionIdx)
    {
        if (constInfo.aicIdx >= constInfo.coreNum) {
            return;
        }

        GetFASectionInfo(sectionIdx);
        RunInfo taskRunInfo[TASK_QUEUE_CAPACITY];
#if CRA_NEXT_K_STAGE_ENABLE && CRA_TILE_STREAM_ENABLE && CRA_QK_ORIENTATION_ENABLE && CRA_PIPELINE_QK_LOOKAHEAD
        constexpr uint32_t noPendingQk = 0xffffffffU;
        uint32_t createdNotIssued = noPendingQk;
        bool pendingStageQueued = false;
#endif

        // Reset pipeline state for each section to avoid cross-section deadlock
        uint32_t createdTaskCount = 0;
        uint32_t executedTaskCount = 0;
        uint32_t validTaskCount = 0;
        mloop = 0;
        nextScaleTask = 0;
        nextPvTask = 0;
        readyPvTaskCount = 0;
#if CRA_TILE_STREAM_ENABLE
        pendingBootstrapTail = NO_BOOTSTRAP_TAIL;
        readyPrefix = 0;
#endif
        headS2Split = false;
        tailS2Split = false;

        uint32_t bN2Cur = bN2Start_;
        uint32_t gS1Cur = gS1OStart_;
        uint32_t s2Cur = s2OStart_;
        prevBN2Idx = bN2Cur;
        prevGS1Idx = gS1Cur;

        bool shouldDispatchTask = true;
        while (shouldDispatchTask || validTaskCount) {
            bool issueCurrentTask = false;
            uint64_t issueLoop = 0;
#if CRA_NEXT_K_STAGE_ENABLE && CRA_TILE_STREAM_ENABLE && CRA_QK_ORIENTATION_ENABLE && CRA_PIPELINE_QK_LOOKAHEAD
            const bool takeCreated = createdNotIssued != noPendingQk;
            bool stagedCurrent = false;
            if (takeCreated) {
                issueLoop = createdNotIssued;
                issueCurrentTask = true;
                stagedCurrent = pendingStageQueued;
                createdNotIssued = noPendingQk;
                pendingStageQueued = false;
            }
#endif
            // 分发任务
            // A task slot is owned until its PV operation has consumed P.
            // Never overwrite a live physical P slot while Cube is waiting
            // on a long S2 sequence.
            shouldDispatchTask = validTaskCount < TASK_QUEUE_CAPACITY && ShouldDispatchTask(bN2Cur, gS1Cur, s2Cur);
            if (shouldDispatchTask
#if CRA_NEXT_K_STAGE_ENABLE && CRA_TILE_STREAM_ENABLE && CRA_QK_ORIENTATION_ENABLE && CRA_PIPELINE_QK_LOOKAHEAD
                && !takeCreated
#endif
            ) {
                TASK_DEAL_MODE taskDealMode = GetTaskDealMode(bN2Cur, gS1Cur, s2Cur);
                if (taskDealMode == TASK_DEAL_MODE::CREATE_TASK) {
                    // 创建任务
                    CreateTask(createdTaskCount, bN2Cur, gS1Cur, s2Cur, taskRunInfo);
                    issueLoop = createdTaskCount;
                    issueCurrentTask = true;
                    createdTaskCount++;
                    validTaskCount++;
                    UpdateAxisInfo(taskDealMode, bN2Cur, gS1Cur, s2Cur);
                } else if (taskDealMode == TASK_DEAL_MODE::DEAL_ZERO) {
                    if ASCEND_IS_AIV {
                        // vectorBlock.DealZeroActSeqLen(bN2Cur);
                    }
                    UpdateAxisInfo(taskDealMode, bN2Cur, gS1Cur, s2Cur);
                    continue;
                } else {
                    UpdateAxisInfo(taskDealMode, bN2Cur, gS1Cur, s2Cur);
                    continue;
                }
            }
#if CRA_NEXT_K_STAGE_ENABLE && CRA_TILE_STREAM_ENABLE && CRA_QK_ORIENTATION_ENABLE && CRA_PIPELINE_QK_LOOKAHEAD
            uint32_t nextQkLoop = noPendingQk;
            bool stageNext = false;
            if constexpr (OrientQK) {
                if (issueCurrentTask && ShouldDispatchTask(bN2Cur, gS1Cur, s2Cur) &&
                    CanStageNextTurn(issueLoop, createdTaskCount, validTaskCount, bN2Cur, gS1Cur, s2Cur, taskRunInfo)) {
                    const TASK_DEAL_MODE nextMode = GetTaskDealMode(bN2Cur, gS1Cur, s2Cur);
                    if (nextMode == TASK_DEAL_MODE::CREATE_TASK) {
                        nextQkLoop = createdTaskCount;
                        CreateTask(createdTaskCount, bN2Cur, gS1Cur, s2Cur, taskRunInfo);
                        ++createdTaskCount;
                        ++validTaskCount;
                        UpdateAxisInfo(nextMode, bN2Cur, gS1Cur, s2Cur);
                        createdNotIssued = nextQkLoop;
                        pendingStageQueued = true;
                        stageNext = true;
                    }
                }
            }
#endif
            // 执行任务
            if (validTaskCount) {
                uint32_t retiredTaskCount =
#if CRA_NEXT_K_STAGE_ENABLE && CRA_TILE_STREAM_ENABLE && CRA_QK_ORIENTATION_ENABLE && CRA_PIPELINE_QK_LOOKAHEAD
                    ExecuteTask CRA_QK_ORIENT_ARGS(executedTaskCount, issueLoop, issueCurrentTask, taskRunInfo,
                                                   nextQkLoop, stagedCurrent, stageNext);
#else
                    ExecuteTask CRA_QK_ORIENT_ARGS(executedTaskCount, issueLoop, issueCurrentTask, taskRunInfo);
#endif
                executedTaskCount++;
                validTaskCount -= retiredTaskCount;
            }
        }
    }

    __aicore__ inline bool ShouldDispatchTask(uint32_t bN2Cur, uint32_t gS1Cur, uint32_t s2Cur)
    {
        if (bN2Cur != bN2End_) {
            return bN2Cur < bN2End_;
        }
        if (gS1Cur != gS1OEnd_) {
            return gS1Cur < gS1OEnd_;
        }
        return s2Cur < s2OEnd_;
    }

    __aicore__ inline void CalcCurS2StartEndNoSparse(uint32_t bN2Cur, uint32_t gS1Cur)
    {
        curS2Start = 0U;
        curS2End = (static_cast<uint32_t>(actSeqLensKv) + s2BaseSize - 1) / s2BaseSize;

        if ((bN2Cur == bN2Start_) && (gS1Cur == gS1OStart_)) {
            headS2Split = s2OStart_ != 0U;
            curS2Start = s2OStart_;
        }

        if ((bN2Cur == bN2End_) && (gS1Cur == gS1OEnd_)) {
            tailS2Split = s2OEnd_ != 0U;
            curS2End = s2OEnd_;
        }
    }

    __aicore__ inline void CalcCurS2StartEndWithSparse(uint32_t bN2Cur, uint32_t gS1Cur) {}

    __aicore__ inline TASK_DEAL_MODE GetTaskDealMode(uint32_t bN2Cur, uint32_t gS1Cur, uint32_t s2Cur)
    {
        bool isFirstTask = (bN2Cur == bN2Start_) && (gS1Cur == gS1OStart_) && (s2Cur == s2OStart_);
        uint32_t bIdx = bN2Cur / constInfo.n2Size;
        if (isFirstTask || prevBIdx != bIdx) {
            prevBIdx = bIdx;
            actSeqLensQ = qSeqLensTool.GetActualSeqLength(bIdx);
            actSeqLensKv = kvSeqLensTool.GetActualSeqLength(bIdx);
        }
        uint64_t s2LoopTimes = (actSeqLensKv + s2BaseSize - 1) / s2BaseSize;
        uint64_t gS1Size = actSeqLensQ * constInfo.gSize;
        uint64_t gS1LoopTimes = (gS1Size + mBaseSize - 1) / mBaseSize;
        if (s2LoopTimes == 0 || gS1LoopTimes == 0) {
            if (gS1Cur == 0 && s2Cur == 0) {
                return TASK_DEAL_MODE::DEAL_ZERO;
            }
            return TASK_DEAL_MODE::SKIP_ZERO;
        }
        // 计算每一行的起止点，只有当换行时（bN2Cur、gS1Cur更新）才需要重新计算
        if (isFirstTask || bN2Cur != prevBN2Idx || gS1Cur != prevGS1Idx) {
            if constexpr (!HAS_MASK) {
                CalcCurS2StartEndNoSparse(bN2Cur, gS1Cur);
            } else {
                CalcCurS2StartEndWithSparse(bN2Cur, gS1Cur);
            }
            prevBN2Idx = bN2Cur;
            prevGS1Idx = gS1Cur;
        }

        if (s2Cur < curS2Start && curS2Start < curS2End) {
            return TASK_DEAL_MODE::NOT_START;
        }

        if (s2Cur < curS2Start || s2Cur >= curS2End) {
            return TASK_DEAL_MODE::SKIP_REMAINING_S2;
        }
        if (s2Cur == curS2Start) {
            mloop++;
        }

        return TASK_DEAL_MODE::CREATE_TASK;
    }

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline uint32_t ExecuteTask(uint64_t loop, uint64_t issueLoop, bool issueCurrentTask,
                                           RunInfo taskRunInfo[TASK_QUEUE_CAPACITY]
#if CRA_NEXT_K_STAGE_ENABLE && CRA_TILE_STREAM_ENABLE && CRA_QK_ORIENTATION_ENABLE && CRA_PIPELINE_QK_LOOKAHEAD
                                           ,
                                           uint32_t nextQkLoop, bool stagedCurrent, bool stageNext
#endif
    )
    {
#if CRA_TILE_STREAM_ENABLE
#if CRA_NEXT_K_STAGE_ENABLE && CRA_TILE_STREAM_ENABLE && CRA_QK_ORIENTATION_ENABLE && CRA_PIPELINE_QK_LOOKAHEAD
        return ExecuteStreamTask CRA_QK_ORIENT_ARGS(issueLoop, issueCurrentTask, taskRunInfo, nextQkLoop, stagedCurrent,
                                                    stageNext);
#else
        return ExecuteStreamTask CRA_QK_ORIENT_ARGS(issueLoop, issueCurrentTask, taskRunInfo);
#endif
#endif
        RunInfo* current = issueCurrentTask ? &taskRunInfo[issueLoop % TASK_QUEUE_CAPACITY] : nullptr;
        // Retire the oldest PV first, matching the proven Cube/Fixpipe order
        // of the v9 baseline.  The retirement cursor is independent of the QK issue
        // cursor.  The group-tail scale token is also the producer-complete
        // token for that group: it is emitted only after all P copies in the
        // group have been queued.  The ownership window keeps the 20-slot L1
        // ring from being overwritten while Cube drains the oldest P tile.
        uint32_t retiredTaskCount = 0;
        // Ring entries are stable until this call returns. Final PV metadata
        // stays valid until its deferred AIV consumer has been submitted.
        RunInfo* pendingFinalPv = nullptr;
#if CRA_PIPELINE_QK_LOOKAHEAD
        bool qkIssued = false;
        if ASCEND_IS_AIC {
            // QK can precede the oldest PV only while its physical P slot
            // is distinct. Distance 20 retains the baseline PV-first order.
            if (current != nullptr && current->isValid && readyPvTaskCount != 0 && issueLoop > nextPvTask &&
                issueLoop - nextPvTask < P_RING_SLOT_COUNT) {
                uint32_t mm1ResBufId = (current->loop / 2) % 2;
                uint32_t subBlockIdx = current->loop % 2;
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[mm1ResBufId] + subBlockIdx * 16);
                ComputeMm1 CRA_QK_ORIENT_ARGS(*current);
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[mm1ResBufId] + subBlockIdx * 16);
                qkIssued = true;
            }
        }
#endif
        if (readyPvTaskCount != 0) { // group readiness, no artificial minimum age
            RunInfo& pv = taskRunInfo[nextPvTask % TASK_QUEUE_CAPACITY];
            if ASCEND_IS_AIC {
                if (pv.isC2Sync) {
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_PSCALE_C2_0 + pv.pscaleNum);
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_PSCALE_C2_0 + pv.pscaleNum + 16);
                }
                ComputeMm2 CRA_QK_ORIENT_ARGS(pv);
                if (pv.isLastS2Loop) {
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_C2_V2);
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_C2_V2 + 16);
                }
            } else if (pv.isLastS2Loop) {
                pendingFinalPv = &pv;
            }
            if (pendingFinalPv == nullptr) {
                pv.isValid = false;
            }
            nextPvTask++;
            readyPvTaskCount--;
            retiredTaskCount = 1;
        }

        // Submit this turn's QK before the previous group's gmax wait on
        // MTE1. Keep PV retirement first, including its P-slot ownership.
        // AIV keeps scale before Vec1; grouped Pscale has independent UB.
        if ASCEND_IS_AIC {
            if (current != nullptr && current->isValid
#if CRA_PIPELINE_QK_LOOKAHEAD
                && !qkIssued
#endif
            ) {
                uint32_t mm1ResBufId = (current->loop / 2) % 2;
                uint32_t subBlockIdx = current->loop % 2;
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[mm1ResBufId] + subBlockIdx * 16);
                ComputeMm1 CRA_QK_ORIENT_ARGS(*current);
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[mm1ResBufId] + subBlockIdx * 16);
            }
        }

        // Service the previous group after AIC QK dispatch. On AIV this
        // still precedes Vec1; scale publication/ownership are unchanged.
        if (nextScaleTask < loop) {
            RunInfo* scale = &taskRunInfo[nextScaleTask % TASK_QUEUE_CAPACITY];
            while (nextScaleTask < loop && scale->isValid && !scale->isUpdatePScale) {
                nextScaleTask++;
                scale = &taskRunInfo[nextScaleTask % TASK_QUEUE_CAPACITY];
            }
            if (nextScaleTask < loop && scale->isValid && scale->isUpdatePScale) {
                if ASCEND_IS_AIC {
                    if (scale->curS2LoopIdx < GROUP_TILE_COUNT) {
                        CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_BUF0_GMAX_UB_TO_L1 +
                                                                  scale->tileMaxIdx / 2);
                        CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_BUF0_GMAX_UB_TO_L1 +
                                                                  scale->tileMaxIdx / 2 + 16);
                        CopyGMaxL1ToUb(*scale);
                        CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_BUF0_GMAX_L1_TO_UB +
                                                                 scale->tileMaxIdx / 2);
                        CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_BUF0_GMAX_L1_TO_UB +
                                                                 scale->tileMaxIdx / 2 + 16);
                    }
                } else {
                    if (scale->curS2LoopIdx < GROUP_TILE_COUNT) {
                        CrossCoreWaitFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_BUF0_GMAX_L1_TO_UB +
                                                               scale->tileMaxIdx / 2);
                    }
                    UpdatePScale(*scale);
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE3>(CROSS_CORE_SYNC_PSCALE_C2_0 + scale->pscaleNum);
                }

                uint32_t groupOffset = scale->curS2LoopIdx % GROUP_TILE_COUNT;
                uint32_t groupSize = groupOffset + 1;
                if (!scale->isLastS2Loop) {
                    groupSize = GROUP_TILE_COUNT;
                }
                readyPvTaskCount += groupSize;
                nextScaleTask++;
            }
        }

        // Publish current P/gmax before any deferred final-output traffic.
        if ASCEND_IS_AIV {
            if (current != nullptr && current->isValid) {
                uint32_t mm1ResBufId = (current->loop / 2) % 2;
                uint32_t subBlockIdx = current->loop % 2;
                if (subBlockIdx == constInfo.subBlockIdx) {
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_V1_C1[mm1ResBufId]);
                    ComputeVec1(*current);
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_V1_C1[mm1ResBufId]);
                    // The last score read is in Vec1, before P DMA submission.
#if !CRA_GMAX_EARLY
                    PublishVec1P(*current);
#endif
                }
                if (current->isUpdatePScale) {
                    if (current->curS2LoopIdx < GROUP_TILE_COUNT) {
                        CopyGMaxUbToL1(*current);
                        CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE3>(CROSS_CORE_SYNC_BUF0_GMAX_UB_TO_L1 +
                                                                 current->tileMaxIdx / 2);
                    }
                }
#if CRA_GMAX_EARLY
                // Both AIVs publish first-group gmax before the matched AIV's P DMA.
                if (subBlockIdx == constInfo.subBlockIdx) {
                    PublishVec1P(*current);
                }
#endif
            }
        }
        if ASCEND_IS_AIV {
            if (pendingFinalPv != nullptr) {
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_C2_V2);
                ComputeVec2(*pendingFinalPv);
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_V2_C2);
                pendingFinalPv->isValid = false;
            }
        }
        return retiredTaskCount;
    }

#if CRA_TILE_STREAM_ENABLE
    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline uint32_t ExecuteStreamTask(uint64_t issueLoop, bool issueCurrentTask,
                                                 RunInfo taskRunInfo[TASK_QUEUE_CAPACITY]
#if CRA_NEXT_K_STAGE_ENABLE && CRA_TILE_STREAM_ENABLE && CRA_QK_ORIENTATION_ENABLE && CRA_PIPELINE_QK_LOOKAHEAD
                                                 ,
                                                 uint32_t nextQkLoop, bool stagedCurrent, bool stageNext
#endif
    )
    {
        RunInfo* current = issueCurrentTask ? &taskRunInfo[issueLoop % TASK_QUEUE_CAPACITY] : nullptr;
        RunInfo* pendingFinalPv = nullptr;
        uint32_t retiredTaskCount = 0;
        bool qkIssued = false;
        bool pvPrepared = false;
#if CRA_NEXT_K_STAGE_ENABLE && CRA_TILE_STREAM_ENABLE && CRA_QK_ORIENTATION_ENABLE && CRA_PIPELINE_QK_LOOKAHEAD
        if ASCEND_IS_AIC {
            if constexpr (OrientQK) {
                // Consume an already-enqueued lease before any fresh guard or
                // dispatch decision. It must never fall into ComputeMm1/2.
                if (stagedCurrent) {
                    RunInfo& qk = taskRunInfo[issueLoop % TASK_QUEUE_CAPACITY];
                    const uint32_t slot = (qk.loop / 2) % 2;
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[slot] + (qk.loop % 2) * 16);
                    cubeBlock.CRA_QK_ORIENT_MEMBER IssueStagedQK CRA_QK_ORIENT_ARGS(qk);
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[slot] + (qk.loop % 2) * 16);
                    qkIssued = true;
                    pvPrepared = true;
                }
            }
        }
#endif
#if CRA_PIPELINE_QK_LOOKAHEAD
        if ASCEND_IS_AIC {
            if (
#if CRA_NEXT_K_STAGE_ENABLE && CRA_TILE_STREAM_ENABLE && CRA_QK_ORIENTATION_ENABLE && CRA_PIPELINE_QK_LOOKAHEAD
                !qkIssued &&
#endif
                current != nullptr && current->isValid && readyPrefix > nextPvTask && issueLoop > nextPvTask &&
                issueLoop - nextPvTask < P_RING_SLOT_COUNT) {
                const uint32_t slot = (current->loop / 2) % 2;
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[slot] + (current->loop % 2) * 16);
#if CRA_QK_ORIENTATION_ENABLE
                if constexpr (OrientQK) {
                    RunInfo& pv = taskRunInfo[nextPvTask % TASK_QUEUE_CAPACITY];
                    if (current->mloop == pv.mloop && current->curS2LoopIdx >= 2 && issueLoop - nextPvTask >= 4 &&
                        !pv.isFirstS2Loop && !pv.isLastS2Loop) {
                        cubeBlock.CRA_QK_ORIENT_MEMBER PrepareQKAndP CRA_QK_ORIENT_ARGS(*current, pv);
                        cubeBlock.CRA_QK_ORIENT_MEMBER IssuePreparedQK CRA_QK_ORIENT_ARGS(*current);
                        pvPrepared = true;
                    } else {
                        ComputeMm1 CRA_QK_ORIENT_ARGS(*current);
                    }
                } else {
                    ComputeMm1 CRA_QK_ORIENT_ARGS(*current);
                }
#else
                ComputeMm1 CRA_QK_ORIENT_ARGS(*current);
#endif
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[slot] + (current->loop % 2) * 16);
                qkIssued = true;
            }
        }
#endif
#if CRA_NEXT_K_STAGE_ENABLE && CRA_TILE_STREAM_ENABLE && CRA_QK_ORIENTATION_ENABLE && CRA_PIPELINE_QK_LOOKAHEAD
        if ASCEND_IS_AIC {
            if constexpr (OrientQK) {
                if (stageNext && qkIssued) {
                    cubeBlock.CRA_QK_ORIENT_MEMBER SubmitNextK CRA_QK_ORIENT_ARGS(
                        taskRunInfo[nextQkLoop % TASK_QUEUE_CAPACITY]);
                }
            }
        }
#endif
        if (
#if CRA_NEXT_K_STAGE_ENABLE && CRA_TILE_STREAM_ENABLE && CRA_QK_ORIENTATION_ENABLE && CRA_PIPELINE_QK_LOOKAHEAD
            stagedCurrent ||
#endif
            readyPrefix > nextPvTask) {
            RunInfo& pv = taskRunInfo[nextPvTask % TASK_QUEUE_CAPACITY];
            if ASCEND_IS_AIC {
                if (pvPrepared) {
#if CRA_QK_ORIENTATION_ENABLE
                    if constexpr (OrientQK) {
                        cubeBlock.CRA_QK_ORIENT_MEMBER FinishVAndPV CRA_QK_ORIENT_ARGS(pv);
                    }
#endif
                } else {
                    if (pv.curS2LoopIdx < GROUP_TILE_COUNT) {
                        if (pv.isC2Sync) {
                            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_PSCALE_C2_0 + pv.pscaleNum);
                            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_PSCALE_C2_0 + pv.pscaleNum + 16);
                        }
                    } else {
                        // Exactly the matched AIV publishes this complete P+PS payload.
                        CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_UB_L1 + (pv.loop % 2) * 16);
                    }
                    ComputeMm2 CRA_QK_ORIENT_ARGS(pv);
                }
                if (pv.isLastS2Loop) {
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_C2_V2);
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_C2_V2 + 16);
                }
            } else if (pv.isLastS2Loop) {
                pendingFinalPv = &pv;
            }
            if (pendingFinalPv == nullptr)
                pv.isValid = false;
            ++nextPvTask;
            retiredTaskCount = 1;
        }
#if CRA_NEXT_K_STAGE_ENABLE && CRA_TILE_STREAM_ENABLE && CRA_QK_ORIENTATION_ENABLE && CRA_PIPELINE_QK_LOOKAHEAD
        if ASCEND_IS_AIC {
            if constexpr (OrientQK) {
                if (stageNext && qkIssued) {
                    // The previous PV is already in the M queue. Return this
                    // K L1 generation here once, never again in QK issue.
                    cubeBlock.CRA_QK_ORIENT_MEMBER StageKOnly CRA_QK_ORIENT_ARGS(
                        taskRunInfo[nextQkLoop % TASK_QUEUE_CAPACITY]);
                    RunInfo& nextPv = taskRunInfo[nextPvTask % TASK_QUEUE_CAPACITY];
                    cubeBlock.CRA_QK_ORIENT_MEMBER SubmitCurrentV CRA_QK_ORIENT_ARGS(nextPv);
                    // StageKOnly's ready SET is before this possible PS wait.
                    cubeBlock.CRA_QK_ORIENT_MEMBER StagePOnly CRA_QK_ORIENT_ARGS(nextPv);
                }
            }
        }
#endif
        if ASCEND_IS_AIC {
            if (current != nullptr && current->isValid && !qkIssued) {
                const uint32_t slot = (current->loop / 2) % 2;
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[slot] + (current->loop % 2) * 16);
                ComputeMm1 CRA_QK_ORIENT_ARGS(*current);
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[slot] + (current->loop % 2) * 16);
            }
        }
        // Only a real bootstrap tail is retained. Steady descriptors can retire
        // immediately; no later scanner walks invalid descriptor entries.
        if (pendingBootstrapTail != NO_BOOTSTRAP_TAIL) {
            RunInfo& scale = taskRunInfo[pendingBootstrapTail % TASK_QUEUE_CAPACITY];
            if ASCEND_IS_AIC {
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_BUF0_GMAX_UB_TO_L1 + scale.tileMaxIdx / 2);
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_BUF0_GMAX_UB_TO_L1 + scale.tileMaxIdx / 2 +
                                                          16);
                CopyGMaxL1ToUb(scale);
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_BUF0_GMAX_L1_TO_UB + scale.tileMaxIdx / 2);
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_BUF0_GMAX_L1_TO_UB + scale.tileMaxIdx / 2 +
                                                         16);
            } else {
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_BUF0_GMAX_L1_TO_UB + scale.tileMaxIdx / 2);
                UpdatePScale(scale);
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE3>(CROSS_CORE_SYNC_PSCALE_C2_0 + scale.pscaleNum);
            }
            readyPrefix = scale.loop + 1;
            pendingBootstrapTail = NO_BOOTSTRAP_TAIL;
        }
        if (current != nullptr && current->isValid) {
            if ASCEND_IS_AIV {
                const uint32_t producer = current->loop % 2;
                if (producer == constInfo.subBlockIdx) {
                    const uint32_t slot = (current->loop / 2) % 2;
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_V1_C1[slot]);
                    ComputeVec1(*current);
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_V1_C1[slot]);
                }
                if (current->curS2LoopIdx < GROUP_TILE_COUNT && current->isUpdatePScale) {
                    CopyGMaxUbToL1(*current);
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE3>(CROSS_CORE_SYNC_BUF0_GMAX_UB_TO_L1 +
                                                             current->tileMaxIdx / 2);
                }
                if (producer == constInfo.subBlockIdx) {
                    PublishVec1P(*current);
                    if (current->curS2LoopIdx >= GROUP_TILE_COUNT) {
                        CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE3>(CROSS_CORE_SYNC_UB_L1);
                    }
                }
            }
            if (current->curS2LoopIdx >= GROUP_TILE_COUNT) {
                readyPrefix = current->loop + 1;
            } else if (current->isUpdatePScale) {
                pendingBootstrapTail = current->loop;
            }
        }
        if ASCEND_IS_AIV {
            if (pendingFinalPv != nullptr) {
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_C2_V2);
                ComputeVec2(*pendingFinalPv);
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_V2_C2);
                pendingFinalPv->isValid = false;
            }
        }
        return retiredTaskCount;
    }
#endif

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void ComputeMm1(RunInfo& runInfo)
    {
        cubeBlock.CRA_QK_ORIENT_MEMBER ComputeMm1 CRA_QK_ORIENT_ARGS(runInfo);
    }

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void ComputeMm2(RunInfo& runInfo)
    {
        cubeBlock.CRA_QK_ORIENT_MEMBER ComputeMm2 CRA_QK_ORIENT_ARGS(runInfo);
    }

    __aicore__ inline void ComputeVec1(RunInfo& runInfo)
    {
        vectorBlock.ComputeVec1(runInfo);
    }
    __aicore__ inline void PublishVec1P(RunInfo& runInfo)
    {
        vectorBlock.PublishVec1P(runInfo);
    }

    __aicore__ inline void CopyGMaxUbToL1(RunInfo& runInfo)
    {
        vectorBlock.CopyGMaxUbToL1(runInfo);
    }

    __aicore__ inline void CopyGMaxL1ToUb(RunInfo& runInfo)
    {
        cubeBlock.CopyGMaxL1ToUb(runInfo);
    }

    __aicore__ inline void UpdatePScale(RunInfo& runInfo)
    {
        vectorBlock.UpdatePScale(runInfo);
    }

    __aicore__ inline void ComputeVec2(RunInfo& runInfo)
    {
        vectorBlock.ComputeVec2(runInfo);
    }

    __aicore__ inline void CreateTask(uint64_t loop, uint32_t bN2Cur, uint32_t gS1Cur, uint32_t s2Cur,
                                      RunInfo taskRunInfo[TASK_QUEUE_CAPACITY])
    {
        RunInfo& runInfo = taskRunInfo[loop % TASK_QUEUE_CAPACITY]; // 本轮任务
        CalcParams(loop, bN2Cur, gS1Cur, s2Cur, runInfo);
        runInfo.isValid = true;
    }

    __aicore__ inline void CalcParams(uint64_t loop, uint32_t bN2Cur, uint32_t gS1Cur, uint32_t s2Cur, RunInfo& info)
    {
        info.loop = loop;
        info.mloop = mloop;
        info.bIdx = bN2Cur / constInfo.n2Size;
        info.n2Idx = bN2Cur % constInfo.n2Size;
        info.gS1Idx = gS1Cur * mBaseSize;
        if constexpr (LAYOUT_Q == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND || LAYOUT_Q == QFA_DIRECT_P_SOFTMAX_LAYOUT::TND) {
            // S1G layout
            info.s1Idx = info.gS1Idx / constInfo.gSize;
        } else {
            // GS1 layout
            info.s1Idx = info.gS1Idx % actSeqLensQ;
        }
        info.s2Idx = s2Cur * s2BaseSize;
        info.curS2LoopIdx = s2Cur - curS2Start;
        info.actS1Size = actSeqLensQ;
        info.actS2Size = actSeqLensKv;

        info.actMSize = mBaseSize;
        uint64_t gS1Size = info.actS1Size * constInfo.gSize;
        if (((gS1Cur + 1) * mBaseSize) > gS1Size) {
            uint64_t tailM = (gS1Size > gS1Cur * mBaseSize) ? (gS1Size - gS1Cur * mBaseSize) : mBaseSize;
            info.actMSize = (tailM < mBaseSize) ? static_cast<uint32_t>(tailM) : mBaseSize;
        }
        info.actSingleLoopS2Size = s2BaseSize;
        if (((s2Cur + 1) * s2BaseSize) > info.actS2Size) {
            info.actSingleLoopS2Size =
                (info.actS2Size > s2Cur * s2BaseSize) ? (info.actS2Size - s2Cur * s2BaseSize) : 0;
        }
        info.actSingleLoopS2SizeAlign =
            Align((uint32_t)info.actSingleLoopS2Size, (uint32_t)AttentionCommon::BYTE_BLOCK);      // 统一对齐到32
        info.actSingleLoopS2SizeAlign16 = Align((uint32_t)info.actSingleLoopS2Size, (uint32_t)16); // 统一对齐到16
        info.actSingleLoopS2SizeAlign64 =
            Align((uint32_t)info.actSingleLoopS2Size, (uint32_t)BUFFER_SIZE_BYTE_64B); // 统一对齐到64

        info.isFirstS2Loop = ((loop == 0) || (s2Cur == curS2Start));
        info.isS2SplitCore = false;
        info.faTmpOutWsPos = coreFirstTmpOutWsPos_;
        info.isLastS2Loop = (s2Cur + 1 == curS2End);
        info.isUpdatePScale = (info.isLastS2Loop || ((info.curS2LoopIdx + 1) % GROUP_TILE_COUNT == 0));
        info.isC2Sync = (info.curS2LoopIdx % GROUP_TILE_COUNT == 0);
        if (info.isFirstS2Loop) {
            s2FirstStartVecCore = loop % 2;
        }
        info.s2FirstStartVecCore = s2FirstStartVecCore;
        if (info.isFirstS2Loop || info.isC2Sync) {
            tileLoopIdx = (tileLoopIdx + 1) % 2;
            pscaleNum = (pscaleNum + 1) % 20;
        }
        // CRA uses the first group of each Q tile as a fixed anchor.
        // Later S2 groups reuse that anchor; rotating tileMaxIdx at every
        // group would make UpdatePScale read an unwritten peer-max slot.
        if (info.isFirstS2Loop) {
            tileMaxIdx = (tileMaxIdx + 1) % 4;
        }
        if (info.isUpdatePScale && info.curS2LoopIdx / 16 != 0) {
            updateScaleNum = (updateScaleNum + 1) % 4;
        }
        info.updateScaleNum = updateScaleNum;
        info.tileBuffIdx = tileLoopIdx;
        info.tileMaxIdx = tileMaxIdx;
        info.isS2FirstTilePerCore = (info.curS2LoopIdx % GROUP_TILE_COUNT / 2 == 0);
        info.pscaleNum = pscaleNum / 10;

        if constexpr (SOFTMAX_DN) {
            info.actMSizeAlign32 = (info.actMSize + 31) >> 5 << 5;
            info.actMSizeAlign128 = (info.actMSize + 127) >> 7 << 7;
            info.actVecMSize = info.actMSize <= 16 ? info.actMSize : (info.actMSizeAlign32 >> 1);
        } else {
            info.actVecMSize = (info.actMSize + 1) >> 1;
        }
        info.vecMbaseIdx = 0;
        if (constInfo.subBlockIdx == 1) {
            info.vecMbaseIdx = info.actVecMSize;
            info.actVecMSize = info.actMSize - info.actVecMSize;
        }

        if (bN2Start_ == bN2End_ && gS1OStart_ == gS1OEnd_) {
            // 所有任务属于同一个S1G
            info.isS2SplitCore = true;
        } else {
            if (headS2Split && (bN2Cur == bN2Start_) && (gS1Cur == gS1OStart_)) {
                // 当前任务属于第一个S1G, 并且第一个S1G的S2被切分了
                info.isS2SplitCore = true;
            } else if (tailS2Split && (bN2Cur == bN2End_) && (gS1Cur == gS1OEnd_)) {
                // 当前任务属于最后一个S1G, 并且最后一个S1G的S2被切分了
                info.isS2SplitCore = true;
                info.faTmpOutWsPos = headS2Split ? (info.faTmpOutWsPos + 1) : info.faTmpOutWsPos;
            }
        }
    }

    __aicore__ inline void UpdateAxisInfo(TASK_DEAL_MODE taskDealMode, uint32_t& bN2Cur, uint32_t& gS1Cur,
                                          uint32_t& s2Cur)
    {
        uint64_t s2LoopTimes = (actSeqLensKv + s2BaseSize - 1) / s2BaseSize;
        uint64_t gS1Size = actSeqLensQ * constInfo.gSize;
        uint64_t gS1LoopTimes = (gS1Size + mBaseSize - 1) / mBaseSize;

        if (taskDealMode == TASK_DEAL_MODE::NOT_START) {
            s2Cur = curS2Start;
            return;
        }
        if (taskDealMode != TASK_DEAL_MODE::SKIP_REMAINING_S2) {
            if (s2Cur + 1 < s2LoopTimes) {
                s2Cur++;
                return;
            }
        }

        s2Cur = 0;
        if (gS1Cur + 1 < gS1LoopTimes) {
            gS1Cur++;
            return;
        }

        // 当前BN2已处理完
        gS1Cur = 0;
        bN2Cur++;
    }

    __aicore__ inline void GetFASectionInfo(uint32_t sectionIdx)
    {
        bN2Start_ = ReadFaMetadata(GetFAMetaDataIndex(constInfo.aicIdx, FLASH_ATTN_BN2_START_INDEX, sectionIdx));
        gS1OStart_ = ReadFaMetadata(GetFAMetaDataIndex(constInfo.aicIdx, FLASH_ATTN_M_START_INDEX, sectionIdx));
        s2OStart_ = ReadFaMetadata(GetFAMetaDataIndex(constInfo.aicIdx, FLASH_ATTN_S2_START_INDEX, sectionIdx));
        bN2End_ = ReadFaMetadata(GetFAMetaDataIndex(constInfo.aicIdx, FLASH_ATTN_BN2_END_INDEX, sectionIdx));
        gS1OEnd_ = ReadFaMetadata(GetFAMetaDataIndex(constInfo.aicIdx, FLASH_ATTN_M_END_INDEX, sectionIdx));
        s2OEnd_ = ReadFaMetadata(GetFAMetaDataIndex(constInfo.aicIdx, FLASH_ATTN_S2_END_INDEX, sectionIdx));
        coreFirstTmpOutWsPos_ = ReadFaMetadata(
            GetFAMetaDataIndex(constInfo.aicIdx, FLASH_ATTN_FIRST_FD_DATA_WORKSPACE_IDX_INDEX, sectionIdx));
    }

#if CRA_TILE_READY_EXECUTOR_ENABLE
    __aicore__ inline bool TileReadyPointValid(uint32_t bn, uint32_t query, uint32_t tile)
    {
        const uint64_t headCount = static_cast<uint64_t>(constInfo.bSize) * constInfo.n2Size;
        if (bn > headCount) {
            return false;
        }
        if (bn == headCount) {
            return query == 0 && tile == 0;
        }
        const uint32_t batch = bn / constInfo.n2Size;
        const uint64_t rows = qSeqLensTool.GetActualSeqLength(batch) * constInfo.gSize;
        const uint64_t queries = (rows + mBaseSize - 1U) / mBaseSize;
        if (query > queries || (query == queries && tile != 0)) {
            return false;
        }
        const uint64_t kvLength = kvSeqLensTool.GetActualSeqLength(batch);
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
        return tile <= (kvLength + s2BaseSize - 1U) / s2BaseSize;
#else
        return tile <= kvLength / s2BaseSize;
#endif
    }

    __aicore__ inline bool EligibleForTileReadyExecutor()
    {
        // Structural eligibility is shared by the entire invocation. The caller
        // separately freezes the experimental fixture's numerical contents.
        if (!useOrientedQK_ || sectionNum_ != 1U || constInfo.coreNum > FA_AIC_CORE_NUM ||
            constInfo.bSize * static_cast<uint64_t>(constInfo.n2Size) > 0xffffffffULL) {
            return false;
        }
        for (uint32_t batch = 0; batch < constInfo.bSize; ++batch) {
            const uint64_t qLength = qSeqLensTool.GetActualSeqLength(batch);
            const uint64_t kvLength = kvSeqLensTool.GetActualSeqLength(batch);
            bool invalidKvTail = kvLength % s2BaseSize != 0;
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
            invalidKvTail = invalidKvTail && constInfo.gSize != 1U;
#endif
            if (qLength == 0 || qLength > constInfo.s1Size || kvLength == 0 || kvLength > constInfo.s2Size ||
                invalidKvTail) {
                return false;
            }
        }
        // Scan every active core, rather than choosing a different executor
        // from each core's local first/last query. Only complete-query ranges
        // enter this experiment; split-KV ranges retain the legacy path.
        for (uint32_t section = 0; section < sectionNum_; ++section) {
            for (uint32_t core = 0; core < constInfo.coreNum; ++core) {
                const uint32_t startBn = ReadFaMetadata(GetFAMetaDataIndex(core, FLASH_ATTN_BN2_START_INDEX, section));
                const uint32_t startQ = ReadFaMetadata(GetFAMetaDataIndex(core, FLASH_ATTN_M_START_INDEX, section));
                const uint32_t startTile = ReadFaMetadata(GetFAMetaDataIndex(core, FLASH_ATTN_S2_START_INDEX, section));
                const uint32_t endBn = ReadFaMetadata(GetFAMetaDataIndex(core, FLASH_ATTN_BN2_END_INDEX, section));
                const uint32_t endQ = ReadFaMetadata(GetFAMetaDataIndex(core, FLASH_ATTN_M_END_INDEX, section));
                const uint32_t endTile = ReadFaMetadata(GetFAMetaDataIndex(core, FLASH_ATTN_S2_END_INDEX, section));
                if (!TileReadyPointValid(startBn, startQ, startTile) || !TileReadyPointValid(endBn, endQ, endTile) ||
                    startBn > endBn || (startBn == endBn && startQ > endQ) ||
                    (startBn == endBn && startQ == endQ && startTile > endTile)) {
                    return false;
                }
                if (startTile != 0) {
                    return false;
                }
                if (endTile != 0) {
                    const uint64_t kvLength = kvSeqLensTool.GetActualSeqLength(endBn / constInfo.n2Size);
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
                    const uint64_t completeKvTiles = (kvLength + s2BaseSize - 1U) / s2BaseSize;
#else
                    const uint64_t completeKvTiles = kvLength / s2BaseSize;
#endif
                    if (endTile != completeKvTiles)
                        return false;
                }
            }
        }
        return true;
    }

    __aicore__ inline RunInfo TileReadyQueryInfo(uint32_t bn, uint32_t query, uint32_t epoch, uint32_t tileCount)
    {
        RunInfo info{};
        info.mloop = epoch;
        info.isValid = true;
        info.bIdx = bn / constInfo.n2Size;
        info.n2Idx = bn % constInfo.n2Size;
        info.gS1Idx = query * mBaseSize;
        info.actS1Size = qSeqLensTool.GetActualSeqLength(info.bIdx);
        info.actS2Size = kvSeqLensTool.GetActualSeqLength(info.bIdx);
        if constexpr (LAYOUT_Q == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) {
            info.s1Idx = info.gS1Idx / constInfo.gSize;
        } else {
            info.s1Idx = info.gS1Idx % info.actS1Size;
        }
        const uint64_t remainingRows = info.actS1Size * constInfo.gSize - info.gS1Idx;
        info.actMSize = remainingRows < mBaseSize ? static_cast<uint32_t>(remainingRows) : mBaseSize;
        info.actMSizeAlign32 = (info.actMSize + 31U) / 32U * 32U;
        info.actMSizeAlign128 = mBaseSize;
        info.actVecMSize = info.actMSize <= 16U ? info.actMSize : info.actMSizeAlign32 / 2U;
        if (constInfo.subBlockIdx == 1U) {
            info.vecMbaseIdx = info.actVecMSize;
            info.actVecMSize = info.actMSize - info.actVecMSize;
        }
        info.actSingleLoopS2Size = s2BaseSize;
        info.actSingleLoopS2SizeAlign = s2BaseSize;
        info.actSingleLoopS2SizeAlign16 = s2BaseSize;
        info.actSingleLoopS2SizeAlign64 = s2BaseSize;
        info.curS2LoopTimes = tileCount;
        info.isFirstS2Loop = true;
        info.isLastS2Loop = tileCount == 1U;
        // Reference/UB slots are query-local and are reused only after drain.
        info.tileMaxIdx = 0;
        info.s2FirstStartVecCore = 0;
        info.isS2SplitCore = false;
        info.faTmpOutWsPos = coreFirstTmpOutWsPos_;
        return info;
    }

    __aicore__ inline void TileReadyRunQuery(const RunInfo& queryFirst, uint32_t tileCount)
    {
        if ASCEND_IS_AIC {
            for (uint32_t producer = 0; producer < 2U; ++producer) {
                // The next query's initial credits follow the previous tail
                // on FIX; an independent MTE1 queue must not overtake it.
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(3U + producer * 16U);
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(4U + producer * 16U);
            }
            const uint32_t qSlot = queryFirst.mloop % 2U;
            ExecuteTileReadyCubeQuery(cubeBlock, queryFirst, tileCount, qSlot);
            // The final notification and its matching ACK belong to this query.
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V2_C2);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V2_C2 + 16U);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(6);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(6 + 16U);
            for (uint32_t producer = 0; producer < 2U; ++producer) {
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(9U + producer * 16U);
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(10U + producer * 16U);
            }
            cubeBlock.TileReadyDrainQuery(qSlot);
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(8);
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(8 + 16U);
        } else {
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(9);
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(10);
            vectorBlock.TileReadyProduceQuery(queryFirst, tileCount);
            // Includes unused slots on a short query. Each ready/free pair is
            // fully retired before this AIV starts a different query epoch.
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE3>(3);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE3>(4);
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE3>(6);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_V>(8);
        }
    }

    __aicore__ inline void ProcessTileReadyExecutor()
    {
        if (constInfo.aicIdx >= constInfo.coreNum) {
            return;
        }
        uint32_t queryEpoch = 0;
        for (uint32_t section = 0; section < sectionNum_; ++section) {
            if ASCEND_IS_AIC {
                cubeBlock.template InitTensors<true>();
            } else {
                vectorBlock.InitTensors();
            }
            GetFASectionInfo(section);
            uint32_t bn = bN2Start_;
            uint32_t query = gS1OStart_;
            while (bn < bN2End_ || (bn == bN2End_ && (query < gS1OEnd_ || (query == gS1OEnd_ && s2OEnd_ != 0U)))) {
                const uint32_t batch = bn / constInfo.n2Size;
                const uint64_t rows = qSeqLensTool.GetActualSeqLength(batch) * constInfo.gSize;
                const uint32_t queryCount = static_cast<uint32_t>((rows + mBaseSize - 1U) / mBaseSize);
                if (query >= queryCount) {
                    ++bn;
                    query = 0;
                    continue;
                }
                const uint32_t tileCount = static_cast<uint32_t>(kvSeqLensTool.GetActualSeqLength(batch) / s2BaseSize);
                const RunInfo queryFirst = TileReadyQueryInfo(bn, query, queryEpoch, tileCount);
                TileReadyRunQuery(queryFirst, tileCount);
                ++queryEpoch;
                ++query;
                if (query == queryCount) {
                    ++bn;
                    query = 0;
                }
            }
            if ASCEND_IS_AIC {
                cubeBlock.template ReleaseTensors<true>();
            } else {
                vectorBlock.ReleaseTensors();
            }
        }
    }
#endif

#if CRA_KV_PARTIAL_PV_STREAM_ENABLE
    __aicore__ inline bool EligibleForPartialPvExecutor()
    {
        if (!useTileReadyExecutor_ || constInfo.dSize != 128U || constInfo.dSizeV != 128U) {
            return false;
        }
        for (uint32_t batch = 0U; batch < constInfo.bSize; ++batch) {
            const uint64_t rows = qSeqLensTool.GetActualSeqLength(batch) * constInfo.gSize;
            bool invalidQueryTail = rows % mBaseSize != 0U;
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
            invalidQueryTail = invalidQueryTail && constInfo.gSize != 1U;
#endif
            if (rows == 0U || invalidQueryTail) {
                return false;
            }
        }
        return true;
    }

    __aicore__ inline void PartialPvRunQuery(const RunInfo& queryFirst, uint32_t tileCount)
    {
        if ASCEND_IS_AIC {
            for (uint32_t producer = 0U; producer < 2U; ++producer) {
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(3U + producer * 16U);
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(4U + producer * 16U);
            }
            const uint32_t qSlot = queryFirst.mloop % 2U;
            ExecutePartialPvCubeQuery(cubeBlock, queryFirst, tileCount, qSlot);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V2_C2);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V2_C2 + 16U);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(6U);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(6U + 16U);
            for (uint32_t producer = 0U; producer < 2U; ++producer) {
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(9U + producer * 16U);
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(10U + producer * 16U);
            }
            cubeBlock.PartialPvDrainQuery(qSlot);
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(8U);
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(8U + 16U);
        } else {
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(9U);
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(10U);
            vectorBlock.TileReadyProduceQuery(queryFirst, tileCount);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE3>(3U);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE3>(4U);
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE3>(6U);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_V>(8U);
        }
    }

    __aicore__ inline void ProcessPartialPvExecutor()
    {
        if (constInfo.aicIdx >= constInfo.coreNum) {
            return;
        }
        uint32_t queryEpoch = 0U;
        for (uint32_t section = 0U; section < sectionNum_; ++section) {
            if ASCEND_IS_AIC {
                cubeBlock.template InitTensors<true>();
            } else {
                vectorBlock.InitTensors();
            }
            GetFASectionInfo(section);
            uint32_t bn = bN2Start_;
            uint32_t query = gS1OStart_;
            while (bn < bN2End_ || (bn == bN2End_ && (query < gS1OEnd_ || (query == gS1OEnd_ && s2OEnd_ != 0U)))) {
                const uint32_t batch = bn / constInfo.n2Size;
                const uint64_t rows = qSeqLensTool.GetActualSeqLength(batch) * constInfo.gSize;
                const uint32_t queryCount = static_cast<uint32_t>(rows / mBaseSize);
                if (query >= queryCount) {
                    ++bn;
                    query = 0U;
                    continue;
                }
                const uint32_t tileCount = static_cast<uint32_t>(kvSeqLensTool.GetActualSeqLength(batch) / s2BaseSize);
                const RunInfo queryFirst = TileReadyQueryInfo(bn, query, queryEpoch, tileCount);
                PartialPvRunQuery(queryFirst, tileCount);
                ++queryEpoch;
                ++query;
                if (query == queryCount) {
                    ++bn;
                    query = 0U;
                }
            }
            if ASCEND_IS_AIC {
                cubeBlock.template ReleaseTensors<true>();
            } else {
                vectorBlock.ReleaseTensors();
            }
        }
    }
#endif

#if CRA_KV_PARTIAL_PV_S3_STREAM_ENABLE
    __aicore__ inline void PartialPvS3RunQuery(const RunInfo& queryFirst, uint32_t tileCount)
    {
        if ASCEND_IS_AIC {
            for (uint32_t producer = 0U; producer < 2U; ++producer) {
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(3U + producer * 16U);
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(4U + producer * 16U);
            }
            const uint32_t qSlot = queryFirst.mloop % 2U;
            ExecutePartialPvS3CubeQuery(cubeBlock, queryFirst, tileCount, qSlot);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V2_C2);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V2_C2 + 16U);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(6U);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(6U + 16U);
            for (uint32_t producer = 0U; producer < 2U; ++producer) {
                for (uint32_t flag = 9U; flag < 9U + 2U * CRA_S3_SLOT_COUNT; ++flag) {
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(flag + producer * 16U);
                }
            }
            cubeBlock.PartialPvDrainQuery(qSlot);
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(8U);
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(8U + 16U);
        } else {
            if (constInfo.subBlockIdx == 0U) {
                // Full S0 spans all three slots; only its joint token is free.
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(9U);
            } else {
                for (uint32_t flag = 9U; flag < 9U + 2U * CRA_S3_SLOT_COUNT; ++flag) {
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(flag);
                }
            }
            vectorBlock.PartialPvS3ProduceQuery(queryFirst, tileCount);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE3>(3U);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE3>(4U);
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE3>(6U);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_V>(8U);
        }
    }

    __aicore__ inline void ProcessPartialPvS3Executor()
    {
        if (constInfo.aicIdx >= constInfo.coreNum) {
            return;
        }
        uint32_t queryEpoch = 0U;
        for (uint32_t section = 0U; section < sectionNum_; ++section) {
            if ASCEND_IS_AIC {
                cubeBlock.template InitTensors<true>();
            } else {
                vectorBlock.InitTensors();
            }
            GetFASectionInfo(section);
            uint32_t bn = bN2Start_;
            uint32_t query = gS1OStart_;
            while (bn < bN2End_ || (bn == bN2End_ && (query < gS1OEnd_ || (query == gS1OEnd_ && s2OEnd_ != 0U)))) {
                const uint32_t batch = bn / constInfo.n2Size;
                const uint64_t rows = qSeqLensTool.GetActualSeqLength(batch) * constInfo.gSize;
                const uint32_t queryCount = static_cast<uint32_t>(rows / mBaseSize);
                if (query >= queryCount) {
                    ++bn;
                    query = 0U;
                    continue;
                }
                const uint32_t tileCount = static_cast<uint32_t>(kvSeqLensTool.GetActualSeqLength(batch) / s2BaseSize);
                const RunInfo queryFirst = TileReadyQueryInfo(bn, query, queryEpoch, tileCount);
                PartialPvS3RunQuery(queryFirst, tileCount);
                ++queryEpoch;
                ++query;
                if (query == queryCount) {
                    ++bn;
                    query = 0U;
                }
            }
            if ASCEND_IS_AIC {
                cubeBlock.template ReleaseTensors<true>();
            } else {
                vectorBlock.ReleaseTensors();
            }
        }
    }
#endif

#if CRA_QROW64_V20_ENABLE
    __aicore__ inline void Q64V20RunQuery(const RunInfo& queryFirst, uint32_t tileCount)
    {
        if ASCEND_IS_AIC {
            for (uint32_t rail = 0U; rail < 2U; ++rail) {
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(3U + rail * 16U);
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(4U + rail * 16U);
            }
            ExecuteQ64V20CubeQuery(cubeBlock, queryFirst, tileCount, queryFirst.mloop % 2U);
            for (uint32_t rail = 0U; rail < 2U; ++rail) {
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(1U + rail * 16U);
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(6U + rail * 16U);
                for (uint32_t slot = 0U; slot < 3U; ++slot) {
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(9U + slot + rail * 16U);
                }
            }
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(8U);
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(8U + 16U);
        } else {
            for (uint32_t slot = 0U; slot < 3U; ++slot) {
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(9U + slot);
            }
            vectorBlock.Q64V20ProduceQuery(queryFirst, tileCount);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE3>(3U);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE3>(4U);
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE3>(6U);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_V>(8U);
        }
    }
#endif

#if CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE
    __aicore__ inline void PartialPvDenseS3RunQuery(const RunInfo& queryFirst, uint32_t tileCount)
    {
#if CRA_QROW64_V20_ENABLE
        Q64V20RunQuery(queryFirst, tileCount);
#else
        if ASCEND_IS_AIC {
            for (uint32_t producer = 0U; producer < 2U; ++producer) {
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(3U + producer * 16U);
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(4U + producer * 16U);
            }
            const uint32_t qSlot = queryFirst.mloop % 2U;
            ExecutePartialPvDenseS3CubeQuery(cubeBlock, queryFirst, tileCount, qSlot);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V2_C2);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V2_C2 + 16U);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(6U);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(6U + 16U);
            for (uint32_t producer = 0U; producer < 2U; ++producer) {
                for (uint32_t flag = 9U; flag < 9U + 2U * CRA_S3_SLOT_COUNT; ++flag) {
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(flag + producer * 16U);
                }
            }
#if !CRA_DENSE64_QPHASE_ENABLE
            cubeBlock.PartialPvDrainQuery(qSlot);
#endif
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(8U);
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(8U + 16U);
        } else {
            if (constInfo.subBlockIdx == 0U) {
                // Full S0 spans all three slots; only its joint token is free.
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(9U);
            } else {
                for (uint32_t flag = 9U; flag < 9U + 2U * CRA_S3_SLOT_COUNT; ++flag) {
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(flag);
                }
            }
            vectorBlock.PartialPvDenseS3ProduceQuery(queryFirst, tileCount);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE3>(3U);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE3>(4U);
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE3>(6U);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_V>(8U);
        }
#endif
    }

    __aicore__ inline void ProcessPartialPvDenseS3Executor()
    {
        if (constInfo.aicIdx >= constInfo.coreNum) {
            return;
        }
#if CRA_QROW64_HYBRID_ENABLE
        if ASCEND_IS_AIC {
            CraScalarFallback::CubeInit();
        }
#endif
        uint32_t queryEpoch = 0U;
        for (uint32_t section = 0U; section < sectionNum_; ++section) {
            if ASCEND_IS_AIC {
                cubeBlock.template InitTensors<true>();
            } else {
                vectorBlock.InitTensors();
            }
            GetFASectionInfo(section);
            uint32_t bn = bN2Start_;
            uint32_t query = gS1OStart_;
            while (bn < bN2End_ || (bn == bN2End_ && (query < gS1OEnd_ || (query == gS1OEnd_ && s2OEnd_ != 0U)))) {
                const uint32_t batch = bn / constInfo.n2Size;
                const uint64_t rows = qSeqLensTool.GetActualSeqLength(batch) * constInfo.gSize;
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
                const uint32_t queryCount = static_cast<uint32_t>((rows + mBaseSize - 1U) / mBaseSize);
#else
                const uint32_t queryCount = static_cast<uint32_t>(rows / mBaseSize);
#endif
                if (query >= queryCount) {
                    ++bn;
                    query = 0U;
                    continue;
                }
                const uint64_t actualKv = kvSeqLensTool.GetActualSeqLength(batch);
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
                const uint32_t tileCount = static_cast<uint32_t>((actualKv + s2BaseSize - 1U) / s2BaseSize);
#else
                const uint32_t tileCount = static_cast<uint32_t>(actualKv / s2BaseSize);
#endif
                const RunInfo queryFirst = TileReadyQueryInfo(bn, query, queryEpoch, tileCount);
                PartialPvDenseS3RunQuery(queryFirst, tileCount);
                ++queryEpoch;
                ++query;
                if (query == queryCount) {
                    ++bn;
                    query = 0U;
                }
            }
            if ASCEND_IS_AIC {
                cubeBlock.template ReleaseTensors<true>();
            } else {
                vectorBlock.ReleaseTensors();
            }
        }
#if CRA_QROW64_HYBRID_ENABLE
        if ASCEND_IS_AIV {
            CraScalarFallback::VectorDrain();
        }
#endif
    }
#endif

#if CRA_QK_ORIENTATION_ENABLE
    __aicore__ inline void Process()
    {
#if CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE
        if (usePartialPvDenseS3Executor_) {
            ProcessPartialPvDenseS3Executor();
            return;
        }
#endif
#if CRA_KV_PARTIAL_PV_S3_STREAM_ENABLE
        if (usePartialPvS3Executor_) {
            ProcessPartialPvS3Executor();
            return;
        }
#endif
#if CRA_KV_PARTIAL_PV_STREAM_ENABLE
        if (usePartialPvExecutor_) {
            ProcessPartialPvExecutor();
            return;
        }
#endif
#if CRA_TILE_READY_EXECUTOR_ENABLE
        if (useTileReadyExecutor_) {
            ProcessTileReadyExecutor();
            return;
        }
#endif
        // Every core takes the same whole-invocation choice outside all sections.
        if (useOrientedQK_) {
            ProcessImpl<true>();
        } else {
            ProcessImpl<false>();
        }
    }
#endif

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void CRA_QK_PROCESS_NAME()
    {
        for (uint32_t sectionIdx = 0; sectionIdx < sectionNum_; sectionIdx++) {
            if (constInfo.aicIdx < constInfo.coreNum) {
                if ASCEND_IS_AIV {
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_V1_C1[0]);
                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_V1_C1[1]);

                    CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_V2_C2);
                    vectorBlock.InitTensors();
                } else {
                    cubeBlock.CRA_QK_ORIENT_MEMBER InitTensors CRA_QK_ORIENT_ARGS();
                }
                FlashAttention CRA_QK_ORIENT_ARGS(sectionIdx);
                if ASCEND_IS_AIV {
                    vectorBlock.ReleaseTensors();
                } else {
                    cubeBlock.CRA_QK_ORIENT_MEMBER ReleaseTensors CRA_QK_ORIENT_ARGS();
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V2_C2);
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V2_C2 + 16);
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[0]);
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[0] + 16);
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[1]);
                    CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_V1_C1[1] + 16);
                }
            }
        }
    }
};

} // namespace QFA_DIRECT_P_SOFTMAX_KERNEL

#endif
