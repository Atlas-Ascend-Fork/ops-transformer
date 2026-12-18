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
 * \file quant_flash_attn_kernel_fullquant_fp8.h
 * \brief
 */

#ifndef QUANT_FLASH_ATTN_KERNEL_FULLQUANT_FP8_H_
#define QUANT_FLASH_ATTN_KERNEL_FULLQUANT_FP8_H_

#include "quant_flash_attn_common_def.h"
#include "../../../common/op_kernel/vector_common.h"
#include "quant_flash_attn_block_cube_fp8.h"
#include "quant_flash_attn_block_vec_fp8.h"
#include "memory_copy_arch35_quant_flash_attn.h"
#include "quant_flash_attn_block_vec_flashdecode.h"

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#include "quant_flash_attn_tiling_data.h"

using namespace AscendC;
using namespace optiling;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;

namespace BaseApi {
template <typename CubeBlockType, typename VecFaBlockType, typename VecFdBlockType>
class QuantFlashAttnKernelFp8 {
public:
    static constexpr uint32_t mBaseSize = CubeBlockType::mBaseSize;
    static constexpr uint32_t s2BaseSize = CubeBlockType::s2BaseSize;
    static constexpr uint32_t dBaseSize = CubeBlockType::dBaseSize;
    static constexpr uint32_t dVBaseSize = CubeBlockType::dVBaseSize;

    static constexpr bool USE_DN = CubeBlockType::USE_DN;
    static constexpr bool HAS_MASK = VecFaBlockType::HAS_MASK;
    static constexpr bool FLASH_DECODE = VecFaBlockType::FLASH_DECODE;

    static constexpr uint32_t PRELOAD_N = 2; // C1 C1 C1 C2
    static constexpr uint32_t PRELOAD_TASK_CACHE_SIZE = PRELOAD_N + 1;

    static constexpr bool PAGE_ATTENTION = CubeBlockType::PAGE_ATTENTION;
    static constexpr LayOutTypeEnum LAYOUT_Q = CubeBlockType::LAYOUT;
    static constexpr LayOutTypeEnum LAYOUT_KV = CubeBlockType::LAYOUT;
    static constexpr ActualSeqLensMode Q_MODE = GetQActSeqMode<LAYOUT_Q>();
    static constexpr ActualSeqLensMode KV_MODE = GetKvActSeqMode<LAYOUT_KV, PAGE_ATTENTION>();

    using INPUT_T = typename CubeBlockType::Q_T;
    using T = typename CubeBlockType::MM_T;
    using OUT_T = typename VecFaBlockType::OUT_T;
    using ConstInfoX = typename CubeBlockType::ConstInfoX;

    GlobalTensor<int32_t> cuSeqLensGmQ_;
    GlobalTensor<int32_t> cuSeqLensGmKv_;
    GlobalTensor<int32_t> seqUsedGmQ_;
    GlobalTensor<int32_t> seqUsedGmKv_;
    GlobalTensor<uint32_t> faMetaDataGm_;
    GlobalTensor<uint32_t> fdMetaDataGm_;
    GlobalTensor<float> softmaxLseGm_;
    __gm__ uint8_t* keyPtr_ = nullptr;
    __gm__ uint8_t* valuePtr_ = nullptr;

    ConstInfoX constInfoFp8_;
    CubeBlockType cubeBlock_;
    VecFaBlockType vecFaBlock_;
    VecFdBlockType vecFdBlock_;

    uint32_t createdTaskCount_ = 0U;

    // schduler params
    uint64_t actSeqLensKvFp8_ = 0;
    uint64_t actSeqLensQFp8_ = 0;
    uint32_t curS2Start_ = 0;
    uint32_t curS2End_ = 0;
    uint32_t prevBIdx_ = 0;
    uint32_t prevBN2Idx_ = 0;
    uint32_t prevGS1Idx_ = 0;
    uint32_t mloop_ = 0;
    bool headS2Split_ = false;
    bool tailS2Split_ = false;

    // metadata
    uint32_t sectionNum_;
    uint32_t metadataAicNum_;
    uint32_t metadataAivNum_;
    // fa metadata
    uint32_t bN2Start_;
    uint32_t bN2End_;
    uint32_t gS1OStart_;
    uint32_t gS1OEnd_;
    uint32_t s2OStart_;
    uint32_t s2OEnd_;
    uint32_t coreFirstTmpOutWsPos_;
    // fd metadata
    FDparamsX fdParams_;

    typename std::conditional<(LAYOUT_Q == LayOutTypeEnum::LAYOUT_TND || LAYOUT_Q == LayOutTypeEnum::LAYOUT_NTD),
                              ActualSeqLensParser<Q_MODE, int32_t, true>, ActualSeqLensParser<Q_MODE, int32_t>>::type
        qCuSeqLensParser_;

    typename std::conditional<
        (!PAGE_ATTENTION && (LAYOUT_KV == LayOutTypeEnum::LAYOUT_TND || LAYOUT_KV == LayOutTypeEnum::LAYOUT_NTD)),
        ActualSeqLensParser<KV_MODE, int32_t, true>, ActualSeqLensParser<KV_MODE, int32_t>>::type kvCuSeqLensParser_;

    ActualSeqLensParser<ActualSeqLensMode::BY_BATCH, int32_t> qSeqUsedParser_;
    ActualSeqLensParser<ActualSeqLensMode::BY_BATCH, int32_t> kvSeqUsedParser_;

    // ==============================fuction=======================================================
    __aicore__ inline QuantFlashAttnKernelFp8()
        : cubeBlock_(constInfoFp8_),
          vecFaBlock_(constInfoFp8_),
          vecFdBlock_(constInfoFp8_){};

    __aicore__ inline void Init(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                __gm__ uint8_t* sinks, __gm__ uint8_t* cuSeqLensQ, __gm__ uint8_t* cuSeqLensKv,
                                __gm__ uint8_t* blockTable, __gm__ uint8_t* dequantScaleQuery,
                                __gm__ uint8_t* dequantScaleKey, __gm__ uint8_t* dequantScaleValue,
                                __gm__ uint8_t* pScale, __gm__ uint8_t* softmaxLse, __gm__ uint8_t* attentionOut,
                                __gm__ uint8_t* workspace, __gm__ uint8_t* metadata, __gm__ uint8_t* sequsedQ,
                                __gm__ uint8_t* sequsedKv, const QuantFlashAttnTilingData& tiling)
    {
        // metadata header 统一经 GlobalTensor 读取, 不直接解引用 gm 地址
        GlobalTensor<uint32_t> metaHeaderGm;
        metaHeaderGm.SetGlobalBuffer((__gm__ uint32_t*)metadata, METADATA_STRIDE);
        sectionNum_ = metaHeaderGm.GetValue(METADATA_HEADER_SECTION_NUM_INDEX);
        metadataAicNum_ = metaHeaderGm.GetValue(METADATA_HEADER_AIC_NUM_INDEX);
        metadataAivNum_ = metaHeaderGm.GetValue(METADATA_HEADER_AIV_NUM_INDEX);
        constInfoFp8_.enableFlashDecode = FLASH_DECODE && (metaHeaderGm.GetValue(METADATA_HEADER_IS_FD_INDEX) != 0U);

        faMetaDataGm_.SetGlobalBuffer((__gm__ uint32_t*)(metadata + METADATA_HEADER_OFFSET),
                                      sectionNum_ * metadataAicNum_ * METADATA_STRIDE);

        InitConstInfo(tiling);
        constInfoFp8_.needInitOutput = metaHeaderGm.GetValue(QFA_HEAD_NEED_INIT_OUTPUT_INDEX) != 0;

        keyPtr_ = key;
        valuePtr_ = value;

        cuSeqLensGmQ_.SetGlobalBuffer((__gm__ int32_t*)cuSeqLensQ, constInfoFp8_.cuSeqLensQSize + 1);
        seqUsedGmKv_.SetGlobalBuffer((__gm__ int32_t*)sequsedKv, constInfoFp8_.seqUsedKvSize);

        InitQCuSeqLensParser(cuSeqLensQ, sequsedQ);
        InitKvCuSeqLensParser(cuSeqLensKv, sequsedKv);

        if ASCEND_IS_AIV {
            vecFaBlock_.InitVecBlock(cuSeqLensQ, cuSeqLensKv, pScale, sinks, blockTable, dequantScaleQuery,
                                     dequantScaleKey, dequantScaleValue, softmaxLse, attentionOut, workspace,
                                     qCuSeqLensParser_);
            vecFaBlock_.ClearOutput();
        }

        if ASCEND_IS_AIC {
            cubeBlock_.InitCubeBlock(query, key, value, blockTable, qCuSeqLensParser_, kvSeqUsedParser_);
        }
        if constexpr (FLASH_DECODE) {
            if ASCEND_IS_AIV {
                fdMetaDataGm_.SetGlobalBuffer(
                    (__gm__ uint32_t*)(metadata + METADATA_HEADER_OFFSET +
                                       sectionNum_ * metadataAicNum_ * METADATA_STRIDE * sizeof(uint32_t)),
                    sectionNum_ * metadataAivNum_ * METADATA_STRIDE);
                vecFdBlock_.InitParams();
                vecFdBlock_.InitGlobalTensor(this->vecFaBlock_.softmaxFDMaxGm_, this->vecFaBlock_.softmaxFDSumGm_,
                                             this->vecFaBlock_.accumOutGm_, this->vecFaBlock_.attentionOutGm_,
                                             this->actualSeqLengthsGmQ_, this->actualSeqLengthsGm, keyPtr_, nullptr,
                                             nullptr);
                if (constInfoFp8_.isSoftmaxLseEnable) {
                    softmaxLseGm_.SetGlobalBuffer((__gm__ float*)softmaxLse);
                    vecFdBlock_.InitSoftmaxLseGm(softmaxLseGm_);
                }
            }
        }
    }

    __aicore__ inline void InitConstInfo(const QuantFlashAttnTilingData& tiling)
    {
        if ASCEND_IS_AIC {
            constInfoFp8_.aicIdx = GetBlockIdx();
        } else {
            constInfoFp8_.aivIdx = GetBlockIdx();
            constInfoFp8_.aicIdx = GetBlockIdx() / GetSubBlockNum();
            constInfoFp8_.subBlockIdx = GetSubBlockIdx();
        }

        const auto& qfaBaseParams = tiling.baseTiling.quantFlashAttnBaseParams;
        const auto& qfaAttenMaskParams = tiling.baseTiling.quantFlashAttnAttenMaskParams;
        const auto& qfaPageAttentionParams = tiling.baseTiling.quantFlashAttnPageAttentionParams;
        const auto& qfaWorkspaceParams = tiling.baseTiling.quantFlashAttnWorkspaceParams;

        constInfoFp8_.bSize = qfaBaseParams.bSize;
        constInfoFp8_.t1Size = qfaBaseParams.t1Size;
        constInfoFp8_.t2Size = qfaBaseParams.t2Size;
        constInfoFp8_.n2Size = qfaBaseParams.n2Size;
        constInfoFp8_.gSize = qfaBaseParams.gSize;
        constInfoFp8_.s1Size = qfaBaseParams.s1Size;
        constInfoFp8_.s2Size = qfaBaseParams.s2Size;
        constInfoFp8_.dSize = qfaBaseParams.dSize;
        constInfoFp8_.dSizeV = qfaBaseParams.dSizeV;
        if constexpr (USE_DN) { // GQA prefill不合轴
            constInfoFp8_.realN2Size = constInfoFp8_.n2Size * constInfoFp8_.gSize;
            constInfoFp8_.realGSize = 1;
        } else {
            constInfoFp8_.realN2Size = constInfoFp8_.n2Size;
            constInfoFp8_.realGSize = constInfoFp8_.gSize;
        }
        constInfoFp8_.cuSeqLensQSize = qfaBaseParams.cuSeqLensQSize;
        constInfoFp8_.cuSeqLensKVSize = qfaBaseParams.cuSeqLensKVSize;
        constInfoFp8_.seqUsedQSize = qfaBaseParams.seqUsedQSize;
        constInfoFp8_.seqUsedKvSize = qfaBaseParams.seqUsedKvSize;
        constInfoFp8_.scaleValue = static_cast<float>(qfaBaseParams.scaleValue);
        constInfoFp8_.coreNum = qfaBaseParams.coreNum;
        constInfoFp8_.outputLayout = static_cast<FA_LAYOUT>(qfaBaseParams.outputLayout);
        // strides
        constInfoFp8_.keyStrides.bnStride = qfaBaseParams.keyStrides.bnStride;
        constInfoFp8_.keyStrides.n2Stride = qfaBaseParams.keyStrides.n2Stride;
        constInfoFp8_.valueStrides.bnStride = qfaBaseParams.valueStrides.bnStride;
        constInfoFp8_.valueStrides.n2Stride = qfaBaseParams.valueStrides.n2Stride;
        constInfoFp8_.kDescaleStrides.bnStride = qfaBaseParams.kDescaleStrides.bnStride;
        constInfoFp8_.kDescaleStrides.n2Stride = qfaBaseParams.kDescaleStrides.n2Stride;
        constInfoFp8_.vDescaleStrides.bnStride = qfaBaseParams.vDescaleStrides.bnStride;
        constInfoFp8_.vDescaleStrides.n2Stride = qfaBaseParams.vDescaleStrides.n2Stride;

        constInfoFp8_.sparseMode = qfaAttenMaskParams.sparseMode;
        constInfoFp8_.preTokens = qfaAttenMaskParams.winLefts;
        constInfoFp8_.nextTokens = qfaAttenMaskParams.winRights;
        constInfoFp8_.attenMaskBatch = qfaAttenMaskParams.attenMaskBatch;
        constInfoFp8_.attenMaskS1Size = qfaAttenMaskParams.attenMaskS1Size;
        constInfoFp8_.attenMaskS2Size = qfaAttenMaskParams.attenMaskS2Size;

        constInfoFp8_.accumOutSize = qfaWorkspaceParams.accumOutSize;
        constInfoFp8_.logSumExpSize = qfaWorkspaceParams.logSumExpSize;

        // pageAttention
        if constexpr (PAGE_ATTENTION) {
            constInfoFp8_.maxBlockNumPerBatch = qfaPageAttentionParams.maxBlockNumPerBatch;
            constInfoFp8_.blockSize = qfaPageAttentionParams.blockSize;
            constInfoFp8_.paLayoutType = qfaPageAttentionParams.paLayoutType;
        }
        // LSE
        constInfoFp8_.isSoftmaxLseEnable = qfaBaseParams.isSoftMaxLseEnable;

        constInfoFp8_.dBasicBlock = Align64Func((uint16_t)constInfoFp8_.dSizeV);
    }

    __aicore__ inline void InitQCuSeqLensParser(__gm__ uint8_t* cuSeqLensQPtr, __gm__ uint8_t* sequsedQPtr)
    {
        if constexpr (LAYOUT_Q == LayOutTypeEnum::LAYOUT_TND || LAYOUT_Q == LayOutTypeEnum::LAYOUT_NTD) {
            qCuSeqLensParser_.Init(cuSeqLensQPtr, constInfoFp8_.cuSeqLensQSize + 1, sequsedQPtr,
                                   constInfoFp8_.seqUsedQSize);
        } else {
            qSeqUsedParser_.Init(seqUsedGmQ_, constInfoFp8_.seqUsedQSize, constInfoFp8_.s1Size);
        }
    }

    __aicore__ inline void InitKvCuSeqLensParser(__gm__ uint8_t* cuSeqLensKvPtr, __gm__ uint8_t* sequsedKvPtr)
    {
        if constexpr (!PAGE_ATTENTION && LAYOUT_KV == LayOutTypeEnum::LAYOUT_TND) {
            kvCuSeqLensParser_.Init(cuSeqLensKvPtr, constInfoFp8_.cuSeqLensKVSize + 1, sequsedKvPtr,
                                    constInfoFp8_.seqUsedKvSize);
        } else if constexpr (PAGE_ATTENTION && LAYOUT_KV == LayOutTypeEnum::LAYOUT_TND) {
            kvCuSeqLensParser_.Init(sequsedKvPtr, constInfoFp8_.seqUsedKvSize, constInfoFp8_.s2Size);
        } else {
            kvSeqUsedParser_.Init(seqUsedGmKv_, constInfoFp8_.seqUsedKvSize, constInfoFp8_.s2Size);
        }
    }

    __aicore__ inline uint32_t GetFAMetaDataIndex(uint32_t coreIdx, uint32_t metaIdx, uint32_t sectionIdx)
    {
        return METADATA_STRIDE * metadataAicNum_ * sectionIdx + METADATA_STRIDE * coreIdx + metaIdx;
    }

    __aicore__ inline uint32_t GetFDMetaDataIndex(uint32_t coreIdx, uint32_t metaIdx, uint32_t sectionIdx)
    {
        return METADATA_STRIDE * metadataAivNum_ * sectionIdx + METADATA_STRIDE * coreIdx + metaIdx;
    }

    __aicore__ inline void CrossCoreBufferInit()
    {
        if ASCEND_IS_AIV {
            vecFaBlock_.InitCrossCoreSync();
        } else {
            cubeBlock_.InitCrossCoreSync();
        }
    }

    __aicore__ inline void CrossCoreBufferUnInit()
    {
        if ASCEND_IS_AIV {
            vecFaBlock_.UnInitCrossCoreSync();
        } else {
            cubeBlock_.UnInitCrossCoreSync();
        }
    }

    __aicore__ inline void FlashAttention(uint32_t sectionIdx)
    {
        if (constInfoFp8_.aicIdx >= constInfoFp8_.coreNum) {
            return;
        }

        GetFASectionInfo(sectionIdx);
        RunInfoX taskRunInfo[PRELOAD_TASK_CACHE_SIZE] = {};

        createdTaskCount_ = 0;
        uint32_t executedTaskCount = 0;
        mloop_ = 0;
        headS2Split_ = false;
        tailS2Split_ = false;

        uint32_t bN2CurFp8 = bN2Start_;
        uint32_t gS1CurFp8 = gS1OStart_;
        uint32_t s2CurFp8 = s2OStart_;
        prevBN2Idx_ = bN2CurFp8;
        prevGS1Idx_ = gS1CurFp8;

        bool shouldDispatchTask = true;
        uint32_t validTaskCount = 0;
        while (shouldDispatchTask || validTaskCount) {
            shouldDispatchTask = ShouldDispatchTask(bN2CurFp8, gS1CurFp8, s2CurFp8);
            if (shouldDispatchTask) {
                TASK_DEAL_MODE taskDealMode = GetTaskDealMode(bN2CurFp8, gS1CurFp8, s2CurFp8);
                if (taskDealMode == TASK_DEAL_MODE::CREATE_TASK) {
                    CreateTask(createdTaskCount_, bN2CurFp8, gS1CurFp8, s2CurFp8, taskRunInfo);
                    createdTaskCount_++;
                    validTaskCount++;
                    UpdateAxisInfo(taskDealMode, bN2CurFp8, gS1CurFp8, s2CurFp8);
                } else if (taskDealMode == TASK_DEAL_MODE::DEAL_ZERO) {
                    UpdateAxisInfo(taskDealMode, bN2CurFp8, gS1CurFp8, s2CurFp8);
                    continue;
                } else {
                    UpdateAxisInfo(taskDealMode, bN2CurFp8, gS1CurFp8, s2CurFp8);
                    continue;
                }
            }
            if (validTaskCount) {
                ExecuteTask(executedTaskCount, taskRunInfo);
                executedTaskCount++;
                if (executedTaskCount > PRELOAD_N) {
                    validTaskCount--;
                }
            }
        }
    }

    __aicore__ inline bool ShouldDispatchTask(uint32_t bN2CurFp8, uint32_t gS1CurFp8, uint32_t s2CurFp8)
    {
        if (bN2CurFp8 != bN2End_) {
            return bN2CurFp8 < bN2End_;
        }
        if (gS1CurFp8 != gS1OEnd_) {
            return gS1CurFp8 < gS1OEnd_;
        }
        return s2CurFp8 < s2OEnd_;
    }

    __aicore__ inline TASK_DEAL_MODE GetTaskDealMode(uint32_t bN2CurFp8, uint32_t gS1CurFp8, uint32_t s2CurFp8)
    {
        bool isFirstTask = (bN2CurFp8 == bN2Start_) && (gS1CurFp8 == gS1OStart_) && (s2CurFp8 == s2OStart_);
        uint32_t bIdx = bN2CurFp8 / constInfoFp8_.realN2Size;
        if (isFirstTask || prevBIdx_ != bIdx) {
            prevBIdx_ = bIdx;
            if constexpr (!PAGE_ATTENTION &&
                          (LAYOUT_KV == LayOutTypeEnum::LAYOUT_TND || LAYOUT_KV == LayOutTypeEnum::LAYOUT_NTD)) {
                actSeqLensKvFp8_ = kvCuSeqLensParser_.GetActualSeqLength(bIdx);
            } else {
                actSeqLensKvFp8_ = kvSeqUsedParser_.GetActualSeqLength(bIdx);
            }
            if constexpr (LAYOUT_Q == LayOutTypeEnum::LAYOUT_TND || LAYOUT_Q == LayOutTypeEnum::LAYOUT_NTD) {
                actSeqLensQFp8_ = qCuSeqLensParser_.GetActualSeqLength(bIdx);
            } else {
                actSeqLensQFp8_ = qSeqUsedParser_.GetActualSeqLength(bIdx);
            }
        }
        uint64_t s2LoopTimes = (actSeqLensKvFp8_ + s2BaseSize - 1) / s2BaseSize;
        uint64_t gS1Size = actSeqLensQFp8_ * constInfoFp8_.realGSize;
        uint64_t gS1LoopTimes = (gS1Size + mBaseSize - 1) / mBaseSize;
        if (s2LoopTimes == 0 || gS1LoopTimes == 0) {
            if (gS1CurFp8 == 0 && s2CurFp8 == 0) {
                return TASK_DEAL_MODE::DEAL_ZERO;
            }
            return TASK_DEAL_MODE::SKIP_ZERO;
        }

        if (isFirstTask || bN2CurFp8 != prevBN2Idx_ || gS1CurFp8 != prevGS1Idx_) {
            if constexpr (!HAS_MASK) {
                CalcCurS2StartEndNoSparse(bN2CurFp8, gS1CurFp8);
            } else {
                CalcCurS2StartEndWithSparse(bN2CurFp8, gS1CurFp8);
            }
            prevBN2Idx_ = bN2CurFp8;
            prevGS1Idx_ = gS1CurFp8;
        }

        if (s2CurFp8 < curS2Start_ && curS2Start_ < curS2End_) {
            return TASK_DEAL_MODE::NOT_START;
        }
        if (s2CurFp8 < curS2Start_ || s2CurFp8 >= curS2End_) {
            return TASK_DEAL_MODE::SKIP_REMAINING_S2;
        }

        if (s2CurFp8 == curS2Start_) {
            mloop_++;
        }

        return TASK_DEAL_MODE::CREATE_TASK;
    }

    __aicore__ inline void GetPreNextTokenLeftUp(int64_t actSeqLensQFp8_, int64_t actSeqLensKvFp8_,
                                                 int64_t& preTokenLeftUp, int64_t& nextTokenLeftUp)
    {
        preTokenLeftUp = constInfoFp8_.preTokens;
        nextTokenLeftUp = constInfoFp8_.nextTokens;
        fa_base_vector::GetSafeActToken(actSeqLensQFp8_, actSeqLensKvFp8_, preTokenLeftUp, nextTokenLeftUp,
                                        constInfoFp8_.sparseMode);

        if (constInfoFp8_.sparseMode == fa_base_vector::BAND) {
            preTokenLeftUp =
                static_cast<int64_t>(actSeqLensQFp8_) - static_cast<int64_t>(actSeqLensKvFp8_) + preTokenLeftUp;
        }

        if (constInfoFp8_.sparseMode == fa_base_vector::RIGHT_DOWN_CAUSAL ||
            constInfoFp8_.sparseMode == fa_base_vector::TREE) {
            nextTokenLeftUp = static_cast<int64_t>(actSeqLensKvFp8_) - static_cast<int64_t>(actSeqLensQFp8_);
        } else if (constInfoFp8_.sparseMode == fa_base_vector::BAND) {
            nextTokenLeftUp =
                static_cast<int64_t>(actSeqLensKvFp8_) - static_cast<int64_t>(actSeqLensQFp8_) + nextTokenLeftUp;
        }
    }

    __aicore__ inline void CalcCurS2StartEndNoSparse(uint32_t bN2CurFp8, uint32_t gS1CurFp8)
    {
        curS2Start_ = 0U;
        curS2End_ = (static_cast<uint32_t>(actSeqLensKvFp8_) + s2BaseSize - 1) / s2BaseSize;
        if ((bN2CurFp8 == bN2Start_) && (gS1CurFp8 == gS1OStart_)) {
            headS2Split_ = s2OStart_ != 0U;
            curS2Start_ = s2OStart_;
        }

        if ((bN2CurFp8 == bN2End_) && (gS1CurFp8 == gS1OEnd_)) {
            tailS2Split_ = s2OEnd_ != 0U;
            curS2End_ = s2OEnd_;
        }
    }

    __aicore__ inline void CalcCurS2StartEndWithSparse(uint32_t bN2CurFp8, uint32_t gS1CurFp8)
    {
        int64_t preTokenLeftUp = 0;
        int64_t nextTokenLeftUp = 0;
        GetPreNextTokenLeftUp(actSeqLensQFp8_, actSeqLensKvFp8_, preTokenLeftUp, nextTokenLeftUp);

        int64_t s1GFirstToken = static_cast<int64_t>(gS1CurFp8) * static_cast<int64_t>(mBaseSize);
        int64_t s1GLastToken = AttentionCommon::Min(s1GFirstToken + static_cast<int64_t>(mBaseSize),
                                                    static_cast<int64_t>(actSeqLensQFp8_) *
                                                        static_cast<int64_t>(constInfoFp8_.realGSize)) -
                               1;

        int64_t s1FirstToken = 0;
        int64_t s1LastToken = 0;
        if constexpr (GetOutUbFormat<LAYOUT_Q>() == UbFormat::S1G) {
            s1FirstToken = static_cast<int64_t>(s1GFirstToken / constInfoFp8_.realGSize);
            s1LastToken = static_cast<int64_t>(s1GLastToken / constInfoFp8_.realGSize);
        } else {
            if (s1GFirstToken / static_cast<int64_t>(actSeqLensQFp8_) ==
                s1GLastToken / static_cast<int64_t>(actSeqLensQFp8_)) {
                s1FirstToken = s1GFirstToken % static_cast<int64_t>(actSeqLensQFp8_);
                s1LastToken = s1GLastToken % static_cast<int64_t>(actSeqLensQFp8_);
            } else {
                s1FirstToken = 0;
                s1LastToken = static_cast<int64_t>(actSeqLensQFp8_);
            }
        }

        uint32_t s2StartWithSparse = 0U;
        uint32_t s2EndWithSparse = 0U;
        int64_t s2FirstToken = s1FirstToken - preTokenLeftUp;
        int64_t s2LastToken = s1LastToken + nextTokenLeftUp;
        if (s2FirstToken >= static_cast<int64_t>(actSeqLensKvFp8_) || s2LastToken < 0 || s2LastToken < s2FirstToken) {
            curS2Start_ = 0U;
            curS2End_ = 0U;
            return;
        }
        s2FirstToken = ClipSInnerToken(s2FirstToken, 0, static_cast<int64_t>(actSeqLensKvFp8_ - 1));
        s2LastToken = ClipSInnerToken(s2LastToken, 0, static_cast<int64_t>(actSeqLensKvFp8_ - 1));

        s2StartWithSparse = static_cast<uint32_t>(s2FirstToken) / s2BaseSize;
        s2EndWithSparse = static_cast<uint32_t>(s2LastToken) / s2BaseSize + 1U;

        curS2Start_ = s2StartWithSparse;
        curS2End_ = s2EndWithSparse;

        if (bN2CurFp8 == bN2Start_ && gS1CurFp8 == gS1OStart_) {
            headS2Split_ = s2OStart_ > s2StartWithSparse ? true : false;
            curS2Start_ = AttentionCommon::Max(s2StartWithSparse, s2OStart_);
        }
        if (bN2CurFp8 == bN2End_ && gS1CurFp8 == gS1OEnd_) {
            tailS2Split_ = s2OEnd_ > 0U ? true : false;
            curS2End_ = s2OEnd_ > 0U ? AttentionCommon::Min(s2EndWithSparse, s2OEnd_) : s2EndWithSparse;
        }
        return;
    }

    __aicore__ inline void ExecuteTask(uint64_t loop, RunInfoX taskRunInfo[PRELOAD_TASK_CACHE_SIZE])
    {
        RunInfoX& runInfo0 = taskRunInfo[loop % PRELOAD_TASK_CACHE_SIZE];
        RunInfoX& runInfoNegN = taskRunInfo[(loop - PRELOAD_N) % PRELOAD_TASK_CACHE_SIZE];
        if (runInfo0.isValid) {
            if ASCEND_IS_AIC {
                ComputeMm1(runInfo0);
            } else {
                ComputeVec1(runInfo0);
            }
        }

        if (loop >= PRELOAD_N) {
            if (runInfoNegN.isValid) {
                if ASCEND_IS_AIC {
                    ComputeMm2(runInfoNegN);
                } else {
                    ComputeVec2(runInfoNegN);
                }
                runInfoNegN.isValid = false;
            }
        }
    }

    __aicore__ inline void ComputeMm1(RunInfoX& runInfo)
    {
        cubeBlock_.IterateBmm1(runInfo);
    }

    __aicore__ inline void ComputeMm2(RunInfoX& runInfo)
    {
        cubeBlock_.IterateBmm2(runInfo);
    }

    __aicore__ inline void ComputeVec1(RunInfoX& runInfo)
    {
        vecFaBlock_.ProcessVec1(runInfo);
    }

    __aicore__ inline void ComputeVec2(RunInfoX& runInfo)
    {
        this->vecFaBlock_.ProcessVec2(runInfo);
    }

    __aicore__ inline void CreateTask(uint64_t loop, uint32_t bN2CurFp8, uint32_t gS1CurFp8, uint32_t s2CurFp8,
                                      RunInfoX taskRunInfo[PRELOAD_TASK_CACHE_SIZE])
    {
        RunInfoX& runInfo = taskRunInfo[loop % PRELOAD_TASK_CACHE_SIZE];
        CalcParams(loop, bN2CurFp8, gS1CurFp8, s2CurFp8, runInfo);
        runInfo.isValid = true;
    }

    __aicore__ inline void CalcParams(uint64_t loop, uint32_t bN2CurFp8, uint32_t gS1CurFp8, uint32_t s2CurFp8,
                                      RunInfoX& runInfoFp8)
    {
        runInfoFp8.loop = loop;
        runInfoFp8.mloop = mloop_;
        runInfoFp8.bIdx = bN2CurFp8 / (constInfoFp8_.realN2Size);
        runInfoFp8.n2Idx = (bN2CurFp8 / (constInfoFp8_.realN2Size / constInfoFp8_.n2Size)) % constInfoFp8_.n2Size;
        runInfoFp8.realN2Idx = bN2CurFp8 % constInfoFp8_.realN2Size;
        runInfoFp8.gS1Idx = gS1CurFp8 * mBaseSize;
        if constexpr (LAYOUT_Q == LayOutTypeEnum::LAYOUT_BSH || LAYOUT_Q == LayOutTypeEnum::LAYOUT_SBH ||
                      LAYOUT_Q == LayOutTypeEnum::LAYOUT_TND) {
            // S1G layout
            runInfoFp8.s1Idx = runInfoFp8.gS1Idx / constInfoFp8_.realGSize;
        } else {
            // GS1 layout (NTD)
            runInfoFp8.s1Idx = runInfoFp8.gS1Idx % actSeqLensQFp8_;
        }
        runInfoFp8.s2Idx = s2CurFp8 * s2BaseSize;
        runInfoFp8.actS1Size = actSeqLensQFp8_;
        runInfoFp8.actS2Size = actSeqLensKvFp8_;

        runInfoFp8.actMSize = mBaseSize;
        uint64_t gS1Size = runInfoFp8.actS1Size * constInfoFp8_.realGSize;
        if (((gS1CurFp8 + 1) * mBaseSize) > gS1Size) {
            runInfoFp8.actMSize = gS1Size - gS1CurFp8 * mBaseSize;
        }
        runInfoFp8.actSingleLoopS2Size = s2BaseSize;
        if (((s2CurFp8 + 1) * s2BaseSize) > runInfoFp8.actS2Size) {
            runInfoFp8.actSingleLoopS2Size = runInfoFp8.actS2Size - s2CurFp8 * s2BaseSize;
        }
        runInfoFp8.actSingleLoopS2SizeAlign = AttentionCommon::Align((uint32_t)runInfoFp8.actSingleLoopS2Size,
                                                                     (uint32_t)(FA_BYTE_BLOCK / sizeof(INPUT_T)));

        runInfoFp8.isChangeBatch = false;

        GetPreNextTokenLeftUp(actSeqLensQFp8_, actSeqLensKvFp8_, runInfoFp8.preTokensLeftUp,
                              runInfoFp8.nextTokensLeftUp);

        runInfoFp8.isFirstS2Loop = ((loop == 0) || (s2CurFp8 == curS2Start_));
        runInfoFp8.isS2SplitCore = false;
        runInfoFp8.faTmpOutWsPos = coreFirstTmpOutWsPos_;
        runInfoFp8.isLastS2Loop = (s2CurFp8 + 1 == curS2End_);

        if constexpr (USE_DN) {
            runInfoFp8.actMSizeAlign32 = (runInfoFp8.actMSize + 31) >> 5 << 5;
            runInfoFp8.actVecMSize =
                runInfoFp8.actMSize <= 16 ? runInfoFp8.actMSize : (runInfoFp8.actMSizeAlign32 >> 1);
        } else {
            runInfoFp8.actVecMSize = (runInfoFp8.actMSize + 1) >> 1;
        }
        runInfoFp8.vecMbaseIdx = 0;
        if (constInfoFp8_.subBlockIdx == 1) {
            runInfoFp8.vecMbaseIdx = runInfoFp8.actVecMSize;
            runInfoFp8.actVecMSize = runInfoFp8.actMSize - runInfoFp8.actVecMSize;
        }

        if ((bN2Start_ == bN2End_ && gS1OStart_ == gS1OEnd_)) {
            runInfoFp8.isS2SplitCore = true;
        } else {
            if (headS2Split_ && (bN2CurFp8 == bN2Start_) && (gS1CurFp8 == gS1OStart_)) {
                runInfoFp8.isS2SplitCore = true;
            } else if (tailS2Split_ && (bN2CurFp8 == bN2End_) && (gS1CurFp8 == gS1OEnd_)) {
                runInfoFp8.isS2SplitCore = true;
                runInfoFp8.faTmpOutWsPos = headS2Split_ ? (runInfoFp8.faTmpOutWsPos + 1) : runInfoFp8.faTmpOutWsPos;
            }
        }
    }

    __aicore__ inline void UpdateAxisInfo(TASK_DEAL_MODE taskDealMode, uint32_t& bN2CurFp8, uint32_t& gS1CurFp8,
                                          uint32_t& s2CurFp8)
    {
        uint64_t s2LoopTimes = (actSeqLensKvFp8_ + s2BaseSize - 1) / s2BaseSize;
        uint64_t gS1Size = actSeqLensQFp8_ * constInfoFp8_.realGSize;
        uint64_t gS1LoopTimes = (gS1Size + mBaseSize - 1) / mBaseSize;
        if (taskDealMode == TASK_DEAL_MODE::NOT_START) {
            s2CurFp8 = curS2Start_;
            return;
        }
        if (taskDealMode != TASK_DEAL_MODE::SKIP_REMAINING_S2) {
            if (s2CurFp8 + 1 < s2LoopTimes) {
                s2CurFp8++;
                return;
            }
        }

        s2CurFp8 = 0;
        if (gS1CurFp8 + 1 < gS1LoopTimes) {
            gS1CurFp8++;
            return;
        }

        gS1CurFp8 = 0;
        bN2CurFp8++;
    }
    __aicore__ inline void FlashDecode(uint32_t sectionIdx)
    {
        // FD静态Tensor业务区必须完全落在FA瞬态区内, 编译期校验布局容量
        static_assert(VecFdBlockType::GetFdTotalUbSize() <= VecFaBlockType::GetTransientUbSize(),
                      "FD static UB region exceeds FA transient region");
        if (!constInfoFp8_.enableFlashDecode) {
            return;
        }
        GetFDSectionInfo(sectionIdx);
        const bool fdActive = (fdParams_.fdCoreEnable != 0U);
        if (fdActive) {
            vecFdBlock_.template InitBuffers<VecFaBlockType::GetMmUbTotalSize() + VecFaBlockType::GetPersistUbSize()>();
            AscendC::ICachePreLoad(2);
            vecFdBlock_.AllocEventID();
        }
        SyncAll();
        if (fdActive) {
            vecFdBlock_.FlashDecode(fdParams_);
            vecFdBlock_.FreeEventID();
        }
        SyncAll();
    }

    __aicore__ inline void GetFDSectionInfo(uint32_t sectionIdx)
    {
        fdParams_.mLen =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfoFp8_.aivIdx, QFA_FD_M_NUM_INDEX, sectionIdx));
        fdParams_.fdCoreEnable = fdParams_.mLen > 0 ? 1U : 0U;
        if (!fdParams_.fdCoreEnable) {
            return;
        }
        fdParams_.fdBN2Idx =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfoFp8_.aivIdx, QFA_FD_BN2_IDX_INDEX, sectionIdx));
        fdParams_.fdMIdx =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfoFp8_.aivIdx, QFA_FD_M_IDX_INDEX, sectionIdx));
        fdParams_.fdWorkspaceIdx =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfoFp8_.aivIdx, QFA_FD_WORKSPACE_IDX_INDEX, sectionIdx));
        fdParams_.fdS2SplitNum =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfoFp8_.aivIdx, QFA_FD_WORKSPACE_NUM_INDEX, sectionIdx));
        fdParams_.mStart =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfoFp8_.aivIdx, QFA_FD_M_START_INDEX, sectionIdx));
    }

    __aicore__ inline void GetFASectionInfo(uint32_t sectionIdx)
    {
        bN2Start_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfoFp8_.aicIdx, QFA_BN2_START_INDEX, sectionIdx));
        gS1OStart_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfoFp8_.aicIdx, QFA_M_START_INDEX, sectionIdx));
        s2OStart_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfoFp8_.aicIdx, QFA_S2_START_INDEX, sectionIdx));
        bN2End_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfoFp8_.aicIdx, QFA_BN2_END_INDEX, sectionIdx));
        gS1OEnd_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfoFp8_.aicIdx, QFA_M_END_INDEX, sectionIdx));
        s2OEnd_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfoFp8_.aicIdx, QFA_S2_END_INDEX, sectionIdx));
        coreFirstTmpOutWsPos_ = faMetaDataGm_.GetValue(
            GetFAMetaDataIndex(constInfoFp8_.aicIdx, QFA_FIRST_FD_DATA_WORKSPACE_IDX_INDEX, sectionIdx));
    }

    __aicore__ inline void Process()
    {
        if (constInfoFp8_.aicIdx < constInfoFp8_.coreNum) {
            if ASCEND_IS_AIV {
                vecFaBlock_.InitBuffers();
                vecFaBlock_.AllocEventID();
            } else {
                cubeBlock_.InitBuffers();
                cubeBlock_.AllocEventID();
            }
            CrossCoreBufferInit();
        }
        for (uint32_t sectionIdx = 0; sectionIdx < sectionNum_; sectionIdx++) {
            if (constInfoFp8_.aicIdx < constInfoFp8_.coreNum) {
                FlashAttention(sectionIdx);
            }
            if constexpr (FLASH_DECODE) {
                if ASCEND_IS_AIV {
                    FlashDecode(sectionIdx);
                }
            }
        }

        if (constInfoFp8_.aicIdx < constInfoFp8_.coreNum) {
            if ASCEND_IS_AIV {
                vecFaBlock_.FreeEventID();
            } else {
                cubeBlock_.FreeEventID();
            }
            CrossCoreBufferUnInit();
        }
    }
}; // QuantFlashAttnKernelFp8

} // namespace BaseApi

#endif // QUANT_FLASH_ATTN_KERNEL_FULLQUANT_FP8_H_
