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
 * \file quant_flash_attn_kernel_hif8.h
 * \brief
 */

#ifndef QUANT_FLASH_ATTN_KERNEL_HIF8_H_
#define QUANT_FLASH_ATTN_KERNEL_HIF8_H_

#include "quant_flash_attn_common_def.h"
#include "quant_flash_attn_block_cube_hif8.h"
#include "quant_flash_attn_block_vec_hif8.h"
#include "quant_flash_attn_block_vec_flashdecode.h"
#include "memory_copy_arch35_quant_flash_attn.h"
#include "../../../common/op_kernel/vector_common.h"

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
__aicore__ inline int64_t ClipSInnerTokenHif8(int64_t sInnerToken, int64_t minValue, int64_t maxValue)
{
    sInnerToken = sInnerToken > minValue ? sInnerToken : minValue;
    sInnerToken = sInnerToken < maxValue ? sInnerToken : maxValue;
    return sInnerToken;
}

template <typename CubeBlockType, typename VecFaBlockType, typename VecFdBlockType>
class QuantFlashAttnKernelHif8 {
public:
    static constexpr uint32_t mBaseSize = CubeBlockType::mBaseSize;
    static constexpr uint32_t s2BaseSize = CubeBlockType::s2BaseSize;
    static constexpr uint32_t dBaseSize = CubeBlockType::dBaseSize;
    static constexpr uint32_t dVBaseSize = CubeBlockType::dVBaseSize;

    static constexpr bool USE_DN = CubeBlockType::USE_DN;
    static constexpr bool HAS_MASK = VecFaBlockType::HAS_MASK;

    static constexpr uint32_t PRELOAD_N = 2; // 2 : C1 C1 C1 C2
    static constexpr uint32_t PRELOAD_TASK_CACHE_SIZE = PRELOAD_N + 1;

    static constexpr bool PAGE_ATTENTION = CubeBlockType::PAGE_ATTENTION;
    static constexpr bool FLASH_DECODE = VecFaBlockType::FLASH_DECODE;
    static constexpr bool HAS_DROP = VecFaBlockType::HAS_DROP;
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

    ConstInfoX constInfoHif8_;
    CubeBlockType cubeBlock_;
    VecFaBlockType vecFaBlock_;
    VecFdBlockType vecFdBlock_;

    uint32_t createdTaskCount_ = 0U;

    // schduler params
    uint64_t actSeqLensKvHif8_ = 0;
    uint64_t actSeqLensQHif8_ = 0;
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

    typename std::conditional<(LAYOUT_Q == LayOutTypeEnum::LAYOUT_TND), ActualSeqLensParser<Q_MODE, int32_t, true>,
                              ActualSeqLensParser<Q_MODE, int32_t>>::type qCuSeqLensParser_;

    typename std::conditional<(!PAGE_ATTENTION && LAYOUT_KV == LayOutTypeEnum::LAYOUT_TND),
                              ActualSeqLensParser<KV_MODE, int32_t, true>, ActualSeqLensParser<KV_MODE, int32_t>>::type
        kvCuSeqLensParser_;

    ActualSeqLensParser<ActualSeqLensMode::BY_BATCH, int32_t> qSeqUsedParser_;
    ActualSeqLensParser<ActualSeqLensMode::BY_BATCH, int32_t> kvSeqUsedParser_;

    // ==============================fuction=======================================================
    __aicore__ inline QuantFlashAttnKernelHif8()
        : cubeBlock_(constInfoHif8_),
          vecFaBlock_(constInfoHif8_),
          vecFdBlock_(constInfoHif8_){};
    __aicore__ inline void Init(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                __gm__ uint8_t* sinks, __gm__ uint8_t* attnMask, __gm__ uint8_t* cuSeqLensQ,
                                __gm__ uint8_t* cuSeqLensKv, __gm__ uint8_t* blockTable,
                                __gm__ uint8_t* dequantScaleQuery, __gm__ uint8_t* dequantScaleKey,
                                __gm__ uint8_t* dequantScaleValue, __gm__ uint8_t* pScale, __gm__ uint8_t* softmaxLse,
                                __gm__ uint8_t* attnOut, __gm__ uint8_t* workspace, __gm__ uint8_t* metadata,
                                __gm__ uint8_t* sequsedQ, __gm__ uint8_t* sequsedKv, __gm__ uint8_t* seed,
                                __gm__ uint8_t* offset, const QuantFlashAttnTilingData& tiling)
    {
        // metadata header 统一经 GlobalTensor 读取, 不直接解引用 gm 地址
        GlobalTensor<uint32_t> metaHeaderGm;
        metaHeaderGm.SetGlobalBuffer((__gm__ uint32_t*)metadata, METADATA_STRIDE);
        InitConstInfo(tiling);
        InitDropoutInfo(tiling, seed, offset);
        constInfoHif8_.needInitOutput =
            (metadata != nullptr) && (metaHeaderGm.GetValue(QFA_HEAD_NEED_INIT_OUTPUT_INDEX) != 0);

        keyPtr_ = key;
        valuePtr_ = value;

        if constexpr (LAYOUT_Q == LayOutTypeEnum::LAYOUT_TND) {
            cuSeqLensGmQ_.SetGlobalBuffer((__gm__ int32_t*)cuSeqLensQ, constInfoHif8_.cuSeqLensQSize);
            seqUsedGmQ_.SetGlobalBuffer((__gm__ int32_t*)sequsedQ, constInfoHif8_.seqUsedQSize);
        } else {
            seqUsedGmQ_.SetGlobalBuffer((__gm__ int32_t*)sequsedQ, constInfoHif8_.seqUsedQSize);
        }
        if constexpr (LAYOUT_KV == LayOutTypeEnum::LAYOUT_TND) {
            cuSeqLensGmKv_.SetGlobalBuffer((__gm__ int32_t*)cuSeqLensKv, constInfoHif8_.cuSeqLensKVSize);
            seqUsedGmKv_.SetGlobalBuffer((__gm__ int32_t*)sequsedKv, constInfoHif8_.seqUsedKvSize);
        } else {
            seqUsedGmKv_.SetGlobalBuffer((__gm__ int32_t*)sequsedKv, constInfoHif8_.seqUsedKvSize);
        }
        sectionNum_ = metaHeaderGm.GetValue(METADATA_HEADER_SECTION_NUM_INDEX);
        metadataAicNum_ = metaHeaderGm.GetValue(METADATA_HEADER_AIC_NUM_INDEX);
        metadataAivNum_ = metaHeaderGm.GetValue(METADATA_HEADER_AIV_NUM_INDEX);
        constInfoHif8_.enableFlashDecode = FLASH_DECODE && (metaHeaderGm.GetValue(METADATA_HEADER_IS_FD_INDEX) != 0U);

        faMetaDataGm_.SetGlobalBuffer((__gm__ uint32_t*)(metadata + METADATA_HEADER_OFFSET),
                                      sectionNum_ * metadataAicNum_ * METADATA_STRIDE);

        InitQCuSeqLensParser(cuSeqLensQ, sequsedQ);
        InitKvCuSeqLensParser(cuSeqLensKv, sequsedKv);

        if ASCEND_IS_AIV {
            if constexpr (LAYOUT_Q == LayOutTypeEnum::LAYOUT_TND) {
                vecFaBlock_.InitVecBlock(cuSeqLensQ, cuSeqLensKv, dequantScaleQuery, dequantScaleKey, dequantScaleValue,
                                         pScale, sinks, attnMask, softmaxLse, attnOut, workspace);
                vecFaBlock_.SetCuSeqLensParser(qCuSeqLensParser_);
            } else {
                vecFaBlock_.InitVecBlock(sequsedQ, sequsedKv, dequantScaleQuery, dequantScaleKey, dequantScaleValue,
                                         pScale, sinks, attnMask, softmaxLse, attnOut, workspace);
                vecFaBlock_.SetCuSeqLensParser(qSeqUsedParser_);
            }
            // dropout 变长前缀需要 KV 实际长度: 统一解析器内部按 seqUsed/cu_seqlens/静态默认值兼容各布局
            if constexpr (HAS_DROP) {
                vecFaBlock_.InitKvSeqParser(cuSeqLensKv, constInfoHif8_.cuSeqLensKVSize, sequsedKv,
                                            constInfoHif8_.seqUsedKvSize, constInfoHif8_.s2Size);
            }
            vecFaBlock_.ClearOutput();
        }

        if ASCEND_IS_AIC {
            if constexpr (LAYOUT_Q == LayOutTypeEnum::LAYOUT_TND) {
                cubeBlock_.InitCubeBlock(query, key, value, blockTable, dequantScaleQuery, dequantScaleKey,
                                         dequantScaleValue, qCuSeqLensParser_, kvCuSeqLensParser_);
            } else {
                cubeBlock_.InitCubeBlock(query, key, value, blockTable, dequantScaleQuery, dequantScaleKey,
                                         dequantScaleValue, qSeqUsedParser_, kvSeqUsedParser_);
            }
        }
        if constexpr (FLASH_DECODE) {
            if ASCEND_IS_AIV {
                fdMetaDataGm_.SetGlobalBuffer(
                    (__gm__ uint32_t*)(metadata + METADATA_HEADER_OFFSET +
                                       sectionNum_ * metadataAicNum_ * METADATA_STRIDE * sizeof(uint32_t)),
                    sectionNum_ * metadataAivNum_ * METADATA_STRIDE);
                vecFdBlock_.InitParams();
                vecFdBlock_.InitGlobalTensor(this->vecFaBlock_.softmaxFDMaxGm_, this->vecFaBlock_.softmaxFDSumGm_,
                                             this->vecFaBlock_.accumOutGm_, this->vecFaBlock_.attentionOutGm_, keyPtr_);
                if (constInfoHif8_.isSoftmaxLseEnable) {
                    softmaxLseGm_.SetGlobalBuffer((__gm__ float*)softmaxLse);
                    vecFdBlock_.InitSoftmaxLseGm(softmaxLseGm_);
                }
                if constexpr (LAYOUT_Q == LayOutTypeEnum::LAYOUT_TND) {
                    vecFdBlock_.SetCuSeqLensParsers(qCuSeqLensParser_, kvCuSeqLensParser_);
                } else {
                    vecFdBlock_.SetCuSeqLensParsers(qSeqUsedParser_, kvSeqUsedParser_);
                }
            }
        }
    }

    __aicore__ inline void InitConstInfo(const QuantFlashAttnTilingData& tiling)
    {
        if ASCEND_IS_AIC {
            constInfoHif8_.aicIdx = GetBlockIdx();
        } else {
            constInfoHif8_.aivIdx = GetBlockIdx();
            constInfoHif8_.aicIdx = GetBlockIdx() / GetSubBlockNum();
            constInfoHif8_.subBlockIdx = GetSubBlockIdx();
        }

        const auto& qfaBaseParams = tiling.baseTiling.quantFlashAttnBaseParams;
        const auto& qfaAttenMaskParams = tiling.baseTiling.quantFlashAttnAttenMaskParams;
        const auto& qfaPageAttentionParams = tiling.baseTiling.quantFlashAttnPageAttentionParams;
        const auto& qfaWorkspaceParams = tiling.baseTiling.quantFlashAttnWorkspaceParams;

        constInfoHif8_.bSize = qfaBaseParams.bSize;
        constInfoHif8_.t1Size = qfaBaseParams.t1Size;
        constInfoHif8_.t2Size = qfaBaseParams.t2Size;
        constInfoHif8_.n2Size = qfaBaseParams.n2Size;
        constInfoHif8_.gSize = qfaBaseParams.gSize;
        constInfoHif8_.s1Size = qfaBaseParams.s1Size;
        constInfoHif8_.s2Size = qfaBaseParams.s2Size;
        constInfoHif8_.dSize = qfaBaseParams.dSize;
        constInfoHif8_.dSizeV = qfaBaseParams.dSizeV;
        if constexpr (USE_DN) { // prefill不合轴
            constInfoHif8_.realN2Size = constInfoHif8_.n2Size * constInfoHif8_.gSize;
            constInfoHif8_.realGSize = 1;
        } else { // decode合轴
            constInfoHif8_.realN2Size = constInfoHif8_.n2Size;
            constInfoHif8_.realGSize = constInfoHif8_.gSize;
        }
        constInfoHif8_.cuSeqLensQSize = qfaBaseParams.cuSeqLensQSize;
        constInfoHif8_.cuSeqLensKVSize = qfaBaseParams.cuSeqLensKVSize;
        constInfoHif8_.seqUsedQSize = qfaBaseParams.seqUsedQSize;
        constInfoHif8_.seqUsedKvSize = qfaBaseParams.seqUsedKvSize;
        constInfoHif8_.scaleValue = static_cast<float>(qfaBaseParams.scaleValue);
        constInfoHif8_.coreNum = qfaBaseParams.coreNum;
        constInfoHif8_.outputLayout = static_cast<FA_LAYOUT>(qfaBaseParams.outputLayout);
        constInfoHif8_.sparseMode = qfaAttenMaskParams.sparseMode;
        constInfoHif8_.preTokens = qfaAttenMaskParams.winLefts;
        constInfoHif8_.nextTokens = qfaAttenMaskParams.winRights;
        constInfoHif8_.attenMaskBatch = qfaAttenMaskParams.attenMaskBatch;
        constInfoHif8_.attenMaskS1Size = qfaAttenMaskParams.attenMaskS1Size;
        constInfoHif8_.attenMaskS2Size = qfaAttenMaskParams.attenMaskS2Size;

        constInfoHif8_.accumOutSize = qfaWorkspaceParams.accumOutSize;
        constInfoHif8_.logSumExpSize = qfaWorkspaceParams.logSumExpSize;

        // pageAttention
        if constexpr (PAGE_ATTENTION) {
            constInfoHif8_.maxBlockNumPerBatch = qfaPageAttentionParams.maxBlockNumPerBatch;
            constInfoHif8_.blockSize = qfaPageAttentionParams.blockSize;
            constInfoHif8_.paLayoutType = qfaPageAttentionParams.paLayoutType;
        }
        // LSE
        constInfoHif8_.isSoftmaxLseEnable = qfaBaseParams.isSoftMaxLseEnable;

        constInfoHif8_.dBasicBlock = Align64Func((uint16_t)constInfoHif8_.dSizeV);
    }

    __aicore__ inline uint64_t ReadDropoutScalar(__gm__ uint8_t* scalarPtr)
    {
        // seed/offset 为 uint64 张量: 用 GlobalTensor 读取标量, 不直接解引用 GM 地址
        if (scalarPtr == nullptr) {
            return 0U;
        }
        GlobalTensor<uint64_t> scalarGm;
        scalarGm.SetGlobalBuffer((__gm__ uint64_t*)scalarPtr, 1U);
        return scalarGm.GetValue(0);
    }

    __aicore__ inline void InitDropoutInfo(const QuantFlashAttnTilingData& tiling, __gm__ uint8_t* seed,
                                           __gm__ uint8_t* offset)
    {
        if constexpr (HAS_DROP) {
            const auto& qfaBaseParams = tiling.baseTiling.quantFlashAttnBaseParams;
            constInfoHif8_.keepProb = qfaBaseParams.keepProb;
            constInfoHif8_.keepProbUint8 = qfaBaseParams.keepProbUint8;
            constInfoHif8_.seed = ReadDropoutScalar(seed);
            constInfoHif8_.offset = ReadDropoutScalar(offset);
            constInfoHif8_.hasDrop = 1U;
        } else {
            constInfoHif8_.seed = 0U;
            constInfoHif8_.offset = 0U;
            constInfoHif8_.hasDrop = 0U;
        }
    }

    __aicore__ inline void InitQCuSeqLensParser(__gm__ uint8_t* cuSeqLensQPtr, __gm__ uint8_t* sequsedQPtr)
    {
        if constexpr (LAYOUT_Q == LayOutTypeEnum::LAYOUT_TND) {
            qCuSeqLensParser_.Init(cuSeqLensQPtr, constInfoHif8_.cuSeqLensQSize, sequsedQPtr,
                                   constInfoHif8_.seqUsedQSize);
        } else {
            qSeqUsedParser_.Init(seqUsedGmQ_, constInfoHif8_.seqUsedQSize, constInfoHif8_.s1Size);
        }
    }

    __aicore__ inline void InitKvCuSeqLensParser(__gm__ uint8_t* cuSeqLensKvPtr, __gm__ uint8_t* sequsedKvPtr)
    {
        if constexpr (!PAGE_ATTENTION && LAYOUT_KV == LayOutTypeEnum::LAYOUT_TND) {
            kvCuSeqLensParser_.Init(cuSeqLensKvPtr, constInfoHif8_.cuSeqLensKVSize, sequsedKvPtr,
                                    constInfoHif8_.seqUsedKvSize);
        } else if constexpr (PAGE_ATTENTION && LAYOUT_KV == LayOutTypeEnum::LAYOUT_TND) {
            kvCuSeqLensParser_.Init(sequsedKvPtr, constInfoHif8_.seqUsedKvSize, constInfoHif8_.s2Size);
        } else {
            kvSeqUsedParser_.Init(seqUsedGmKv_, constInfoHif8_.seqUsedKvSize, constInfoHif8_.s2Size);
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
        if (constInfoHif8_.aicIdx >= constInfoHif8_.coreNum) {
            return;
        }

        GetFASectionInfo(sectionIdx);
        RunInfoX taskRunInfo[PRELOAD_TASK_CACHE_SIZE] = {};

        createdTaskCount_ = 0;
        uint32_t executedTaskCount = 0;
        mloop_ = 0;
        headS2Split_ = false;
        tailS2Split_ = false;

        uint32_t bN2CurHif8 = bN2Start_;
        uint32_t gS1CurHif8 = gS1OStart_;
        uint32_t s2CurHif8 = s2OStart_;
        prevBN2Idx_ = bN2CurHif8;
        prevGS1Idx_ = gS1CurHif8;

        bool shouldDispatchTask = true;
        uint32_t validTaskCount = 0;
        while (shouldDispatchTask || validTaskCount) {
            shouldDispatchTask = ShouldDispatchTask(bN2CurHif8, gS1CurHif8, s2CurHif8);
            if (shouldDispatchTask) {
                TASK_DEAL_MODE taskDealMode = GetTaskDealMode(bN2CurHif8, gS1CurHif8, s2CurHif8);
                if (taskDealMode == TASK_DEAL_MODE::CREATE_TASK) {
                    CreateTask(createdTaskCount_, bN2CurHif8, gS1CurHif8, s2CurHif8, taskRunInfo);
                    createdTaskCount_++;
                    validTaskCount++;
                    UpdateAxisInfo(taskDealMode, bN2CurHif8, gS1CurHif8, s2CurHif8);
                } else if (taskDealMode == TASK_DEAL_MODE::DEAL_ZERO) {
                    UpdateAxisInfo(taskDealMode, bN2CurHif8, gS1CurHif8, s2CurHif8);
                    continue;
                } else {
                    UpdateAxisInfo(taskDealMode, bN2CurHif8, gS1CurHif8, s2CurHif8);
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

    __aicore__ inline bool ShouldDispatchTask(uint32_t bN2CurHif8, uint32_t gS1CurHif8, uint32_t s2CurHif8)
    {
        if (bN2CurHif8 != bN2End_) {
            return bN2CurHif8 < bN2End_;
        }
        if (gS1CurHif8 != gS1OEnd_) {
            return gS1CurHif8 < gS1OEnd_;
        }
        return s2CurHif8 < s2OEnd_;
    }

    __aicore__ inline TASK_DEAL_MODE GetTaskDealMode(uint32_t bN2CurHif8, uint32_t gS1CurHif8, uint32_t s2CurHif8)
    {
        bool isFirstTask = (bN2CurHif8 == bN2Start_) && (gS1CurHif8 == gS1OStart_) && (s2CurHif8 == s2OStart_);
        uint32_t bIdx = bN2CurHif8 / constInfoHif8_.realN2Size;
        if (isFirstTask || prevBIdx_ != bIdx) {
            prevBIdx_ = bIdx;
            if constexpr (LAYOUT_KV == LayOutTypeEnum::LAYOUT_TND) {
                actSeqLensKvHif8_ = kvCuSeqLensParser_.GetActualSeqLength(bIdx);
            } else {
                actSeqLensKvHif8_ = kvSeqUsedParser_.GetActualSeqLength(bIdx);
            }
            if constexpr (LAYOUT_Q == LayOutTypeEnum::LAYOUT_TND) {
                actSeqLensQHif8_ = qCuSeqLensParser_.GetActualSeqLength(bIdx);
            } else {
                actSeqLensQHif8_ = qSeqUsedParser_.GetActualSeqLength(bIdx);
            }
        }
        uint64_t s2LoopTimes = (actSeqLensKvHif8_ + s2BaseSize - 1) / s2BaseSize;
        uint64_t gS1Size = actSeqLensQHif8_ * constInfoHif8_.realGSize;
        uint64_t gS1LoopTimes = (gS1Size + mBaseSize - 1) / mBaseSize;
        if (s2LoopTimes == 0 || gS1LoopTimes == 0) {
            if (gS1CurHif8 == 0 && s2CurHif8 == 0) {
                return TASK_DEAL_MODE::DEAL_ZERO;
            }
            return TASK_DEAL_MODE::SKIP_ZERO;
        }

        // 计算每一行的起止点，只有当换行时（bN2CurHif8、gS1CurHif8更新）才需要重新计算
        if (isFirstTask || bN2CurHif8 != prevBN2Idx_ || gS1CurHif8 != prevGS1Idx_) {
            if constexpr (!HAS_MASK) {
                CalcCurS2StartEndNoSparse(bN2CurHif8, gS1CurHif8);
            } else {
                CalcCurS2StartEndWithSparse(bN2CurHif8, gS1CurHif8);
            }
            prevBN2Idx_ = bN2CurHif8;
            prevGS1Idx_ = gS1CurHif8;
        }

        // S2有效块区间为[curS2Start_, curS2End_), s2CurHif8尚未到达有效区间且该行有有效块,
        // 需快进到curS2Start_继续计算, 不能跳行 (BAND等sparse模式curS2Start_常>0)
        if (s2CurHif8 < curS2Start_ && curS2Start_ < curS2End_) {
            return TASK_DEAL_MODE::NOT_START;
        }
        // 该行无有效块(curS2Start_>=curS2End_)或s2CurHif8已越过有效区间, 跳过当前行
        if (s2CurHif8 < curS2Start_ || s2CurHif8 >= curS2End_) {
            return TASK_DEAL_MODE::SKIP_REMAINING_S2;
        }

        if (s2CurHif8 == curS2Start_) {
            mloop_++;
        }

        return TASK_DEAL_MODE::CREATE_TASK;
    }

    __aicore__ inline void GetPreNextTokenLeftUp(int64_t actSeqLensQ, int64_t actSeqLensKv, int64_t& preTokenLeftUp,
                                                 int64_t& nextTokenLeftUp)
    {
        preTokenLeftUp = constInfoHif8_.preTokens;
        nextTokenLeftUp = constInfoHif8_.nextTokens;
        fa_base_vector::GetSafeActToken(actSeqLensQ, actSeqLensKv, preTokenLeftUp, nextTokenLeftUp,
                                        constInfoHif8_.sparseMode);

        if (constInfoHif8_.sparseMode == fa_base_vector::BAND) {
            preTokenLeftUp = static_cast<int64_t>(actSeqLensQ) - static_cast<int64_t>(actSeqLensKv) + preTokenLeftUp;
        }

        if (constInfoHif8_.sparseMode == fa_base_vector::RIGHT_DOWN_CAUSAL ||
            constInfoHif8_.sparseMode == fa_base_vector::TREE) {
            nextTokenLeftUp = static_cast<int64_t>(actSeqLensKv) - static_cast<int64_t>(actSeqLensQ);
        } else if (constInfoHif8_.sparseMode == fa_base_vector::BAND) {
            nextTokenLeftUp = static_cast<int64_t>(actSeqLensKv) - static_cast<int64_t>(actSeqLensQ) + nextTokenLeftUp;
        }
    }

    __aicore__ inline void CalcCurS2StartEndNoSparse(uint32_t bN2CurHif8, uint32_t gS1CurHif8)
    {
        curS2Start_ = 0U;
        curS2End_ = (static_cast<uint32_t>(actSeqLensKvHif8_) + s2BaseSize - 1) / s2BaseSize;
        if ((bN2CurHif8 == bN2Start_) && (gS1CurHif8 == gS1OStart_)) {
            headS2Split_ = s2OStart_ != 0U;
            curS2Start_ = s2OStart_;
        }

        if ((bN2CurHif8 == bN2End_) && (gS1CurHif8 == gS1OEnd_)) {
            tailS2Split_ = s2OEnd_ != 0U;
            curS2End_ = s2OEnd_;
        }
    }

    __aicore__ inline void CalcCurS2StartEndWithSparse(uint32_t bN2CurHif8, uint32_t gS1CurHif8)
    {
        // 1. Calc preTokenLeftUp, nextTokenLeftUp
        int64_t preTokenLeftUp = 0;
        int64_t nextTokenLeftUp = 0;
        GetPreNextTokenLeftUp(actSeqLensQHif8_, actSeqLensKvHif8_, preTokenLeftUp, nextTokenLeftUp);

        // 2. calc index of s2FirstToken, s2LastToken by index of s1GFirstToken, s1GLastToken
        int64_t s1GFirstToken = static_cast<int64_t>(gS1CurHif8) * static_cast<int64_t>(mBaseSize);
        int64_t s1GLastToken = AttentionCommon::Min(s1GFirstToken + static_cast<int64_t>(mBaseSize),
                                                    static_cast<int64_t>(actSeqLensQHif8_) *
                                                        static_cast<int64_t>(constInfoHif8_.realGSize)) -
                               1;

        int64_t s1FirstToken = 0;
        int64_t s1LastToken = 0;
        if constexpr (GetOutUbFormat<LAYOUT_Q>() == UbFormat::S1G) {
            s1FirstToken = static_cast<int64_t>(s1GFirstToken / constInfoHif8_.realGSize);
            s1LastToken = static_cast<int64_t>(s1GLastToken / constInfoHif8_.realGSize);
        } else {
            if (s1GFirstToken / static_cast<int64_t>(actSeqLensQHif8_) ==
                s1GLastToken / static_cast<int64_t>(actSeqLensQHif8_)) {
                // start and end locate in one G
                s1FirstToken = s1GFirstToken % static_cast<int64_t>(actSeqLensQHif8_);
                s1LastToken = s1GLastToken % static_cast<int64_t>(actSeqLensQHif8_);
            } else {
                // start and end locate in tow or more G, but working same as crossing one complete block
                s1FirstToken = 0;
                s1LastToken = static_cast<int64_t>(actSeqLensQHif8_);
            }
        }

        // 3. trans index of token to index of block
        uint32_t s2StartWithSparse = 0U;
        uint32_t s2EndWithSparse = 0U;
        int64_t s2FirstToken = s1FirstToken - preTokenLeftUp;
        int64_t s2LastToken = s1LastToken + nextTokenLeftUp;
        // no valid token
        if (s2FirstToken >= static_cast<int64_t>(actSeqLensKvHif8_) || s2LastToken < 0 || s2LastToken < s2FirstToken) {
            curS2Start_ = 0U;
            curS2End_ = 0U;
            return;
        }
        // get valid range
        s2FirstToken = ClipSInnerTokenHif8(s2FirstToken, 0, static_cast<int64_t>(actSeqLensKvHif8_ - 1));
        s2LastToken = ClipSInnerTokenHif8(s2LastToken, 0, static_cast<int64_t>(actSeqLensKvHif8_ - 1));

        s2StartWithSparse = static_cast<uint32_t>(s2FirstToken) / s2BaseSize;
        s2EndWithSparse = static_cast<uint32_t>(s2LastToken) / s2BaseSize + 1U;

        // 4. Calc curS2Start_, curS2End_
        curS2Start_ = s2StartWithSparse;
        curS2End_ = s2EndWithSparse;

        if (bN2CurHif8 == bN2Start_ && gS1CurHif8 == gS1OStart_) { // first line
            headS2Split_ = s2OStart_ > s2StartWithSparse ? true : false;
            curS2Start_ = AttentionCommon::Max(s2StartWithSparse, s2OStart_);
        }
        if (bN2CurHif8 == bN2End_ && gS1CurHif8 == gS1OEnd_) { // last line
            tailS2Split_ = s2OEnd_ > 0U ? true : false;
            curS2End_ = s2OEnd_ > 0U ? AttentionCommon::Min(s2EndWithSparse, s2OEnd_) : s2EndWithSparse;
        }
        return;
    }

    __aicore__ inline void ExecuteTask(uint64_t loop, RunInfoX taskRunInfo[PRELOAD_TASK_CACHE_SIZE])
    {
        RunInfoX& runInfo0 = taskRunInfo[loop % PRELOAD_TASK_CACHE_SIZE];                  // 本轮任务
        RunInfoX& runInfoNegN = taskRunInfo[(loop - PRELOAD_N) % PRELOAD_TASK_CACHE_SIZE]; // 上PRELOAD_N轮任务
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

    __aicore__ inline void CreateTask(uint64_t loop, uint32_t bN2CurHif8, uint32_t gS1CurHif8, uint32_t s2CurHif8,
                                      RunInfoX taskRunInfo[PRELOAD_TASK_CACHE_SIZE])
    {
        RunInfoX& runInfo = taskRunInfo[loop % PRELOAD_TASK_CACHE_SIZE]; // 本轮任务
        CalcParams(loop, bN2CurHif8, gS1CurHif8, s2CurHif8, runInfo);
        runInfo.isValid = true;
    }

    __aicore__ inline void CalcParams(uint64_t loop, uint32_t bN2CurHif8, uint32_t gS1CurHif8, uint32_t s2CurHif8,
                                      RunInfoX& runInfoHif8)
    {
        runInfoHif8.loop = loop;
        runInfoHif8.mloop = mloop_;
        runInfoHif8.bIdx = bN2CurHif8 / (constInfoHif8_.realN2Size);
        runInfoHif8.n2Idx = (bN2CurHif8 / (constInfoHif8_.realN2Size / constInfoHif8_.n2Size)) % constInfoHif8_.n2Size;
        runInfoHif8.realN2Idx = bN2CurHif8 % constInfoHif8_.realN2Size;
        runInfoHif8.gS1Idx = gS1CurHif8 * mBaseSize;
        if constexpr (LAYOUT_Q == LayOutTypeEnum::LAYOUT_BSH || LAYOUT_Q == LayOutTypeEnum::LAYOUT_SBH ||
                      LAYOUT_Q == LayOutTypeEnum::LAYOUT_TND) {
            // S1G layout
            runInfoHif8.s1Idx = runInfoHif8.gS1Idx / constInfoHif8_.realGSize;
        } else {
            // GS1 layout
            runInfoHif8.s1Idx = runInfoHif8.gS1Idx % actSeqLensQHif8_;
        }
        runInfoHif8.s2Idx = s2CurHif8 * s2BaseSize;
        runInfoHif8.actS1Size = actSeqLensQHif8_;
        runInfoHif8.actS2Size = actSeqLensKvHif8_;

        runInfoHif8.actMSize = mBaseSize;
        uint64_t gS1Size = runInfoHif8.actS1Size * constInfoHif8_.realGSize;
        if (((gS1CurHif8 + 1) * mBaseSize) > gS1Size) {
            runInfoHif8.actMSize = gS1Size - gS1CurHif8 * mBaseSize;
        }
        runInfoHif8.actSingleLoopS2Size = s2BaseSize;
        if (((s2CurHif8 + 1) * s2BaseSize) > runInfoHif8.actS2Size) {
            runInfoHif8.actSingleLoopS2Size = runInfoHif8.actS2Size - s2CurHif8 * s2BaseSize;
        }
        runInfoHif8.actSingleLoopS2SizeAlign =
            AttentionCommon::Align((uint32_t)runInfoHif8.actSingleLoopS2Size, (uint32_t)(BYTE_BLOCK / sizeof(INPUT_T)));

        runInfoHif8.isChangeBatch = false;

        GetPreNextTokenLeftUp(actSeqLensQHif8_, actSeqLensKvHif8_, runInfoHif8.preTokensLeftUp,
                              runInfoHif8.nextTokensLeftUp);

        // 情况1: loop不等于0时, 第一个S2 inner循环就是第一个S2 outer循环, 即s2CurHif8=0
        // 情况2: loop=0时, 如果(bN2Start, gS1OStart, s2Start)任务有效, 对于当前核, 为第一个S2 inner循环
        // 情况3: loop=0时, 如果(bN2Start, gS1OStart, s2Start)任务无效,
        // 下一个有效任务一定是某个head的第一个S2外切块，s2CurHif8=0
        runInfoHif8.isFirstS2Loop = ((loop == 0) || (s2CurHif8 == curS2Start_));
        runInfoHif8.isS2SplitCore = false;
        runInfoHif8.faTmpOutWsPos = coreFirstTmpOutWsPos_;
        runInfoHif8.isLastS2Loop = (s2CurHif8 + 1 == curS2End_);

        if constexpr (USE_DN) {
            runInfoHif8.actMSizeAlign32 = (runInfoHif8.actMSize + 31) >> 5 << 5;
            runInfoHif8.actVecMSize =
                runInfoHif8.actMSize <= 16 ? runInfoHif8.actMSize : (runInfoHif8.actMSizeAlign32 >> 1);
        } else {
            runInfoHif8.actMSizeAlign32 = (runInfoHif8.actMSize + 31) >> 5 << 5;
            runInfoHif8.actVecMSize = (runInfoHif8.actMSize + 1) >> 1;
        }
        runInfoHif8.vecMbaseIdx = 0;
        if (constInfoHif8_.subBlockIdx == 1) {
            runInfoHif8.vecMbaseIdx = USE_DN ? runInfoHif8.actVecMSize : (runInfoHif8.actMSizeAlign32 >> 1);
            runInfoHif8.actVecMSize = runInfoHif8.actMSize - runInfoHif8.actVecMSize;
        }

        if ((bN2Start_ == bN2End_ && gS1OStart_ == gS1OEnd_)) {
            // 所有任务属于同一个S1G
            runInfoHif8.isS2SplitCore = true;
        } else {
            if (headS2Split_ && (bN2CurHif8 == bN2Start_) && (gS1CurHif8 == gS1OStart_)) {
                // 当前任务属于第一个S1G, 并且第一个S1G的S2被切分了
                runInfoHif8.isS2SplitCore = true;
            } else if (tailS2Split_ && (bN2CurHif8 == bN2End_) && (gS1CurHif8 == gS1OEnd_)) {
                // 当前任务属于最后一个S1G, 并且最后一个S1G的S2被切分了
                runInfoHif8.isS2SplitCore = true;
                runInfoHif8.faTmpOutWsPos = headS2Split_ ? (runInfoHif8.faTmpOutWsPos + 1) : runInfoHif8.faTmpOutWsPos;
            }
        }
        // sink owner: 只有承接本 task 起始 S2 的分片(或非拆分 task)唯一计入 sink 分母项。
        // headS2Split_ 表示本核 section 的首个 S2 不是该 task 的起点(起点在别的核),
        // 此时该分片 sum0=0, 由起点分片计入一次, FD 合并按 max 归一后 sink 项恰好出现一次。
        runInfoHif8.isSinkOwner = !(headS2Split_ && (bN2CurHif8 == bN2Start_) && (gS1CurHif8 == gS1OStart_));
    }

    __aicore__ inline void UpdateAxisInfo(TASK_DEAL_MODE taskDealMode, uint32_t& bN2CurHif8, uint32_t& gS1CurHif8,
                                          uint32_t& s2CurHif8)
    {
        uint64_t s2LoopTimes = (actSeqLensKvHif8_ + s2BaseSize - 1) / s2BaseSize;
        uint64_t gS1Size = actSeqLensQHif8_ * constInfoHif8_.realGSize;
        uint64_t gS1LoopTimes = (gS1Size + mBaseSize - 1) / mBaseSize;
        // 尚未到达有效区间, 快进s2CurHif8到curS2Start_, 不跳行
        if (taskDealMode == TASK_DEAL_MODE::NOT_START) {
            s2CurHif8 = curS2Start_;
            return;
        }
        if (taskDealMode != TASK_DEAL_MODE::SKIP_REMAINING_S2) {
            // 当前S2未处理完
            if (s2CurHif8 + 1 < s2LoopTimes) {
                s2CurHif8++;
                return;
            }
        }

        // 当前BN2未处理完
        s2CurHif8 = 0;
        if (gS1CurHif8 + 1 < gS1LoopTimes) {
            gS1CurHif8++;
            return;
        }

        // 当前BN2已处理完
        gS1CurHif8 = 0;
        bN2CurHif8++;
    }

    __aicore__ inline void FlashDecode(uint32_t sectionIdx)
    {
        // FD静态Tensor业务区必须完全落在FA瞬态区内, 编译期校验布局容量
        static_assert(VecFdBlockType::GetFdTotalUbSize() <= VecFaBlockType::GetTransientUbSize(),
                      "FD static UB region exceeds FA transient region");
        if (!constInfoHif8_.enableFlashDecode) {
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

    __aicore__ inline void GetFASectionInfo(uint32_t sectionIdx)
    {
        bN2Start_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfoHif8_.aicIdx, QFA_BN2_START_INDEX, sectionIdx));
        gS1OStart_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfoHif8_.aicIdx, QFA_M_START_INDEX, sectionIdx));
        s2OStart_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfoHif8_.aicIdx, QFA_S2_START_INDEX, sectionIdx));
        bN2End_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfoHif8_.aicIdx, QFA_BN2_END_INDEX, sectionIdx));
        gS1OEnd_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfoHif8_.aicIdx, QFA_M_END_INDEX, sectionIdx));
        s2OEnd_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfoHif8_.aicIdx, QFA_S2_END_INDEX, sectionIdx));
        coreFirstTmpOutWsPos_ = faMetaDataGm_.GetValue(
            GetFAMetaDataIndex(constInfoHif8_.aicIdx, QFA_FIRST_FD_DATA_WORKSPACE_IDX_INDEX, sectionIdx));
    }

    __aicore__ inline void GetFDSectionInfo(uint32_t sectionIdx)
    {
        fdParams_.mLen =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfoHif8_.aivIdx, QFA_FD_M_NUM_INDEX, sectionIdx));
        fdParams_.fdCoreEnable = fdParams_.mLen > 0 ? 1U : 0U;
        if (!fdParams_.fdCoreEnable) {
            return;
        }
        fdParams_.fdBN2Idx =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfoHif8_.aivIdx, QFA_FD_BN2_IDX_INDEX, sectionIdx));
        fdParams_.fdMIdx =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfoHif8_.aivIdx, QFA_FD_M_IDX_INDEX, sectionIdx));
        fdParams_.fdWorkspaceIdx =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfoHif8_.aivIdx, QFA_FD_WORKSPACE_IDX_INDEX, sectionIdx));
        fdParams_.fdS2SplitNum =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfoHif8_.aivIdx, QFA_FD_WORKSPACE_NUM_INDEX, sectionIdx));
        fdParams_.mStart =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfoHif8_.aivIdx, QFA_FD_M_START_INDEX, sectionIdx));
    }

    __aicore__ inline void Process()
    {
        if (constInfoHif8_.aicIdx < constInfoHif8_.coreNum) {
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
            if (constInfoHif8_.aicIdx < constInfoHif8_.coreNum) {
                FlashAttention(sectionIdx);
            }
            if constexpr (FLASH_DECODE) {
                if ASCEND_IS_AIV {
                    FlashDecode(sectionIdx);
                }
            }
        }

        if (constInfoHif8_.aicIdx < constInfoHif8_.coreNum) {
            if ASCEND_IS_AIV {
                vecFaBlock_.FreeEventID();
            } else {
                cubeBlock_.FreeEventID();
            }
            CrossCoreBufferUnInit();
        }
    }
}; // QuantFlashAttnKernelHif8

} // namespace BaseApi

#endif // QUANT_FLASH_ATTN_KERNEL_HIF8_H_
