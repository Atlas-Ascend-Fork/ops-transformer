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
 * \file quant_flash_attn_kernel_mxfp8.h
 * \brief
 */

#ifndef QUANT_FLASH_ATTN_KERNEL_MXFP8_H_
#define QUANT_FLASH_ATTN_KERNEL_MXFP8_H_

#include "quant_flash_attn_common_def.h"
#include "quant_flash_attn_block_cube_mxfp8.h"
#include "quant_flash_attn_block_vec_mxfp8.h"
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
__aicore__ inline int64_t ClipSInnerToken(int64_t sInnerToken, int64_t minValue, int64_t maxValue)
{
    sInnerToken = sInnerToken > minValue ? sInnerToken : minValue;
    sInnerToken = sInnerToken < maxValue ? sInnerToken : maxValue;
    return sInnerToken;
}

// The disabled specialization carries no tail state or initialization.
template <bool hasVTail>
struct QuantFlashAttnKernelVTailState {};

template <>
struct QuantFlashAttnKernelVTailState<true> {
    GlobalTensor<int32_t> seqUsedKvTailGm_;
    uint32_t actTailLen_ = 0;
    uint32_t tailSplitStep_ = 0;
};

template <typename CubeBlockType, typename VecFaBlockType, typename VecFdBlockType>
class QuantFlashAttnKernelMxfp8 : private QuantFlashAttnKernelVTailState<CubeBlockType::HAS_V_TAIL> {
public:
    static constexpr uint32_t mBaseSize = CubeBlockType::mBaseSize;
    static constexpr uint32_t s2BaseSize = CubeBlockType::s2BaseSize;
    static constexpr uint32_t dBaseSize = CubeBlockType::dBaseSize;
    static constexpr uint32_t dVBaseSize = CubeBlockType::dVBaseSize;
    static constexpr uint32_t s2SplitSize = (dBaseSize == 256) ? 128U : 256U;

    static constexpr bool IS_MXFP8_D512 = (dBaseSize == 512U && dVBaseSize == 512U);

    // 跨核bmm1/bmm2结果区占用的UB字节数, 与原InitMMResBuf分配公式一致,
    // 作为FD静态Tensor业务区(FD InitBuffers)的起始基准偏移
    static constexpr uint32_t GetMmUbTotalSize()
    {
        constexpr uint32_t mm1ResultSize = mBaseSize / CV_RATIO * s2BaseSize * sizeof(T) / 2;
        constexpr uint32_t mm2ResultSize = mBaseSize / CV_RATIO * dVBaseSize * sizeof(T);
        // D=512时，BMM1和BMM2结果分时复用同一块UB
        return IS_MXFP8_D512 ? mm1ResultSize : mm1ResultSize * 2 + mm2ResultSize;
    }

    static constexpr bool USE_DN = CubeBlockType::USE_DN;
    static constexpr bool HAS_MASK = VecFaBlockType::HAS_MASK;
    static constexpr bool HAS_V_TAIL = CubeBlockType::HAS_V_TAIL;

    static constexpr uint32_t PRELOAD_N = 2; // C1 C1 C1 C2
    static constexpr uint32_t PRELOAD_TASK_CACHE_SIZE = PRELOAD_N + 1;

    static constexpr bool PAGE_ATTENTION = CubeBlockType::PAGE_ATTENTION;
    static constexpr bool FLASH_DECODE = VecFaBlockType::FLASH_DECODE;
    static constexpr LayOutTypeEnum LAYOUT_Q = CubeBlockType::LAYOUT; // V100 只支持一种??
    static constexpr LayOutTypeEnum LAYOUT_KV = CubeBlockType::LAYOUT;
    static constexpr ActualSeqLensMode Q_MODE = GetQActSeqMode<LAYOUT_Q>();
    static constexpr ActualSeqLensMode KV_MODE = GetKvActSeqMode<LAYOUT_KV, PAGE_ATTENTION>();

    // D=192 / D_v=128(config5) 场景 L1 超预算, 定向回退为 3 槽;
    // P 槽深度与 D 无关, producer(AIV) 领先 consumer(AIC) 恒为 2, 3 槽为理论下限
    static constexpr bool USE_3_P_SLOTS = (dBaseSize == 192U && dVBaseSize == 128U);

    using INPUT_T = typename CubeBlockType::Q_T;
    using T = typename CubeBlockType::MM_T;
    using OUT_T = typename VecFaBlockType::OUT_T;
    using ConstInfoX = typename CubeBlockType::ConstInfoX;
    using RunInfoX = typename CubeBlockType::RunInfoX;

    GlobalTensor<int32_t> cuSeqLensGmQ_;
    GlobalTensor<int32_t> cuSeqLensGmKv_;
    GlobalTensor<int32_t> seqUsedGmQ_;
    GlobalTensor<int32_t> seqUsedGmKv_;
    GlobalTensor<uint32_t> faMetaDataGm_;
    GlobalTensor<uint32_t> fdMetaDataGm_;
    GlobalTensor<float> softmaxLseGm_;
    __gm__ uint8_t* keyPtr_ = nullptr;
    __gm__ uint8_t* valuePtr_ = nullptr;

    ConstInfoX constInfoMx_;
    CubeBlockType cubeBlock_;
    VecFaBlockType vecFaBlock_;
    VecFdBlockType vecFdBlock_;

    uint32_t createdTaskCount_ = 0U;

    // schduler params
    uint64_t actSeqLensKvMx_ = 0;
    uint64_t actSeqLensQMx_ = 0;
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
    __aicore__ inline QuantFlashAttnKernelMxfp8()
        : cubeBlock_(constInfoMx_),
          vecFaBlock_(constInfoMx_),
          vecFdBlock_(constInfoMx_){};
    __aicore__ inline void Init(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                __gm__ uint8_t* sinks, __gm__ uint8_t* attnMask, __gm__ uint8_t* cuSeqLensQ,
                                __gm__ uint8_t* cuSeqLensKv, __gm__ uint8_t* blockTable,
                                __gm__ uint8_t* dequantScaleQuery, __gm__ uint8_t* dequantScaleKey,
                                __gm__ uint8_t* dequantScaleValue, __gm__ uint8_t* pScale, __gm__ uint8_t* softmaxLse,
                                __gm__ uint8_t* attnOut, __gm__ uint8_t* workspace, __gm__ uint8_t* metadata,
                                __gm__ uint8_t* sequsedQ, __gm__ uint8_t* sequsedKv, __gm__ uint8_t* vTail,
                                __gm__ uint8_t* blockTableTail, __gm__ uint8_t* sequsedVTail,
                                const QuantFlashAttnTilingData& tiling)
    {
        // metadata header 统一经 GlobalTensor 读取, 不直接解引用 gm 地址
        GlobalTensor<uint32_t> metaHeaderGm;
        metaHeaderGm.SetGlobalBuffer((__gm__ uint32_t*)metadata, METADATA_STRIDE);
        InitConstInfo(tiling);
        constInfoMx_.needInitOutput = metaHeaderGm.GetValue(QFA_HEAD_NEED_INIT_OUTPUT_INDEX) != 0;
        constInfoMx_.enableFlashDecode = static_cast<bool>(metaHeaderGm.GetValue(METADATA_HEADER_IS_FD_INDEX));

        keyPtr_ = key;
        valuePtr_ = value;

        if constexpr (LAYOUT_Q == LayOutTypeEnum::LAYOUT_TND) {
            cuSeqLensGmQ_.SetGlobalBuffer((__gm__ int32_t*)cuSeqLensQ, constInfoMx_.cuSeqLensQSize + 1);
            seqUsedGmQ_.SetGlobalBuffer((__gm__ int32_t*)sequsedQ, constInfoMx_.seqUsedQSize);
        } else {
            seqUsedGmQ_.SetGlobalBuffer((__gm__ int32_t*)sequsedQ, constInfoMx_.seqUsedQSize);
        }
        if constexpr (LAYOUT_KV == LayOutTypeEnum::LAYOUT_TND) {
            cuSeqLensGmKv_.SetGlobalBuffer((__gm__ int32_t*)cuSeqLensKv, constInfoMx_.cuSeqLensKVSize + 1);
            seqUsedGmKv_.SetGlobalBuffer((__gm__ int32_t*)sequsedKv, constInfoMx_.seqUsedKvSize);
        } else {
            seqUsedGmKv_.SetGlobalBuffer((__gm__ int32_t*)sequsedKv, constInfoMx_.seqUsedKvSize);
        }
        if constexpr (HAS_V_TAIL) {
            if (constInfoMx_.seqUsedKvTailSize > 0) {
                this->seqUsedKvTailGm_.SetGlobalBuffer((__gm__ int32_t*)sequsedVTail, constInfoMx_.seqUsedKvTailSize);
            }
        }
        sectionNum_ = metaHeaderGm.GetValue(METADATA_HEADER_SECTION_NUM_INDEX);
        metadataAicNum_ = metaHeaderGm.GetValue(METADATA_HEADER_AIC_NUM_INDEX);
        metadataAivNum_ = metaHeaderGm.GetValue(METADATA_HEADER_AIV_NUM_INDEX);

        faMetaDataGm_.SetGlobalBuffer((__gm__ uint32_t*)(metadata + METADATA_HEADER_OFFSET),
                                      sectionNum_ * metadataAicNum_ * METADATA_STRIDE);

        InitQCuSeqLensParser(cuSeqLensQ, sequsedQ);
        InitKvCuSeqLensParser(cuSeqLensKv, sequsedKv);

        if ASCEND_IS_AIV {
            if constexpr (LAYOUT_Q == LayOutTypeEnum::LAYOUT_TND) {
                vecFaBlock_.InitVecBlock(cuSeqLensQ, cuSeqLensKv, pScale, sinks, attnMask, softmaxLse, attnOut,
                                         workspace);
                vecFaBlock_.SetCuSeqLensParser(qCuSeqLensParser_);
            } else {
                vecFaBlock_.InitVecBlock(sequsedQ, sequsedKv, pScale, sinks, attnMask, softmaxLse, attnOut, workspace);
                vecFaBlock_.SetCuSeqLensParser(qSeqUsedParser_);
            }
            vecFaBlock_.ClearOutput();
        }

        if ASCEND_IS_AIC {
            if constexpr (LAYOUT_Q == LayOutTypeEnum::LAYOUT_TND) {
                cubeBlock_.InitCubeBlock(query, key, value, blockTable, dequantScaleQuery, dequantScaleKey,
                                         dequantScaleValue, qCuSeqLensParser_, kvCuSeqLensParser_, vTail,
                                         blockTableTail);
            } else {
                cubeBlock_.InitCubeBlock(query, key, value, blockTable, dequantScaleQuery, dequantScaleKey,
                                         dequantScaleValue, qSeqUsedParser_, kvSeqUsedParser_, vTail, blockTableTail);
            }
        }
        if constexpr (FLASH_DECODE) {
            if (constInfoMx_.enableFlashDecode) {
                if ASCEND_IS_AIV {
                    fdMetaDataGm_.SetGlobalBuffer(
                        (__gm__ uint32_t*)(metadata + METADATA_HEADER_OFFSET +
                                           METADATA_STRIDE * metadataAicNum_ * sectionNum_ * sizeof(uint32_t)),
                        sectionNum_ * metadataAivNum_ * METADATA_STRIDE);
                    vecFdBlock_.InitParams();
                    vecFdBlock_.InitGlobalTensor(this->vecFaBlock_.softmaxFDMaxGm_, this->vecFaBlock_.softmaxFDSumGm_,
                                                 this->vecFaBlock_.accumOutGm_, this->vecFaBlock_.attentionOutGm_,
                                                 keyPtr_);
                    vecFdBlock_.InitPScaleValue(this->vecFaBlock_.pScaleValue_);
                    if (constInfoMx_.isSoftmaxLseEnable) {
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
    }

    __aicore__ inline void InitConstInfo(const QuantFlashAttnTilingData& tiling)
    {
        if ASCEND_IS_AIC {
            constInfoMx_.aicIdx = GetBlockIdx();
        } else {
            constInfoMx_.aivIdx = GetBlockIdx();
            constInfoMx_.aicIdx = GetBlockIdx() / GetSubBlockNum();
            constInfoMx_.subBlockIdx = GetSubBlockIdx();
        }

        const auto& qfaBaseParams = tiling.baseTiling.quantFlashAttnBaseParams;
        const auto& qfaAttenMaskParams = tiling.baseTiling.quantFlashAttnAttenMaskParams;
        const auto& qfaPageAttentionParams = tiling.baseTiling.quantFlashAttnPageAttentionParams;
        const auto& qfaWorkspaceParams = tiling.baseTiling.quantFlashAttnWorkspaceParams;

        constInfoMx_.bSize = qfaBaseParams.bSize;
        constInfoMx_.t1Size = qfaBaseParams.t1Size;
        constInfoMx_.t2Size = qfaBaseParams.t2Size;
        constInfoMx_.n2Size = qfaBaseParams.n2Size;
        constInfoMx_.gSize = qfaBaseParams.gSize;
        constInfoMx_.s1Size = qfaBaseParams.s1Size;
        constInfoMx_.s2Size = qfaBaseParams.s2Size;
        constInfoMx_.dSize = qfaBaseParams.dSize;
        constInfoMx_.dSizeV = qfaBaseParams.dSizeV;
        if constexpr (USE_DN) { // prefill不合轴
            constInfoMx_.realN2Size = constInfoMx_.n2Size * constInfoMx_.gSize;
            constInfoMx_.realGSize = 1;
        } else { // decode合轴
            constInfoMx_.realN2Size = constInfoMx_.n2Size;
            constInfoMx_.realGSize = constInfoMx_.gSize;
        }
        constInfoMx_.cuSeqLensQSize = qfaBaseParams.cuSeqLensQSize;
        constInfoMx_.cuSeqLensKVSize = qfaBaseParams.cuSeqLensKVSize;
        constInfoMx_.seqUsedQSize = qfaBaseParams.seqUsedQSize;
        constInfoMx_.seqUsedKvSize = qfaBaseParams.seqUsedKvSize;
        constInfoMx_.scaleValue = static_cast<float>(qfaBaseParams.scaleValue);
        constInfoMx_.coreNum = qfaBaseParams.coreNum;
        constInfoMx_.outputLayout = static_cast<FA_LAYOUT>(qfaBaseParams.outputLayout);
        constInfoMx_.sparseMode = qfaAttenMaskParams.sparseMode;
        constInfoMx_.preTokens = qfaAttenMaskParams.winLefts;
        constInfoMx_.nextTokens = qfaAttenMaskParams.winRights;
        constInfoMx_.attenMaskBatch = qfaAttenMaskParams.attenMaskBatch;
        constInfoMx_.attenMaskS1Size = qfaAttenMaskParams.attenMaskS1Size;
        constInfoMx_.attenMaskS2Size = qfaAttenMaskParams.attenMaskS2Size;

        constInfoMx_.accumOutSize = qfaWorkspaceParams.accumOutSize;
        constInfoMx_.logSumExpSize = qfaWorkspaceParams.logSumExpSize;

        if constexpr (HAS_V_TAIL) {
            const auto& qfaVTailParams = tiling.baseTiling.quantFlashAttnVTailParams;
            constInfoMx_.seqUsedKvTailSize = qfaVTailParams.seqUsedKvTailSize;
            constInfoMx_.tailMaxBlockNum = qfaVTailParams.tailMaxBlockNum;
            constInfoMx_.vTailStrides.bnStride = qfaVTailParams.vTailStrides.bnStride;
            constInfoMx_.vTailStrides.n2Stride = qfaVTailParams.vTailStrides.n2Stride;
        }

        // strides
        constInfoMx_.keyStrides.bnStride = qfaBaseParams.keyStrides.bnStride;
        constInfoMx_.keyStrides.n2Stride = qfaBaseParams.keyStrides.n2Stride;
        constInfoMx_.valueStrides.bnStride = qfaBaseParams.valueStrides.bnStride;
        constInfoMx_.valueStrides.n2Stride = qfaBaseParams.valueStrides.n2Stride;
        constInfoMx_.kDescaleStrides.bnStride = qfaBaseParams.kDescaleStrides.bnStride;
        constInfoMx_.kDescaleStrides.n2Stride = qfaBaseParams.kDescaleStrides.n2Stride;
        constInfoMx_.vDescaleStrides.bnStride = qfaBaseParams.vDescaleStrides.bnStride;
        constInfoMx_.vDescaleStrides.n2Stride = qfaBaseParams.vDescaleStrides.n2Stride;

        // pageAttention
        if constexpr (PAGE_ATTENTION) {
            constInfoMx_.maxBlockNumPerBatch = qfaPageAttentionParams.maxBlockNumPerBatch;
            constInfoMx_.blockSize = qfaPageAttentionParams.blockSize;
            constInfoMx_.paLayoutType = qfaPageAttentionParams.paLayoutType;
        }
        // LSE
        constInfoMx_.isSoftmaxLseEnable = qfaBaseParams.isSoftMaxLseEnable;

        constInfoMx_.dBasicBlock = Align64Func((uint16_t)constInfoMx_.dSizeV);
    }

    __aicore__ inline void InitQCuSeqLensParser(__gm__ uint8_t* cuSeqLensQPtr, __gm__ uint8_t* sequsedQPtr)
    {
        if constexpr (LAYOUT_Q == LayOutTypeEnum::LAYOUT_TND) {
            qCuSeqLensParser_.Init(cuSeqLensQPtr, constInfoMx_.cuSeqLensQSize + 1, sequsedQPtr,
                                   constInfoMx_.seqUsedQSize);
        } else {
            qSeqUsedParser_.Init(seqUsedGmQ_, constInfoMx_.seqUsedQSize, constInfoMx_.s1Size);
        }
    }

    __aicore__ inline void InitKvCuSeqLensParser(__gm__ uint8_t* cuSeqLensKvPtr, __gm__ uint8_t* sequsedKvPtr)
    {
        if constexpr (!PAGE_ATTENTION && LAYOUT_KV == LayOutTypeEnum::LAYOUT_TND) {
            kvCuSeqLensParser_.Init(cuSeqLensKvPtr, constInfoMx_.cuSeqLensKVSize + 1, sequsedKvPtr,
                                    constInfoMx_.seqUsedKvSize);
        } else if constexpr (PAGE_ATTENTION && LAYOUT_KV == LayOutTypeEnum::LAYOUT_TND) {
            kvCuSeqLensParser_.Init(sequsedKvPtr, constInfoMx_.seqUsedKvSize, constInfoMx_.s2Size);
        } else {
            kvSeqUsedParser_.Init(seqUsedGmKv_, constInfoMx_.seqUsedKvSize, constInfoMx_.s2Size);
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
        if (constInfoMx_.aicIdx >= constInfoMx_.coreNum) {
            return;
        }

        GetFASectionInfo(sectionIdx);
        RunInfoX taskRunInfo[PRELOAD_TASK_CACHE_SIZE] = {};

        createdTaskCount_ = 0;
        uint32_t executedTaskCount = 0;
        mloop_ = 0;
        headS2Split_ = false;
        tailS2Split_ = false;
        if constexpr (HAS_V_TAIL) {
            this->tailSplitStep_ = 0;
        }
        if ASCEND_IS_AIC {
            cubeBlock_.ResetPrefetchState();
        }

        uint32_t bN2CurMx = bN2Start_;
        uint32_t gS1CurMx = gS1OStart_;
        uint32_t s2CurMx = s2OStart_;
        prevBN2Idx_ = bN2CurMx;
        prevGS1Idx_ = gS1CurMx;

        bool shouldDispatchTask = true;
        uint32_t validTaskCount = 0;
        while (shouldDispatchTask || validTaskCount) {
            shouldDispatchTask = ShouldDispatchTask(bN2CurMx, gS1CurMx, s2CurMx);
            if (shouldDispatchTask) {
                TASK_DEAL_MODE taskDealMode = GetTaskDealMode(bN2CurMx, gS1CurMx, s2CurMx);
                if (taskDealMode == TASK_DEAL_MODE::CREATE_TASK) {
                    CreateTask(createdTaskCount_, bN2CurMx, gS1CurMx, s2CurMx, taskRunInfo);
                    createdTaskCount_++;
                    validTaskCount++;
                    UpdateAxisInfo(taskDealMode, bN2CurMx, gS1CurMx, s2CurMx);
                } else if (taskDealMode == TASK_DEAL_MODE::DEAL_ZERO) {
                    UpdateAxisInfo(taskDealMode, bN2CurMx, gS1CurMx, s2CurMx);
                    continue;
                } else {
                    UpdateAxisInfo(taskDealMode, bN2CurMx, gS1CurMx, s2CurMx);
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

    __aicore__ inline bool ShouldDispatchTask(uint32_t bN2CurMx, uint32_t gS1CurMx, uint32_t s2CurMx)
    {
        if (bN2CurMx != bN2End_) {
            return bN2CurMx < bN2End_;
        }
        if (gS1CurMx != gS1OEnd_) {
            return gS1CurMx < gS1OEnd_;
        }
        return s2CurMx < s2OEnd_;
    }

    __aicore__ inline TASK_DEAL_MODE GetTaskDealMode(uint32_t bN2CurMx, uint32_t gS1CurMx, uint32_t s2CurMx)
    {
        bool isFirstTask = (bN2CurMx == bN2Start_) && (gS1CurMx == gS1OStart_) && (s2CurMx == s2OStart_);
        uint32_t bIdx = bN2CurMx / constInfoMx_.realN2Size;
        if (isFirstTask || prevBIdx_ != bIdx) {
            prevBIdx_ = bIdx;
            if constexpr (LAYOUT_KV == LayOutTypeEnum::LAYOUT_TND) {
                actSeqLensKvMx_ = kvCuSeqLensParser_.GetActualSeqLength(bIdx);
            } else {
                actSeqLensKvMx_ = kvSeqUsedParser_.GetActualSeqLength(bIdx);
            }
            if constexpr (LAYOUT_Q == LayOutTypeEnum::LAYOUT_TND) {
                actSeqLensQMx_ = qCuSeqLensParser_.GetActualSeqLength(bIdx);
            } else {
                actSeqLensQMx_ = qSeqUsedParser_.GetActualSeqLength(bIdx);
            }
            if constexpr (HAS_V_TAIL) {
                // Keep the main KV length aligned to 64 for V-scale addressing.
                if (constInfoMx_.seqUsedKvTailSize > 0) {
                    int32_t tailInput = this->seqUsedKvTailGm_.GetValue(bIdx);
                    uint32_t kvLen = static_cast<uint32_t>(actSeqLensKvMx_);
                    uint32_t alignedDown = kvLen / MXFP8_V_TAIL_BOUNDARY * MXFP8_V_TAIL_BOUNDARY;
                    uint32_t tailLenU = (tailInput < 0) ? 0 : static_cast<uint32_t>(tailInput);
                    if ((tailLenU >= MXFP8_V_TAIL_BOUNDARY) || (kvLen - tailLenU != alignedDown)) {
                        tailLenU = kvLen - alignedDown;
                    }
                    this->actTailLen_ = tailLenU;
                } else {
                    this->actTailLen_ = 0;
                }
            }
        }
        uint64_t s2LoopTimes = (actSeqLensKvMx_ + s2BaseSize - 1) / s2BaseSize;
        uint64_t gS1Size = actSeqLensQMx_ * constInfoMx_.realGSize;
        uint64_t gS1LoopTimes = (gS1Size + mBaseSize - 1) / mBaseSize;
        if (s2LoopTimes == 0 || gS1LoopTimes == 0) {
            if (gS1CurMx == 0 && s2CurMx == 0) {
                return TASK_DEAL_MODE::DEAL_ZERO;
            }
            return TASK_DEAL_MODE::SKIP_ZERO;
        }

        // 计算每一行的起止点，只有当换行时（bN2CurMx、gS1CurMx更新）才需要重新计算
        if (isFirstTask || bN2CurMx != prevBN2Idx_ || gS1CurMx != prevGS1Idx_) {
            if constexpr (!HAS_MASK) {
                CalcCurS2StartEndNoSparse(bN2CurMx, gS1CurMx);
            } else {
                CalcCurS2StartEndWithSparse(bN2CurMx, gS1CurMx);
            }
            prevBN2Idx_ = bN2CurMx;
            prevGS1Idx_ = gS1CurMx;
        }

        // S2有效块区间为[curS2Start_, curS2End_), s2CurMx尚未到达有效区间且该行有有效块,
        // 需快进到curS2Start_继续计算, 不能跳行 (BAND等sparse模式curS2Start_常>0)
        if (s2CurMx < curS2Start_ && curS2Start_ < curS2End_) {
            return TASK_DEAL_MODE::NOT_START;
        }
        // 该行无有效块(curS2Start_>=curS2End_)或s2CurMx已越过有效区间, 跳过当前行
        if (s2CurMx < curS2Start_ || s2CurMx >= curS2End_) {
            return TASK_DEAL_MODE::SKIP_REMAINING_S2;
        }

        // Main and tail tasks share the same softmax state slot.
        if constexpr (HAS_V_TAIL) {
            if (s2CurMx == curS2Start_ && this->tailSplitStep_ == 0) {
                mloop_++;
            }
        } else if (s2CurMx == curS2Start_) {
            mloop_++;
        }

        return TASK_DEAL_MODE::CREATE_TASK;
    }

    // Split only a final block containing both main and tail tokens.
    __aicore__ inline bool NeedSplitTailTask(uint32_t s2CurMx)
    {
        if constexpr (!HAS_V_TAIL) {
            return false;
        } else {
            if (this->actTailLen_ == 0) {
                return false;
            }
            uint64_t s2LoopTimes = (actSeqLensKvMx_ + s2BaseSize - 1) / s2BaseSize;
            if (s2CurMx + 1 != s2LoopTimes) {
                return false; // 非序列最后一块
            }
            uint32_t lastBlock = static_cast<uint32_t>(actSeqLensKvMx_) - s2CurMx * s2BaseSize;
            return lastBlock > this->actTailLen_; // kMain>0才拆(kMain==0为纯尾task)
        }
    }

    __aicore__ inline void GetPreNextTokenLeftUp(int64_t actSeqLensQ, int64_t actSeqLensKv, int64_t& preTokenLeftUp,
                                                 int64_t& nextTokenLeftUp)
    {
        preTokenLeftUp = constInfoMx_.preTokens;
        nextTokenLeftUp = constInfoMx_.nextTokens;
        fa_base_vector::GetSafeActToken(actSeqLensQ, actSeqLensKv, preTokenLeftUp, nextTokenLeftUp,
                                        constInfoMx_.sparseMode);

        if (constInfoMx_.sparseMode == fa_base_vector::BAND) {
            preTokenLeftUp = static_cast<int64_t>(actSeqLensQ) - static_cast<int64_t>(actSeqLensKv) + preTokenLeftUp;
        }

        if (constInfoMx_.sparseMode == fa_base_vector::RIGHT_DOWN_CAUSAL ||
            constInfoMx_.sparseMode == fa_base_vector::TREE) {
            nextTokenLeftUp = static_cast<int64_t>(actSeqLensKv) - static_cast<int64_t>(actSeqLensQ);
        } else if (constInfoMx_.sparseMode == fa_base_vector::BAND) {
            nextTokenLeftUp = static_cast<int64_t>(actSeqLensKv) - static_cast<int64_t>(actSeqLensQ) + nextTokenLeftUp;
        }
    }

    __aicore__ inline void CalcCurS2StartEndNoSparse(uint32_t bN2CurMx, uint32_t gS1CurMx)
    {
        curS2Start_ = 0U;
        curS2End_ = (static_cast<uint32_t>(actSeqLensKvMx_) + s2BaseSize - 1) / s2BaseSize;
        if ((bN2CurMx == bN2Start_) && (gS1CurMx == gS1OStart_)) {
            headS2Split_ = s2OStart_ != 0U;
            curS2Start_ = s2OStart_;
        }

        if ((bN2CurMx == bN2End_) && (gS1CurMx == gS1OEnd_)) {
            tailS2Split_ = s2OEnd_ != 0U;
            curS2End_ = s2OEnd_;
        }
    }

    __aicore__ inline void CalcCurS2StartEndWithSparse(uint32_t bN2CurMx, uint32_t gS1CurMx)
    {
        // 1. Calc preTokenLeftUp, nextTokenLeftUp
        int64_t preTokenLeftUp = 0;
        int64_t nextTokenLeftUp = 0;
        GetPreNextTokenLeftUp(actSeqLensQMx_, actSeqLensKvMx_, preTokenLeftUp, nextTokenLeftUp);

        // 2. calc index of s2FirstToken, s2LastToken by index of s1GFirstToken, s1GLastToken
        int64_t s1GFirstToken = static_cast<int64_t>(gS1CurMx) * static_cast<int64_t>(mBaseSize);
        int64_t s1GLastToken =
            AttentionCommon::Min(s1GFirstToken + static_cast<int64_t>(mBaseSize),
                                 static_cast<int64_t>(actSeqLensQMx_) * static_cast<int64_t>(constInfoMx_.realGSize)) -
            1;

        int64_t s1FirstToken = 0;
        int64_t s1LastToken = 0;
        if constexpr (GetOutUbFormat<LAYOUT_Q>() == UbFormat::S1G) {
            s1FirstToken = static_cast<int64_t>(s1GFirstToken / constInfoMx_.realGSize);
            s1LastToken = static_cast<int64_t>(s1GLastToken / constInfoMx_.realGSize);
        } else {
            if (s1GFirstToken / static_cast<int64_t>(actSeqLensQMx_) ==
                s1GLastToken / static_cast<int64_t>(actSeqLensQMx_)) {
                // start and end locate in one G
                s1FirstToken = s1GFirstToken % static_cast<int64_t>(actSeqLensQMx_);
                s1LastToken = s1GLastToken % static_cast<int64_t>(actSeqLensQMx_);
            } else {
                // start and end locate in tow or more G, but working same as crossing one complete block
                s1FirstToken = 0;
                s1LastToken = static_cast<int64_t>(actSeqLensQMx_);
            }
        }

        // 3. trans index of token to index of block
        uint32_t s2StartWithSparse = 0U;
        uint32_t s2EndWithSparse = 0U;
        int64_t s2FirstToken = s1FirstToken - preTokenLeftUp;
        int64_t s2LastToken = s1LastToken + nextTokenLeftUp;
        // no valid token
        if (s2FirstToken >= static_cast<int64_t>(actSeqLensKvMx_) || s2LastToken < 0 || s2LastToken < s2FirstToken) {
            curS2Start_ = 0U;
            curS2End_ = 0U;
            return;
        }
        // get valid range
        s2FirstToken = ClipSInnerToken(s2FirstToken, 0, static_cast<int64_t>(actSeqLensKvMx_ - 1));
        s2LastToken = ClipSInnerToken(s2LastToken, 0, static_cast<int64_t>(actSeqLensKvMx_ - 1));

        s2StartWithSparse = static_cast<uint32_t>(s2FirstToken) / s2BaseSize;
        s2EndWithSparse = static_cast<uint32_t>(s2LastToken) / s2BaseSize + 1U;

        // 4. Calc curS2Start_, curS2End_
        curS2Start_ = s2StartWithSparse;
        curS2End_ = s2EndWithSparse;

        if (bN2CurMx == bN2Start_ && gS1CurMx == gS1OStart_) { // first line
            headS2Split_ = s2OStart_ > s2StartWithSparse ? true : false;
            curS2Start_ = AttentionCommon::Max(s2StartWithSparse, s2OStart_);
        }
        if (bN2CurMx == bN2End_ && gS1CurMx == gS1OEnd_) { // last line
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
            uint32_t c1v1Loop = CeilDiv(runInfo0.actSingleLoopS2Size, s2SplitSize);
            RunInfoX* nextBmm2Info = (loop >= PRELOAD_N && runInfoNegN.isValid) ? &runInfoNegN : nullptr;
            for (uint32_t subLoop = 0; subLoop < c1v1Loop; ++subLoop) {
                if ASCEND_IS_AIC {
                    ComputeMm1(runInfo0, subLoop, nextBmm2Info);
                } else {
                    ComputeVec1(runInfo0, subLoop);
                }
            }
        }

        if (loop >= PRELOAD_N) {
            if (runInfoNegN.isValid) {
                if ASCEND_IS_AIC {
                    RunInfoX* curBmm1Info = (runInfo0.isValid && !runInfo0.isLastS2Loop) ? &runInfo0 : nullptr;
                    ComputeMm2(runInfoNegN, curBmm1Info);
                } else {
                    ComputeVec2(runInfoNegN);
                }
                runInfoNegN.isValid = false;
            }
        }
    }

    __aicore__ inline void ComputeMm1(RunInfoX& runInfo, uint32_t subLoop, RunInfoX* nextBmm2Info = nullptr)
    {
        cubeBlock_.IterateBmm1(runInfo, subLoop, nextBmm2Info);
    }

    __aicore__ inline void ComputeMm2(RunInfoX& runInfo, RunInfoX* curBmm1Info = nullptr)
    {
        cubeBlock_.IterateBmm2(runInfo, curBmm1Info);
    }

    __aicore__ inline void ComputeVec1(RunInfoX& runInfo, uint32_t subLoop)
    {
        vecFaBlock_.ProcessVec1(runInfo, subLoop);
    }

    __aicore__ inline void ComputeVec2(RunInfoX& runInfo)
    {
        this->vecFaBlock_.ProcessVec2(runInfo);
    }

    __aicore__ inline void CreateTask(uint64_t loop, uint32_t bN2CurMx, uint32_t gS1CurMx, uint32_t s2CurMx,
                                      RunInfoX taskRunInfo[PRELOAD_TASK_CACHE_SIZE])
    {
        RunInfoX& runInfo = taskRunInfo[loop % PRELOAD_TASK_CACHE_SIZE]; // 本轮任务
        CalcParams(loop, bN2CurMx, gS1CurMx, s2CurMx, runInfo);
        runInfo.isValid = true;
    }

    __aicore__ inline void CalcParams(uint64_t loop, uint32_t bN2CurMx, uint32_t gS1CurMx, uint32_t s2CurMx,
                                      RunInfoX& runInfoMx)
    {
        runInfoMx.loop = loop;
        runInfoMx.mloop = mloop_;
        runInfoMx.bIdx = bN2CurMx / (constInfoMx_.realN2Size);
        runInfoMx.n2Idx = (bN2CurMx / (constInfoMx_.realN2Size / constInfoMx_.n2Size)) % constInfoMx_.n2Size;
        runInfoMx.realN2Idx = bN2CurMx % constInfoMx_.realN2Size;
        runInfoMx.gS1Idx = gS1CurMx * mBaseSize;
        if constexpr (LAYOUT_Q == LayOutTypeEnum::LAYOUT_BSH || LAYOUT_Q == LayOutTypeEnum::LAYOUT_SBH ||
                      LAYOUT_Q == LayOutTypeEnum::LAYOUT_TND) {
            // S1G layout
            runInfoMx.s1Idx = runInfoMx.gS1Idx / constInfoMx_.realGSize;
        } else {
            // GS1 layout
            runInfoMx.s1Idx = runInfoMx.gS1Idx % actSeqLensQMx_;
        }
        runInfoMx.s2Idx = s2CurMx * s2BaseSize;
        runInfoMx.actS1Size = actSeqLensQMx_;
        runInfoMx.actS2Size = actSeqLensKvMx_;

        runInfoMx.actMSize = mBaseSize;
        uint64_t gS1Size = runInfoMx.actS1Size * constInfoMx_.realGSize;
        if (((gS1CurMx + 1) * mBaseSize) > gS1Size) {
            runInfoMx.actMSize = gS1Size - gS1CurMx * mBaseSize;
        }
        if constexpr (HAS_V_TAIL) {
            runInfoMx.kvTailLen = this->actTailLen_;
        }
        runInfoMx.actSingleLoopS2Size = s2BaseSize;
        if (((s2CurMx + 1) * s2BaseSize) > runInfoMx.actS2Size) {
            runInfoMx.actSingleLoopS2Size = runInfoMx.actS2Size - s2CurMx * s2BaseSize;
        }
        // Process main KV tokens before the BF16 tail; Vec2 merges their softmax states.
        bool splitCurBlock = false;
        if constexpr (HAS_V_TAIL) {
            splitCurBlock = NeedSplitTailTask(s2CurMx);
            if (this->tailSplitStep_ == 1) {
                runInfoMx.s2Idx += runInfoMx.actSingleLoopS2Size - this->actTailLen_;
                runInfoMx.actSingleLoopS2Size = this->actTailLen_;
            } else if (splitCurBlock) {
                runInfoMx.actSingleLoopS2Size -= this->actTailLen_;
            }
            runInfoMx.isVtailTask = (this->actTailLen_ > 0) && (runInfoMx.actSingleLoopS2Size == this->actTailLen_) &&
                                    (runInfoMx.s2Idx + runInfoMx.actSingleLoopS2Size >= runInfoMx.actS2Size);
        }
        runInfoMx.actSingleLoopS2SizeAlign =
            AttentionCommon::Align((uint32_t)runInfoMx.actSingleLoopS2Size, (uint32_t)(BYTE_BLOCK / sizeof(INPUT_T)));

        runInfoMx.isChangeBatch = false;

        GetPreNextTokenLeftUp(actSeqLensQMx_, actSeqLensKvMx_, runInfoMx.preTokensLeftUp, runInfoMx.nextTokensLeftUp);

        // 情况1: loop不等于0时, 第一个S2 inner循环就是第一个S2 outer循环, 即s2CurMx=0
        // 情况2: loop=0时, 如果(bN2Start, gS1OStart, s2Start)任务有效, 对于当前核, 为第一个S2 inner循环
        // 情况3: loop=0时, 如果(bN2Start, gS1OStart, s2Start)任务无效,
        // 下一个有效任务一定是某个head的第一个S2外切块，s2CurMx=0
        // 拆分的尾半步不是首个task(主体半步必先建), 排除以免误初始化sum/max
        runInfoMx.isFirstS2Loop = (loop == 0) || (s2CurMx == curS2Start_);
        if constexpr (HAS_V_TAIL) {
            runInfoMx.isFirstS2Loop = runInfoMx.isFirstS2Loop && this->tailSplitStep_ == 0;
        }
        runInfoMx.isS2SplitCore = false;
        runInfoMx.faTmpOutWsPos = coreFirstTmpOutWsPos_;
        // 需拆分的主体半步不是本核最后task(尾task在后, Vec2需走FlashUpdateNew累加
        // 而非LastNew提前除sum, FD/GM写出也须推迟到尾task)
        runInfoMx.isLastS2Loop = s2CurMx + 1 == curS2End_;
        if constexpr (HAS_V_TAIL) {
            runInfoMx.isLastS2Loop = runInfoMx.isLastS2Loop && !(splitCurBlock && this->tailSplitStep_ == 0);
        }
        // Release the main task's Q slot before the tail task reuses it.
        if constexpr (HAS_V_TAIL) {
            runInfoMx.isLastDnTask = (s2CurMx + 1 == curS2End_) && (this->tailSplitStep_ == 0);
        }

        runInfoMx.actMSizeAlign32 = (runInfoMx.actMSize + 31) >> 5 << 5;
        if constexpr (USE_DN) {
            // DN(含尾task)统一公式: actM<=16时sub0全包、sub1早退(actVecM=0)
            runInfoMx.actVecMSize = runInfoMx.actMSize <= 16 ? runInfoMx.actMSize : (runInfoMx.actMSizeAlign32 >> 1);
        } else {
            runInfoMx.actVecMSize = (runInfoMx.actMSize + 1) >> 1;
        }
        runInfoMx.vecMbaseIdx = 0;
        if (constInfoMx_.subBlockIdx == 1) {
            // ND subblocks use the aligned half-row offset; DN uses the actual row count.
            runInfoMx.vecMbaseIdx = USE_DN ? runInfoMx.actVecMSize : (runInfoMx.actMSizeAlign32 >> 1);
            runInfoMx.actVecMSize = runInfoMx.actMSize - runInfoMx.actVecMSize;
        }

        if ((bN2Start_ == bN2End_ && gS1OStart_ == gS1OEnd_)) {
            // 所有任务属于同一个S1G
            runInfoMx.isS2SplitCore = true;
        } else {
            if (headS2Split_ && (bN2CurMx == bN2Start_) && (gS1CurMx == gS1OStart_)) {
                // 当前任务属于第一个S1G, 并且第一个S1G的S2被切分了
                runInfoMx.isS2SplitCore = true;
            } else if (tailS2Split_ && (bN2CurMx == bN2End_) && (gS1CurMx == gS1OEnd_)) {
                // 当前任务属于最后一个S1G, 并且最后一个S1G的S2被切分了
                runInfoMx.isS2SplitCore = true;
                runInfoMx.faTmpOutWsPos = headS2Split_ ? (runInfoMx.faTmpOutWsPos + 1) : runInfoMx.faTmpOutWsPos;
            }
        }
        // sink owner: 只有承接本 task 起始 S2 的分片(或非拆分 task)唯一计入 sink 分母项。
        // headS2Split_ 表示本核 section 的首个 S2 不是该 task 的起点(起点在别的核),
        // 此时该分片 sum0=0, 由起点分片计入一次, FD 合并按 max 归一后 sink 项恰好出现一次。
        runInfoMx.isSinkOwner = !(headS2Split_ && (bN2CurMx == bN2Start_) && (gS1CurMx == gS1OStart_));
    }

    __aicore__ inline void UpdateAxisInfo(TASK_DEAL_MODE taskDealMode, uint32_t& bN2CurMx, uint32_t& gS1CurMx,
                                          uint32_t& s2CurMx)
    {
        // Process the tail half before advancing to the next S2 block.
        if constexpr (HAS_V_TAIL) {
            if (taskDealMode == TASK_DEAL_MODE::CREATE_TASK) {
                if (this->tailSplitStep_ == 0) {
                    if (NeedSplitTailTask(s2CurMx)) {
                        this->tailSplitStep_ = 1;
                        return;
                    }
                } else {
                    this->tailSplitStep_ = 0;
                }
            }
        }
        uint64_t s2LoopTimes = (actSeqLensKvMx_ + s2BaseSize - 1) / s2BaseSize;
        uint64_t gS1Size = actSeqLensQMx_ * constInfoMx_.realGSize;
        uint64_t gS1LoopTimes = (gS1Size + mBaseSize - 1) / mBaseSize;
        // 尚未到达有效区间, 快进s2CurMx到curS2Start_, 不跳行
        if (taskDealMode == TASK_DEAL_MODE::NOT_START) {
            s2CurMx = curS2Start_;
            return;
        }
        if (taskDealMode != TASK_DEAL_MODE::SKIP_REMAINING_S2) {
            // 当前S2未处理完
            if (s2CurMx + 1 < s2LoopTimes) {
                s2CurMx++;
                return;
            }
        }

        // 当前BN2未处理完
        s2CurMx = 0;
        if (gS1CurMx + 1 < gS1LoopTimes) {
            gS1CurMx++;
            return;
        }

        // 当前BN2已处理完
        gS1CurMx = 0;
        bN2CurMx++;
    }

    __aicore__ inline void FlashDecode(uint32_t sectionIdx)
    {
        // FD静态Tensor业务区必须完全落在FA瞬态区内, 编译期校验布局容量
        static_assert(VecFdBlockType::GetFdTotalUbSize() <= VecFaBlockType::GetTransientUbSize(),
                      "FD static UB region exceeds FA transient region");
        if (!constInfoMx_.enableFlashDecode) {
            return;
        }
        GetFDSectionInfo(sectionIdx);
        // FD静态Tensor业务区起始偏移: 跨核bmm区 + FA保留区, 落在FA瞬态区内分时复用
        vecFdBlock_.template InitBuffers<GetMmUbTotalSize() + VecFaBlockType::GetPersistUbSize()>();
        AscendC::ICachePreLoad(2);
        SyncAll();
        vecFdBlock_.FlashDecode(fdParams_);
        SyncAll(); // 多section场景: 保证所有核FD读workspace完成后, 才能进入下一section FA覆写
    }

    __aicore__ inline void GetFASectionInfo(uint32_t sectionIdx)
    {
        bN2Start_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfoMx_.aicIdx, QFA_BN2_START_INDEX, sectionIdx));
        gS1OStart_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfoMx_.aicIdx, QFA_M_START_INDEX, sectionIdx));
        s2OStart_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfoMx_.aicIdx, QFA_S2_START_INDEX, sectionIdx));
        bN2End_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfoMx_.aicIdx, QFA_BN2_END_INDEX, sectionIdx));
        gS1OEnd_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfoMx_.aicIdx, QFA_M_END_INDEX, sectionIdx));
        s2OEnd_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfoMx_.aicIdx, QFA_S2_END_INDEX, sectionIdx));
        coreFirstTmpOutWsPos_ = faMetaDataGm_.GetValue(
            GetFAMetaDataIndex(constInfoMx_.aicIdx, QFA_FIRST_FD_DATA_WORKSPACE_IDX_INDEX, sectionIdx));
    }

    __aicore__ inline void GetFDSectionInfo(uint32_t sectionIdx)
    {
        fdParams_.mLen =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfoMx_.aivIdx, QFA_FD_M_NUM_INDEX, sectionIdx));
        fdParams_.fdCoreEnable = fdParams_.mLen > 0 ? 1U : 0U;
        if (!fdParams_.fdCoreEnable) {
            return;
        }
        fdParams_.fdBN2Idx =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfoMx_.aivIdx, QFA_FD_BN2_IDX_INDEX, sectionIdx));
        fdParams_.fdMIdx =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfoMx_.aivIdx, QFA_FD_M_IDX_INDEX, sectionIdx));
        fdParams_.fdWorkspaceIdx =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfoMx_.aivIdx, QFA_FD_WORKSPACE_IDX_INDEX, sectionIdx));
        fdParams_.fdS2SplitNum =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfoMx_.aivIdx, QFA_FD_WORKSPACE_NUM_INDEX, sectionIdx));
        fdParams_.mStart =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfoMx_.aivIdx, QFA_FD_M_START_INDEX, sectionIdx));
    }

    __aicore__ inline void Process()
    {
        // small/mid workload hint.
        const uint32_t pfPanels = (constInfoMx_.s2Size + s2BaseSize - 1U) / s2BaseSize;
        const uint64_t pfWork = static_cast<uint64_t>(constInfoMx_.bSize) * constInfoMx_.n2Size * pfPanels;
        if (pfWork != 0U && pfWork <= 4ULL * constInfoMx_.coreNum) {
            AscendC::ICachePreLoad(7);
        }
        if (constInfoMx_.aicIdx < constInfoMx_.coreNum) {
            CrossCoreBufferInit();
            if ASCEND_IS_AIV {
                vecFaBlock_.InitBuffers();
                vecFaBlock_.AllocEventID();
            } else {
                cubeBlock_.InitBuffers();
                cubeBlock_.AllocEventID();
            }
        }
        // large-workload hint right before the section loop (the hot path starts here).
        if (pfWork > 4ULL * constInfoMx_.coreNum) {
            AscendC::ICachePreLoad(7);
        }
        for (uint32_t sectionIdx = 0; sectionIdx < sectionNum_; sectionIdx++) {
            if (constInfoMx_.aicIdx < constInfoMx_.coreNum) {
                FlashAttention(sectionIdx);
            }
            if constexpr (FLASH_DECODE) {
                if ASCEND_IS_AIV {
                    FlashDecode(sectionIdx);
                }
            }
        }

        if (constInfoMx_.aicIdx < constInfoMx_.coreNum) {
            if ASCEND_IS_AIV {
                vecFaBlock_.FreeEventID();
            } else {
                cubeBlock_.FreeEventID();
            }
            CrossCoreBufferUnInit();
        }
    }
}; // QuantFlashAttnKernelMxfp8

} // namespace BaseApi

#endif // QUANT_FLASH_ATTN_KERNEL_MXFP8_H_
