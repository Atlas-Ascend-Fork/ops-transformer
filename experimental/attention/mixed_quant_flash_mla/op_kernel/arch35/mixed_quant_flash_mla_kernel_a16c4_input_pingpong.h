/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mixed_quant_flash_mla_kernel_a16c4_input_pingpong.h
 * \brief MixedQuantFlashMla A16C4 (arch35) kernel：BF16 Query/输出；KV 的 NoPE 部分为
 *        E2M1 FP4，并附带 BF16 D32 scale（每 32 个通道一组）用于反量化；K RoPE 为独立 BF16；
 *        KV 反量化与 Cube 计算重叠，输入经 ping-pong（双缓冲 staging）进入 L1；
 *        多 section metadata 调度，自 FIA MLA kernel 裁剪适配。
 */

#ifndef MIXED_QUANT_FLASH_MLA_KERNEL_A16C4_INPUT_PINGPONG_H_
#define MIXED_QUANT_FLASH_MLA_KERNEL_A16C4_INPUT_PINGPONG_H_

#include "mixed_quant_flash_mla_common_def.h"
#include "mixed_quant_flash_mla_tiling_data.h"
#include "../../../common/op_kernel/vector_common.h"
#include "../../../common/op_kernel/arch35/flash_attention_score_common_regbase_arch35.h"
#include "mixed_quant_flash_mla_block_cube.h"
#include "mixed_quant_flash_mla_block_vec.h"
#include "mixed_quant_flash_mla_block_vec_flashdecode.h"
#include "memory_copy_arch35_mixed_quant_flash_mla.h"

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

using namespace AscendC;
using namespace optiling;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;

namespace BaseApi {
template <typename CubeBlockType, typename VecFaBlockType, typename VecFdBlockType>
class MixedQuantFlashMlaKernelA16C4InputPingpong {
public:
    static constexpr uint32_t mBaseSize = CubeBlockType::mBaseSize;
    static constexpr uint32_t s2BaseSize = CubeBlockType::s2BaseSize;
    static constexpr uint32_t dBaseSize = CubeBlockType::dBaseSize;
    static constexpr uint32_t dVBaseSize = CubeBlockType::dVBaseSize;

    static constexpr bool USE_DN = CubeBlockType::USE_DN;
    static constexpr bool HAS_MASK = VecFaBlockType::HAS_MASK;
    static constexpr bool FLASH_DECODE = VecFaBlockType::FLASH_DECODE;

    static constexpr uint32_t PRELOAD_N = 1; // C1(i), C2(i-1)
    // Four task slots keep L+1 (prefetch), L (QK), and L-1 (PV) distinct.
    static constexpr uint32_t PRELOAD_TASK_CACHE_SIZE = 4U;

    static constexpr bool PAGE_ATTENTION = CubeBlockType::PAGE_ATTENTION;
    static constexpr LayOutTypeEnum LAYOUT_Q = CubeBlockType::LAYOUT;
    static constexpr ActualSeqLensMode Q_MODE = GetQActSeqMode<LAYOUT_Q>();
    static constexpr ActualSeqLensMode KV_MODE = GetKvActSeqMode<LAYOUT_Q, PAGE_ATTENTION>();

    using INPUT_T = typename CubeBlockType::Q_T;
    using T = typename CubeBlockType::MM_T;
    using OUT_T = typename VecFaBlockType::OUT_T;
    using ConstInfoX = typename CubeBlockType::ConstInfoX;

    GlobalTensor<int32_t> cacheSeqLensGm_;
    GlobalTensor<uint32_t> faMetaDataGm_;
    GlobalTensor<uint32_t> fdMetaDataGm_;
    GlobalTensor<float> softmaxLseGm_;

    ConstInfoX constInfo_;

    CubeBlockType cubeBlock_;
    VecFaBlockType vecFaBlock_;
    VecFdBlockType vecFdBlock_;

    uint32_t createdTaskCount_ = 0U;

    // First-batch sequence lengths are cold scalar GM reads on the task
    // dispatch path. Issue them during Init so their latency is covered by the
    // remaining prologue work instead of stalling the first KV prepare.
    uint64_t prefetchedKvLen_ = 0;
    uint64_t prefetchedQLen_ = 0;
    bool prefetchValid_ = false;

    // scheduler params
    uint64_t actSeqLensKv_ = 0;
    uint64_t actSeqLensQ_ = 0;
    uint32_t curS2Start_ = 0;
    uint32_t curS2End_ = 0;
    uint32_t prevBIdx_ = 0;
    uint32_t prevBN2Idx_ = 0;
    uint32_t prevGS1Idx_ = 0;
    uint32_t mloop_ = 0;
    bool headS2Split_ = false;
    bool tailS2Split_ = false;

    // metadata
    uint32_t sectionNum_ = 0;
    uint32_t aicCoreNum_ = 0;
    uint32_t aivCoreNum_ = 0;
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

    // Q: TND用ACCUM(cu_seq含前导0+seq_used); BSND/BNSD用BY_BATCH(seqused_q, 缺省时按s1Size)
    using QSeqParserType = ActualSeqLensParser<Q_MODE, int32_t, Q_MODE == ActualSeqLensMode::ACCUM>;
    QSeqParserType qCuSeqLensParser_;
    // KV: PA, cache_seqlens按batch, int32（BY_BATCH模式）
    using KvSeqParserType = ActualSeqLensParser<ActualSeqLensMode::BY_BATCH, int32_t>;
    KvSeqParserType kvSeqUsedParser_;

    // ==============================function========================================
    __aicore__ inline MixedQuantFlashMlaKernelA16C4InputPingpong()
        : cubeBlock_(constInfo_),
          vecFaBlock_(constInfo_),
          vecFdBlock_(constInfo_){};

    // TilingPtr is a pointer to a (possibly __gm__-qualified) tiling struct.
    // Reading through a __gm__ pointer keeps the fields as direct scalar GM loads
    // on the vector core, avoiding the compiler's GM->UB bulk copy + MTE2 wait
    // that a whole-struct copy (GET_TILING_DATA) generates there.
    template <typename TilingPtr>
    __aicore__ inline bool Init(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* qDescale,
                                __gm__ uint8_t* kDescale, __gm__ uint8_t* blockTable, __gm__ uint8_t* cacheSeqLens,
                                __gm__ uint8_t* cuSeqLensQ, __gm__ uint8_t* sequsedQ, __gm__ uint8_t* attnMask,
                                __gm__ uint8_t* metadata, __gm__ uint8_t* attnOut, __gm__ uint8_t* softmaxLse,
                                __gm__ uint8_t* workspace, TilingPtr tiling)
    {
        InitConstInfo(tiling);
        // metadata header: [0]=sectionNum, [4]=aicCoreNum, [5]=aivCoreNum
        // The header words live in one 64B line; read them as aligned pairs
        // (3 x 64-bit loads) instead of five separate 32-bit scalar loads.
        const uint64_t head0 =
            *reinterpret_cast<const __gm__ uint64_t*>(metadata + QFMLA_HEAD_SECTION_NUM_INDEX * sizeof(uint32_t));
        const uint64_t head4 =
            *reinterpret_cast<const __gm__ uint64_t*>(metadata + QFMLA_HEAD_AIC_NUM_INDEX * sizeof(uint32_t));
        const uint64_t head14 = *reinterpret_cast<const __gm__ uint64_t*>(
            metadata + (QFMLA_HEAD_NEED_INIT_OUTPUT_INDEX - 1) * sizeof(uint32_t));
        sectionNum_ = static_cast<uint32_t>(head0);
        constInfo_.enableFlashDecode = static_cast<bool>(static_cast<uint32_t>(head0 >> 32));
        aicCoreNum_ = static_cast<uint32_t>(head4);
        aivCoreNum_ = static_cast<uint32_t>(head4 >> 32);
        constInfo_.needInitOutput = static_cast<uint32_t>(head14 >> 32) != 0;
        const auto maxSections = static_cast<uint64_t>(constInfo_.bSize) * constInfo_.n2Size;
        // Host has already checked one row can hold maxSections records for the launch grid.
        const bool gridOk = sectionNum_ > 0 && sectionNum_ <= maxSections && aicCoreNum_ > 0 &&
                            aicCoreNum_ == constInfo_.coreNum && aivCoreNum_ == aicCoreNum_ * qfmla_a16c4::kCvRatio;
        ASSERT_MSG(gridOk, "MixedQuantFlashMla A16C4: metadata section count or core grid does not match tiling");
        if (!gridOk) {
            return false;
        }
        // FA区: header之后, 布局[section][aicIdx][16]
        faMetaDataGm_.SetGlobalBuffer((__gm__ uint32_t*)(metadata + QFMLA_METADATA_HEADER_SIZE * sizeof(uint32_t)),
                                      aicCoreNum_ * QFMLA_FA_METADATA_SIZE * sectionNum_);
        // FD区: FA区之后, 布局[section][aivIdx][16]
        fdMetaDataGm_.SetGlobalBuffer(
            (__gm__ uint32_t*)(metadata +
                               (QFMLA_METADATA_HEADER_SIZE + sectionNum_ * aicCoreNum_ * QFMLA_FA_METADATA_SIZE) *
                                   sizeof(uint32_t)),
            aivCoreNum_ * QFMLA_FD_METADATA_SIZE * sectionNum_);

        // Q序列解析: TND(ACCUM): cu_seqlens_q(B+1) + seqused_q(B); BSND/BNSD(BY_BATCH): seqused_q(B), 缺省按s1Size
        // cuSeqLensQSize为tiling已算好的元素个数(B+1), 此处不得再+1:
        // 重复+1会使GetTSize()越界读cu_seqlens_q[B+1], 批跑时该位置残留前序case脏数据导致死循环
        if constexpr (Q_MODE == ActualSeqLensMode::ACCUM) {
            qCuSeqLensParser_.Init(cuSeqLensQ, constInfo_.cuSeqLensQSize, sequsedQ, constInfo_.seqUsedQSize);
        } else {
            qCuSeqLensParser_.Init(sequsedQ, constInfo_.seqUsedQSize, constInfo_.s1Size);
        }
        // KV序列解析: cache_seqlens(B)
        cacheSeqLensGm_.SetGlobalBuffer((__gm__ int32_t*)cacheSeqLens, constInfo_.kvSeqUsedSize);
        kvSeqUsedParser_.Init(cacheSeqLensGm_, constInfo_.kvSeqUsedSize, constInfo_.s2Size);
        // Only the vector core is latency-critical in this shape; keeping the
        // cube core at its baseline load pattern avoids two extra cold reads on
        // all 28 AIC blocks.
        if ASCEND_IS_AIV {
            prefetchedKvLen_ = kvSeqUsedParser_.GetActualSeqLength(0);
            prefetchedQLen_ = qCuSeqLensParser_.GetActualSeqLength(0);
            prefetchValid_ = true;
        }
        workspace = GetUserWorkspace(workspace);

        if ASCEND_IS_AIV {
            // MLA: V=K_nope, descale共用k_descale
            vecFaBlock_.InitVecBlock(qDescale, kDescale, kDescale, softmaxLse, attnOut, workspace, qCuSeqLensParser_,
                                     attnMask);
            vecFaBlock_.ClearOutput();
        }

        if ASCEND_IS_AIC {
            // MLA: 无独立v_cache, value复用key指针
            cubeBlock_.InitCubeBlock(query, key, key, blockTable, qDescale, kDescale, kDescale, qCuSeqLensParser_,
                                     kvSeqUsedParser_);
        }
        if constexpr (FLASH_DECODE) {
            if ASCEND_IS_AIV {
                vecFdBlock_.InitParams();
                vecFdBlock_.InitGlobalTensor(this->vecFaBlock_.softmaxFDMaxGm_, this->vecFaBlock_.softmaxFDSumGm_,
                                             this->vecFaBlock_.accumOutGm_, this->vecFaBlock_.attentionOutGm_);
                vecFdBlock_.SetCuSeqLensParsers(qCuSeqLensParser_);
                if (constInfo_.isSoftmaxLseEnable) {
                    softmaxLseGm_.SetGlobalBuffer((__gm__ float*)softmaxLse);
                    vecFdBlock_.InitSoftmaxLseGm(softmaxLseGm_);
                }
            }
        }
        (void)attnMask;
        return true;
    }

    template <typename TilingPtr>
    __aicore__ inline void InitConstInfo(TilingPtr tiling)
    {
        if ASCEND_IS_AIC {
            constInfo_.aicIdx = GetBlockIdx();
        } else {
            constInfo_.aivIdx = GetBlockIdx();
            constInfo_.aicIdx = GetBlockIdx() / GetSubBlockNum();
            constInfo_.subBlockIdx = GetSubBlockIdx();
        }

        constInfo_.bSize = tiling->baseParams.bSize;
        constInfo_.t1Size = tiling->baseParams.t1Size;
        constInfo_.t2Size = tiling->baseParams.t2Size;
        constInfo_.n2Size = tiling->baseParams.n2Size;
        constInfo_.gSize = tiling->baseParams.gSize;
        constInfo_.s1Size = tiling->baseParams.s1Size;
        constInfo_.s2Size = tiling->baseParams.s2Size;
        constInfo_.dSize = tiling->baseParams.dSize;
        constInfo_.dSizeV = tiling->baseParams.dSizeV;
        constInfo_.dSizeRope = constInfo_.dSize - constInfo_.dSizeV;
        // MLA不合轴: N2=1(KV头), G轴承载Q头数(n1Size/n2Size)
        constInfo_.realN2Size = constInfo_.n2Size;
        constInfo_.realGSize = (constInfo_.n2Size > 0) ? (tiling->baseParams.n1Size / constInfo_.n2Size) : 1U;
        constInfo_.cuSeqLensQSize = tiling->baseParams.cuSeqLensQSize;
        constInfo_.seqUsedQSize = tiling->baseParams.seqUsedQSize;
        // cache_seqlens元素个数=B（MLA场景必传）
        constInfo_.kvSeqUsedSize = tiling->baseParams.bSize;
        constInfo_.scaleValue = static_cast<float>(tiling->baseParams.scaleValue);
        constInfo_.coreNum = tiling->baseParams.coreNum;
        constInfo_.needInitOutput = tiling->emptyTensorParams.needInit;
        constInfo_.outputLayout = ConvertToQfmlaKernelLayout(tiling->baseParams.outputLayout);
        // strides: k_cache非连续stride, 0表示按shape推连续; V=K_nope复用同一tensor, valueStrides取keyStrides
        constInfo_.keyStrides.bnStride = tiling->baseParams.keyStrides.bnStride;
        constInfo_.keyStrides.n2Stride = tiling->baseParams.keyStrides.n2Stride;
        constInfo_.valueStrides = constInfo_.keyStrides;

        constInfo_.sparseMode = tiling->attenMaskParams.maskMode;
        constInfo_.preTokens = 0;
        constInfo_.nextTokens = 0;
        constInfo_.attenMaskS1Size = tiling->attenMaskParams.attenMaskS1Size;
        constInfo_.attenMaskS2Size = tiling->attenMaskParams.attenMaskS2Size;

        constInfo_.accumOutSize = tiling->workspaceParams.accumOutSize;
        constInfo_.logSumExpSize = tiling->workspaceParams.logSumExpSize;

        // pageAttention（MLA固定PA场景）
        constInfo_.maxBlockNumPerBatch = tiling->pageAttentionParams.maxBlockNumPerBatch;
        constInfo_.blockSize = tiling->pageAttentionParams.blockSize;
        constInfo_.paLayoutType = tiling->pageAttentionParams.paLayoutType;
        // LSE
        constInfo_.isSoftmaxLseEnable = tiling->baseParams.isSoftMaxLseEnable;

        constInfo_.dBasicBlock = Align64Func((uint16_t)constInfo_.dSizeV);
    }

    __aicore__ inline uint32_t GetFAMetaDataIndex(uint32_t coreIdx, uint32_t metaIdx, uint32_t sectionIdx)
    {
        return QFMLA_FA_METADATA_SIZE * aicCoreNum_ * sectionIdx + QFMLA_FA_METADATA_SIZE * coreIdx + metaIdx;
    }

    __aicore__ inline uint32_t GetFDMetaDataIndex(uint32_t coreIdx, uint32_t metaIdx, uint32_t sectionIdx)
    {
        return QFMLA_FD_METADATA_SIZE * aivCoreNum_ * sectionIdx + QFMLA_FD_METADATA_SIZE * coreIdx + metaIdx;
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
        if ASCEND_IS_AIC {
            cubeBlock_.UnInitCrossCoreSync();
        } else {
            vecFaBlock_.UnInitCrossCoreSync();
        }
    }

    // A record ending in the same M tile can contain just one or two KV tasks even when the whole shape is large.
    __aicore__ inline bool ExecuteShortRecord()
    {
        const uint32_t bn = bN2Start_, m = gS1OStart_, k = s2OStart_;
        if (!ShouldDispatchTask(bn, m, k)) {
            return false;
        }
        mloop_ = 0;
        headS2Split_ = false;
        tailS2Split_ = false;
        if (GetTaskDealMode(bn, m, k) != TASK_DEAL_MODE::CREATE_TASK) {
            return false;
        }
        const uint64_t mTiles = (actSeqLensQ_ * constInfo_.realGSize + mBaseSize - 1U) / mBaseSize;
        const bool sameM = (bn == bN2End_ && m == gS1OEnd_) || (bn == bN2End_ && m + 1U == gS1OEnd_ && s2OEnd_ == 0) ||
                           (bn + 1U == bN2End_ && m + 1U == mTiles && gS1OEnd_ == 0 && s2OEnd_ == 0);
        if (!sameM || k != curS2Start_ || curS2End_ <= k || curS2End_ - k > 3U) {
            return false;
        }
        if (curS2End_ - k == 3U) {
            RunInfoX a{}, b{}, c{};
            CalcParams(0, bn, m, k, a);
            CalcParams(1, bn, m, k + 1, b);
            CalcParams(2, bn, m, k + 2, c);
            a.isValid = b.isValid = c.isValid = true;
            if ASCEND_IS_AIV {
                vecFaBlock_.PrepareKv(a, &b);
                vecFaBlock_.PrepareKv(b, &c);
                ComputeVec1(a);
                vecFaBlock_.PrepareKv(c, nullptr);
                ComputeVec1(b);
                ComputeVec2(a);
                ComputeVec1(c);
                ComputeVec2(b);
                ComputeVec2(c);
            } else {
                ComputeBmm1Load(b);
                ComputeQPreload(a);
                ComputeBmm1Load(a);
                ComputeMm1(a, a.qPreloaded);
                ComputeBmm1Load(c);
                ComputeMm1(b, b.qPreloaded);
                ComputeMm2(a);
                ComputeMm1(c, c.qPreloaded);
                ComputeMm2(b);
                ComputeMm2(c);
            }
            return true;
        }
        const bool two = curS2End_ - k == 2U;
        RunInfoX first{};
        RunInfoX second{};
        CalcParams(0, bn, m, k, first);
        first.isValid = true;
        if (two) {
            CalcParams(1, bn, m, k + 1U, second);
            second.isValid = true;
        }
        if ASCEND_IS_AIV {
            if (!two && first.actS2Size <= A16C4_KV_ROWS_PER_AIV) {
                vecFaBlock_.PrepareSingleShortTile(first);
            } else {
                vecFaBlock_.PrepareKv(first, two ? &second : nullptr);
            }
            if (two) {
                vecFaBlock_.PrepareKv(second, nullptr);
            }
            ComputeVec1(first);
            if (two) {
                ComputeVec1(second);
            }
            ComputeVec2(first);
            if (two) {
                ComputeVec2(second);
            }
        } else {
            if (two) {
                ComputeBmm1Load(second);
            }
            ComputeQPreload(first);
            ComputeBmm1Load(first);
            ComputeMm1(first, first.qPreloaded);
            if (two) {
                ComputeMm1(second, second.qPreloaded);
            }
            ComputeMm2(first);
            if (two) {
                ComputeMm2(second);
            }
        }
        return true;
    }
    __aicore__ inline void FlashAttention(uint32_t sectionIdx)
    {
        if (constInfo_.aicIdx >= constInfo_.coreNum) {
            return;
        }

        if ASCEND_IS_AIV {
            vecFaBlock_.StartPrepareSection();
        }
        GetFASectionInfo(sectionIdx);
        if (ExecuteShortRecord()) {
            if ASCEND_IS_AIV {
                vecFaBlock_.FinishPrepareSection();
            }
            return;
        }
        RunInfoX taskRunInfo[PRELOAD_TASK_CACHE_SIZE] = {};

        createdTaskCount_ = 0;
        uint32_t executedTaskCount = 0;
        mloop_ = 0;
        headS2Split_ = false;
        tailS2Split_ = false;

        uint32_t bN2Cur = bN2Start_;
        uint32_t gS1Cur = gS1OStart_;
        uint32_t s2Cur = s2OStart_;
        prevBN2Idx_ = bN2Cur;
        prevGS1Idx_ = gS1Cur;

        bool shouldDispatchTask = true;
        uint32_t validTaskCount = 0;
        while (shouldDispatchTask || validTaskCount) {
            shouldDispatchTask = ShouldDispatchTask(bN2Cur, gS1Cur, s2Cur);
            if (shouldDispatchTask) {
                TASK_DEAL_MODE taskDealMode = GetTaskDealMode(bN2Cur, gS1Cur, s2Cur);
                if (taskDealMode == TASK_DEAL_MODE::CREATE_TASK) {
                    CreateTask(createdTaskCount_, bN2Cur, gS1Cur, s2Cur, taskRunInfo);
                    createdTaskCount_++;
                    validTaskCount++;
                    UpdateAxisInfo(taskDealMode, bN2Cur, gS1Cur, s2Cur);
                } else if (taskDealMode == TASK_DEAL_MODE::DEAL_ZERO) {
                    UpdateAxisInfo(taskDealMode, bN2Cur, gS1Cur, s2Cur);
                    continue;
                } else {
                    UpdateAxisInfo(taskDealMode, bN2Cur, gS1Cur, s2Cur);
                    continue;
                }
            }
            // 执行门控: 分发未结束时须保证ExecuteTask(L)前任务L+1已创建(validTaskCount>=3),
            // 供ExecuteTask提前一轮预取下一任务的K/Q; 收尾阶段(分发完毕)放行, 逐个排空流水
            if (validTaskCount >= 3 || (!shouldDispatchTask && validTaskCount > 0)) {
                ExecuteTask(executedTaskCount, taskRunInfo);
                executedTaskCount++;
                if (executedTaskCount > PRELOAD_N) {
                    validTaskCount--;
                }
            }
        }
        if ASCEND_IS_AIV {
            vecFaBlock_.FinishPrepareSection();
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

    __aicore__ inline TASK_DEAL_MODE GetTaskDealMode(uint32_t bN2Cur, uint32_t gS1Cur, uint32_t s2Cur)
    {
        bool isFirstTask = (bN2Cur == bN2Start_) && (gS1Cur == gS1OStart_) && (s2Cur == s2OStart_);
        uint32_t bIdx = bN2Cur / constInfo_.realN2Size;
        if (isFirstTask || prevBIdx_ != bIdx) {
            prevBIdx_ = bIdx;
            // MLA PA场景: KV实际长度来自cache_seqlens
            if (prefetchValid_ && (bIdx == 0)) {
                actSeqLensKv_ = prefetchedKvLen_;
                actSeqLensQ_ = prefetchedQLen_;
            } else {
                actSeqLensKv_ = kvSeqUsedParser_.GetActualSeqLength(bIdx);
                // Q实际长度: cu_seq+seq_used解析
                actSeqLensQ_ = qCuSeqLensParser_.GetActualSeqLength(bIdx);
            }
        }
        uint64_t s2LoopTimes = (actSeqLensKv_ + s2BaseSize - 1) / s2BaseSize;
        uint64_t gS1Size = actSeqLensQ_ * constInfo_.realGSize;
        uint64_t gS1LoopTimes = (gS1Size + mBaseSize - 1) / mBaseSize;
        if (s2LoopTimes == 0 || gS1LoopTimes == 0) {
            if (gS1Cur == 0 && s2Cur == 0) {
                return TASK_DEAL_MODE::DEAL_ZERO;
            }
            return TASK_DEAL_MODE::SKIP_ZERO;
        }

        if (isFirstTask || bN2Cur != prevBN2Idx_ || gS1Cur != prevGS1Idx_) {
            CalcCurS2StartEndNoSparse(bN2Cur, gS1Cur);
            prevBN2Idx_ = bN2Cur;
            prevGS1Idx_ = gS1Cur;
        }

        if (s2Cur < curS2Start_ && curS2Start_ < curS2End_) {
            return TASK_DEAL_MODE::NOT_START;
        }
        if (s2Cur < curS2Start_ || s2Cur >= curS2End_) {
            return TASK_DEAL_MODE::SKIP_REMAINING_S2;
        }

        if (s2Cur == curS2Start_) {
            mloop_++;
        }

        return TASK_DEAL_MODE::CREATE_TASK;
    }

    __aicore__ inline void GetPreNextTokenLeftUp(int64_t actSeqLensQ_, int64_t actSeqLensKv_, int64_t& preTokenLeftUp,
                                                 int64_t& nextTokenLeftUp)
    {
        preTokenLeftUp = 0;
        nextTokenLeftUp = 0;
        if (constInfo_.sparseMode == fa_base_vector::RIGHT_DOWN_CAUSAL) {
            nextTokenLeftUp = static_cast<int64_t>(actSeqLensKv_) - static_cast<int64_t>(actSeqLensQ_);
        }
    }

    __aicore__ inline void CalcCurS2StartEndNoSparse(uint32_t bN2Cur, uint32_t gS1Cur)
    {
        curS2Start_ = 0U;
        curS2End_ = (static_cast<uint32_t>(actSeqLensKv_) + s2BaseSize - 1) / s2BaseSize;
        if ((bN2Cur == bN2Start_) && (gS1Cur == gS1OStart_)) {
            headS2Split_ = s2OStart_ != 0U;
            curS2Start_ = s2OStart_;
        }

        // fdOn=0时s2OEnd_=0是正常行为(SectionStreamK不推进s2轴).
        // 仅当s2OEnd_非0时才做tail split, 避免curS2End_被错误设为0导致kernel不执行s2循环.
        if ((bN2Cur == bN2End_) && (gS1Cur == gS1OEnd_) && (s2OEnd_ != 0U)) {
            tailS2Split_ = true;
            curS2End_ = s2OEnd_;
        }
    }

    __aicore__ inline void ExecuteTask(uint64_t loop, RunInfoX taskRunInfo[PRELOAD_TASK_CACHE_SIZE])
    {
        RunInfoX& runInfo0 = taskRunInfo[loop % PRELOAD_TASK_CACHE_SIZE];                  // 本轮任务: C1
        RunInfoX& runInfoNegN = taskRunInfo[(loop - PRELOAD_N) % PRELOAD_TASK_CACHE_SIZE]; // 上PRELOAD_N轮: C2
        RunInfoX& runInfoNext = taskRunInfo[(loop + 1) % PRELOAD_TASK_CACHE_SIZE]; // 下一轮: 仅用于提前搬运K/Q

        RunInfoX& future = taskRunInfo[(loop + 2) % PRELOAD_TASK_CACHE_SIZE];
        bool hasNext = runInfoNext.isValid && runInfoNext.loop == loop + 1;
        bool hasFuture = future.isValid && future.loop == loop + 2;
        if ASCEND_IS_AIV {
            // Bootstrap in logical order, so input slot0 can be reused by task2
            // only after task0's final VF read. Steady V0 stays one task ahead.
            if (loop == 0 && runInfo0.isValid)
                vecFaBlock_.PrepareKv(runInfo0, hasNext ? &runInfoNext : nullptr);
            if (hasNext)
                vecFaBlock_.PrepareKv(runInfoNext, hasFuture ? &future : nullptr);
        }
        if (hasNext) {
            if ASCEND_IS_AIC {
                ComputeBmm1Load(runInfoNext);
            }
        }
        if (loop == 0 && runInfo0.isValid) {
            if ASCEND_IS_AIC {
                if (runInfo0.isFirstS2Loop)
                    ComputeQPreload(runInfo0);
                ComputeBmm1Load(runInfo0);
            }
        }

        if (runInfo0.isValid) {
            if ASCEND_IS_AIC {
                ComputeMm1(runInfo0, runInfo0.qPreloaded);
            } else {
                ComputeVec1(runInfo0);
            }
        }

        // 下一任务为换Q块首任务: Q的MTE2提前到本轮发起(须在ComputeMm1之后:
        // 本轮Q的MTE1锁已在IterateBmm1Internal末尾释放且qL1BufId_已轮转到新槽, 预取写新槽无冲突)
        if (runInfo0.isValid && runInfoNext.isValid && runInfo0.isLastS2Loop && runInfoNext.isFirstS2Loop) {
            if ASCEND_IS_AIC {
                ComputeQPreload(runInfoNext);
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

    __aicore__ inline void ComputeBmm1Load(RunInfoX& runInfo)
    {
        cubeBlock_.IterateBmm1Load(runInfo);
    }

    __aicore__ inline void ComputeQPreload(RunInfoX& runInfo)
    {
        cubeBlock_.IterateQPreload(runInfo);
    }

    __aicore__ inline void ComputeMm1(RunInfoX& runInfo, bool qPreloaded = false)
    {
        cubeBlock_.IterateBmm1(runInfo, qPreloaded);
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

    __aicore__ inline void CreateTask(uint64_t loop, uint32_t bN2Cur, uint32_t gS1Cur, uint32_t s2Cur,
                                      RunInfoX taskRunInfo[PRELOAD_TASK_CACHE_SIZE])
    {
        RunInfoX& runInfo = taskRunInfo[loop % PRELOAD_TASK_CACHE_SIZE];
        CalcParams(loop, bN2Cur, gS1Cur, s2Cur, runInfo);
        runInfo.isValid = true;
        runInfo.keyPrefetched = false; // slot复用, 清除上一个任务残留的预取标记
        runInfo.qPreloaded = false;
    }

    __aicore__ inline void CalcParams(uint64_t loop, uint32_t bN2Cur, uint32_t gS1Cur, uint32_t s2Cur, RunInfoX& info)
    {
        info.loop = loop;
        info.mloop = mloop_;
        info.bIdx = bN2Cur / (constInfo_.realN2Size);
        info.n2Idx = (bN2Cur / (constInfo_.realN2Size / constInfo_.n2Size)) % constInfo_.n2Size;
        info.realN2Idx = bN2Cur % constInfo_.realN2Size;
        info.gS1Idx = gS1Cur * mBaseSize;
        // MLA TND: S1G layout, s1Idx = gS1Idx / realGSize
        info.s1Idx = info.gS1Idx / constInfo_.realGSize;
        info.s2Idx = s2Cur * s2BaseSize;
        info.s2LocalIdx = (s2Cur - curS2Start_) * s2BaseSize;
        info.actS1Size = actSeqLensQ_;
        info.actS2Size = actSeqLensKv_;

        info.actMSize = mBaseSize;
        uint64_t gS1Size = info.actS1Size * constInfo_.realGSize;
        if (((gS1Cur + 1) * mBaseSize) > gS1Size) {
            info.actMSize = gS1Size - gS1Cur * mBaseSize;
        }
        info.actSingleLoopS2Size = s2BaseSize;
        if (((s2Cur + 1) * s2BaseSize) > info.actS2Size) {
            info.actSingleLoopS2Size = info.actS2Size - s2Cur * s2BaseSize;
        }
        info.actSingleLoopS2SizeAlign =
            AttentionCommon::Align((uint32_t)info.actSingleLoopS2Size, (uint32_t)(FA_BYTE_BLOCK / sizeof(INPUT_T)));

        info.isChangeBatch = false;

        GetPreNextTokenLeftUp(actSeqLensQ_, actSeqLensKv_, info.preTokensLeftUp, info.nextTokensLeftUp);

        info.isFirstS2Loop = ((loop == 0) || (s2Cur == curS2Start_));
        info.isS2SplitCore = false;
        info.faTmpOutWsPos = coreFirstTmpOutWsPos_;
        info.isLastS2Loop = (s2Cur + 1 == curS2End_);

        // MLA不合轴: vec视角M减半（V0/V1两核分担）
        info.actVecMSize = (info.actMSize + 1) >> 1;
        info.vecMbaseIdx = 0;
        if (constInfo_.subBlockIdx == 1) {
            info.vecMbaseIdx = info.actVecMSize;
            info.actVecMSize = info.actMSize - info.actVecMSize;
        }

        if constexpr (IsSameType<INPUT_T, bfloat16_t>::value) {
            info.vecMbaseIdx = constInfo_.subBlockIdx * A16C4_VEC_ROWS_PER_AIV;
            info.actVecMSize = info.actMSize > info.vecMbaseIdx ? info.actMSize - info.vecMbaseIdx : 0U;
            info.actVecMSize = info.actVecMSize > A16C4_VEC_ROWS_PER_AIV ? A16C4_VEC_ROWS_PER_AIV : info.actVecMSize;
        }

        if ((bN2Start_ == bN2End_ && gS1OStart_ == gS1OEnd_)) {
            info.isS2SplitCore = true;
        } else {
            if (headS2Split_ && (bN2Cur == bN2Start_) && (gS1Cur == gS1OStart_)) {
                info.isS2SplitCore = true;
            } else if (tailS2Split_ && (bN2Cur == bN2End_) && (gS1Cur == gS1OEnd_)) {
                info.isS2SplitCore = true;
                info.faTmpOutWsPos = headS2Split_ ? (info.faTmpOutWsPos + 1) : info.faTmpOutWsPos;
            }
        }
    }

    __aicore__ inline void UpdateAxisInfo(TASK_DEAL_MODE taskDealMode, uint32_t& bN2Cur, uint32_t& gS1Cur,
                                          uint32_t& s2Cur)
    {
        uint64_t s2LoopTimes = (actSeqLensKv_ + s2BaseSize - 1) / s2BaseSize;
        uint64_t gS1Size = actSeqLensQ_ * constInfo_.realGSize;
        uint64_t gS1LoopTimes = (gS1Size + mBaseSize - 1) / mBaseSize;
        if (taskDealMode == TASK_DEAL_MODE::NOT_START) {
            s2Cur = curS2Start_;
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

        gS1Cur = 0;
        bN2Cur++;
    }

    __aicore__ inline void FlashDecode(uint32_t sectionIdx)
    {
        if (!constInfo_.enableFlashDecode) {
            return;
        }
        GetFDSectionInfo(sectionIdx);
        // FlashDecode（FD，分片部分和归约路径）的缓冲区使用绝对偏移构造 LocalTensor
        // （不触碰 TPipe），在 SyncAll 前调用无副作用，行为与 flash_attn 的 FD 一致；
        // FD 内部用 Mutex 轮转双 buffer，不占用 EventID 池。
        vecFdBlock_.InitBuffers();
        AscendC::ICachePreLoad(2);
        // FlashAttention（FA，常规分块注意力路径）切换到 FD 前，需排空本核全部在途流水线：
        // FA 最后 tile 的 workspace GM 写（MTE3）与广播源 buffer 读（其 UB 区域与 FD 工作区重叠）
        // 必须全部完成，FD 的 MTE2/V 才能安全覆写。PipeBarrier<PIPE_ALL> 等待所有流水线
        // （MTE1/2/3/SCALAR/VECTOR/FIX）在途操作完成，不依赖 EventID 分配，
        // 避免事件 ID 错位导致排空失效；所有 AIV 都在各自 SyncAll 前排空。
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll();
        vecFdBlock_.FlashDecode(fdParams_);
        // FD 切换到下一段 FA(i+1) 前，同样需排空本核全部在途流水线：FD 的 attenOut/lse
        // GM 写与 fdOutputBuf_ 源读必须全部完成，FA(i+1) 的 V/MTE2 才能安全覆写 FD 曾用 UB 区域。
        AscendC::PipeBarrier<PIPE_ALL>();
        if (sectionIdx + 1 < sectionNum_) {
            AscendC::SyncAll();
        }
    }

    __aicore__ inline void GetFDSectionInfo(uint32_t sectionIdx)
    {
        fdParams_.mLen =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfo_.aivIdx, QFMLA_FD_M_NUM_INDEX, sectionIdx));
        fdParams_.fdCoreEnable = fdParams_.mLen > 0 ? 1U : 0U;
        if (!fdParams_.fdCoreEnable) {
            return;
        }
        fdParams_.fdBN2Idx =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfo_.aivIdx, QFMLA_FD_BN_IDX_INDEX, sectionIdx));
        fdParams_.fdMIdx =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfo_.aivIdx, QFMLA_FD_M_IDX_INDEX, sectionIdx));
        fdParams_.fdWorkspaceIdx =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfo_.aivIdx, QFMLA_FD_WORKSPACE_IDX_INDEX, sectionIdx));
        fdParams_.fdS2SplitNum =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfo_.aivIdx, QFMLA_FD_WORKSPACE_NUM_INDEX, sectionIdx));
        fdParams_.mStart =
            fdMetaDataGm_.GetValue(GetFDMetaDataIndex(constInfo_.aivIdx, QFMLA_FD_M_START_INDEX, sectionIdx));
    }

    __aicore__ inline void GetFASectionInfo(uint32_t sectionIdx)
    {
        bN2Start_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfo_.aicIdx, QFMLA_FA_BN_START_INDEX, sectionIdx));
        gS1OStart_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfo_.aicIdx, QFMLA_FA_M_START_INDEX, sectionIdx));
        s2OStart_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfo_.aicIdx, QFMLA_FA_S2_START_INDEX, sectionIdx));
        bN2End_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfo_.aicIdx, QFMLA_FA_BN_END_INDEX, sectionIdx));
        gS1OEnd_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfo_.aicIdx, QFMLA_FA_M_END_INDEX, sectionIdx));
        s2OEnd_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfo_.aicIdx, QFMLA_FA_S2_END_INDEX, sectionIdx));
        coreFirstTmpOutWsPos_ = faMetaDataGm_.GetValue(
            GetFAMetaDataIndex(constInfo_.aicIdx, QFMLA_FA_FIRST_FD_DATA_WORKSPACE_IDX_INDEX, sectionIdx));
    }

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    __aicore__ inline bool IsPairScheduleCompatible()
    {
        if (sectionNum_ != 1U || !constInfo_.enableFlashDecode || constInfo_.needInitOutput ||
            aicCoreNum_ != qfmla_a16c4::kPairAicCount || constInfo_.bSize != qfmla_a16c4::kPairBatches ||
            constInfo_.n2Size != 1U || constInfo_.realGSize != qfmla_a16c4::kPairQHeads ||
            constInfo_.t1Size != qfmla_a16c4::kPairBatches * qfmla_a16c4::kPairQRows ||
            (constInfo_.sparseMode != fa_base_vector::DEFAULT_MASK &&
             constInfo_.sparseMode != fa_base_vector::RIGHT_DOWN_CAUSAL) ||
            constInfo_.blockSize != qfmla_a16c4::kPageRows ||
            constInfo_.maxBlockNumPerBatch < qfmla_a16c4::kPairPages || constInfo_.dSize != qfmla_a16c4::kQkDim ||
            constInfo_.dSizeV != qfmla_a16c4::kValueDim || constInfo_.outputLayout != QFMLA_LAYOUT::TND) {
            return false;
        }
        // All actors must make the same decision before any AIV enters the FD barrier.
        for (uint32_t b = 0U; b < qfmla_a16c4::kPairBatches; ++b) {
            if (qCuSeqLensParser_.GetActualSeqLength(b) != qfmla_a16c4::kPairQRows ||
                kvSeqUsedParser_.GetActualSeqLength(b) != qfmla_a16c4::kPairPages * s2BaseSize) {
                return false;
            }
        }
        return true;
    }

    __aicore__ inline void InitPairRun(uint32_t b, uint32_t m, bool partial, uint32_t partialSlot, RunInfoX& ri)
    {
        ri.bIdx = b;
        ri.gS1Idx = m * mBaseSize;
        ri.s1Idx = ri.gS1Idx / qfmla_a16c4::kPairQHeads;
        ri.actS1Size = qfmla_a16c4::kPairQRows;
        ri.actS2Size = qfmla_a16c4::kPairPages * s2BaseSize;
        ri.actMSize = m == 0U ? mBaseSize : mBaseSize / 2U;
        ri.actSingleLoopS2Size = s2BaseSize;
        ri.actSingleLoopS2SizeAlign = s2BaseSize;
        ri.actVecMSize = A16C4_VEC_ROWS_PER_AIV;
        ri.vecMbaseIdx = constInfo_.subBlockIdx * A16C4_VEC_ROWS_PER_AIV;
        ri.nextTokensLeftUp = ri.actS2Size - ri.actS1Size;
        ri.isS2SplitCore = partial;
        ri.faTmpOutWsPos = partialSlot + m * qfmla_a16c4::kPairSplits;
    }

    __aicore__ inline void SetPairPage(uint32_t serial, uint32_t page, uint32_t begin, uint32_t end, RunInfoX& ri)
    {
        ri.loop = serial;
        ri.s2Idx = page * s2BaseSize;
        ri.s2LocalIdx = (page - begin) * s2BaseSize;
        ri.isFirstS2Loop = page == begin;
        ri.isLastS2Loop = page + 1U == end;
    }

    __aicore__ inline void ProcessPairFragment(uint32_t serialBase, uint32_t b, uint32_t begin, uint32_t end,
                                               bool partial, uint32_t partialSlot)
    {
        RunInfoX wide{}, tail{};
        InitPairRun(b, 0U, partial, partialSlot, wide);
        InitPairRun(b, 1U, partial, partialSlot, tail);
        SetPairPage(serialBase, begin, begin, end, wide);
        SetPairPage(serialBase, begin, begin, end, tail);
        RunInfoX next = wide;
#ifdef __DAV_C310_CUBE__
        cubeBlock_.StagePairQ(wide, tail);
        cubeBlock_.template IterateBmm1<true>(wide);
#else
        vecFaBlock_.template PrepareKv<true>(wide, nullptr);
        if (begin + 1U < end) {
            SetPairPage(serialBase + 1U, begin + 1U, begin, end, next);
            vecFaBlock_.template PrepareKv<true>(next, nullptr);
        }
        vecFaBlock_.template ProcessVec1<true>(wide);
#endif
        for (uint32_t p = begin; p < end; ++p) {
            const uint32_t serial = serialBase + p - begin;
            SetPairPage(serial, p, begin, end, wide);
            SetPairPage(serial, p, begin, end, tail);
            const bool hasNext = p + 1U < end;
            if (hasNext) {
                SetPairPage(serial + 1U, p + 1U, begin, end, next);
            }
#ifdef __DAV_C310_CUBE__
            cubeBlock_.template IterateBmm1<true>(tail, false, true);
            cubeBlock_.template IterateBmm2<true>(wide);
            // Only the next wide QK passes the current tail PV. The tail QK
            // stays behind that PV to avoid inserting its FIX waits first.
            if (hasNext) {
                cubeBlock_.template IterateBmm1<true>(next);
            }
            cubeBlock_.template IterateBmm2<true>(tail, true);
#else
            vecFaBlock_.template ProcessVec1<true>(tail, true);
            vecFaBlock_.template ProcessVec2<true>(wide);
            if (hasNext) {
                vecFaBlock_.template ProcessVec1<true>(next);
            }
            vecFaBlock_.template ProcessVec2<true>(tail, true);
            if (p + 2U < end) {
                SetPairPage(serial + 2U, p + 2U, begin, end, next);
                vecFaBlock_.template PrepareKv<true>(next, nullptr);
            }
#endif
        }
    }

    __aicore__ inline void ProcessPairSchedule()
    {
        const bool compatible = IsPairScheduleCompatible();
        ASSERT_MSG(compatible, "MixedQuantFlashMla A16C4: incompatible paired schedule metadata");
        if (!compatible) {
            return;
        }
        const uint32_t c = constInfo_.aicIdx;
        const uint32_t team = c / qfmla_a16c4::kPairSplits;
        const uint32_t shard = c % qfmla_a16c4::kPairSplits;
        const uint32_t extra = qfmla_a16c4::kPairAicCount + team;
        const uint32_t begin = shard * qfmla_a16c4::kPairPages / qfmla_a16c4::kPairSplits;
        const uint32_t end = (shard + 1U) * qfmla_a16c4::kPairPages / qfmla_a16c4::kPairSplits;
        const uint32_t slot = 2U * qfmla_a16c4::kPairSplits * team + shard;
#ifdef __DAV_C310_CUBE__
        cubeBlock_.template InitCrossCoreSync<true>();
        cubeBlock_.template InitBuffers<true>();
#else
        vecFaBlock_.InitCrossCoreSync();
        vecFaBlock_.ArmPairedPvGroup();
        vecFaBlock_.template InitBuffers<true>();
        vecFaBlock_.AllocEventID();
        vecFaBlock_.template StartPrepareSection<true>();
#endif
        ProcessPairFragment(0U, c, 0U, qfmla_a16c4::kPairPages, false, 0U);
        // Continue the FIFO page generation across fragments; the previous one is drained by stage order.
        ProcessPairFragment(qfmla_a16c4::kPairPages, extra, begin, end, true, slot);
#ifdef __DAV_C310_CUBE__
        cubeBlock_.template UnInitCrossCoreSync<true>();
#else
        vecFaBlock_.template FinishPrepareSection<true>();
        vecFaBlock_.FreeEventID();
        vecFaBlock_.template UnInitCrossCoreSync<true>();
        // Standard barrier and FD records: all partial pairs are visible before reduction.
        FlashDecode(0U);
#endif
    }
#endif

    __aicore__ inline void Process()
    {
        if (constInfo_.aicIdx < constInfo_.coreNum) {
            CrossCoreBufferInit();
            if ASCEND_IS_AIV {
                vecFaBlock_.InitBuffers();
                vecFaBlock_.AllocEventID();
            } else {
                cubeBlock_.InitBuffers();
                cubeBlock_.AllocEventID();
            }
        }
        for (uint32_t sectionIdx = 0; sectionIdx < sectionNum_; sectionIdx++) {
            if (constInfo_.aicIdx < constInfo_.coreNum) {
                FlashAttention(sectionIdx);
            }
            if constexpr (FLASH_DECODE) {
                if ASCEND_IS_AIV {
                    FlashDecode(sectionIdx);
                }
            }
        }

        if (constInfo_.aicIdx < constInfo_.coreNum) {
            if ASCEND_IS_AIV {
                vecFaBlock_.FreeEventID();
            } else {
                cubeBlock_.FreeEventID();
            }
            CrossCoreBufferUnInit();
        }
    }
}; // MixedQuantFlashMlaKernelA16C4InputPingpong

} // namespace BaseApi
#endif // MIXED_QUANT_FLASH_MLA_KERNEL_A16C4_INPUT_PINGPONG_H_
