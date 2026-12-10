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
 * \file quant_flash_attn_kernel_mxfp8_softmax_fp16.h
 * \brief MxFP8 Softmax FP16 kernel 主框架：核间流水（C1/V1/C2/V2 + 六条事件），计算由 block 层完成
 */

#ifndef CRA_LFD_QUANT_FLASH_ATTN_KERNEL_MXFP8_SOFTMAX_FP16_H_
#define CRA_LFD_QUANT_FLASH_ATTN_KERNEL_MXFP8_SOFTMAX_FP16_H_

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_vec_intf.h"
#include "kernel_cube_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "quant_flash_attn_common_def_mxfp8_softmax_fp16.h"
#include "quant_flash_attn_tiling_data.h"

#include "quant_flash_attn_block_cube_mxfp8_softmax_fp16.h"
#include "quant_flash_attn_block_vector_mxfp8_softmax_fp16.h"
#include "../common/op_kernel/memcopy/attn/parser.h"

enum class TaskDealMode : uint32_t {
    CREATE_TASK = 0,
    DEAL_ZERO = 1,
    SKIP_ZERO = 2,
    SKIP_REMAINING_S2 = 3,
    NOT_START = 4,
};
using namespace AscendC;

namespace CraLatestFdKernel {
using namespace CraLatestFdTiling;
using namespace CraLatestAttentionCommon;

template <typename CubeBlockType, typename VectorBlockType>
class QuantFlashAttnKernelMxfp8SoftmaxFp16 {
public:
    // [LSE 特化] 由 VectorBlockType 决定编译期是否开启 LSE
    static constexpr bool K_LSE = VectorBlockType::K_LSE_ENABLE;

public:
    __aicore__ inline QuantFlashAttnKernelMxfp8SoftmaxFp16()
        : cubeBlock_(constInfo_),
          vectorBlock_(constInfo_)
    {}

    // ===== Init =====
    __aicore__ inline void Init(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                __gm__ uint8_t* dequantScaleQuery, __gm__ uint8_t* dequantScaleKey,
                                __gm__ uint8_t* dequantScaleValue, __gm__ uint8_t* blockTable, __gm__ uint8_t* pScale,
                                __gm__ uint8_t* cuSeqLensQ, __gm__ uint8_t* cuSeqLensKv, __gm__ uint8_t* sequsedQ,
                                __gm__ uint8_t* sequsedKv, __gm__ uint8_t* sinks, __gm__ uint8_t* attnMask,
                                __gm__ uint8_t* metadata, __gm__ uint8_t* attnOut, __gm__ uint8_t* softmaxLse,
                                __gm__ uint8_t* workspace, const __gm__ QuantFlashAttnTilingData* __restrict tiling)
    {
        this->tilingData_ = tiling;
        this->metadata_ = metadata;
        // [metadata 头] GlobalTensor 视图：superKernel 下 GetValue 自带 DCCI，比直接解引用 __gm__ 指针安全；长度 16 个
        // uint32
        metaHeadGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(metadata), META_HEAD_U32_NUM);
        InitConstInfo();
        // metadata 头由 AICPU 先于 kernel 写入：sectionNum >= 1、metaAicNum == 平台 aicNum、metaAivNum >= 1，
        // 不满足时走 !hasTask 空跑、不会越界读；容量上界 16 + sectionNum*(aicNum+aivNum)*16 由 metadata op 校验。
        const uint32_t metaSection = (constInfo_.sectionNum != 0U) ? constInfo_.sectionNum : 1U;
        const uint32_t metaAic = (constInfo_.metaAicNum != 0U) ? constInfo_.metaAicNum : 1U;
        faMetaDataGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint32_t*>(metadata + FA_METADATA_HEADER_OFFSET),
            static_cast<uint64_t>(metaSection) * static_cast<uint64_t>(metaAic) * METADATA_STRIDE);
        qSeqUsedParser_.Init(sequsedQ, constInfo_.seqUsedQSize, constInfo_.s1Size);
        kvSeqUsedParser_.Init(sequsedKv, constInfo_.seqUsedKvSize, constInfo_.s2Size);
        cubeBlock_.InitInput(query, key, value, dequantScaleQuery, dequantScaleKey, dequantScaleValue, qSeqUsedParser_,
                             kvSeqUsedParser_);

        // GM 指针暂存：仅 p_scale 仍被 AIV 侧 InitPScale 读取
        pScalePtr_ = pScale;
        vectorBlock_.SetAttnOut(attnOut, qSeqUsedParser_);
        if constexpr (K_LSE) {
            vectorBlock_.SetSoftmaxLse(softmaxLse); // [LSE] 输出 GM 视图（关闭时不触碰）
        }

        if ASCEND_IS_AIC {
        } else {
            // [p_scale] AIV 侧读一次外部 headroom 因子并舍入为 half；缺省、残留值或 p==1 恒为 1.0f，
            // VF 因此走与基线相同的模板实例，p==1 时无额外向量指令
            vectorBlock_.InitPScale(pScalePtr_);
        }
    }

    __aicore__ inline void InitConstInfo()
    {
        if ASCEND_IS_AIC {
            constInfo_.aicIdx = GetBlockIdx();
            constInfo_.subBlockIdx = 0;
        } else {
            constInfo_.aivIdx = GetBlockIdx();
            constInfo_.aicIdx = GetBlockIdx() / GetSubBlockNum();
            constInfo_.subBlockIdx = GetSubBlockIdx();
        }

        // auto& 保留 __gm__ 地址空间；显式类型会丢掉它，编译报 address space 错误
        const auto& p = this->tilingData_->quantTiling.quantFlashAttnBaseParams;
        constInfo_.bSize = p.bSize;
        constInfo_.t1Size = p.t1Size;
        constInfo_.t2Size = p.t2Size;
        constInfo_.n2Size = p.n2Size;
        constInfo_.gSize = p.gSize;
        constInfo_.s1Size = p.s1Size;
        constInfo_.s2Size = p.s2Size;
        constInfo_.dSize = p.dSize;
        constInfo_.dSizeV = p.dSizeV;
        constInfo_.cuSeqLensQSize = p.cuSeqLensQSize;
        constInfo_.cuSeqLensKvSize = p.cuSeqLensKVSize;
        constInfo_.seqUsedQSize = p.seqUsedQSize;
        constInfo_.seqUsedKvSize = p.seqUsedKvSize;
        constInfo_.scaleValue = p.scaleValue;
        constInfo_.coreNum = p.coreNum;
        constInfo_.isSoftmaxLseEnable = (p.isSoftMaxLseEnable != 0U);
        constInfo_.needInitOutput = p.needInitOutput;

        constInfo_.sectionNum = metaHeadGm_.GetValue(META_HEAD_SECTION_NUM_INDEX);
        constInfo_.metaMBaseSize = metaHeadGm_.GetValue(META_HEAD_M_BASE_SIZE_INDEX);
        constInfo_.metaS2BaseSize = metaHeadGm_.GetValue(META_HEAD_S2_BASE_SIZE_INDEX);
        constInfo_.metaAicNum = metaHeadGm_.GetValue(META_HEAD_AIC_NUM_INDEX);
        constInfo_.metaAivNum = metaHeadGm_.GetValue(META_HEAD_AIV_NUM_INDEX);
        if (metaHeadGm_.GetValue(META_HEAD_NEED_INIT_OUTPUT_INDEX) != 0U) {
            constInfo_.needInitOutput = true;
        }

        // 头维表示：G 折入 N（realN2Size = n2Size × gSize），G 轴恒 1、M 轴只取 S1
        constInfo_.realN2Size = constInfo_.n2Size * constInfo_.gSize;
        constInfo_.realGSize = 1U;
    }

    // ===== metadata 任务分派 =====
    __aicore__ inline uint64_t GetFAMetaDataIndex(uint32_t coreIdx, uint32_t metaIdx, uint32_t sectionIdx)
    {
        return static_cast<uint64_t>(METADATA_STRIDE) * static_cast<uint64_t>(constInfo_.metaAicNum) * sectionIdx +
               static_cast<uint64_t>(METADATA_STRIDE) * static_cast<uint64_t>(coreIdx) + metaIdx;
    }

    __aicore__ inline void GetFASectionInfo(uint32_t sectionIdx)
    {
        // [metadata 上界] aicIdx 的 coreNum 上界来自 TilingData，缓冲长度来自 metadata 头 metaAicNum；
        //   两者不同源：越界时置 0 个 task、分派立即结束。
        if (unlikely(constInfo_.aicIdx >= constInfo_.metaAicNum)) {
            bN2Start_ = gS1OStart_ = s2OStart_ = 0U;
            bN2End_ = gS1OEnd_ = s2OEnd_ = 0U;
            return;
        }
        bN2Start_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfo_.aicIdx, QFA_BN2_START_INDEX, sectionIdx));
        gS1OStart_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfo_.aicIdx, QFA_M_START_INDEX, sectionIdx));
        s2OStart_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfo_.aicIdx, QFA_S2_START_INDEX, sectionIdx));
        bN2End_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfo_.aicIdx, QFA_BN2_END_INDEX, sectionIdx));
        gS1OEnd_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfo_.aicIdx, QFA_M_END_INDEX, sectionIdx));
        s2OEnd_ = faMetaDataGm_.GetValue(GetFAMetaDataIndex(constInfo_.aicIdx, QFA_S2_END_INDEX, sectionIdx));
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
        curS2Start_ = 0U;
        curS2End_ = (static_cast<uint32_t>(actSeqLensKv_) + S2_BASE_NUM - 1U) / S2_BASE_NUM;
        if ((bN2Cur == bN2Start_) && (gS1Cur == gS1OStart_)) {
            curS2Start_ = s2OStart_;
        }
        if ((bN2Cur == bN2End_) && (gS1Cur == gS1OEnd_)) {
            curS2End_ = s2OEnd_;
        }
    }

    __aicore__ inline TaskDealMode GetTaskDealMode(uint32_t bN2Cur, uint32_t gS1Cur, uint32_t s2Cur)
    {
        const bool isFirstTask = (bN2Cur == bN2Start_) && (gS1Cur == gS1OStart_) && (s2Cur == s2OStart_);
        const uint32_t bIdx = (isFirstTask || bN2Cur != prevBN2Idx_) ? bN2Cur / constInfo_.realN2Size : prevBIdx_;
        if (isFirstTask || prevBIdx_ != bIdx) {
            prevBIdx_ = bIdx;
            actSeqLensKv_ = kvSeqUsedParser_.GetActualSeqLength(bIdx);
            actSeqLensQ_ = qSeqUsedParser_.GetActualSeqLength(bIdx);
        }
        const uint64_t s2LoopTimes = (actSeqLensKv_ + S2_BASE_NUM - 1U) / S2_BASE_NUM;
        const uint64_t gS1LoopTimes = (actSeqLensQ_ * constInfo_.realGSize + S1_BASE_NUM - 1U) / S1_BASE_NUM;
        if (s2LoopTimes == 0U || gS1LoopTimes == 0U) {
            return (gS1Cur == 0U && s2Cur == 0U) ? TaskDealMode::DEAL_ZERO : TaskDealMode::SKIP_ZERO;
        }

        if (isFirstTask || bN2Cur != prevBN2Idx_ || gS1Cur != prevGS1Idx_) {
            CalcCurS2StartEndNoSparse(bN2Cur, gS1Cur);
            prevBN2Idx_ = bN2Cur;
            prevGS1Idx_ = gS1Cur;
        }

        if (s2Cur < curS2Start_ && curS2Start_ < curS2End_) {
            return TaskDealMode::NOT_START;
        }
        if (s2Cur < curS2Start_ || s2Cur >= curS2End_) {
            return TaskDealMode::SKIP_REMAINING_S2;
        }
        if (s2Cur == curS2Start_) {
            mloop_++;
        }
        return TaskDealMode::CREATE_TASK;
    }

    __aicore__ inline void UpdateAxisInfo(TaskDealMode taskDealMode, uint32_t& bN2Cur, uint32_t& gS1Cur,
                                          uint32_t& s2Cur)
    {
        const uint64_t s2LoopTimes = (actSeqLensKv_ + S2_BASE_NUM - 1U) / S2_BASE_NUM;
        const uint64_t gS1LoopTimes = (actSeqLensQ_ * constInfo_.realGSize + S1_BASE_NUM - 1U) / S1_BASE_NUM;
        if (taskDealMode == TaskDealMode::NOT_START) {
            s2Cur = curS2Start_;
            return;
        }
        if (taskDealMode != TaskDealMode::SKIP_REMAINING_S2) {
            if (s2Cur + 1U < s2LoopTimes) {
                s2Cur++;
                return;
            }
        }
        s2Cur = 0U;
        if (gS1Cur + 1U < gS1LoopTimes) {
            gS1Cur++;
            return;
        }
        gS1Cur = 0U;
        bN2Cur++;
    }

    __aicore__ inline void CalcParams(uint32_t loop, uint32_t bN2Cur, uint32_t gS1Cur, uint32_t s2Cur,
                                      RunInfoMxfp8SoftmaxFp16& info) const
    {
        info.loop = loop;
        info.mloop = mloop_;
        info.bIdx = bN2Cur / constInfo_.realN2Size;
        info.n2Idx = bN2Cur % constInfo_.realN2Size;
        info.s1Idx = gS1Cur * S1_BASE_NUM;
        info.s2Idx = s2Cur * S2_BASE_NUM;
        info.realN2Idx = info.n2Idx; // BNGSD
        info.gS1Idx = info.s1Idx;    // realGSize==1：G 未并入 S1，gS1Idx 就是 S1 行偏移

        const uint32_t actS1 = static_cast<uint32_t>(actSeqLensQ_);
        const uint32_t actS2 = static_cast<uint32_t>(actSeqLensKv_);
        info.actMSize = (actS1 > info.s1Idx) ? (actS1 - info.s1Idx) : 0U;
        info.actMSize = (info.actMSize > S1_BASE_NUM) ? S1_BASE_NUM : info.actMSize;
        info.actMSizeAlign16 = AlignUp16(info.actMSize);
        info.actSingleLoopS2Size = (actS2 > info.s2Idx) ? (actS2 - info.s2Idx) : 0U;
        info.actSingleLoopS2Size = (info.actSingleLoopS2Size > S2_BASE_NUM) ? S2_BASE_NUM : info.actSingleLoopS2Size;
        // MX 组对齐：每 MX_GROUP(32) 个元素对应一个 e8m0 指数
        info.actSingleLoopS2SizeAlign = (info.actSingleLoopS2Size + MX_GROUP - 1U) / MX_GROUP * MX_GROUP;

        const uint32_t rowBase = constInfo_.subBlockIdx * S1_SUB_BLOCK_NUM;
        info.actVecS1Size = (info.actMSize > rowBase) ? (info.actMSize - rowBase) : 0U;
        info.actVecS1Size = (info.actVecS1Size > S1_SUB_BLOCK_NUM) ? S1_SUB_BLOCK_NUM : info.actVecS1Size;

        info.isFirstS2Loop = (s2Cur == curS2Start_);
        info.isLastS2Loop = (s2Cur + 1U >= curS2End_);
        info.rowSlot = mloop_ % PRELOAD_TASK_CACHE_NUM;
        info.pSlot = loop % PRELOAD_N; // P 的 L1 缓冲共 PRELOAD_N 份、按 loop 轮转复用；覆盖前需等 AIC 发 P_FREE
    }

    // ===== block 层调用（kernel 层一行转发）=====
    __aicore__ inline void ComputeMm1(RunInfoMxfp8SoftmaxFp16& runInfo, uint32_t subLoopIdx, bool isLastSubLoop)
    {
        cubeBlock_.ComputeMm1(runInfo, subLoopIdx, isLastSubLoop);
    }

    __aicore__ inline void FixpipeMm1(RunInfoMxfp8SoftmaxFp16& runInfo, uint32_t subLoopIdx, uint32_t subBlockId)
    {
        cubeBlock_.FixpipeMm1(runInfo, subLoopIdx, subBlockId);
    }

    __aicore__ inline void ComputeVec1(RunInfoMxfp8SoftmaxFp16& runInfo, uint32_t subLoopIdx)
    {
        vectorBlock_.ComputeVec1(runInfo, subLoopIdx);
    }

    __aicore__ inline void ComputeMm2(RunInfoMxfp8SoftmaxFp16& runInfo)
    {
        cubeBlock_.ComputeMm2(runInfo);
    }

    __aicore__ inline void FixpipeMm2(RunInfoMxfp8SoftmaxFp16& runInfo)
    {
        cubeBlock_.FixpipeMm2(runInfo);
    }

    __aicore__ inline void ComputeVec2(RunInfoMxfp8SoftmaxFp16& runInfo)
    {
        vectorBlock_.ComputeVec2(runInfo);
    }

    // ===== Process =====
    // [superKernel] 所有 AIV 核执行与计算核相同次数的 SyncAll（padding 清零 1 次、LSE 预置 1 次）；AIC 不参与 SyncAll。
    // 启动核数可能多于本 op 使用核数，metadata 只覆盖 metaAicNum 个 AIC ⇒ hasTask 受 coreNum 与 metaAicNum
    // 两个上界约束。
    __aicore__ inline void Process()
    {
        // hasTask：aicIdx 同时受 TilingData 启动范围 coreNum 与 metadata 的 metaAicNum 两个上界约束；
        // false 的核不参与计算，但 AIV 仍需执行同样次数的 SyncAll 并回收 InitTensorsVec 预置的事件；
        // AIC 的 false 核直接返回。metadata 头非法（含 sectionNum == 0）时整核空跑，不会越界读。
        const bool metadataValid =
            (constInfo_.sectionNum >= 1U) && (constInfo_.metaAicNum >= 1U) && (constInfo_.metaAivNum >= 1U);
        const bool hasTask =
            metadataValid && (constInfo_.aicIdx < constInfo_.coreNum) && (constInfo_.aicIdx < constInfo_.metaAicNum);
        if (hasTask) {
            Prologue();
        }
        if ASCEND_IS_AIC {
            if (hasTask) {
                cubeBlock_.InitTensors();
            }
        } else {
            vectorBlock_.InitTensorsVec();
            vectorBlock_.ClearOutputIfPadded(qSeqUsedParser_); // [S1 泛化] 有 padding 才清零
            if constexpr (K_LSE) {
                vectorBlock_.InitLseOutputSingleCore(); // [LSE] 初值 0，全量预清零
            }
        }
        if (!hasTask) {
            if ASCEND_IS_AIC {
                return;
            }
            vectorBlock_.ReleaseTensorsVec();
            return;
        }
        FlashAttention(0U);
        if ASCEND_IS_AIC {
            cubeBlock_.ReleaseTensors();
        } else {
            vectorBlock_.ReleaseTensorsVec();
        }
        Epilogue();
    }

    // 三层任务分派：按 metadata 的本核区间跑 (bN2, gS1, s2)
    __aicore__ inline void FlashAttention(uint32_t sectionIdx)
    {
        GetFASectionInfo(sectionIdx);

        RunInfoMxfp8SoftmaxFp16 taskRunInfo[PRELOAD_TASK_CACHE_NUM] = {};
        uint32_t createdTaskCount = 0;
        uint32_t executedTaskCount = 0;
        uint32_t validTaskCount = 0;
        mloop_ = 0;

        uint32_t bN2Cur = bN2Start_;
        uint32_t gS1Cur = gS1OStart_;
        uint32_t s2Cur = s2OStart_;
        bool shouldDispatchTask = true;

        while (shouldDispatchTask || validTaskCount) {
            shouldDispatchTask = ShouldDispatchTask(bN2Cur, gS1Cur, s2Cur);
            if (shouldDispatchTask) {
                const TaskDealMode taskDealMode = GetTaskDealMode(bN2Cur, gS1Cur, s2Cur);
                if (taskDealMode == TaskDealMode::CREATE_TASK) {
                    RunInfoMxfp8SoftmaxFp16& runInfo = taskRunInfo[createdTaskCount % PRELOAD_TASK_CACHE_NUM];
                    CalcParams(createdTaskCount, bN2Cur, gS1Cur, s2Cur, runInfo);
                    runInfo.isValid = true;
                    createdTaskCount++;
                    validTaskCount++;
                    UpdateAxisInfo(taskDealMode, bN2Cur, gS1Cur, s2Cur);
                } else {
                    // [LSE] 空 KV 批（seqused_kv == 0）：[0, actQ) 行 lse = -inf，padding 行保持 0
                    //   （由 InitLseOutputSingleCore 预清零保证）。DEAL_ZERO 只在 (gS1Cur==0 && s2Cur==0)
                    //   返回一次，即每个 (b,n) 只写一次；两个 AIV 只需一个写（值相同，省一半 DMA）。
                    if ASCEND_IS_AIV {
                        if constexpr (K_LSE) {
                            if ((taskDealMode == TaskDealMode::DEAL_ZERO) && (constInfo_.subBlockIdx == 0U)) {
                                vectorBlock_.WriteLseInf(bN2Cur / constInfo_.realN2Size, bN2Cur % constInfo_.realN2Size,
                                                         static_cast<uint32_t>(actSeqLensQ_));
                            }
                        }
                    }
                    UpdateAxisInfo(taskDealMode, bN2Cur, gS1Cur, s2Cur);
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

    // C1/V1：AIC 计算 S（QK^T）产出、AIV 消费并写 P
    __aicore__ inline void ExecutePhase1(RunInfoMxfp8SoftmaxFp16& runInfo0)
    {
        if (likely(runInfo0.isValid)) {
            if ASCEND_IS_AIV {
                // 写 P 之前等 P 缓冲释放（P 缓冲数 = L1_P_BUFCNT = PRELOAD_N）
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE3>(static_cast<uint16_t>(
                    CROSS_CORE_SYNC_P_FREE + (static_cast<uint32_t>(runInfo0.loop) % L1_P_BUFCNT)));
            }
            const uint32_t c1v1Loop = CeilDiv(runInfo0.actSingleLoopS2Size, static_cast<uint32_t>(S2_SUB_LOOP_NUM));
            for (uint32_t subLoopIdx = 0U; subLoopIdx < c1v1Loop; subLoopIdx++) {
                // 每个 UB 缓冲独立释放：Fixpipe 填另一缓冲时 Vector 可消费本缓冲，按 S 缓冲分 id
                const uint16_t c1v1Flag =
                    static_cast<uint16_t>(CROSS_CORE_SYNC_C1_V1 + (static_cast<uint32_t>(runInfo0.loop) % S_SLOT_NUM));
                for (uint32_t subBlockId = 0U; subBlockId < AIV_SUBBLOCK_NUM; subBlockId++) {
                    if ASCEND_IS_AIC {
                        // S 缓冲空闲（对应 V 核已消费完）
                        if (subLoopIdx == 0U) {
                            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(c1v1Flag + subBlockId * AIV_EVENT_ID_OFFSET);
                        }
                        if (subBlockId == 0U) {
                            ComputeMm1(runInfo0, subLoopIdx, subLoopIdx + 1U == c1v1Loop);
                        }
                        FixpipeMm1(runInfo0, subLoopIdx, subBlockId);
                        if (subLoopIdx + 1U == c1v1Loop) {
                            CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(c1v1Flag + subBlockId * AIV_EVENT_ID_OFFSET);
                        }
                    } else {
                        if (subBlockId == constInfo_.subBlockIdx) {
                            // subLoop0 不等不消费，最后一个 subLoop 等一次即消费全部 512 列
                            if (subLoopIdx + 1U == c1v1Loop) {
                                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_V>(c1v1Flag);
                                ComputeVec1(runInfo0, 0U);
                                CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE3>(
                                    c1v1Flag); // 释放 S 缓冲前需等 P 的 UB->L1 拷贝完成
                            }
                        }
                    }
                }
            }
            if ASCEND_IS_AIV {
                // P 就绪：每 task 一次
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE3>(CROSS_CORE_SYNC_V1_P_READY);
            }
        }
    }
    // C2/V2：AIC 消费 P 产出 pv、AIV 累积 acc
    __aicore__ inline void ExecutePhase2(uint64_t loop, RunInfoMxfp8SoftmaxFp16& runInfo2)
    {
        if (likely(loop >= PRELOAD_N && runInfo2.isValid)) {
            if ASCEND_IS_AIC {
                // 等两个 AIV 都把 P 写进 L1
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_V1_P_READY);
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE1>(CROSS_CORE_SYNC_V1_P_READY + AIV_EVENT_ID_OFFSET);
                ComputeMm2(runInfo2);
                // P 已全部进 L0A，两个 AIV 的 P 缓冲可覆盖
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE1>(static_cast<uint16_t>(
                    CROSS_CORE_SYNC_P_FREE + (static_cast<uint32_t>(runInfo2.loop) % L1_P_BUFCNT)));
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE1>(
                    static_cast<uint16_t>(CROSS_CORE_SYNC_P_FREE +
                                          (static_cast<uint32_t>(runInfo2.loop) % L1_P_BUFCNT) + AIV_EVENT_ID_OFFSET));
                // 等两个 AIV 的 pv 缓冲空，再一次性 SplitM 双目标搬出
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_C2_V2);
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_C2_V2 + AIV_EVENT_ID_OFFSET);
                FixpipeMm2(runInfo2);
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_C2_V2);
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_C2_V2 + AIV_EVENT_ID_OFFSET);
            } else {
                CrossCoreWaitFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_C2_V2);
                ComputeVec2(runInfo2);
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_C2_V2);
            }
            runInfo2.isValid = false;
        }
    }
    __aicore__ inline void ExecuteTask(uint64_t loop, RunInfoMxfp8SoftmaxFp16* taskRunInfo)
    {
        const uint32_t loop32 = static_cast<uint32_t>(loop);
        auto& current = taskRunInfo[loop32 % PRELOAD_TASK_CACHE_NUM];
        auto& delayed = taskRunInfo[(loop32 - PRELOAD_N) % PRELOAD_TASK_CACHE_NUM];
        // Phase1（当前）先、Phase2（滞后 2 轮）后：C1 的 mm1(id) 依赖 C2 的 mm2(id-2) 的结果。
        // C2 每轮装→算→释放，峰值只占 1 个 L0 缓冲，故 C1 与上一 task 的 C2 可部分重叠。
        ExecutePhase1(current);
        ExecutePhase2(loop, delayed);
    }

    __aicore__ inline void Prologue()
    {
        if ASCEND_IS_AIC {
            // P 缓冲初始事件计数（每个 Vector 核一个）
            for (uint16_t ps = 0U; ps < static_cast<uint16_t>(L1_P_BUFCNT); ++ps) {
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE1>(static_cast<uint16_t>(CROSS_CORE_SYNC_P_FREE + ps));
                CrossCoreSetFlag<SYNC_MODE_4, PIPE_MTE1>(
                    static_cast<uint16_t>(CROSS_CORE_SYNC_P_FREE + ps + AIV_EVENT_ID_OFFSET));
            }
        } else {
            // 初始释放两个 UB 缓冲（S 的两个 subLoop）与 pv 缓冲
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_C1_V1);
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_C1_V1_SECOND);
            CrossCoreSetFlag<SYNC_MODE_4, PIPE_V>(CROSS_CORE_SYNC_C2_V2);
        }
    }

    __aicore__ inline void Epilogue()
    {
        if ASCEND_IS_AIC {
            // 收回两个 Vector 核的六个初始事件计数
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_C1_V1);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_C1_V1 + AIV_EVENT_ID_OFFSET);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_C1_V1_SECOND);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_C1_V1_SECOND + AIV_EVENT_ID_OFFSET);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_C2_V2);
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_FIX>(CROSS_CORE_SYNC_C2_V2 + AIV_EVENT_ID_OFFSET);
        } else {
            // 收回 P 缓冲的初始事件计数
            CrossCoreWaitFlag<SYNC_MODE_4, PIPE_MTE3>(CROSS_CORE_SYNC_P_FREE);
        }
    }

public:
    ConstInfo constInfo_;
    GlobalTensor<uint32_t> metaHeadGm_;
    GlobalTensor<uint32_t> faMetaDataGm_;
    uint32_t bN2Start_ = 0;
    uint32_t gS1OStart_ = 0;
    uint32_t s2OStart_ = 0;
    uint32_t bN2End_ = 0;
    uint32_t gS1OEnd_ = 0;
    uint32_t s2OEnd_ = 0;
    uint64_t actSeqLensKv_ = 0;
    uint64_t actSeqLensQ_ = 0;
    uint32_t prevBIdx_ = 0;
    uint32_t prevBN2Idx_ = 0;
    uint32_t prevGS1Idx_ = 0;
    uint32_t curS2Start_ = 0;
    uint32_t curS2End_ = 0;
    uint32_t mloop_ = 0;
    ActualSeqLensParser<ActualSeqLensMode::BY_BATCH, int32_t> qSeqUsedParser_;
    ActualSeqLensParser<ActualSeqLensMode::BY_BATCH, int32_t> kvSeqUsedParser_;
    CubeBlockType cubeBlock_;
    VectorBlockType vectorBlock_;

private:
    const __gm__ QuantFlashAttnTilingData* __restrict tilingData_ = nullptr;
    __gm__ uint8_t* metadata_ = nullptr;

    __gm__ uint8_t* pScalePtr_ = nullptr;
};

} // namespace CraLatestFdKernel

#endif
