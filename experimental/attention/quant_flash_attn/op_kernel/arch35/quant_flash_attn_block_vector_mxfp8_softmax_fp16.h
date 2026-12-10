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
 * \file quant_flash_attn_block_vector_mxfp8_softmax_fp16.h
 * \brief MxFP8 Softmax FP16 Vector Block：V1 在线 softmax 量化、V2 累加输出
 */

#ifndef QUANT_FLASH_ATTN_BLOCK_VECTOR_MXFP8_SOFTMAX_FP16_H_
#define QUANT_FLASH_ATTN_BLOCK_VECTOR_MXFP8_SOFTMAX_FP16_H_

#include "kernel_operator.h"
#include "quant_flash_attn_common_def_mxfp8_softmax_fp16.h"
#include "vf/vf_softmax_fp16_to_fp8.h"
#include "vf/vf_mask_s2_tail_frac.h"
#include "vf/vf_acc_vec2.h"
#include "vf/vf_out_vec2.h"
#include "vf/vf_write_softmax_lse.h"
using namespace AscendC; // 与 block_cube 一致：common 层搬运算子内部直接使用 GlobalTensor 等类型
#include "../../common/op_kernel/memcopy/attn/const_def.h"     // AttentionCommon::BYTE_BLOCK
#include "../../common/op_kernel/memcopy/attn/fa_gm_tensor.h"  // 输出 GM：FaGmTensor + OffsetCalculator
#include "../../common/op_kernel/memcopy/attn/fa_ub_tensor.h"  // FaUbTensor
#include "../../common/op_kernel/memcopy/attn/gm_coord.h"      // GmCoordS1Only
#include "../../common/op_kernel/memcopy/attn/copy_ub_to_gm.h" // CopyAttenOutUbToGm<..., UbFormat::S1_ONLY>
#include "../../common/op_kernel/memcopy/attn/parser.h"        // ActualSeqLensParser

namespace QFA_KERNEL {

// [LSE 特化] LSE 专属成员只在 kLseT==true 的实例存在，false 实例走空基类（EBO），对象布局不变。
template <bool kLseT>
struct QfaLseStorage {};
template <>
struct QfaLseStorage<true> {
    __gm__ float* softmaxLse_ = nullptr;
};

template <typename QUANT_T, typename SCALE_T, typename OUT_T, bool kLseT>
class QuantFlashAttnBlockVectorMxfp8SoftmaxFp16 : public QfaLseStorage<kLseT> {
public:
    // [LSE 特化] 编译期开关：K_LSE_ENABLE=false 的实例不编译任何 LSE 代码
    static constexpr bool K_LSE_ENABLE = kLseT;

public:
    __aicore__ inline explicit QuantFlashAttnBlockVectorMxfp8SoftmaxFp16(const ConstInfo& constInfo)
        : constInfo_(constInfo)
    {}

private:
    const ConstInfo& constInfo_;
    // [p_scale] 可选第 9 个输入（fp32 (1,)）按 half 舍入后的值；缺省/无效/p==1 时恒为 1.0f，VF 走基线实例
    float pScaleValue_ = 1.0f;

    // ===== UB 缓冲（布局见 common_def 的 UB_* 常量）=====
    // S：C1 的 FixpipeMm1 写入（NZ [64,512]），V1 读；只存 S
    LocalTensor<half> mm1ResUB_;
    // pv：C2 的 FixpipeMm2 写入（FP32 ND [64,128]），V2 读
    LocalTensor<float> mm2ResUB_;
    // acc：跨 S2 块的输出累加结果缓冲（FP32 [64,128]），末个 S2 块与 rowSum 归一化后写输出
    LocalTensor<float> accUB_;
    LocalTensor<uint16_t> v2OutUB_; // V2 输出暂存（bf16 行主序，32 行）
    LocalTensor<uint16_t> v2IdxUB_; // V2 的 bf16 交织还原索引（128 项）
    // ===== V2 输出：GM 走 common 层张量视图（batch/折叠头/变长寻址由 OffsetCalculator 负责）=====
    FaGmTensor<OUT_T, GmFormat::BNGSD, int32_t> outGmTensor_;
    CopyAttenOutUbToGm<OUT_T, GmFormat::BNGSD, UbFormat::S1_ONLY> copyAttenOutUbToGm_;
    __gm__ OUT_T* attnOut_ = nullptr;
    // 行和 = softmax 分母：统一累加量化前 exp(x−k) 的 fp32 原值（ΣP16），对齐与尾块一致（尾块只把无效列 exp 置 0）。
    //   V1 累加、V2 只读；下标 rowSlot = mloop % PRELOAD_TASK_CACHE_NUM。
    LocalTensor<float> rowSumUB_;
    // 跨 S2 累加的行最大指数 k（half [64]），下标 rowSlot
    LocalTensor<half> accMaxUB_;
    LocalTensor<half> rowMaxUB_; // 行 max 暂存：[16] half = 32B
    // 跨块因子 2^(k_prev − k_cur)，下标 loop % UB_TASKFACTOR_BUFCNT（V1 写、V2 延后读）
    LocalTensor<float> taskRescaleUB_;
    // 跨 S2 块因子（本 task 的 2^(K_prev − K_cur)），供 V2 用，下标 loop % UB_TASKFACTOR_BUFCNT
    LocalTensor<float> taskFactorUB_;
    // [事件] arch35 事件号仅 0..7（QUE_MAX_EVENT=8）：0=P UB->L1 与 S1/LSE 出口、2/3=v2Out、4..7=P 四区；
    //   S1/LSE 出口在调用内自配对且与 P 不并发，故复用 0 号（1 号原为 pscale 搬运，已随 block 层 Fill 删除）。
    static constexpr uint32_t EVT_P_TO_L1 = 0U;
    static constexpr uint32_t EVT_P_L1_BASE = 4U;
    static constexpr uint32_t EVT_V2OUT = 2U;
    static constexpr uint32_t EVT_INIT_OUT = EVT_P_TO_L1; // [S1 泛化] padding 清零
    static constexpr uint32_t EVT_LSE_OUT = EVT_P_TO_L1;  // [LSE] UB 暂存写 -> 搬
    static_assert(AscendC::QUE_MAX_EVENT > 7, "arch35 event ids must stay within [0, 7]");
    static constexpr uint32_t V2OUT_SLOT_SIZE = 4096U; // 双缓冲：两个 4KB 缓冲
    LocalTensor<uint8_t> l1PVec_;                      // L1 P 缓冲视图
    LocalTensor<uint8_t> pnzIdx_;                      // NZ ↔ lane 重排索引表（uint8 256B）
    LocalTensor<uint8_t> gatherIdxUB_;
    LocalTensor<half> laneIdxVec_; // lane 0..15 x8，列尾掩码用
    // 本 task 的 k_i（每个 task 覆盖写）
    LocalTensor<half> kUsedUB_;
    LocalTensor<float> dScratchF_; // d = K_old - k_used 的 float 暂存
    // ===== [LSE] 输出（仅 constInfo_.isSoftmaxLseEnable 时使用）；数据成员见基类 QfaLseStorage =====

public:
    // ===== block 层接口 =====

    // V1：在线 softmax：行 max / k = ceil(max/ln2) / exp / 量化为 e4m3 写 P
    // S2 尾块：无效列填 -inf（exp 后为 0）；Fixpipe 只写 ceil(actK/16) 个分形、VF 恒扫 512 列。
    // 实现：整块 Duplicate 填 -inf，再用 VF 内 Select 覆盖边界分形的尾列。
    // 残留值可能是 ±inf/NaN，直接参与运算会传错；掩码用 vector 指令写入（标量写 UB 与 VF
    // 读之间无顺序保证，需额外同步）。
    __aicore__ inline void MaskInvalidS2Columns(const RunInfoMxfp8SoftmaxFp16& runInfo, uint32_t segBase)
    {
        constexpr half kMaskSentinel = static_cast<half>(-65504.0f);
        constexpr uint32_t kFracCols = 16U;
        constexpr uint32_t kFracElem = kFracCols * S1_SUB_BLOCK_NUM;
        constexpr uint32_t kFracPerHalf = S2_SUB_LOOP_NUM / kFracCols;
        constexpr uint32_t kHalfElem = S2_SUB_LOOP_NUM * S1_SUB_BLOCK_NUM;
        for (uint32_t h = 0U; h < (S2_BASE_NUM / S2_SUB_LOOP_NUM); ++h) { // S 的两个 256 列半区
            const uint32_t colStart = h * S2_SUB_LOOP_NUM;
            uint32_t validCols = 0U;
            if (runInfo.actSingleLoopS2Size > colStart) {
                validCols = runInfo.actSingleLoopS2Size - colStart;
                if (validCols > S2_SUB_LOOP_NUM) {
                    validCols = S2_SUB_LOOP_NUM;
                }
            }
            if (validCols >= S2_SUB_LOOP_NUM) {
                continue;
            }
            const uint32_t nFullFrac = validCols / kFracCols; // 完整有效的分形数
            const uint32_t remCols = validCols % kFracCols;   // 边界分形内的有效列数
            const uint32_t firstInvalidFrac = (remCols == 0U) ? nFullFrac : (nFullFrac + 1U);
            for (uint32_t f = firstInvalidFrac; f < kFracPerHalf; ++f) {
                Duplicate<half>(mm1ResUB_[segBase + h * kHalfElem + f * kFracElem], kMaskSentinel, kFracElem);
            }
            if (remCols != 0U) {
                QfaVectorApi::MaskS2TailFrac(mm1ResUB_, segBase + h * kHalfElem + nFullFrac * kFracElem, laneIdxVec_,
                                             static_cast<uint16_t>(remCols));
            }
        }
    }

    __aicore__ inline void ComputeVec1(const RunInfoMxfp8SoftmaxFp16& runInfo)
    {
        const uint32_t segBase = (runInfo.loop % UB_MM1RES_BUFCNT) * (UB_MM1RES_SLOT_SIZE / sizeof(half));

        // 【S2 泛化】尾块先掩掉无效列（对齐路径零成本）
        if (unlikely(runInfo.actSingleLoopS2Size < S2_BASE_NUM)) {
            MaskInvalidS2Columns(runInfo, segBase);
        }

        // 本行块滚动 k 缓冲（rowSlot）
        const uint32_t accSlotElem = static_cast<uint32_t>(runInfo.rowSlot) * (UB_ACCMAX_SLOT_SIZE / sizeof(half));
        const bool isFirstTask = runInfo.isFirstS2Loop;
        // 【尾块】tail task：本 task 有效 S2 列数 < 512（该 batch 最后一个 S2 task），仅用于选择尾列掩码 VF 实例
        const bool isTail = (runInfo.actSingleLoopS2Size < S2_BASE_NUM);

        // 跨块因子 2^(k_prev − k_cur) 按 task 编号取缓冲（loop % UB_RESCALE_BUFCNT）：V1 写，V2
        // 滞后两轮读。 不用 rowSlot：同一行块的多个 S2 task 共用行级缓冲，会互相覆盖。
        const uint32_t rescaleSlotElem =
            static_cast<uint32_t>(runInfo.loop % UB_RESCALE_BUFCNT) * (UB_RESCALE_SLOT_SIZE / sizeof(float));
        const uint32_t rowSumSlotElem = static_cast<uint32_t>(runInfo.rowSlot) * (UB_ROWSUM_SLOT_SIZE / sizeof(float));
        // P 的 UB 区按 task 缓冲分块（每块含两个 32KB 半区），同区 2 个 task 后才复用，故只等同区上次拷贝
        const uint32_t pL1Evt = EVT_P_L1_BASE + static_cast<uint32_t>(runInfo.loop % UB_MM1RES_BUFCNT);
        WaitFlag<HardEvent::MTE3_V>(pL1Evt);
        // 行块第一个 task 无历史 k/行和：accMax 填 -65504、因子 1、行和清零；后续从 accMax 算 2^d 缩放旧行和。
        // 两条路径各写一次调用，让 isFirstTask 成为编译期常量、VF 内 4 处 if 内联折叠。
        if (unlikely(isFirstTask)) {
            QfaVectorApi::SoftmaxFp16ToFp8(mm1ResUB_, segBase, rowMaxUB_, kUsedUB_, accMaxUB_[accSlotElem],
                                           taskRescaleUB_[rescaleSlotElem],
                                           LocalTensor<float>(TPosition::VECCALC, UB_RESCALE_SCRATCH_BASE,
                                                              UB_RESCALE_SCRATCH_SIZE / sizeof(float)),
                                           gatherIdxUB_, rowSumUB_[rowSumSlotElem],
                                           taskFactorUB_[static_cast<uint32_t>(runInfo.loop % UB_TASKFACTOR_BUFCNT) *
                                                         (UB_TASKFACTOR_SLOT_SIZE / sizeof(float))],
                                           true, isTail, pScaleValue_);
        } else {
            QfaVectorApi::SoftmaxFp16ToFp8(mm1ResUB_, segBase, rowMaxUB_, kUsedUB_, accMaxUB_[accSlotElem],
                                           taskRescaleUB_[rescaleSlotElem],
                                           LocalTensor<float>(TPosition::VECCALC, UB_RESCALE_SCRATCH_BASE,
                                                              UB_RESCALE_SCRATCH_SIZE / sizeof(float)),
                                           gatherIdxUB_, rowSumUB_[rowSumSlotElem],
                                           taskFactorUB_[static_cast<uint32_t>(runInfo.loop % UB_TASKFACTOR_BUFCNT) *
                                                         (UB_TASKFACTOR_SLOT_SIZE / sizeof(float))],
                                           false, isTail, pScaleValue_);
        }

        // ===== 阶段 6：P 从 UB 搬到 L1（V1 -> C2）=====
        //   P：UB 里是 8 段各 2048B（[64 行 x 32 列] fp8）连续排布，一条 strided DataCopy 铺到 L1（段间隔 2048B）；
        //      L1 基址 = pSlot*65536 + subBlockIdx*2048，半区 1 在 +32768（由下面两条 DataCopy 分别搬）
        SetFlag<HardEvent::V_MTE3>(EVT_P_TO_L1);
        WaitFlag<HardEvent::V_MTE3>(EVT_P_TO_L1);
        {
            const uint32_t pL1Elem = runInfo.pSlot * L1_P_SLOT_SIZE + constInfo_.subBlockIdx * (S1_SUB_BLOCK_NUM * 32U);
            // 8 个列块合并成一条 strided 拷贝（单位 32B）：源 8 x 2048B 连续，目的块间隔 2048B
            // （L1 两个 AIV 交错）；P 在 UB 分两块：半区 0 在 +0、半区 1 在 +32768（各占 S 区前 16 KB）
            AscendC::DataCopyParams pCopyParams;
            pCopyParams.blockCount = 8U;
            pCopyParams.blockLen = static_cast<uint16_t>((S1_SUB_BLOCK_NUM * 32U) / 32U);
            pCopyParams.srcGap = 0U;
            pCopyParams.dstGap = pCopyParams.blockLen;
            AscendC::DataCopy(l1PVec_[pL1Elem], mm1ResUB_[segBase].template ReinterpretCast<uint8_t>(), pCopyParams);
            AscendC::DataCopy(l1PVec_[pL1Elem + L1_P_ROUND_SIZE],
                              mm1ResUB_[segBase + static_cast<uint32_t>(L1_P_ROUND_SIZE / sizeof(half))]
                                  .template ReinterpretCast<uint8_t>(),
                              pCopyParams);
            // 本区拷贝完成 -> 允许 2 个 task 之后复用该区（与入口的 MTE3_V 等待配对）
            SetFlag<HardEvent::MTE3_V>(pL1Evt);
        }
    }

    __aicore__ inline void ComputeVec2(const RunInfoMxfp8SoftmaxFp16& runInfo)
    {
        // V2：pv 跨 S2 块累加，末个 S2 块除以 rowSum 并写回 GM（全部走 VF/RegTensor）
        //   o_acc = pv（首块）/ o_acc = o_acc*2^(K_prev-K_cur) + pv（其余）/ out = o_acc/rowSum（末块）
        const uint32_t dSize = constInfo_.dSize;
        const uint32_t rowBase = runInfo.s1Idx + constInfo_.subBlockIdx * S1_SUB_BLOCK_NUM;
        const uint32_t pvElem =
            static_cast<uint32_t>(runInfo.loop % UB_MM2RES_BUFCNT) * (UB_MM2RES_SLOT_SIZE / sizeof(float));
        const uint32_t rowSumElem = static_cast<uint32_t>(runInfo.rowSlot) * (UB_ROWSUM_SLOT_SIZE / sizeof(float));
        const uint32_t taskFactorElem =
            static_cast<uint32_t>(runInfo.loop % UB_TASKFACTOR_BUFCNT) * (UB_TASKFACTOR_SLOT_SIZE / sizeof(float));
        // 等 C2_V2 后本核才动 acc（C2 的 Fixpipe 已把 pv 直接写进 acc，无需再搬一遍）
        if (likely(!runInfo.isFirstS2Loop)) {
            QfaVectorApi::AccVec2(accUB_, mm2ResUB_, taskFactorUB_, pvElem, taskFactorElem, dSize, S1_SUB_BLOCK_NUM);
        }
        if (likely(!runInfo.isLastS2Loop)) {
            return;
        }
        // AccVec2 写的 accUB_ 与 OutVec2 读的是同一块，均为 V 管道操作、按程序序执行，无需屏障
        // [S1 泛化] 行数取 per-batch 有效行（对齐场景 64）
        uint32_t rowNum = runInfo.actVecS1Size;
        if (unlikely(rowNum > S1_SUB_BLOCK_NUM)) {
            rowNum = S1_SUB_BLOCK_NUM;
        }
        if (unlikely(rowBase + rowNum > constInfo_.s1Size)) {
            rowNum = (constInfo_.s1Size > rowBase) ? (constInfo_.s1Size - rowBase) : 0U;
        }
        const uint32_t chunkRowNum = V2OUT_SLOT_SIZE / (dSize * sizeof(OUT_T));
        LocalTensor<OUT_T> outUb = v2OutUB_.template ReinterpretCast<OUT_T>();
        for (uint32_t baseRow = 0U; baseRow < rowNum; baseRow += chunkRowNum) {
            uint32_t curRowNum = rowNum - baseRow;
            if (curRowNum > chunkRowNum) {
                curRowNum = chunkRowNum;
            }
            const uint32_t v2s = (baseRow / chunkRowNum) & 1U;
            WaitFlag<HardEvent::MTE3_V>(EVT_V2OUT + v2s);
            QfaVectorApi::OutVec2(accUB_, rowSumUB_, v2OutUB_[(V2OUT_SLOT_SIZE / sizeof(uint16_t)) * v2s], v2IdxUB_,
                                  rowSumElem, dSize, static_cast<uint16_t>(baseRow), static_cast<uint16_t>(curRowNum));
            SetFlag<HardEvent::V_MTE3>(EVT_V2OUT + v2s);
            WaitFlag<HardEvent::V_MTE3>(EVT_V2OUT + v2s);
            FaUbTensor<OUT_T> srcTensor{outUb[(V2OUT_SLOT_SIZE / sizeof(OUT_T)) * v2s], curRowNum, dSize};
            GmCoordS1Only gmCoord{};
            gmCoord.bIdx = runInfo.bIdx;
            gmCoord.n2Idx = runInfo.realN2Idx;
            gmCoord.gIdx = 0U;
            gmCoord.s1Idx = rowBase + baseRow;
            gmCoord.dIdx = 0U;
            gmCoord.s1DealSize = curRowNum;
            gmCoord.dDealSize = dSize;
            copyAttenOutUbToGm_(outGmTensor_, srcTensor, gmCoord);
            SetFlag<HardEvent::MTE3_V>(EVT_V2OUT + v2s);
        }
        // [LSE] 行和已终值，末个 S2 task 写一次
        if constexpr (K_LSE_ENABLE) {
            SoftmaxLseCopyOut(runInfo, rowNum);
        }
    }

    // 输出 GM Tensor 初始化：绑定输出指针，并用 qSeqParser 初始化 OffsetCalculator
    __aicore__ inline void SetAttnOut(__gm__ uint8_t* p,
                                      const ActualSeqLensParser<ActualSeqLensMode::BY_BATCH, int32_t>& qSeqParser)
    {
        attnOut_ = reinterpret_cast<__gm__ OUT_T*>(p);
        outGmTensor_.gmTensor.SetGlobalBuffer(attnOut_);
        outGmTensor_.offsetCalculator.Init(constInfo_.bSize, constInfo_.realN2Size, constInfo_.realGSize,
                                           constInfo_.s1Size, constInfo_.dSizeV, qSeqParser);
    }

    // [S1 泛化] 变长 padding 行清零：B>1 且各 batch seqused_q 不同时，本 batch 尾块之后的行不会被调度，
    //   输出 GM 会保留上一轮残留值；仅在存在 padding 时执行（对齐/全长用例直接返回，零指令零 DMA）。
    __aicore__ inline void ClearOutputIfPadded(
        const ActualSeqLensParser<ActualSeqLensMode::BY_BATCH, int32_t>& qSeqParser)
    {
        bool hasPadding = constInfo_.needInitOutput;
        for (uint32_t b = 0U; (b < constInfo_.bSize) && (!hasPadding); ++b) {
            if (static_cast<uint32_t>(qSeqParser.GetActualSeqLength(b)) < constInfo_.s1Size) {
                hasPadding = true;
            }
        }
        if (!hasPadding) {
            // hasPadding 由各核从同一份输入算出、结果一致；无 padding 时所有核都在这里返回
            return;
        }
        const uint64_t total = static_cast<uint64_t>(constInfo_.bSize) * constInfo_.realN2Size * constInfo_.realGSize *
                               constInfo_.s1Size * constInfo_.dSizeV;
        const uint32_t aivNum = 2U * constInfo_.coreNum; // MIX_AIC_1_2：AIC:AIV = 1:2
        // 非本核切片不搬数据，但仍要执行末尾 SyncAll
        const bool hasSlice = (constInfo_.aivIdx < aivNum);
        uint64_t begin = 0U;
        uint64_t endIdx = 0U;
        if (hasSlice) {
            const uint64_t perAiv = (total + aivNum - 1U) / aivNum;
            begin = static_cast<uint64_t>(constInfo_.aivIdx) * perAiv;
            endIdx = ((begin + perAiv) < total) ? (begin + perAiv) : total;
        }
        if (hasSlice && (begin < total)) {
            constexpr uint32_t chunkSize = 2048U; // OUT_T 元素数（bf16: 4 KB），写入 v2OutUB_ 的一个缓冲
            LocalTensor<OUT_T> zeroUb = v2OutUB_.template ReinterpretCast<OUT_T>();
            Duplicate<OUT_T>(zeroUb, static_cast<OUT_T>(0), chunkSize);
            SetFlag<HardEvent::V_MTE3>(EVT_INIT_OUT);
            WaitFlag<HardEvent::V_MTE3>(EVT_INIT_OUT);
            for (uint64_t off = begin; off < endIdx; off += chunkSize) {
                const uint32_t n = static_cast<uint32_t>(((endIdx - off) < chunkSize) ? (endIdx - off) : chunkSize);
                DataCopyExtParams outParams{1U, static_cast<uint32_t>(n * sizeof(OUT_T)), 0U, 0U, 0U};
                DataCopyPad(outGmTensor_.gmTensor[off], zeroUb, outParams);
            }
        }
        // 清零按平铺切片分配，V2 有效行写入不受切片约束 ⇒ 必须等所有 AIV 清零 DMA 完成再写
        SyncAll();
    }

    // [S1 泛化] 空 KV 批：[0, actS1) 行写 0（两个 AIV 各一半），每 (b,n) 只做一次，非空 KV 零开销
    __aicore__ inline void ClearOutputForEmptyKv(uint32_t bIdx, uint32_t n2Idx, uint32_t actS1)
    {
        constexpr uint32_t kChunkRows = 16U; // 16 行 x dSizeV <= V2OUT 单槽（4 KB）
        if (actS1 == 0U) {
            return;
        }
        const uint32_t perAiv = (actS1 + 1U) / 2U;
        const uint32_t begin = constInfo_.subBlockIdx * perAiv;
        const uint32_t end = ((begin + perAiv) < actS1) ? (begin + perAiv) : actS1;
        if (begin >= end) {
            return;
        }
        LocalTensor<OUT_T> zeroUb = v2OutUB_.template ReinterpretCast<OUT_T>();
        uint32_t chunkElems = kChunkRows * constInfo_.dSizeV;
        const uint32_t slotElems = V2OUT_SLOT_SIZE / sizeof(OUT_T);
        if (chunkElems > slotElems) {
            chunkElems = slotElems;
        }
        Duplicate<OUT_T>(zeroUb, static_cast<OUT_T>(0), chunkElems);
        SetFlag<HardEvent::V_MTE3>(EVT_INIT_OUT);
        WaitFlag<HardEvent::V_MTE3>(EVT_INIT_OUT);
        const uint32_t chunkRows = chunkElems / constInfo_.dSizeV;
        for (uint32_t row = begin; row < end; row += chunkRows) {
            uint32_t curRowNum = end - row;
            if (curRowNum > chunkRows) {
                curRowNum = chunkRows;
            }
            FaUbTensor<OUT_T> srcTensor{zeroUb, curRowNum, constInfo_.dSizeV};
            GmCoordS1Only gmCoord{};
            gmCoord.bIdx = bIdx;
            gmCoord.n2Idx = n2Idx;
            gmCoord.gIdx = 0U;
            gmCoord.s1Idx = row;
            gmCoord.dIdx = 0U;
            gmCoord.s1DealSize = curRowNum;
            gmCoord.dDealSize = constInfo_.dSizeV;
            copyAttenOutUbToGm_(outGmTensor_, srcTensor, gmCoord);
        }
        SetFlag<HardEvent::MTE3_V>(EVT_INIT_OUT);
        WaitFlag<HardEvent::MTE3_V>(EVT_INIT_OUT);
    }

    // ===== [LSE] softmax log-sum-exp 输出 =====
    // lse = k0*ln2 + ln(rowSum)，rowSum 是本行块全部 S2 列的 exp2(x − k0) 之和（未归一化分母），
    //   k0 = 行块恒定的指数基准（accMaxUB_ 行状态缓冲）；GM 布局 [b][n][q] float 行主序，初值 0。
    __aicore__ inline void SetSoftmaxLse(__gm__ uint8_t* p)
    {
        this->softmaxLse_ = reinterpret_cast<__gm__ float*>(p);
    }

    // 全量零初始化：仅 LSE 开启时调用（按 AIV 做平铺切片）；SyncAll 必须由所有 AIV 无条件执行
    __aicore__ inline void InitLseOutputSingleCore()
    {
        const uint64_t total =
            static_cast<uint64_t>(constInfo_.bSize) * constInfo_.realN2Size * constInfo_.s1Size; // realGSize == 1
        const uint32_t aivNum = 2U * constInfo_.coreNum;
        constexpr uint32_t chunkSize = 2048U; // float 元素数（8 KB，正好落在 v2OutUB_ 内）
        LocalTensor<float> zeroUb = v2OutUB_.template ReinterpretCast<float>();
        GlobalTensor<float> lseGm;
        lseGm.SetGlobalBuffer(this->softmaxLse_, total);
        if (constInfo_.aivIdx < aivNum) {
            const uint64_t perAiv = (total + aivNum - 1U) / aivNum;
            const uint64_t begin = static_cast<uint64_t>(constInfo_.aivIdx) * perAiv;
            if (begin < total) {
                const uint64_t endIdx = ((begin + perAiv) < total) ? (begin + perAiv) : total;
                Duplicate<float>(zeroUb, 0.0f, chunkSize);
                SetFlag<HardEvent::V_MTE3>(EVT_LSE_OUT);
                WaitFlag<HardEvent::V_MTE3>(EVT_LSE_OUT);
                for (uint64_t off = begin; off < endIdx; off += chunkSize) {
                    const uint32_t n = static_cast<uint32_t>(((endIdx - off) < chunkSize) ? (endIdx - off) : chunkSize);
                    DataCopyExtParams outParams{1U, static_cast<uint32_t>(n * sizeof(float)), 0U, 0U, 0U};
                    DataCopyPad(lseGm[off], zeroUb, outParams);
                }
                SetFlag<HardEvent::MTE3_V>(EVT_LSE_OUT);
                WaitFlag<HardEvent::MTE3_V>(EVT_LSE_OUT);
            }
        }
        // 全量清零必须对后续 LSE 拷贝可见：PIPE_ALL 保证本核 DMA 完成，SyncAll 保证跨核
        SyncAll();
    }

    // 空 KV 批（seqused_kv == 0）：[0, rowCount) 行写 -inf，其余行由预清零保持 0。
    //   用向量 Duplicate 写、紧接 DMA 搬出（同 pipe 序列安全）；标量 SetValue 预写对 VF 不可见。
    __aicore__ inline void WriteLseInf(uint32_t bIdx, uint32_t realN2Idx, uint32_t rowCount)
    {
        if (rowCount == 0U) {
            return;
        }
        const uint64_t base = (static_cast<uint64_t>(bIdx) * constInfo_.realN2Size + realN2Idx) * constInfo_.s1Size;
        constexpr uint32_t chunkSize = 64U; // 一次搬 64 行（256B）
        LocalTensor<float> lseUb(TPosition::VECCALC, UB_LSE_BASE, UB_LSE_SIZE / sizeof(float));
        GlobalTensor<float> lseGm;
        lseGm.SetGlobalBuffer(this->softmaxLse_,
                              static_cast<uint64_t>(constInfo_.bSize) * constInfo_.realN2Size * constInfo_.s1Size);
        const float kNegInf = -__builtin_huge_valf(); // fp32 -inf（避免 union 类型双关 UB）
        Duplicate<float>(lseUb, kNegInf, chunkSize);
        SetFlag<HardEvent::V_MTE3>(EVT_LSE_OUT);
        WaitFlag<HardEvent::V_MTE3>(EVT_LSE_OUT);
        for (uint32_t off = 0U; off < rowCount; off += chunkSize) {
            const uint32_t n = ((rowCount - off) < chunkSize) ? (rowCount - off) : chunkSize;
            DataCopyExtParams outParams{1U, static_cast<uint32_t>(n * sizeof(float)), 0U, 0U, 0U};
            DataCopyPad(lseGm[base + off], lseUb, outParams);
        }
        SetFlag<HardEvent::MTE3_V>(EVT_LSE_OUT);
        WaitFlag<HardEvent::MTE3_V>(EVT_LSE_OUT);
    }

    // 行块 LSE 输出：只在该 S1 行块最后一个 S2 task（rowSum 已终值）调用一次。
    __aicore__ inline void SoftmaxLseCopyOut(const RunInfoMxfp8SoftmaxFp16& runInfo, uint32_t rowNum)
    {
        if (rowNum == 0U) {
            return;
        }
        const uint32_t rowBase = runInfo.s1Idx + constInfo_.subBlockIdx * S1_SUB_BLOCK_NUM;
        const uint32_t rowSumElem = static_cast<uint32_t>(runInfo.rowSlot) * (UB_ROWSUM_SLOT_SIZE / sizeof(float));
        const uint32_t accMaxElem = static_cast<uint32_t>(runInfo.rowSlot) * (UB_ACCMAX_SLOT_SIZE / sizeof(half));
        LocalTensor<float> lseUb(TPosition::VECCALC, UB_LSE_BASE, UB_LSE_SIZE / sizeof(float));
        QfaVectorApi::WriteSoftmaxLse(lseUb, rowSumUB_, rowSumElem, accMaxUB_, accMaxElem);
        SetFlag<HardEvent::V_MTE3>(EVT_LSE_OUT);
        WaitFlag<HardEvent::V_MTE3>(EVT_LSE_OUT);
        // LSE 输出按 [b][n][s1] 展平
        const uint64_t gmOffset =
            (static_cast<uint64_t>(runInfo.bIdx) * constInfo_.realN2Size + runInfo.realN2Idx) * constInfo_.s1Size +
            rowBase;
        GlobalTensor<float> lseGm;
        lseGm.SetGlobalBuffer(this->softmaxLse_,
                              static_cast<uint64_t>(constInfo_.bSize) * constInfo_.realN2Size * constInfo_.s1Size);
        DataCopyExtParams outParams{1U, static_cast<uint32_t>(rowNum * sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(lseGm[gmOffset], lseUb, outParams);
        SetFlag<HardEvent::MTE3_V>(EVT_LSE_OUT);
        WaitFlag<HardEvent::MTE3_V>(EVT_LSE_OUT); // 本次搬完才返回，暂存区可复用
    }

    // UB Tensor 初始化：建立各 UB 视图，并按预置事件完成首轮放行
    __aicore__ inline void InitTensorsVec()
    {
        mm1ResUB_ = LocalTensor<half>(TPosition::VECCALC, UB_MM1RES_BASE,
                                      UB_MM1RES_BUFCNT * (UB_MM1RES_SLOT_SIZE / sizeof(half)));
        mm2ResUB_ = LocalTensor<float>(TPosition::VECCALC, UB_MM2RES_BASE,
                                       UB_MM2RES_BUFCNT * (UB_MM2RES_SLOT_SIZE / sizeof(float)));
        accUB_ = LocalTensor<float>(TPosition::VECCALC, UB_ACC_BASE, UB_ACC_SIZE / sizeof(float));
        v2OutUB_ = LocalTensor<uint16_t>(TPosition::VECCALC, UB_V2OUT_BASE, UB_V2OUT_SIZE / sizeof(uint16_t));
        SetFlag<HardEvent::MTE3_V>(EVT_V2OUT);
        SetFlag<HardEvent::MTE3_V>(EVT_V2OUT + 1); // 两个缓冲初始视为空闲
        // 索引表 Init 一次写满、之后只读
        v2IdxUB_ = LocalTensor<uint16_t>(TPosition::VECCALC, UB_V2IDX_BASE, UB_V2IDX_SIZE / sizeof(uint16_t));
        for (uint16_t jj = 0U; jj < 128U; ++jj) {
            const uint16_t srcIdx =
                (jj < 64U) ? static_cast<uint16_t>(2U * jj) : static_cast<uint16_t>(2U * (jj - 64U) + 1U);
            v2IdxUB_.SetValue(jj, srcIdx);
        }
        rowSumUB_ = LocalTensor<float>(TPosition::VECCALC, UB_ROWSUM_BASE,
                                       UB_ROWSUM_BUFCNT * (UB_ROWSUM_SLOT_SIZE / sizeof(float)));
        rowMaxUB_ = LocalTensor<half>(TPosition::VECCALC, UB_ROWMAX_BASE, UB_ROWMAX_SIZE / sizeof(half));
        accMaxUB_ = LocalTensor<half>(TPosition::VECCALC, UB_ACCMAX_BASE,
                                      UB_ACCMAX_BUFCNT * (UB_ACCMAX_SLOT_SIZE / sizeof(half)));
        taskRescaleUB_ = LocalTensor<float>(TPosition::VECCALC, UB_RESCALE_BASE,
                                            UB_RESCALE_BUFCNT * (UB_RESCALE_SLOT_SIZE / sizeof(float)));
        taskFactorUB_ = LocalTensor<float>(TPosition::VECCALC, UB_TASKFACTOR_BASE,
                                           UB_TASKFACTOR_BUFCNT * (UB_TASKFACTOR_SLOT_SIZE / sizeof(float)));
        kUsedUB_ = LocalTensor<half>(TPosition::VECCALC, UB_KUSED_BASE, UB_KUSED_SIZE / sizeof(half));
        dScratchF_ =
            LocalTensor<float>(TPosition::VECCALC, UB_RESCALE_SCRATCH_BASE, UB_RESCALE_SCRATCH_SIZE / sizeof(float));
        // [LSE] 行块 LSE 暂存（事件为每次调用内局部配对）；lseUb 在 helper 内按需构建
        pnzIdx_ = LocalTensor<uint8_t>(TPosition::VECCALC, UB_PNZIDX_BASE, UB_PNZIDX_SIZE);
        // Gather 索引表：绑定后填充（row-major 重排，128 项）
        gatherIdxUB_ = LocalTensor<uint8_t>(TPosition::VECCALC, UB_GATHER_IDX_BASE, UB_GATHER_IDX_SIZE);
        for (uint32_t rr = 0U; rr < 8U; ++rr) {
            for (uint32_t cc = 0U; cc < 32U; ++cc) {
                gatherIdxUB_.SetValue(rr * 32U + cc,
                                      static_cast<uint8_t>(4U * ((rr % 4U) * 8U + (cc % 16U) / 2U) +
                                                           ((cc >= 16U) ? 1U : 0U) + (((cc % 2U) != 0U) ? 2U : 0U) +
                                                           ((rr >= 4U) ? 128U : 0U))); // rr>=4：行 4..7 从 PU 上半区取
            }
        }
        l1PVec_ = LocalTensor<uint8_t>(TPosition::A1, L1_P_BASE, L1_P_BUFCNT * L1_P_SLOT_SIZE);
        // lane 索引向量（half 128 = lane 0..15 重复 8 次），供列尾掩码用
        {
            LocalTensor<half> laneIdxT = pnzIdx_.ReinterpretCast<half>();
            for (uint32_t li = 0; li < 128U; ++li) {
                laneIdxT.SetValue(li, static_cast<half>(static_cast<float>(li % 16U)));
            }
        }
        laneIdxVec_ = pnzIdx_.ReinterpretCast<half>();
        // 三张索引表由标量预写、VF 的 LoadAlign 读不到，Init 期用一次 PIPE_ALL 保证可见性
        PipeBarrier<PIPE_ALL>();
        // 首轮预置：每个 task 缓冲的 P 区初始为空，让 ComputeVec1 入口的 MTE3_V 等待第一次即可通过
        for (uint32_t ev = 0U; ev < UB_MM1RES_BUFCNT; ++ev) {
            SetFlag<HardEvent::MTE3_V>(EVT_P_L1_BASE + ev);
        }
    }

    // ===== [p_scale] 外部 headroom 因子（可选第 9 个输入，fp32 shape (1,)）=====
    // P' = half(p) * exp(x*g - k*ln2)：p 必须在 exp 之后、fp8 量化之前乘入，
    //   不能乘到 logits / Fixpipe deqScalar 上（会改变 softmax 分布）；本函数只做 GM 读标量 + half 舍入。
    __aicore__ inline void InitPScale(__gm__ uint8_t* pScalePtr)
    {
        pScaleValue_ = 1.0f; // 缺省（未传 p_scale）=> 基线路径
        if (pScalePtr == nullptr) {
            return;
        }
        // p_scale 只有 4B：Init 期用 DataCopyPad 搬到 UB_PS_SCALAR 暂存，取一次标量。
        GlobalTensor<float> pScaleGm;
        pScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pScalePtr), 1);
        LocalTensor<float> pScratch(TPosition::VECCALC, UB_PS_SCALAR_BASE, 8U);
        AscendC::DataCopyExtParams pCopyParams{1U, static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<float> pPadParams{false, 0U, 0U, 0.0f};
        AscendC::DataCopyPad(pScratch, pScaleGm, pCopyParams, pPadParams);
        SetFlag<HardEvent::MTE2_S>(EVT_P_TO_L1);
        WaitFlag<HardEvent::MTE2_S>(EVT_P_TO_L1);
        const float pRaw = pScratch.GetValue(0);
        const half pHalf = static_cast<half>(pRaw); // p 先舍入到 half 精度再参与计算
        const float p = static_cast<float>(pHalf);
        if (!(p > 0.0f) || !(p <= 65504.0f)) { // 无效值（NaN / <=0 / 超 half 范围）=> 基线路径
            return;
        }
        pScaleValue_ = p;
    }

    // 收尾：与 InitTensorsVec() 预置的 P_L1 / V2OUT 事件配对，使set/wait 成对。
    //   UB Tensor 只是视图、无资源可释放；保留该接口是为了与 InitTensorsVec() 成对调用。
    __aicore__ inline void ReleaseTensorsVec()
    {
        // P 区：每个 task 缓冲一个（共 UB_MM1RES_BUFCNT 个）
        for (uint32_t pL1Slot = 0U; pL1Slot < UB_MM1RES_BUFCNT; ++pL1Slot) {
            WaitFlag<HardEvent::MTE3_V>(EVT_P_L1_BASE + pL1Slot);
        }
        // V2 输出：双缓冲，每个槽一个
        for (uint32_t v2OutSlot = 0U; v2OutSlot < 2U; ++v2OutSlot) {
            WaitFlag<HardEvent::MTE3_V>(EVT_V2OUT + v2OutSlot);
        }
    }
};

} // namespace QFA_KERNEL

#endif
