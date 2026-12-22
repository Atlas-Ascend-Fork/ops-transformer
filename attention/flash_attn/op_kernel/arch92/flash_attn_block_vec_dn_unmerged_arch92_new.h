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
 * \file flash_attn_block_vec_dn_unmerged_arch92_new.h
 * \brief FANoQuantGqaBlockVecDnUnmergedNew —— arch92 不合轴 DN 共用 Vec Block
 *        （templateId=3 的 D64/D72/D128 与 templateId=4 的 D192/DV128 专用模板共用）。
 *
 * 设计口径（QK head_dim 只影响 Cube 侧，Vec 只按 P 槽布局区分不同 D）：
 *   - task = 一个 Q block（s1=0/1 各 64 行）x 一个 S2 base block（D64=384，其余=256），不是整个 KV；
 *   - score 按 s1 两槽（每槽 64 x S2base FP32，行距 64），所有 D 一致；Vec1 每个 s1 只调用一次 VF
 *     ProcessVec1VfDnLine（M=HALF_M=64，列数=整个 actS2），不做按 s2 分块的 VF，也没有块内 alpha
 *     重缩放逻辑；
 *   - P L1 6 槽，槽号=(loop*S1_SUBBLOCK_NUM+s1)%6；P ready/free 与 P L1 槽同 ID（4..9），每个 s1 各一次；
 *   - Vec2 每个 s1 消费一个 O_BLOCK（跨核 ready/free ID 2/3）：首个 S2 base 直接搬入 O_STATE，
 *     后续 S2 base 用 VF 输出的 expMax 做 FlashUpdateDn 累加，然后立即释放 O_BLOCK；只有本核
 *     S2 范围的最后一个 base 才输出：非 FD 走 FlashUpdateDnLastTrans -> O_OUT ->
 *     copyAttenOutUbToGm_，FD 走 FlashOutputDnWorkspace -> P_UB(FP32) -> DataCopyPad accumOutGm_；
 *   - sum/max/exp 槽数 = PRELOAD_N+1（见下方注释），保证 Vec1 与延迟 PRELOAD_N 的 Vec2 不撞槽；
 *   - CV 1:1，单 AIV 串行处理 s1=0/1，无 AIV0/AIV1 offset。
 *
 * 说明：Cube 每个 (task, s1) 只产出当前 S2 base 的 O_BLOCK 分部；Vec2 必须按 S2 base 顺序
 *       在 O_STATE 上累加（首个 base 直接搬入，后续 base 用 expMax 重缩放），归一/转置/写出
 *       只在 isLastS2Loop 做一次。块内按 s2 分段的 alpha 不存在（Vec1 每个 s1 只调用一次 VF）。
 */
#ifndef FLASH_ATTN_BLOCK_VEC_DN_UNMERGED_ARCH92_NEW_H_
#define FLASH_ATTN_BLOCK_VEC_DN_UNMERGED_ARCH92_NEW_H_

#include <limits>

#include <cstddef>

#include "../utils/flash_attn_type.h"
#include "../utils/attn_softmax_dn_bn1s1s2_vf.h"
#include "../utils/attenmask_m_s1.h"
#include "../arch35/vf_flashupdate_dn.h"
#include "../../../common/op_kernel/memcopy/copy_ub_to_gm.h"
#include "../../../common/op_kernel/arch35/flash_attention_score_common_regbase_arch35.h"
#include "../../../common/op_kernel/arch35/vf/vf_basic_block_utils.h"
#include "../../../common/op_kernel/arch35/vf/vf_mul_sel_softmaxflashv2_cast_nz_dn.h"
#include "../../../common/op_kernel/arch92/vf/vf_mul_sel_softmaxflashv2_cast_nz_dn_arch92.h"
#include "../../../common/op_kernel/arch35/vf/vf_flashupdate_new.h"
#include "../../../common/op_kernel/const_def.h"
#include "../../../common/op_kernel/init_output.h"
#include "../../../common/op_kernel/arch_info.h"

using namespace AscendC;
using namespace FaVectorApi;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;
using namespace AttentionCommon;

namespace FlashAttnKernel {
using ArchInfo::CV_RATIO;

template <typename FA_T>
class FANoQuantGqaBlockVecDnUnmergedNew {
public:
    using INPUT_T = typename FA_T::inputType;
    using OUTPUT_T = typename FA_T::outputType;
    static constexpr uint32_t mBaseSize = (uint32_t)FA_T::mBaseSize;
    static constexpr uint32_t s2BaseSize = (uint32_t)FA_T::s2BaseSize;
    static constexpr uint32_t dBaseSize = (uint32_t)FA_T::dBaseSize;
    static constexpr uint32_t dVBaseSize = (uint32_t)FA_T::dVBaseSize;
    static constexpr FA_LAYOUT LAYOUT_T = FA_T::qLayout;
    static constexpr FA_LAYOUT LAYOUT_KV = FA_T::kvLayout;
    static constexpr FA_LAYOUT LAYOUT_OUT = FA_T::attnOutLayout;
    static constexpr bool PAGE_ATTENTION = FA_T::pageAttention;
    static constexpr bool HAS_MASK = FA_T::hasMask;
    static constexpr uint32_t L1_P_BUFCNT = FA_T::L1_P_BUFCNT;
    static constexpr uint32_t L1_Q_BUFCNT = FA_T::L1_Q_BUFCNT;
    static constexpr uint32_t L1_KV_BUFCNT = FA_T::L1_KV_BUFCNT;
    static_assert(mBaseSize == 128U, "arch92 DN unmerged template requires mBaseSize=128");
    static_assert(L1_P_BUFCNT == 6U && L1_Q_BUFCNT == 2U && L1_KV_BUFCNT % 2U == 0U,
                  "Vec L1 expects 6 P slots, 2 Q slots and even KV slots");

    // arch92 单 AIV 串行处理 S1_SUBBLOCK_NUM 个 S1 子块（每块 HALF_M=64 行）
    static constexpr uint32_t HALF_M = mBaseSize / 2U;
    static constexpr uint32_t S1_SUBBLOCK_NUM = 2U; // 一个 task 的 mBaseSize 行沿 S1/M 切成的子块数

    using T = float;
    static constexpr uint32_t dTemplateAlign64 = BaseApi::Align64Func((uint16_t)FA_T::dVBaseSize);
    // 实际 DV 的 16 对齐：非 FD 输出行距 = dTransCT + 16（每行多 1 个 32B pad 块）
    static constexpr uint32_t dTransCT = (static_cast<uint32_t>(FA_T::originalDV) + 15U) & ~15U;
    static constexpr bool rowPad = (static_cast<uint32_t>(FA_T::originalDV) % 16U != 0U);

    // 核间同步 ID（mode 4，单 AIV）
    //   score ready/free：0/1（按 s1）
    //   O_BLOCK ready/free：2/3（按 s1）
    //   P L1 ready/free：4..9（按 P L1 槽）
    static constexpr uint64_t CROSS_CORE_SYNC_MODE = 4;
    static constexpr uint32_t CC_SCORE_0 = 0U;
    static constexpr uint32_t CC_SCORE_1 = 1U;
    static constexpr uint32_t CC_O_0 = 2U;
    static constexpr uint32_t CC_O_1 = 3U;
    static constexpr uint32_t CC_L1P_0 = 4U;
    static constexpr uint32_t CC_L1P_1 = 5U;
    static constexpr uint32_t CC_L1P_2 = 6U;
    static constexpr uint32_t CC_L1P_3 = 7U;
    static constexpr uint32_t CC_L1P_4 = 8U;
    static constexpr uint32_t CC_L1P_5 = 9U;

    // 核内同步 ID
    //   0   -> O_OUT
    //   1   -> O_STATE
    //   2/3 -> P_UB(s1=0/1)
    //   4/5 -> LSE/FD stats 输出
    static constexpr uint32_t UB_OUT_VEC2_RES_EVENT0 = 0U;
    static constexpr uint32_t UB_OUT_O_STATE_EVENT0 = 1U;
    static constexpr uint32_t UB_OUT_VEC1_RES_EVENT0 = 2U;
    static constexpr uint32_t UB_OUT_VEC1_RES_EVENT1 = 3U;
    static constexpr uint32_t UB_OUT_LSE_OUT_EVENT0 = 4U;
    static constexpr uint32_t UB_OUT_LSE_OUT_EVENT1 = 5U;

    // L1：Vec 只写 P 槽，但用与 Cube 相同的 L1BankLayout 表达每半区 KV | Q | P 的排布，
    // P 区起点由结构体成员偏移直接给出，避免两边各写一套偏移公式。
    static constexpr uint32_t L1_HALF_BYTES = 256U * 1024U;
    static constexpr uint32_t L1_P_BUF_BYTES = HALF_M * s2BaseSize * sizeof(INPUT_T);
    static constexpr uint32_t L1_Q_ROWS = mBaseSize; // 与 Cube 共用：Q 槽按合并两 s1 的 mBaseSize 行分配
    static constexpr uint32_t L1_KV_BUF_BYTES = s2BaseSize * dBaseSize * sizeof(INPUT_T);
    static constexpr uint32_t L1_Q_BUF_BYTES = L1_Q_ROWS * dBaseSize * sizeof(INPUT_T);
    // 每个 bank 的显式布局（同 UbLayout）：成员偏移即 bank 内各区域起始地址；
    // bank[1] 的槽地址在表里统一加 L1_HALF_BYTES，故这里不再补 reserved。
    struct L1BankLayout {
        uint8_t kvSlots[L1_KV_BUFCNT / 2U][L1_KV_BUF_BYTES];
        uint8_t qSlots[L1_Q_BUFCNT / 2U][L1_Q_BUF_BYTES];
        uint8_t pSlots[L1_P_BUFCNT / 2U][L1_P_BUF_BYTES];
    };
    static_assert(sizeof(L1BankLayout) <= L1_HALF_BYTES, "L1 bank must be <= 256KB");
    static constexpr uint32_t L1_P_HALF_OFFSET = static_cast<uint32_t>(offsetof(L1BankLayout, pSlots));
    static_assert(L1_P_BUFCNT % 2U == 0U, "Vec L1 P slots must be even");
    static __aicore__ inline uint32_t L1POffset(uint32_t slot)
    {
        return (slot / (L1_P_BUFCNT / 2U)) * L1_HALF_BYTES + L1_P_HALF_OFFSET +
               (slot % (L1_P_BUFCNT / 2U)) * L1_P_BUF_BYTES;
    }
    LocalTensor<uint8_t> l1PBuffers_;

    // UB：score 缓冲 2 槽（DB），Cube 的 fixpipe 按 s1 分别写入对应槽
    static constexpr uint32_t UB_SCORE_BUFCNT = 2U;
    static constexpr uint32_t UB_SCORE_BUF_BYTES = HALF_M * (s2BaseSize + 2U * DN_SCORE_GAP_COLS) * sizeof(T);
    LocalTensor<uint8_t> ubScoreBuffers_;

    // UB：O_BLOCK 缓冲 2 槽（DB，[dV][64] FP32，DN 累加布局 acc[d*64+m]）
    static constexpr uint32_t UB_OBLOCK_BUFCNT = 2U;
    static constexpr uint32_t UB_OBLOCK_BUF_BYTES = HALF_M * dVBaseSize * sizeof(T);
    LocalTensor<uint8_t> ubOBlockBuffers_;

    // UB：O_STATE 单槽，保存整个 Q block 两个 s1 的 DN 结果，每个 s1 64 行
    // 总大小 = mBaseSize(128) * dVBaseSize * sizeof(T)
    static constexpr uint32_t UB_O_STATE_BUF_BYTES = mBaseSize * dVBaseSize * sizeof(T);
    static_assert(dVBaseSize >= dTransCT, "template DV must cover align16(originalDV) rows");
    LocalTensor<T> ubOState_;

    // UB：P_UB 缓冲 2 槽（DB，按 s1 使用），布局 32 列一组、组内 8 个 544B fractal
    static constexpr uint32_t UB_P_UB_BUFCNT = 2U;
    // P: [half][mFrac][half+1][16]；半区之间 1 列 pad，8-block store stride = half+1
    static constexpr uint32_t UB_P_UB_BUF_BYTES = 8U * (s2BaseSize / 2U + 1U) * 16U * sizeof(INPUT_T);
    static_assert(UB_P_UB_BUF_BYTES >= HALF_M * dTemplateAlign64 * sizeof(T),
                  "P_UB slot must hold the FD fp32 workspace tile");
    LocalTensor<uint8_t> ubPUbBuffers_;

    // UB：sum/max/exp 按 Q block 分配（每槽 mBaseSize=128，两个 s1 各占 64 行）。
    // PRELOAD_N 延迟下 Vec1(task n) 与 Vec2(task n-PRELOAD_N) 同 step 执行，
    // 缓冲槽数必须 > PRELOAD_N，否则 Vec1(n) 会覆盖 Vec2(n-PRELOAD_N) 仍在使用的槽。
    static constexpr uint32_t UB_SOFTMAX_BUFCNT = static_cast<uint32_t>(FA_T::PRELOAD_N) + 1U;
    static constexpr uint32_t UB_SOFTMAX_SUM_BUFCNT = UB_SOFTMAX_BUFCNT;
    static constexpr uint32_t UB_SOFTMAX_SUM_BUF_BYTES =
        AttentionCommon::Align(mBaseSize * static_cast<uint32_t>(sizeof(T)), 256U);
    LocalTensor<T> softmaxSumBuf_;
    static constexpr uint32_t UB_SOFTMAX_MAX_BUFCNT = UB_SOFTMAX_BUFCNT;
    static constexpr uint32_t UB_SOFTMAX_MAX_BUF_BYTES =
        AttentionCommon::Align(mBaseSize * static_cast<uint32_t>(sizeof(T)), 256U);
    LocalTensor<T> softmaxMaxBuf_;
    static constexpr uint32_t UB_SOFTMAX_EXP_BUFCNT = UB_SOFTMAX_BUFCNT;
    static constexpr uint32_t UB_SOFTMAX_EXP_BUF_BYTES =
        AttentionCommon::Align(mBaseSize * static_cast<uint32_t>(sizeof(T)), 256U);
    LocalTensor<T> softmaxExpBuf_;

    // UB：非 FD 输出 O_OUT（行距 dTransCT+16）
    static constexpr uint32_t UB_O_OUT_BUF_BYTES = HALF_M * (dTransCT + 16U) * sizeof(OUTPUT_T);
    LocalTensor<uint8_t> ubOOut_;

    // UB：LSE / FD sum-max 输出
    static constexpr uint32_t UB_LSE_OUT_BUFCNT = 2U;
    static constexpr uint32_t UB_LSE_OUT_BUF_BYTES = HALF_M * 8U * static_cast<uint32_t>(sizeof(float));
    LocalTensor<uint8_t> ubLseOutBuffers_;
    uint32_t lseOutUbBufId_ = 0U;

    // FD 业务区在 UB 中的起始字节偏移（score + O_BLOCK 之后），供 kernel 传给 FD block 的 InitBuffers
    static __aicore__ inline constexpr uint32_t GetFdBaseOffset()
    {
        return UB_SCORE_BUFCNT * UB_SCORE_BUF_BYTES + UB_OBLOCK_BUFCNT * UB_OBLOCK_BUF_BYTES;
    }

    using ConstInfoX = ConstInfo_t;
    const ConstInfoX& constInfo_;

    using SEQLEN_T = uint32_t;
    SeqLensTool<LAYOUT_T, SEQLEN_T>& qSeqLensTool_;
    SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool_;

    // GM
    static constexpr GmFormat OUT_FORMAT = GetAttentionOutGmFormat<LAYOUT_OUT>();
    using FaGmTensorOut = FaGmTensor<OUTPUT_T, OUT_FORMAT, SEQLEN_T, IS_TND<LAYOUT_OUT>()>;
    FaGmTensorOut outGmTensor_;
    CopyAttenOutUbToGm<OUTPUT_T, OUT_FORMAT, UbFormat::S1_ONLY> copyAttenOutUbToGm_;
    GlobalTensor<OUTPUT_T> attentionOutGm_;
    static constexpr GmFormat LSE_FORMAT = IS_TND<LAYOUT_T>() ? GmFormat::LSE_N2GT : GmFormat::LSE_BN2GS1;
    FaGmTensor<float, LSE_FORMAT, SEQLEN_T, IS_TND<LAYOUT_T>()> lseGmTensor_;
    GlobalTensor<uint8_t> attenMaskGmInt_;
    GlobalTensor<float> accumOutGm_;
    GlobalTensor<float> softmaxFDSumGm_;
    GlobalTensor<float> softmaxFDMaxGm_;
    GlobalTensor<float> sinkGm_;

    T negativeFloatScalar_;

    // ==================== Functions ======================
    __aicore__ inline FANoQuantGqaBlockVecDnUnmergedNew(ConstInfoX& constInfo,
                                                        SeqLensTool<LAYOUT_T, SEQLEN_T>& qSeqLensTool,
                                                        SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool)
        : constInfo_(constInfo),
          qSeqLensTool_(qSeqLensTool),
          kvSeqLensTool_(kvSeqLensTool){};

    __aicore__ inline void InitBlock(__gm__ uint8_t* attenMask, __gm__ uint8_t* learnableSink,
                                     __gm__ uint8_t* softmaxLse, __gm__ uint8_t* attentionOut,
                                     __gm__ uint8_t* workspace)
    {
        uint32_t tmp1 = NEGATIVE_MIN_VALUE_FP32;
        this->negativeFloatScalar_ = *((T*)&tmp1);

        this->attentionOutGm_.SetGlobalBuffer((__gm__ OUTPUT_T*)attentionOut);
        InitAttenOutBuffer(constInfo_.bSize, constInfo_.n2Size, constInfo_.gSize, constInfo_.s1Size, constInfo_.dSizeV,
                           outGmTensor_, attentionOut);

        if (constInfo_.isSoftmaxLseEnable) {
            InitLseBuffer(softmaxLse);
        }

        if constexpr (HAS_MASK) {
            attenMaskGmInt_.SetGlobalBuffer((__gm__ uint8_t*)attenMask);
        }

        if (constInfo_.learnableSinkFlag) {
            sinkGm_.SetGlobalBuffer((__gm__ float*)learnableSink);
        }

        if (constInfo_.enableFlashDecode) {
            accumOutGm_.SetGlobalBuffer((__gm__ float*)workspace);
            softmaxFDSumGm_.SetGlobalBuffer((__gm__ float*)workspace + constInfo_.accumOutSize);
            softmaxFDMaxGm_.SetGlobalBuffer((__gm__ float*)workspace + constInfo_.accumOutSize +
                                            constInfo_.logSumExpSize);
        }
    }

    __aicore__ inline void InitBuffers()
    {
        /*--------------------------------------------L1--------------------------------------------*/
        // P 6 槽，每槽 64 x S2base；槽号 = (loop*S1_SUBBLOCK_NUM+s1)%6；双半区布局与 Cube 的 P 槽一致
        l1PBuffers_ = LocalTensor<uint8_t>(TPosition::A1, 0U, L1_HALF_BYTES + sizeof(L1BankLayout));

        /*--------------------------------------------UB--------------------------------------------*/
        struct UbLayout {
            uint8_t scoreBuffers[UB_SCORE_BUFCNT][UB_SCORE_BUF_BYTES];    // CV通信：MM1 score
            uint8_t oBlockBuffers[UB_OBLOCK_BUFCNT][UB_OBLOCK_BUF_BYTES]; // CV通信：MM2 O_BLOCK
            uint8_t oState[UB_O_STATE_BUF_BYTES];                         // O_BLOCK -> O_STATE 暂存
            uint8_t pUbBuffers[UB_P_UB_BUFCNT][UB_P_UB_BUF_BYTES];        // softmax P（VF 输出/MTE3 搬入 L1）
            uint8_t softmaxSumBuf_[UB_SOFTMAX_SUM_BUFCNT][UB_SOFTMAX_SUM_BUF_BYTES];
            uint8_t softmaxMaxBuf_[UB_SOFTMAX_MAX_BUFCNT][UB_SOFTMAX_MAX_BUF_BYTES];
            uint8_t softmaxExpBuf_[UB_SOFTMAX_EXP_BUFCNT][UB_SOFTMAX_EXP_BUF_BYTES];
            uint8_t oOut[UB_O_OUT_BUF_BYTES];                               // 非 FD 输出（转置+Cast）
            uint8_t lseOutBuffers[UB_LSE_OUT_BUFCNT][UB_LSE_OUT_BUF_BYTES]; // LSE / FD sum-max 输出
        };
        static_assert(sizeof(UbLayout) <= 376U * 1024U, "UB buffer too large");
        ubScoreBuffers_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, scoreBuffers),
                                               SIZE_OF_MEMBER(UbLayout, scoreBuffers));
        ubOBlockBuffers_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, oBlockBuffers),
                                                SIZE_OF_MEMBER(UbLayout, oBlockBuffers));
        ubOState_ =
            LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, oState), SIZE_OF_MEMBER(UbLayout, oState))
                .template ReinterpretCast<T>();
        ubPUbBuffers_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, pUbBuffers),
                                             SIZE_OF_MEMBER(UbLayout, pUbBuffers));
        softmaxSumBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, softmaxSumBuf_),
                                              SIZE_OF_MEMBER(UbLayout, softmaxSumBuf_))
                             .template ReinterpretCast<T>();
        softmaxMaxBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, softmaxMaxBuf_),
                                              SIZE_OF_MEMBER(UbLayout, softmaxMaxBuf_))
                             .template ReinterpretCast<T>();
        softmaxExpBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, softmaxExpBuf_),
                                              SIZE_OF_MEMBER(UbLayout, softmaxExpBuf_))
                             .template ReinterpretCast<T>();
        ubOOut_ =
            LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, oOut), SIZE_OF_MEMBER(UbLayout, oOut));
        ubLseOutBuffers_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, lseOutBuffers),
                                                SIZE_OF_MEMBER(UbLayout, lseOutBuffers));
    }

    __aicore__ inline void InitCrossCoreSync()
    {
        // 启动时由消费者发放空槽许可：score 每个 buffer 槽一个 free（0/1），O 每个 buffer 槽一个（2/3）。
        // P L1 的消费者是 AIC，P free 4..9 由 Cube 的 InitCrossCoreSync 发放。
        for (uint32_t bufId = 0U; bufId < UB_SCORE_BUFCNT; ++bufId) {
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(CC_SCORE_0 + bufId);
        }
        for (uint32_t bufId = 0U; bufId < UB_OBLOCK_BUFCNT; ++bufId) {
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(CC_O_0 + bufId);
        }
    }

    __aicore__ inline void UnInitCrossCoreSync()
    {
        // P free 的初始 token 由 Cube 发放，Vec1 是 free 的等待方，结束时由 Vec 排空。
        for (uint32_t pBufId = 0U; pBufId < L1_P_BUFCNT; ++pBufId) {
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(CC_L1P_0 + pBufId);
        }
    }

    __aicore__ inline void AllocEventID() {}

    __aicore__ inline void FreeEventID() {}

    // s1 半区有效行数（<= HALF_M）
    static __aicore__ inline uint32_t GetS1Rows(const RunInfo& runInfo, uint32_t s1)
    {
        const uint32_t rowBegin = s1 * HALF_M;
        if (runInfo.actMSize <= rowBegin) {
            return 0U;
        }
        return AttentionCommon::Min(runInfo.actMSize - rowBegin, HALF_M);
    }

    static __aicore__ inline uint32_t GetStatSlot(const RunInfo& runInfo, uint32_t s1)
    {
        return runInfo.mloop % UB_SOFTMAX_SUM_BUFCNT;
    }

    // expMax(alpha) 跨 task 存活：Vec1(task n) 与 Vec2(task n-PRELOAD_N) 同 step 执行，
    // 必须按 task 轮转且槽数 > PRELOAD_N，不能与 sum/max 共用 mloop 槽。
    static __aicore__ inline uint32_t GetExpSlot(const RunInfo& runInfo, uint32_t s1)
    {
        return runInfo.loop % UB_SOFTMAX_EXP_BUFCNT;
    }

    static __aicore__ inline uint32_t GetPL1BufId(const RunInfo& runInfo, uint32_t s1)
    {
        return (runInfo.loop * S1_SUBBLOCK_NUM + s1) % L1_P_BUFCNT;
    }

    __aicore__ inline void ResetSoftmaxBuffer(uint32_t slotIdx, uint32_t s1, const RunInfo& runInfo)
    {
        if (unlikely(runInfo.actMSize == 0U)) {
            return;
        }
        constexpr uint32_t softmaxSlotElementCount = UB_SOFTMAX_SUM_BUF_BYTES / sizeof(T);
        LocalTensor<T> sumUb = softmaxSumBuf_[slotIdx * softmaxSlotElementCount + s1 * HALF_M];
        LocalTensor<T> maxUb = softmaxMaxBuf_[slotIdx * softmaxSlotElementCount + s1 * HALF_M];
        constexpr uint32_t softmaxBufElementCount = HALF_M;
        T sumInitValue = static_cast<T>(0);
        T maxInitValue = static_cast<T>(-std::numeric_limits<float>::infinity());
        if (constInfo_.learnableSinkFlag && runInfo.isFirstFdBlock) {
            // S1-only: 本 M 块属单一 head(n2Idx, gIdx), sink 为单值标量广播
            // (sum=1, max=sink, 虚拟 sink token value=0)
            sumInitValue = static_cast<T>(1);
            maxInitValue = sinkGm_.GetValue(runInfo.n2Idx * constInfo_.gSize + runInfo.gIdx);
        }
        FaVectorApi::ResetSoftmaxBuffer<T, softmaxBufElementCount>(sumUb, maxUb, sumInitValue, maxInitValue);
    }

    __aicore__ inline void ProcessVec1(RunInfo& runInfo)
    {
        // task 内固定 s1=0/1 两个 64 行半区
        ProcessVec1S1(runInfo, 0U);
        ProcessVec1S1(runInfo, 1U);
    }

    __aicore__ inline void ProcessVec1S1(RunInfo& runInfo, uint32_t s1)
    {
        const uint32_t pL1BufId = GetPL1BufId(runInfo, s1);
        const uint32_t pSyncId = CC_L1P_0 + pL1BufId;
        const uint32_t scoreSyncId = CC_SCORE_0 + s1;
        const uint32_t statSlot = GetStatSlot(runInfo, s1);

        const uint32_t expSlot = GetExpSlot(runInfo, s1);
        LocalTensor<T> sumUb = softmaxSumBuf_[statSlot * (UB_SOFTMAX_SUM_BUF_BYTES / sizeof(T)) + s1 * HALF_M];
        LocalTensor<T> maxUb = softmaxMaxBuf_[statSlot * (UB_SOFTMAX_MAX_BUF_BYTES / sizeof(T)) + s1 * HALF_M];
        LocalTensor<T> expUb = softmaxExpBuf_[expSlot * (UB_SOFTMAX_EXP_BUF_BYTES / sizeof(T)) + s1 * HALF_M];

        if (unlikely(runInfo.isFirstS2Loop)) {
            // 本 Q block 的首个有效 S2 分片：重置该 (Q block, s1) 的 running sum/max
            ResetSoftmaxBuffer(statSlot, s1, runInfo);
        }

        // 每个 s1 只等一次：P L1 空槽 + score ready
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(pSyncId);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(scoreSyncId);

        if (unlikely(GetS1Rows(runInfo, s1) == 0U)) {
            // 空半区：只做一次 ready/free 交换，保证 Cube 的 score/P/O token 计数平衡
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(scoreSyncId);
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(pSyncId);
            return;
        }

        LocalTensor<T> scoreUb = ubScoreBuffers_[s1 * UB_SCORE_BUF_BYTES].template ReinterpretCast<T>();
        LocalTensor<INPUT_T> pUb = ubPUbBuffers_[s1 * UB_P_UB_BUF_BYTES].template ReinterpretCast<INPUT_T>();

        const uint32_t actS2 = runInfo.actSingleLoopS2Size;

        // 每个 s1 只做一次 VF：M=HALF_M=64，列数=整个 actS2（不分块，无 alpha 重缩放）
        Mutex::Lock<PIPE_V>(UB_OUT_VEC1_RES_EVENT0 + s1);
        if constexpr (HAS_MASK) {
            const int64_t firstQ = static_cast<int64_t>(runInfo.s1Idx) + static_cast<int64_t>(s1) * HALF_M;
            const int64_t maskLine = runInfo.nextTokensLeftUp + firstQ - static_cast<int64_t>(runInfo.s2Idx);
            const bool needMask = (static_cast<int64_t>(runInfo.s2Idx) + static_cast<int64_t>(actS2)) >
                                  (firstQ + runInfo.nextTokensLeftUp);
            if (needMask) {
                ProcessVec1VfDnLine<T, INPUT_T, true, static_cast<uint16_t>(s2BaseSize)>(
                    pUb, sumUb, maxUb, scoreUb, expUb, HALF_M, actS2, static_cast<T>(constInfo_.scaleValue),
                    negativeFloatScalar_, maskLine);
            } else {
                ProcessVec1VfDnLine<T, INPUT_T, false, static_cast<uint16_t>(s2BaseSize)>(
                    pUb, sumUb, maxUb, scoreUb, expUb, HALF_M, actS2, static_cast<T>(constInfo_.scaleValue),
                    negativeFloatScalar_, maskLine);
            }
        } else {
            ProcessVec1VfDnLine<T, INPUT_T, false, static_cast<uint16_t>(s2BaseSize)>(
                pUb, sumUb, maxUb, scoreUb, expUb, HALF_M, actS2, static_cast<T>(constInfo_.scaleValue),
                negativeFloatScalar_, 0);
        }
        Mutex::Unlock<PIPE_V>(UB_OUT_VEC1_RES_EVENT0 + s1);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(scoreSyncId); // 本 s1 的 score 已读完

        // 整个 P（64 x actS2）按满列布局搬到 P L1 槽
        LocalTensor<INPUT_T> pL1Tensor = l1PBuffers_[L1POffset(pL1BufId)].template ReinterpretCast<INPUT_T>();
        Mutex::Lock<PIPE_MTE3>(UB_OUT_VEC1_RES_EVENT0 + s1);
        CopyPUbToL1(pL1Tensor, pUb, runInfo.actSingleLoopS2SizeAlign, actS2);
        Mutex::Unlock<PIPE_MTE3>(UB_OUT_VEC1_RES_EVENT0 + s1);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(pSyncId); // 本 s1 的 P 已就绪

        if (likely(runInfo.isLastS2Loop)) {
            SoftmaxDataCopyOut(runInfo, s1, sumUb, maxUb);
        }
    }

    // P_UB([half][mFrac][half+1][16]) -> P L1(NZ, 标准列序)
    //   半区之间 1 列 pad；每个 mFrac 两条 DataCopy（half0/half1），src/dst 均连续。
    __aicore__ inline void CopyPUbToL1(const LocalTensor<INPUT_T>& pL1Tensor, const LocalTensor<INPUT_T>& pUbTensor,
                                       uint32_t actS2Align, uint32_t actS2)
    {
        // P_UB([2][mFrac][half+1][16]) -> P L1(NZ, 标准列序)：上下半区（part0/part1）各一条指令，
        // 每条一次搬 4 个 mFrac；part1 的 padding 在 stage 里已为 0。
        const uint32_t halfCols = s2BaseSize / 2U;
        const uint32_t pStride = halfCols + 1U;
        const uint32_t r0 = ((actS2 + 31U) >> 5) << 4; // 16*ceil(actS2/32)，与 cube 切点一致
        const uint32_t r1 = (actS2 > halfCols) ? (actS2Align - r0) : r0;
        // P L1 目的 stride 恒定为 s2BaseSize（与尾块无关），S1 方向每个 mFrac 占 16*s2BaseSize。
        const uint32_t pDstStride = s2BaseSize;
        DataCopy(pL1Tensor[0], pUbTensor[0],
                 {static_cast<uint16_t>(4U), static_cast<uint16_t>(r0), static_cast<uint16_t>(pStride - r0),
                  static_cast<uint16_t>(pDstStride - r0)});
        DataCopy(pL1Tensor[r0 * 16U], pUbTensor[4U * pStride * 16U],
                 {static_cast<uint16_t>(4U), static_cast<uint16_t>(r1), static_cast<uint16_t>(pStride - r1),
                  static_cast<uint16_t>(pDstStride - r1)});
    }

    __aicore__ inline void ProcessVec2(RunInfo& runInfo)
    {
        // 每个 (task, s1) 消费一次 O_BLOCK（ready ID 2/3）：首 base 直接搬入 O_STATE，
        // 后续 base 用 expMax 累加；只有本核 S2 范围最后一个 base 才归一/转置/写出。
        ProcessVec2S1(runInfo, 0U);
        ProcessVec2S1(runInfo, 1U);
    }

    __aicore__ inline void ProcessVec2S1(RunInfo& runInfo, uint32_t s1)
    {
        const uint32_t oSyncId = CC_O_0 + s1;
        const uint32_t rows = GetS1Rows(runInfo, s1);
        const uint32_t statSlot = GetStatSlot(runInfo, s1);
        const uint32_t expSlot = GetExpSlot(runInfo, s1);
        LocalTensor<T> sumUb = softmaxSumBuf_[statSlot * (UB_SOFTMAX_SUM_BUF_BYTES / sizeof(T)) + s1 * HALF_M];
        LocalTensor<T> maxUb = softmaxMaxBuf_[statSlot * (UB_SOFTMAX_MAX_BUF_BYTES / sizeof(T)) + s1 * HALF_M];
        LocalTensor<T> expUb = softmaxExpBuf_[expSlot * (UB_SOFTMAX_EXP_BUF_BYTES / sizeof(T)) + s1 * HALF_M];

        const uint32_t dSizeV = static_cast<uint32_t>(constInfo_.dSizeV);
        const uint32_t dTrans = (dSizeV + 15U) & ~15U;
        const uint16_t groups = static_cast<uint16_t>(dTrans >> 4);
        const bool isFdOut = (constInfo_.enableFlashDecode && runInfo.isS2SplitCore);

        LocalTensor<T> oStateUb = ubOState_[s1 * HALF_M * dVBaseSize];

        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(oSyncId);
        {
            Mutex::Lock<PIPE_V>(UB_OUT_O_STATE_EVENT0);
            LocalTensor<T> oBlockUb = ubOBlockBuffers_[s1 * UB_OBLOCK_BUF_BYTES].template ReinterpretCast<T>();
            if (unlikely(rows == 0U)) {
                // 空半区不读写 O_STATE，只归还 O token
            } else if (unlikely(runInfo.isFirstS2Loop)) {
                // 本 Q block 的首个 S2 base：O_BLOCK 即累加初值
                DataCopy(oStateUb, oBlockUb, dTrans * HALF_M);
            } else {
                // 后续 S2 base：O_STATE = O_STATE * expMax + O_BLOCK（expMax 来自 Vec1 的 VF）
                FlashUpdateDn(oStateUb, oBlockUb, expUb, rows, static_cast<uint16_t>(dTrans));
            }
            Mutex::Unlock<PIPE_V>(UB_OUT_O_STATE_EVENT0);
        }
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(oSyncId); // O_BLOCK 已消费，槽可复用

        if (unlikely(rows == 0U) || unlikely(!runInfo.isLastS2Loop)) {
            return;
        }
        if (isFdOut) {
            // FD：FP32 转置/归一复用本 s1 的 P_UB，写 accumOutGm_
            LocalTensor<float> fdOutUb = ubPUbBuffers_[s1 * UB_P_UB_BUF_BYTES].template ReinterpretCast<float>();
            Mutex::Lock<PIPE_V>(UB_OUT_VEC1_RES_EVENT0 + s1);
            FlashOutputDnWorkspace(fdOutUb, oStateUb, sumUb, static_cast<uint16_t>(rows), static_cast<uint16_t>(dSizeV),
                                   static_cast<uint16_t>(dTemplateAlign64));
            Mutex::Unlock<PIPE_V>(UB_OUT_VEC1_RES_EVENT0 + s1);
            Mutex::Lock<PIPE_MTE3>(UB_OUT_VEC1_RES_EVENT0 + s1);
            Bmm2ResForFDCopyOut(runInfo, s1, fdOutUb, rows);
            Mutex::Unlock<PIPE_MTE3>(UB_OUT_VEC1_RES_EVENT0 + s1);
        } else {
            LocalTensor<OUTPUT_T> outNd = ubOOut_.template ReinterpretCast<OUTPUT_T>();
            const uint16_t needInvalid = CalcNeedInvalid(runInfo, s1, rows);
            Mutex::Lock<PIPE_V>(UB_OUT_VEC2_RES_EVENT0);
            FlashUpdateDnLastTrans<OUTPUT_T, HAS_MASK>(outNd, oStateUb, sumUb, maxUb, rows, needInvalid, groups,
                                                       negativeFloatScalar_);
            Mutex::Unlock<PIPE_V>(UB_OUT_VEC2_RES_EVENT0);
            Mutex::Lock<PIPE_MTE3>(UB_OUT_VEC2_RES_EVENT0);
            Bmm2DataCopyOutTrans(runInfo, outNd, s1, rows);
            Mutex::Unlock<PIPE_MTE3>(UB_OUT_VEC2_RES_EVENT0);
        }
    }

    __aicore__ inline uint16_t CalcNeedInvalid(const RunInfo& runInfo, uint32_t s1, uint32_t rows)
    {
        uint16_t needInvalid = 0U;
        if constexpr (HAS_MASK) {
            // 与 ND 相同的 coarse 判定：整块至少一行不可见时才做逐 lane 清零
            const int64_t firstRow = static_cast<int64_t>(runInfo.s1Idx) + static_cast<int64_t>(s1) * HALF_M;
            const int64_t lastRow = firstRow + static_cast<int64_t>(rows) - 1;
            if (firstRow + runInfo.nextTokensLeftUp < 0 ||
                lastRow - runInfo.preTokensLeftUp >= static_cast<int64_t>(runInfo.actS2Size)) {
                needInvalid = 1U;
            }
        }
        return needInvalid;
    }

    __aicore__ inline void Bmm2DataCopyOutTrans(const RunInfo& runInfo, LocalTensor<OUTPUT_T>& attenOutUb, uint32_t s1,
                                                uint32_t rows)
    {
        // 转置输出行距 = dTransCT + 16（每行多 1 个 32B pad 块）
        FaUbTensor<OUTPUT_T, rowPad> ubTensor{.tensor = attenOutUb, .rowCount = rows, .colCount = dTransCT + 16U};
        GmCoordS1Only gmCoord{.bIdx = runInfo.bIdx,
                              .n2Idx = runInfo.n2Idx,
                              .gIdx = runInfo.gIdx,
                              .s1Idx = runInfo.s1Idx + s1 * HALF_M,
                              .dIdx = 0,
                              .s1DealSize = rows,
                              .dDealSize = static_cast<uint32_t>(constInfo_.dSizeV)};
        copyAttenOutUbToGm_(outGmTensor_, ubTensor, gmCoord);
    }

    __aicore__ inline void Bmm2ResForFDCopyOut(const RunInfo& runInfo, uint32_t s1, LocalTensor<T>& ubVec2Res,
                                               uint32_t mDealSize)
    {
        int64_t dSizeAligned64 = static_cast<int64_t>(dTemplateAlign64);
        uint64_t gmOffset = static_cast<uint64_t>(runInfo.faTmpOutWsPos) * mBaseSize * constInfo_.dSizeV +
                            static_cast<uint64_t>(s1 * HALF_M) * constInfo_.dSizeV;

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = mDealSize;
        dataCopyParams.blockLen = constInfo_.dSizeV * sizeof(T);
        dataCopyParams.srcStride = (dSizeAligned64 - constInfo_.dSizeV) / (BaseApi::FA_BYTE_BLOCK / sizeof(T));
        dataCopyParams.dstStride = 0;

        DataCopyPad(accumOutGm_[gmOffset], ubVec2Res, dataCopyParams);
    }

    __aicore__ inline void SoftmaxDataCopyOut(const RunInfo& runInfo, uint32_t s1, LocalTensor<float>& sumUb,
                                              LocalTensor<float>& maxUb)
    {
        if (constInfo_.enableFlashDecode) {
            if (runInfo.isS2SplitCore) {
                ComputeLogSumExpAndCopyToGm(runInfo, s1, sumUb, maxUb);
            } else if (constInfo_.isSoftmaxLseEnable) {
                SoftmaxLseCopyOut(runInfo, s1, sumUb, maxUb);
            }
        } else if (constInfo_.isSoftmaxLseEnable) {
            SoftmaxLseCopyOut(runInfo, s1, sumUb, maxUb);
        }
    }

    __aicore__ inline void SoftmaxLseCopyOut(const RunInfo& runInfo, uint32_t s1, LocalTensor<float>& softmaxSumTmp,
                                             LocalTensor<float>& softmaxMaxTmp)
    {
        const uint32_t rows = GetS1Rows(runInfo, s1);
        if (unlikely(rows == 0U)) {
            return;
        }

        Mutex::Lock<PIPE_V>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        LocalTensor<float> lseUb =
            ubLseOutBuffers_[lseOutUbBufId_ * UB_LSE_OUT_BUF_BYTES].template ReinterpretCast<float>();
        ComputeLseOutputVF(lseUb, softmaxSumTmp, softmaxMaxTmp, rows);
        Mutex::Unlock<PIPE_V>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        Mutex::Lock<PIPE_MTE3>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);

        GmCoordS1Only coord{.bIdx = runInfo.bIdx,
                            .n2Idx = runInfo.n2Idx,
                            .gIdx = runInfo.gIdx,
                            .s1Idx = runInfo.s1Idx + s1 * HALF_M,
                            .s1DealSize = rows};
        CopyLseOutUbToGm<float, LSE_FORMAT, UbFormat::S1_ONLY> copyLse;
        copyLse(lseGmTensor_, lseUb, coord);
        Mutex::Unlock<PIPE_MTE3>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        lseOutUbBufId_ = (lseOutUbBufId_ + 1U) % UB_LSE_OUT_BUFCNT;
    }

    __aicore__ inline void BroadCastAndCopyOut(LocalTensor<float>& sumUb, LocalTensor<float>& maxUb, int64_t gmOffset,
                                               int64_t calculateSize, uint32_t rows)
    {
        LocalTensor<float> sumBrdcstBuf =
            ubLseOutBuffers_[lseOutUbBufId_ * UB_LSE_OUT_BUF_BYTES].template ReinterpretCast<float>();
        Mutex::Lock<PIPE_V>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        FaVectorApi::BroadcastMaxSum(sumBrdcstBuf, sumUb, rows);
        Mutex::Unlock<PIPE_V>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        Mutex::Lock<PIPE_MTE3>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        DataCopy(softmaxFDSumGm_[gmOffset], sumBrdcstBuf, calculateSize);
        Mutex::Unlock<PIPE_MTE3>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        lseOutUbBufId_ = (lseOutUbBufId_ + 1U) % UB_LSE_OUT_BUFCNT;

        LocalTensor<float> maxBrdcstBuf =
            ubLseOutBuffers_[lseOutUbBufId_ * UB_LSE_OUT_BUF_BYTES].template ReinterpretCast<float>();
        Mutex::Lock<PIPE_V>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        FaVectorApi::BroadcastMaxSum(maxBrdcstBuf, maxUb, rows);
        Mutex::Unlock<PIPE_V>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        Mutex::Lock<PIPE_MTE3>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        DataCopy(softmaxFDMaxGm_[gmOffset], maxBrdcstBuf, calculateSize);
        Mutex::Unlock<PIPE_MTE3>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        lseOutUbBufId_ = (lseOutUbBufId_ + 1U) % UB_LSE_OUT_BUFCNT;
    }

    __aicore__ inline void ComputeLogSumExpAndCopyToGm(const RunInfo& runInfo, uint32_t s1, LocalTensor<float>& sumUb,
                                                       LocalTensor<float>& maxUb)
    {
        const uint32_t rows = GetS1Rows(runInfo, s1);
        if (unlikely(rows == 0U)) {
            return;
        }
        int64_t calculateSize = static_cast<int64_t>(rows) * fp32BaseSize;
        int64_t gmOffset = static_cast<int64_t>(runInfo.faTmpOutWsPos) * mBaseSize * fp32BaseSize +
                           static_cast<int64_t>(s1 * HALF_M) * fp32BaseSize;
        BroadCastAndCopyOut(sumUb, maxUb, gmOffset, calculateSize, rows);
    }

    __aicore__ inline void ClearOutput()
    {
        if (constInfo_.needInitOutput) {
            uint32_t vecCoreNum = CV_RATIO * constInfo_.coreNum;
            uint64_t tSize = constInfo_.bSize * constInfo_.s1Size;
            if constexpr (LAYOUT_T == FA_LAYOUT::TND) {
                tSize = qSeqLensTool_.cuSeqLensParser.GetTSize();
            }
            uint64_t attenOutTotalSize = tSize * constInfo_.n2Size * constInfo_.gSize * constInfo_.dSizeV;

            static constexpr uint32_t INIT_BUF_BYTES = 32U * 1024U;
            static constexpr OUTPUT_T ATTEN_OUT_INIT_VAL = 0;
            static constexpr uint32_t ATTEN_OUT_POP_BUF_START_ADDR = 0;
            static constexpr uint32_t ATTEN_OUT_POP_BUF_ELE_SIZE = INIT_BUF_BYTES / sizeof(OUTPUT_T);
            AttentionCommon::InitOutput<OUTPUT_T, EVENT_ID0, ATTEN_OUT_POP_BUF_START_ADDR, ATTEN_OUT_POP_BUF_ELE_SIZE,
                                        true>(attentionOutGm_, attenOutTotalSize, vecCoreNum, ATTEN_OUT_INIT_VAL);

            if (constInfo_.isSoftmaxLseEnable) {
                uint64_t lseTotalSize = tSize * constInfo_.n2Size * constInfo_.gSize;

                static constexpr float LSE_INIT_VAL = 3e+99;
                static constexpr uint32_t LSE_POP_BUF_START_ADDR = INIT_BUF_BYTES;
                static constexpr uint32_t LSE_POP_BUF_ELE_SIZE = INIT_BUF_BYTES / sizeof(float);
                if (unlikely(constInfo_.learnableSinkFlag)) {
                    uint64_t seqSize = LAYOUT_T == FA_LAYOUT::TND ? tSize : constInfo_.s1Size;
                    AttentionCommon::InitOutputPerHead<float, EVENT_ID1, LSE_POP_BUF_START_ADDR, LSE_POP_BUF_ELE_SIZE>(
                        lseGmTensor_.gmTensor, sinkGm_, lseTotalSize, seqSize, constInfo_.n2Size * constInfo_.gSize,
                        vecCoreNum);
                } else {
                    AttentionCommon::InitOutput<float, EVENT_ID1, LSE_POP_BUF_START_ADDR, LSE_POP_BUF_ELE_SIZE, true>(
                        lseGmTensor_.gmTensor, lseTotalSize, vecCoreNum, LSE_INIT_VAL);
                }
            }

            SyncAll();
        }
    }

    __aicore__ inline void InitLseBuffer(__gm__ uint8_t* softmaxLse)
    {
        lseGmTensor_.gmTensor.SetGlobalBuffer((__gm__ float*)softmaxLse);
        if constexpr (IS_TND<LAYOUT_T>()) {
            lseGmTensor_.offsetCalculator.Init(constInfo_.t1Size, constInfo_.n2Size, constInfo_.gSize,
                                               qSeqLensTool_.cuSeqLensParser);
        } else {
            lseGmTensor_.offsetCalculator.Init(constInfo_.bSize, constInfo_.n2Size, constInfo_.gSize, constInfo_.s1Size,
                                               qSeqLensTool_.seqUsedParser);
        }
    }

    __aicore__ inline void InitAttenOutBuffer(uint32_t batchSize, uint32_t n2Size, uint32_t gSize, uint32_t qSeqSize,
                                              uint32_t headDim, FaGmTensorOut& outGmTensor, __gm__ uint8_t* gm)
    {
        outGmTensor.gmTensor.SetGlobalBuffer((__gm__ OUTPUT_T*)gm);
        if constexpr (GmLayoutParams<OUT_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_BNGSD) {
            outGmTensor.offsetCalculator.Init(batchSize, n2Size, gSize, qSeqSize, headDim, qSeqLensTool_.seqUsedParser);
        } else {
            outGmTensor.offsetCalculator.Init(n2Size, gSize, headDim, qSeqLensTool_.cuSeqLensParser);
        }
    }
};

// AIC/AIV 分编译占位（Mix kernel 在 AIC 侧重编译时使用）
template <typename FA_T>
class FANoQuantGqaBlockVecDummyDnUnmergedNew {
public:
    static constexpr FA_LAYOUT LAYOUT_T = FA_T::qLayout;
    static constexpr FA_LAYOUT LAYOUT_KV = FA_T::kvLayout;
    using SEQLEN_T = uint32_t;
    using ConstInfoX = ConstInfo_t;

    __aicore__ inline FANoQuantGqaBlockVecDummyDnUnmergedNew(ConstInfoX& constInfo,
                                                             SeqLensTool<LAYOUT_T, SEQLEN_T>& qSeqLensTool,
                                                             SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool){};
};

} // namespace FlashAttnKernel
#endif // FLASH_ATTN_BLOCK_VEC_DN_UNMERGED_ARCH92_NEW_H_
