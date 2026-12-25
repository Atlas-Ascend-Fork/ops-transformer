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
 * \file flash_attn_block_vec_nd_arch92.h
 * \brief FANoQuantGqaBlockVecNd —— ND 路径专用 Vec Block 模板（独立类，无 base 基类）。
 */
#ifndef FLASH_ATTN_BLOCK_VEC_ND_ARCH92_H_
#define FLASH_ATTN_BLOCK_VEC_ND_ARCH92_H_

#include <cstddef>
#include <limits>
#include <type_traits>

#include "../utils/attenmask_m_gs1.h"
#include "../../../common/op_kernel/arch35/flash_attention_score_common_regbase_arch35.h"
#include "../../../common/op_kernel/arch35/vf/vf_mul_sel_softmaxflashv2_cast_nz.h"
#include "../../../common/op_kernel/arch35/vf/vf_flashupdate_new.h"
#include "../../../common/op_kernel/arch35/vf/vf_div_cast_arch35.h"
#include "../../../common/op_kernel/arch35/vf/vf_flash_decode_arch35.h"
#include "../../../common/op_kernel/const_def.h"
#include "../../../common/op_kernel/init_output.h"
#include "../../../common/op_kernel/memcopy/copy_ub_to_gm.h"
#include "../../../common/op_kernel/attn_sink_gs1.h"
#include "../../../common/op_kernel/arch_info.h"

using namespace AscendC;
using namespace FaVectorApi;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;
using namespace AttentionCommon;

namespace FlashAttnKernel {
using ArchInfo::CV_RATIO;

template <typename FA_T>
class FANoQuantGqaBlockVecNd {
public:
    using INPUT_T = typename FA_T::inputType;
    using OUTPUT_T = typename FA_T::outputType;
    static constexpr uint32_t singleM = static_cast<uint32_t>(FA_T::mBaseSize);
    static constexpr uint32_t baseM = FA_T::baseM;
    // Vec1/Vec2 以编译期 M_TILES 为循环上界，编译器可优化循环控制，降低scalar开销。
    // 多块时在循环内按 actMSize 判断尾块，确保与 Cube 处理的有效分片数一致。
    static constexpr uint32_t M_TILES = (singleM + baseM - 1U) / baseM;
    static constexpr uint32_t singleS2 = static_cast<uint32_t>(FA_T::s2BaseSize);
    static constexpr uint32_t singleDv = static_cast<uint32_t>(FA_T::dVBaseSize);
    static constexpr bool rowPad = (static_cast<uint32_t>(FA_T::originalDV) % 16 != 0);
    static constexpr FA_LAYOUT LAYOUT_T = FA_T::qLayout;
    static constexpr FA_LAYOUT LAYOUT_KV = FA_T::kvLayout;
    static constexpr FA_LAYOUT LAYOUT_OUT = FA_T::attnOutLayout;
    static constexpr bool PAGE_ATTENTION = FA_T::pageAttention;
    static constexpr bool HAS_MASK = FA_T::hasMask;

    // 一个 VReg 的位宽为 2048 bit（256 B），可容纳 64 个 FP32 元素。Softmax 每项统计量每行占一个 FP32，
    // VF 按整寄存器读写，因此行数向上对齐到 64 的倍数，避免尾组读写越过当前 UB 槽位。
    // 跨轮统计槽覆盖当前 Vector 子核负责的全部行，临时空间和单次初始化仅覆盖一个 baseM 分片。
    static constexpr uint32_t STAT_ROWS_REG_ALIGNED = (singleM / CV_RATIO + 63U) / 64U * 64U;
    static constexpr uint32_t BASE_ROWS_REG_ALIGNED = (baseM + 63U) / 64U * 64U;
    using T = float;
    static constexpr uint32_t dTemplateAlign64 = BaseApi::Align64Func((uint16_t)singleDv);

    // 核间同步模式
    static constexpr uint64_t CROSS_CORE_SYNC_MODE = 4;

    // 与 Cube block 共用核间 flagId 分区，P 槽就绪和释放双向复用同一编号。
    static constexpr uint32_t MM1_FLAG_BASE = 0U;
    static constexpr uint32_t MM2_FLAG_BASE = 2U;
    static constexpr uint32_t P_FLAG_BASE = 4U;

    static constexpr uint32_t CV_SLOTS = 3;

    // 核内同步ID
    // MTE3<->V, 输出buffer
    static constexpr uint32_t UB_OUT_VEC2_RES_EVENT0 = 0;
    static constexpr uint32_t UB_OUT_VEC1_RES_EVENT0 = 2;
    static constexpr uint32_t UB_OUT_VEC1_RES_EVENT1 = 3;
    static constexpr uint32_t UB_OUT_LSE_OUT_EVENT0 = 4;
    static constexpr uint32_t UB_OUT_LSE_OUT_EVENT1 = 5;
    // MTE2<->V, 输入buffer
    static constexpr uint32_t UB_IN_MASK_EVENT0 = 6;
    static constexpr uint32_t UB_IN_MASK_EVENT1 = 7;

    // L1
    static constexpr uint32_t L1_HALF_BYTES = 256U * 1024U;
    static constexpr uint32_t L1_TOTAL_BYTES = 2U * L1_HALF_BYTES;
    static constexpr uint32_t L1_SLOT_BYTES = 64U * 1024U;
    static constexpr uint32_t P_SLOT_BYTES = L1_SLOT_BYTES / 2U;

    // P 和 KV 的偶数槽放在 Bank 0，奇数槽放在 Bank 1。三槽配置保留 P3 的空间。
    struct L1BankLayout {
        uint8_t qSlot[L1_SLOT_BYTES];
        uint8_t pSlots[2][P_SLOT_BYTES];
        uint8_t kvSlots[2][L1_SLOT_BYTES];
    };
    static_assert(sizeof(L1BankLayout) == L1_HALF_BYTES, "Each ND L1 bank must occupy 256 KiB");

    static constexpr uint32_t L1_P_HALF_OFFSET = static_cast<uint32_t>(offsetof(L1BankLayout, pSlots));

    static __aicore__ inline constexpr uint32_t L1POffset(uint32_t slot)
    {
        return (slot % 2U) * L1_HALF_BYTES + L1_P_HALF_OFFSET + (slot / 2U) * P_SLOT_BYTES;
    }

    static constexpr uint32_t L1_P_BUFCNT = FA_T::L1_P_BUFCNT;
    LocalTensor<uint8_t> l1Buffers_;

    // UB
    static constexpr uint32_t UB_MM2_RES_BUFCNT = FA_T::UB_MM2_RES_BUFCNT;
    static constexpr uint32_t UB_MM2_RES_BUF_BYTES = baseM * singleDv * sizeof(T);
    LocalTensor<uint8_t> ubMm2ResBuffers_;

    static constexpr uint32_t UB_MM1_RES_BUFCNT = FA_T::UB_MM1_RES_BUFCNT;
    static constexpr uint32_t UB_MM1_RES_BUF_BYTES = baseM * singleS2 * sizeof(T);
    LocalTensor<uint8_t> ubMm1ResBuffers_;

    // MM2 槽数为 0 时，与 MM1 共用 UB 和核间同步 ID。
    static constexpr bool MM_RES_SEPARATE_BMM2 = (UB_MM2_RES_BUFCNT != 0U);
    static constexpr uint32_t MM2_FLAG_ID0 = MM_RES_SEPARATE_BMM2 ? MM2_FLAG_BASE : MM1_FLAG_BASE;
    static constexpr uint32_t UB_MM1_RES_OFFSET = UB_MM2_RES_BUFCNT * UB_MM2_RES_BUF_BYTES;
    static constexpr uint32_t UB_MM_RES_TOTAL_BYTES = UB_MM1_RES_OFFSET + UB_MM1_RES_BUFCNT * UB_MM1_RES_BUF_BYTES;

    // FD 业务区在 UB 中的起始字节偏移，供 kernel 传给 FD block 的 InitBuffers
    static __aicore__ inline constexpr uint32_t GetFdBaseOffset()
    {
        return UB_MM_RES_TOTAL_BYTES;
    }

    static constexpr uint32_t UB_MASK_BUFCNT = FA_T::UB_MASK_BUFCNT;
    static constexpr uint32_t UB_MASK_BUF_BYTES = baseM * singleS2;

    LocalTensor<uint8_t> ubMaskBuffers_;

    LocalTensor<T> ubVec2Res_; // 存放vec2阶段VEC的中间处理结果, 并且作为attn_out的输出buffer, 需配对的MTE3和V的同步ID

    static constexpr uint32_t UB_VEC1_RES_BUFCNT = FA_T::UB_VEC1_RES_BUFCNT;
    static constexpr uint32_t UB_VEC1_RES_BUF_BYTES = (baseM + 1U) * singleS2 * sizeof(INPUT_T);
    static constexpr uint32_t UB_VEC2_RES_BUFCNT = M_TILES;
    static constexpr uint32_t UB_VEC2_RES_BUF_BYTES = baseM * singleDv * sizeof(T);
    static constexpr uint32_t UB_SOFTMAX_TMP_BYTES = 2U * BASE_ROWS_REG_ALIGNED * sizeof(T);
    LocalTensor<uint8_t> ubVec1ResBuffers_;
    uint32_t vec1ResUbBufId_ = 0;

    // 当前任务与预取任务的统计量不能相互覆盖。
    static constexpr uint32_t UB_SOFTMAX_MAX_BUFCNT = FA_T::PRELOAD_N + 1U;
    static constexpr uint32_t UB_SOFTMAX_MAX_BUF_BYTES = STAT_ROWS_REG_ALIGNED * sizeof(T);
    LocalTensor<T> softmaxSumBuf_;
    static constexpr uint32_t UB_SOFTMAX_SUM_BUFCNT = FA_T::PRELOAD_N + 1U;
    static constexpr uint32_t UB_SOFTMAX_SUM_BUF_BYTES = STAT_ROWS_REG_ALIGNED * sizeof(T);
    LocalTensor<T> softmaxMaxBuf_;
    static constexpr uint32_t UB_SOFTMAX_EXP_BUFCNT = FA_T::PRELOAD_N + 1U;
    static constexpr uint32_t UB_SOFTMAX_EXP_BUF_BYTES = STAT_ROWS_REG_ALIGNED * sizeof(T);
    LocalTensor<T> softmaxExpBuf_;

    static constexpr uint32_t UB_LSE_OUT_BUFCNT = 2U;
    static constexpr uint32_t UB_LSE_OUT_BUF_BYTES = BASE_ROWS_REG_ALIGNED * sizeof(float) * 8;
    LocalTensor<uint8_t> ubLseOutBuffers_;
    uint32_t lseOutUbBufId_ = 0;

    LocalTensor<uint8_t> vec1ApiTmpBuf_;

    uint32_t cvCursor_ = 0;

    using ConstInfoX = ConstInfo_t;
    const ConstInfoX& constInfo_;

    using SEQLEN_T = uint32_t;
    SeqLensTool<LAYOUT_T, SEQLEN_T>& qSeqLensTool_;
    SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool_;

    // GM
    static constexpr GmFormat OUT_FORMAT = GetAttentionOutGmFormat<LAYOUT_OUT>();
    using FaGmTensorOut = FaGmTensor<OUTPUT_T, OUT_FORMAT, SEQLEN_T, IS_TND<LAYOUT_OUT>()>;
    FaGmTensorOut outGmTensor_;
    static constexpr GmFormat LSE_FORMAT = IS_TND<LAYOUT_T>() ? GmFormat::LSE_N2GT : GmFormat::LSE_BN2GS1;
    FaGmTensor<float, LSE_FORMAT, SEQLEN_T, IS_TND<LAYOUT_T>()> lseGmTensor_;
    CopyAttenOutUbToGm<OUTPUT_T, OUT_FORMAT, GetOutUbFormat<LAYOUT_T>()> copyAttenOutUbToGm_;
    GlobalTensor<OUTPUT_T> attentionOutGm_;
    GlobalTensor<uint8_t> attenMaskGmInt_;
    GlobalTensor<float> accumOutGm_;
    GlobalTensor<float> softmaxFDSumGm_;
    GlobalTensor<float> softmaxFDMaxGm_;
    GlobalTensor<float> sinkGm_;

    static constexpr MaskFormat MASK_LAYOUT =
        (LAYOUT_T == FA_LAYOUT::BSND || LAYOUT_T == FA_LAYOUT::TND) ? MaskFormat::SG : MaskFormat::GS;
    T negativeFloatScalar_;

    // ==================== Functions ======================
    __aicore__ inline FANoQuantGqaBlockVecNd(ConstInfoX& constInfo, SeqLensTool<LAYOUT_T, SEQLEN_T>& qSeqLensTool,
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
        /*--------------------------------------------UB--------------------------------------------*/
        struct UbLayout {
            uint8_t vec2Res[UB_VEC2_RES_BUFCNT][UB_VEC2_RES_BUF_BYTES]; // 每个 M 分片独立累加，输出时原地 Cast
            uint8_t vec1ResBuffers[UB_VEC1_RES_BUFCNT][UB_VEC1_RES_BUF_BYTES];
            uint8_t softmaxSumBuf_[UB_SOFTMAX_SUM_BUFCNT][UB_SOFTMAX_SUM_BUF_BYTES];
            uint8_t softmaxMaxBuf_[UB_SOFTMAX_MAX_BUFCNT][UB_SOFTMAX_MAX_BUF_BYTES];
            uint8_t softmaxExpBuf_[UB_SOFTMAX_EXP_BUFCNT][UB_SOFTMAX_EXP_BUF_BYTES];
            uint8_t lseOutBuffers[UB_LSE_OUT_BUFCNT][UB_LSE_OUT_BUF_BYTES];
            uint8_t softmaxTmpBuf[UB_SOFTMAX_TMP_BYTES];
        };
        // 保持各模板原有偏移。MM1/MM2 复用时 MASK 位于向量工作区之后，其余模板位于工作区之前。
        constexpr uint32_t maskBytes = UB_MASK_BUFCNT * UB_MASK_BUF_BYTES;
        constexpr uint32_t vecOffset = UB_MM_RES_TOTAL_BYTES + (MM_RES_SEPARATE_BMM2 ? maskBytes : 0U);
        constexpr uint32_t maskOffset = UB_MM_RES_TOTAL_BYTES + (MM_RES_SEPARATE_BMM2 ? 0U : sizeof(UbLayout));
        constexpr uint32_t ubBytes = UB_MM_RES_TOTAL_BYTES + maskBytes + sizeof(UbLayout);
        static_assert(ubBytes <= 376U * 1024U, "UB buffer too large");

        ubMm1ResBuffers_ =
            LocalTensor<uint8_t>(TPosition::VECIN, UB_MM1_RES_OFFSET, UB_MM1_RES_BUFCNT * UB_MM1_RES_BUF_BYTES);
        if constexpr (MM_RES_SEPARATE_BMM2) {
            ubMm2ResBuffers_ = LocalTensor<uint8_t>(TPosition::VECIN, 0, UB_MM2_RES_BUFCNT * UB_MM2_RES_BUF_BYTES);
        } else {
            ubMm2ResBuffers_ = ubMm1ResBuffers_;
        }
        ubMaskBuffers_ = LocalTensor<uint8_t>(TPosition::VECIN, maskOffset, maskBytes);
        ubVec2Res_ = LocalTensor<uint8_t>(TPosition::VECIN, vecOffset + OFFSET_OF_MEMBER(UbLayout, vec2Res),
                                          SIZE_OF_MEMBER(UbLayout, vec2Res))
                         .template ReinterpretCast<T>();
        ubVec1ResBuffers_ =
            LocalTensor<uint8_t>(TPosition::VECIN, vecOffset + OFFSET_OF_MEMBER(UbLayout, vec1ResBuffers),
                                 SIZE_OF_MEMBER(UbLayout, vec1ResBuffers));
        // 各统计槽按 STAT_ROWS_REG_ALIGNED 个 FP32 元素分配，供共享 VF 以 64 行一组读写。
        softmaxSumBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, vecOffset + OFFSET_OF_MEMBER(UbLayout, softmaxSumBuf_),
                                              SIZE_OF_MEMBER(UbLayout, softmaxSumBuf_))
                             .template ReinterpretCast<T>();
        softmaxMaxBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, vecOffset + OFFSET_OF_MEMBER(UbLayout, softmaxMaxBuf_),
                                              SIZE_OF_MEMBER(UbLayout, softmaxMaxBuf_))
                             .template ReinterpretCast<T>();
        softmaxExpBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, vecOffset + OFFSET_OF_MEMBER(UbLayout, softmaxExpBuf_),
                                              SIZE_OF_MEMBER(UbLayout, softmaxExpBuf_))
                             .template ReinterpretCast<T>();
        ubLseOutBuffers_ = LocalTensor<uint8_t>(TPosition::VECIN, vecOffset + OFFSET_OF_MEMBER(UbLayout, lseOutBuffers),
                                                SIZE_OF_MEMBER(UbLayout, lseOutBuffers));
        vec1ApiTmpBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, vecOffset + OFFSET_OF_MEMBER(UbLayout, softmaxTmpBuf),
                                              SIZE_OF_MEMBER(UbLayout, softmaxTmpBuf));

        /*--------------------------------------------L1--------------------------------------------*/
        l1Buffers_ = LocalTensor<uint8_t>(TPosition::A1, 0U, L1_TOTAL_BYTES);
    }

    __aicore__ inline uint32_t StatsBaseOffset(const RunInfo& info)
    {
        return (info.mloop % UB_SOFTMAX_SUM_BUFCNT) * STAT_ROWS_REG_ALIGNED;
    }

    __aicore__ inline uint32_t ExpBaseOffset(const RunInfo& info)
    {
        return (info.loop % UB_SOFTMAX_EXP_BUFCNT) * STAT_ROWS_REG_ALIGNED;
    }

    __aicore__ inline uint32_t NextCvSlot()
    {
        const uint32_t slot = cvCursor_;
        cvCursor_ = (slot + 1U) % CV_SLOTS;
        return slot;
    }

    __aicore__ inline void ResetSoftmaxBuffer(uint32_t statsOffset, const RunInfo& runInfo)
    {
        LocalTensor<T> sumUb = softmaxSumBuf_[statsOffset];
        LocalTensor<T> maxUb = softmaxMaxBuf_[statsOffset];
        if (constInfo_.learnableSinkFlag && runInfo.isFirstFdBlock) {
            Duplicate<T>(sumUb, static_cast<T>(1), BASE_ROWS_REG_ALIGNED);

            uint32_t gs1Start = runInfo.gS1Idx + runInfo.vecMbaseIdx;

            Mutex::Lock<PIPE_MTE2>(UB_OUT_VEC1_RES_EVENT0 + vec1ResUbBufId_);
            {
                LocalTensor<float> sinkTmpUb =
                    ubVec1ResBuffers_[vec1ResUbBufId_ * UB_VEC1_RES_BUF_BYTES].template ReinterpretCast<float>();
                if constexpr (LAYOUT_T == FA_LAYOUT::BSND || LAYOUT_T == FA_LAYOUT::TND) {
                    AttentionCommon::SinkCopyInS1G(sinkTmpUb, sinkGm_, gs1Start, runInfo.actVecMSize,
                                                   static_cast<uint32_t>(runInfo.actS1Size), runInfo.n2Idx,
                                                   constInfo_.gSize);
                } else if constexpr (LAYOUT_T == FA_LAYOUT::BNSD) {
                    AttentionCommon::SinkCopyInGS1(sinkTmpUb, sinkGm_, gs1Start, runInfo.actVecMSize,
                                                   static_cast<uint32_t>(runInfo.actS1Size), runInfo.n2Idx,
                                                   constInfo_.gSize);
                } else {
                    static_assert(
                        LAYOUT_T == FA_LAYOUT::BSND || LAYOUT_T == FA_LAYOUT::TND || LAYOUT_T == FA_LAYOUT::BNSD,
                        "sink injection only supports BNSD/BSND/TND layout");
                }
            }
            Mutex::Unlock<PIPE_MTE2>(UB_OUT_VEC1_RES_EVENT0 + vec1ResUbBufId_);

            Mutex::Lock<PIPE_V>(UB_OUT_VEC1_RES_EVENT0 + vec1ResUbBufId_);
            {
                LocalTensor<float> sinkTmpUb =
                    ubVec1ResBuffers_[vec1ResUbBufId_ * UB_VEC1_RES_BUF_BYTES].template ReinterpretCast<float>();

                if constexpr (LAYOUT_T == FA_LAYOUT::BNSD) {
                    AttentionCommon::SinkExpandMaxVf<T, float, true, baseM>(
                        maxUb, sinkTmpUb, gs1Start, runInfo.actVecMSize, static_cast<uint32_t>(runInfo.actS1Size),
                        constInfo_.gSize);
                } else if constexpr (LAYOUT_T == FA_LAYOUT::BSND || LAYOUT_T == FA_LAYOUT::TND) {
                    AttentionCommon::SinkExpandMaxVf<T, float, false, baseM>(
                        maxUb, sinkTmpUb, gs1Start, runInfo.actVecMSize, static_cast<uint32_t>(runInfo.actS1Size),
                        constInfo_.gSize);
                } else {
                    static_assert(
                        LAYOUT_T == FA_LAYOUT::BSND || LAYOUT_T == FA_LAYOUT::TND || LAYOUT_T == FA_LAYOUT::BNSD,
                        "sink injection only supports BNSD/BSND/TND layout");
                }
            }
            Mutex::Unlock<PIPE_V>(UB_OUT_VEC1_RES_EVENT0 + vec1ResUbBufId_);
        } else {
            Duplicate<T>(sumUb, static_cast<T>(0), BASE_ROWS_REG_ALIGNED);
            Duplicate<T>(maxUb, static_cast<T>(-std::numeric_limits<float>::infinity()), BASE_ROWS_REG_ALIGNED);
        }
    }

    __aicore__ inline void InitCrossCoreSync()
    {
        if constexpr (MM_RES_SEPARATE_BMM2) {
            for (uint32_t i = 0; i < UB_MM2_RES_BUFCNT; ++i) {
                CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(MM2_FLAG_ID0 + i);
            }
        }
        for (uint32_t i = 0; i < UB_MM1_RES_BUFCNT; ++i) {
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(MM1_FLAG_BASE + i);
        }
    }

    __aicore__ inline void UnInitCrossCoreSync()
    {
        for (uint32_t p = 0; p < L1_P_BUFCNT; ++p) {
            const uint32_t pFlag = P_FLAG_BASE + p;
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(pFlag);
        }
    }

    __aicore__ inline void AllocEventID() {}

    __aicore__ inline void FreeEventID() {}

    __aicore__ inline void SetVecMRange(RunInfo& runInfo, uint32_t m)
    {
        runInfo.vecMbaseIdx = m * baseM;
        runInfo.actVecMSize = AttentionCommon::Min(baseM, runInfo.actMSize - runInfo.vecMbaseIdx);
    }

    __aicore__ inline void ProcessVec1Tile(const RunInfo& runInfo, uint32_t p, uint32_t statsBase, uint32_t expBase,
                                           uint32_t separateMm1Slot)
    {
        const uint32_t statsOffset = statsBase + runInfo.vecMbaseIdx;
        const uint32_t expOffset = expBase + runInfo.vecMbaseIdx;
        auto pL1Tensor = l1Buffers_[L1POffset(p)].template ReinterpretCast<INPUT_T>();
        const uint32_t mm1ResUbBufId = MM_RES_SEPARATE_BMM2 ? separateMm1Slot : NextCvSlot();
        const uint32_t c1v1CrossCoreSyncIdx = MM1_FLAG_BASE + mm1ResUbBufId;
        const uint32_t v1c2CrossCoreSyncIdx = P_FLAG_BASE + p;
        auto mm1ResUbTensor = ubMm1ResBuffers_[mm1ResUbBufId * UB_MM1_RES_BUF_BYTES].template ReinterpretCast<T>();

        if (unlikely(runInfo.isFirstS2Loop)) {
            ResetSoftmaxBuffer(statsOffset, runInfo);
            AscendC::PipeBarrier<PIPE_V>();
        }

        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(c1v1CrossCoreSyncIdx);
        // 模式 4 下仅 MTE3 等待 P 槽释放，V 流水可继续计算 Softmax。
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(v1c2CrossCoreSyncIdx);
        ProcessVec1Nd(pL1Tensor, mm1ResUbTensor, runInfo, statsOffset, expOffset);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(c1v1CrossCoreSyncIdx);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(v1c2CrossCoreSyncIdx);
        Vec1PostProcess(runInfo, statsOffset, expOffset);
    }

    __aicore__ inline void ProcessVec1(const RunInfo& inputRunInfo)
    {
        if (inputRunInfo.actMSize == 0) {
            return;
        }
        std::conditional_t<M_TILES == 1U, const RunInfo&, RunInfo> runInfo = inputRunInfo;
        const uint32_t firstP = (runInfo.loop * M_TILES) % L1_P_BUFCNT;
        const uint32_t statsBase = StatsBaseOffset(runInfo);
        const uint32_t expBase = ExpBaseOffset(runInfo);
        uint32_t separateMm1Slot = 0U;
        if constexpr (MM_RES_SEPARATE_BMM2) {
            separateMm1Slot = runInfo.loop % UB_MM1_RES_BUFCNT;
        }
        for (uint32_t m = 0; m < M_TILES; ++m) {
            if constexpr (M_TILES > 1U) {
                if (m * baseM >= runInfo.actMSize) {
                    break;
                }
                SetVecMRange(runInfo, m);
            }
            ProcessVec1Tile(runInfo, firstP + m, statsBase, expBase, separateMm1Slot);
        }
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

            static constexpr OUTPUT_T ATTEN_OUT_INIT_VAL = 0;
            static constexpr uint32_t ATTEN_OUT_POP_BUF_START_ADDR = 0;
            static constexpr uint32_t ATTEN_OUT_POP_BUF_ELE_SIZE = BUFFER_SIZE_BYTE_32K / sizeof(OUTPUT_T);
            AttentionCommon::InitOutput<OUTPUT_T, EVENT_ID0, ATTEN_OUT_POP_BUF_START_ADDR, ATTEN_OUT_POP_BUF_ELE_SIZE,
                                        true>(attentionOutGm_, attenOutTotalSize, vecCoreNum, ATTEN_OUT_INIT_VAL);

            if (constInfo_.isSoftmaxLseEnable) {
                uint64_t lseTotalSize = tSize * constInfo_.n2Size * constInfo_.gSize;

                static constexpr float LSE_INIT_VAL = 3e+99;
                static constexpr uint32_t LSE_POP_BUF_START_ADDR = BUFFER_SIZE_BYTE_32K;
                static constexpr uint32_t LSE_POP_BUF_ELE_SIZE = BUFFER_SIZE_BYTE_32K / sizeof(float);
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

    __aicore__ inline void SoftmaxLseCopyOut(LocalTensor<float>& softmaxSumTmp, LocalTensor<float>& softmaxMaxTmp,
                                             const RunInfo& runInfo)
    {
        if (unlikely(runInfo.actVecMSize == 0)) {
            return;
        }

        Mutex::Lock<PIPE_V>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        uint32_t vecMIdx = runInfo.gS1Idx + runInfo.vecMbaseIdx;
        LocalTensor<float> lseUb =
            ubLseOutBuffers_[lseOutUbBufId_ * UB_LSE_OUT_BUF_BYTES].template ReinterpretCast<float>();
        ComputeLseOutputVF(lseUb, softmaxSumTmp, softmaxMaxTmp, runInfo.actVecMSize);
        Mutex::Unlock<PIPE_V>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        Mutex::Lock<PIPE_MTE3>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        GmCoordGs1Merge coord{
            .bIdx = runInfo.bIdx, .n2Idx = runInfo.n2Idx, .gS1Idx = vecMIdx, .gS1DealSize = runInfo.actVecMSize};
        CopyLseOutUbToGm<float, LSE_FORMAT, GetOutUbFormat<LAYOUT_T>()> copyLse;
        copyLse(lseGmTensor_, lseUb, coord);
        Mutex::Unlock<PIPE_MTE3>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        lseOutUbBufId_ = (lseOutUbBufId_ + 1U) % UB_LSE_OUT_BUFCNT;
    }

    __aicore__ inline void ProcessVec1Nd(LocalTensor<INPUT_T>& pL1Tensor, LocalTensor<T>& mm1ResUbTensor,
                                         const RunInfo& runInfo, uint32_t statsOffset, uint32_t expOffset)
    {
        if (unlikely(runInfo.actVecMSize == 0)) {
            return;
        }

        static constexpr bool hasDrop = false;

        LocalTensor<uint8_t> dropMaskUb;
        LocalTensor<INPUT_T> nonePseUb; // PSE不支持，占位
        LocalTensor<uint8_t> attenMaskUb;
        LocalTensor<uint8_t> attenMaskUbPre;
        LocalTensor<T> pScaleUb;
        LocalTensor<T> queryScaleUb;
        float descaleQK = 1.0;
        float deSCaleKValue = 1.0;
        LocalTensor<T> sumUb = softmaxSumBuf_[statsOffset];
        LocalTensor<T> maxUb = softmaxMaxBuf_[statsOffset];
        LocalTensor<T> expUb = softmaxExpBuf_[expOffset];

        // mask buffer 数量由 config 决定
        const uint32_t maskBufId = runInfo.loop & (UB_MASK_BUFCNT - 1U);
        if constexpr (HAS_MASK) {
            attenMaskUb = ubMaskBuffers_[maskBufId * UB_MASK_BUF_BYTES];
            AttenMaskCopyIn(attenMaskUb, 0, runInfo.actVecMSize, runInfo);
            Mutex::Lock<PIPE_V>(UB_IN_MASK_EVENT0 + maskBufId);
        }

        Mutex::Lock<PIPE_V>(UB_OUT_VEC1_RES_EVENT0 + vec1ResUbBufId_);

        LocalTensor<INPUT_T> stage1CastTensor =
            ubVec1ResBuffers_[vec1ResUbBufId_ * UB_VEC1_RES_BUF_BYTES].template ReinterpretCast<INPUT_T>();
        if (likely(runInfo.actSingleLoopS2Size == 128)) {
            FaVectorApi::ProcessVec1Vf<T, INPUT_T, INPUT_T /*pseShiftType*/, true, baseM, singleS2, EQ_128, HAS_MASK,
                                       PseTypeEnum::PSE_NONE_TYPE, false, false, false>(
                stage1CastTensor, nullptr, sumUb, maxUb, mm1ResUbTensor, expUb, sumUb, maxUb, attenMaskUb, nonePseUb,
                dropMaskUb, vec1ApiTmpBuf_, pScaleUb, runInfo.actVecMSize, runInfo.actSingleLoopS2Size,
                0 /* pseStride */, 0.0f /* slopes */, 0.0f /* posShift */, static_cast<T>(constInfo_.scaleValue),
                descaleQK, negativeFloatScalar_, 0.0F, queryScaleUb, deSCaleKValue);
        } else if (runInfo.actSingleLoopS2Size <= 64) {
            FaVectorApi::ProcessVec1Vf<T, INPUT_T, INPUT_T /*pseShiftType*/, true, baseM, singleS2, GT_0_AND_LTE_64,
                                       HAS_MASK, PseTypeEnum::PSE_NONE_TYPE, false, false, false>(
                stage1CastTensor, nullptr, sumUb, maxUb, mm1ResUbTensor, expUb, sumUb, maxUb, attenMaskUb, nonePseUb,
                dropMaskUb, vec1ApiTmpBuf_, pScaleUb, runInfo.actVecMSize, runInfo.actSingleLoopS2Size,
                0 /* pseStride */, 0.0f /* slopes */, 0.0f /* posShift */, static_cast<T>(constInfo_.scaleValue),
                descaleQK, negativeFloatScalar_, 0.0F, queryScaleUb, deSCaleKValue);
        } else if (runInfo.actSingleLoopS2Size < 128) {
            FaVectorApi::ProcessVec1Vf<T, INPUT_T, INPUT_T /*pseShiftType*/, true, baseM, singleS2, GT_64_AND_LTE_128,
                                       HAS_MASK, PseTypeEnum::PSE_NONE_TYPE, false, false, false>(
                stage1CastTensor, nullptr, sumUb, maxUb, mm1ResUbTensor, expUb, sumUb, maxUb, attenMaskUb, nonePseUb,
                dropMaskUb, vec1ApiTmpBuf_, pScaleUb, runInfo.actVecMSize, runInfo.actSingleLoopS2Size,
                0 /* pseStride */, 0.0f /* slopes */, 0.0f /* posShift */, static_cast<T>(constInfo_.scaleValue),
                descaleQK, negativeFloatScalar_, 0.0F, queryScaleUb, deSCaleKValue);
        } else {
            if constexpr (singleS2 == 256) {
                FaVectorApi::ProcessVec1Vf<T, INPUT_T, INPUT_T /*pseShiftType*/, true, baseM, singleS2,
                                           GT_128_AND_LTE_256, HAS_MASK, PseTypeEnum::PSE_NONE_TYPE, false>(
                    stage1CastTensor, nullptr, sumUb, maxUb, mm1ResUbTensor, expUb, sumUb, maxUb, attenMaskUb,
                    nonePseUb, dropMaskUb, vec1ApiTmpBuf_, expUb, runInfo.actVecMSize, runInfo.actSingleLoopS2Size,
                    0 /* pseStride */, 0.0f /* slopes */, 0.0f /* posShift */, static_cast<T>(constInfo_.scaleValue),
                    descaleQK, negativeFloatScalar_, 0.0F);
            }
        }
        Mutex::Unlock<PIPE_V>(UB_OUT_VEC1_RES_EVENT0 + vec1ResUbBufId_);

        if constexpr (HAS_MASK) {
            Mutex::Unlock<PIPE_V>(UB_IN_MASK_EVENT0 + maskBufId);
        }

        Mutex::Lock<PIPE_MTE3>(UB_OUT_VEC1_RES_EVENT0 + vec1ResUbBufId_);
        if (likely(runInfo.actVecMSize != 0)) {
            static constexpr uint32_t VEC1_SRC_STRIDE = baseM + 1;
            const uint16_t groups =
                baseM < singleM ? (uint16_t)((runInfo.actSingleLoopS2Size + 15U) / 16U) : (uint16_t)(singleS2 / 16U);
            DataCopy(pL1Tensor, stage1CastTensor,
                     {groups, (uint16_t)runInfo.actVecMSize, (uint16_t)(VEC1_SRC_STRIDE - runInfo.actVecMSize),
                      (uint16_t)(baseM - runInfo.actVecMSize)});
        }
        Mutex::Unlock<PIPE_MTE3>(UB_OUT_VEC1_RES_EVENT0 + vec1ResUbBufId_);
        vec1ResUbBufId_ = (vec1ResUbBufId_ + 1U) % UB_VEC1_RES_BUFCNT;
    }

    __aicore__ inline void Vec1PostProcess(const RunInfo& runInfo, uint32_t statsOffset, uint32_t expOffset)
    {
        LocalTensor<T> sumUb = softmaxSumBuf_[statsOffset];
        LocalTensor<T> maxUb = softmaxMaxBuf_[statsOffset];
        LocalTensor<T> expUb = softmaxExpBuf_[expOffset];

        UpdateExpSumAndExpMax<T, baseM>(sumUb, maxUb, expUb, sumUb, maxUb, vec1ApiTmpBuf_, runInfo.actVecMSize);

        if (unlikely(runInfo.isLastS2Loop)) {
            if (constInfo_.enableFlashDecode && runInfo.isS2SplitCore) {
                // Publish the final shard statistics while MM2 runs. Vec2 still reads the original UB slots.
                ComputeLogSumExpAndCopyToGm(runInfo, sumUb, maxUb);
            } else if (constInfo_.isSoftmaxLseEnable) {
                SoftmaxLseCopyOut(sumUb, maxUb, runInfo);
            }
        }
    }

    __aicore__ inline bool CalcBlockNeedRowInvalid(const RunInfo& runInfo, int64_t s1FirstValidToken,
                                                   int64_t s1LastValidToken)
    {
        int32_t vecMStartIdx = runInfo.gS1Idx + runInfo.vecMbaseIdx;
        int32_t vecMEndIdx = vecMStartIdx + runInfo.actVecMSize - 1;
        int32_t s1StartTdx, s1EndTdx;
        bool ret = false;
        if constexpr (LAYOUT_T == FA_LAYOUT::BSND || LAYOUT_T == FA_LAYOUT::TND) {
            // S1G layout
            s1StartTdx = vecMStartIdx / constInfo_.gSize;
            s1EndTdx = vecMEndIdx / constInfo_.gSize;
            ret = (s1StartTdx < s1FirstValidToken) || (s1EndTdx > s1LastValidToken);
        } else {
            // GS1 layout
            s1StartTdx = vecMStartIdx % runInfo.actS1Size;
            s1EndTdx = vecMEndIdx % runInfo.actS1Size;
            int32_t gStartIdx = vecMStartIdx / runInfo.actS1Size;
            int32_t gEndIdx = vecMEndIdx / runInfo.actS1Size;
            if (gStartIdx == gEndIdx) {
                // 只跨1个G
                ret = (s1StartTdx < s1FirstValidToken) || (s1EndTdx > s1LastValidToken);
            } else {
                // 跨多个G: 后续G的s1均从0开始, 存在左无效行(s1FirstValidToken>0)必命中;
                // 中间G的s1均到actS1Size-1结束, 存在右无效行(s1LastValidToken<actS1Size-1)必命中
                ret = (s1FirstValidToken > 0) || (s1LastValidToken < static_cast<int64_t>(runInfo.actS1Size) - 1);
            }
        }
        return ret;
    }

    template <typename VEC2_RES_T>
    __aicore__ inline void RowInvalid(LocalTensor<VEC2_RES_T>& ubVec2Res, int64_t mStartVec, int64_t mDealSize,
                                      const RunInfo& runInfo, int64_t dSizeAligned64, uint32_t statsOffset)
    {
        if constexpr (HAS_MASK) {
            int64_t s1FirstValidToken =
                AttentionCommon::Min(AttentionCommon::Max(-runInfo.nextTokensLeftUp, 0), runInfo.actS1Size);
            int64_t s1LastValidToken = AttentionCommon::Min(
                AttentionCommon::Max(runInfo.preTokensLeftUp + runInfo.actS2Size, 0), runInfo.actS1Size);
            s1LastValidToken = AttentionCommon::Max(s1LastValidToken - 1, 0);
            bool hasValidRow = (s1FirstValidToken > 0) || (s1LastValidToken < runInfo.actS1Size);
            bool batchNeedRowInvalid = hasValidRow; // mask_mode = 3 or 4，preToekens or nextTokens负数
            if (!batchNeedRowInvalid) {
                return;
            }

            bool blockNeedRowInvalid = CalcBlockNeedRowInvalid(runInfo, s1FirstValidToken, s1LastValidToken);

            if (blockNeedRowInvalid) {
                LocalTensor<float> maxTensor = softmaxMaxBuf_[statsOffset + mStartVec];
                RowInvalidUpdateVF<float>(ubVec2Res, maxTensor, mDealSize, constInfo_.dSizeV,
                                          static_cast<uint32_t>(dSizeAligned64));
            }
        }
    }

    __aicore__ inline void Bmm2DataCopyOutTrans(const RunInfo& info, LocalTensor<OUTPUT_T>& attenOutUb,
                                                uint32_t vecMIdx, uint32_t dealRowCount)
    {
        FaUbTensor<OUTPUT_T, rowPad> ubTensor{
            .tensor = attenOutUb, .rowCount = dealRowCount, .colCount = dTemplateAlign64};
        GmCoordGs1Merge gmCoord{.bIdx = info.bIdx,
                                .n2Idx = info.n2Idx,
                                .gS1Idx = info.gS1Idx + info.vecMbaseIdx + vecMIdx,
                                .dIdx = 0,
                                .gS1DealSize = dealRowCount,
                                .dDealSize = (uint32_t)constInfo_.dSizeV};
        copyAttenOutUbToGm_(outGmTensor_, ubTensor, gmCoord);
    }

    __aicore__ inline void BroadCastAndCopyOut(const RunInfo& runInfo, LocalTensor<float>& sumUb,
                                               LocalTensor<float>& maxUb, int64_t gmOffset, int64_t calculateSize)
    {
        LocalTensor<float> sumBrdcstBuf =
            ubLseOutBuffers_[lseOutUbBufId_ * UB_LSE_OUT_BUF_BYTES].template ReinterpretCast<float>();
        Mutex::Lock<PIPE_V>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        FaVectorApi::BroadcastMaxSum(sumBrdcstBuf, sumUb, runInfo.actVecMSize);
        Mutex::Unlock<PIPE_V>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        Mutex::Lock<PIPE_MTE3>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        DataCopy(softmaxFDSumGm_[gmOffset], sumBrdcstBuf, calculateSize);
        Mutex::Unlock<PIPE_MTE3>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        lseOutUbBufId_ = (lseOutUbBufId_ + 1U) % UB_LSE_OUT_BUFCNT;

        LocalTensor<float> maxBrdcstBuf =
            ubLseOutBuffers_[lseOutUbBufId_ * UB_LSE_OUT_BUF_BYTES].template ReinterpretCast<float>();
        Mutex::Lock<PIPE_V>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        FaVectorApi::BroadcastMaxSum(maxBrdcstBuf, maxUb, runInfo.actVecMSize);
        Mutex::Unlock<PIPE_V>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        Mutex::Lock<PIPE_MTE3>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        DataCopy(softmaxFDMaxGm_[gmOffset], maxBrdcstBuf, calculateSize);
        Mutex::Unlock<PIPE_MTE3>(UB_OUT_LSE_OUT_EVENT0 + lseOutUbBufId_);
        lseOutUbBufId_ = (lseOutUbBufId_ + 1U) % UB_LSE_OUT_BUFCNT;
    }

    __aicore__ inline void ComputeLogSumExpAndCopyToGm(const RunInfo& runInfo, LocalTensor<float>& sumUb,
                                                       LocalTensor<float>& maxUb)
    {
        if (unlikely(runInfo.actVecMSize == 0)) {
            return;
        }
        int64_t calculateSize = runInfo.actVecMSize * fp32BaseSize;
        int64_t gmOffset = runInfo.faTmpOutWsPos * singleM * fp32BaseSize + runInfo.vecMbaseIdx * fp32BaseSize;
        // Copy sum to gm
        BroadCastAndCopyOut(runInfo, sumUb, maxUb, gmOffset, calculateSize);
    }

    __aicore__ inline void Bmm2ResForFDCopyOut(const RunInfo& runInfo, LocalTensor<T>& ubVec2Res, uint32_t mStartVec,
                                               uint32_t mDealSize)
    {
        int64_t dSizeAligned64 = (int64_t)singleDv;
        uint64_t gmOffset =
            runInfo.faTmpOutWsPos * singleM * constInfo_.dSizeV + (runInfo.vecMbaseIdx + mStartVec) * constInfo_.dSizeV;

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = mDealSize;
        dataCopyParams.blockLen = constInfo_.dSizeV * sizeof(T);
        dataCopyParams.srcStride = (dSizeAligned64 - constInfo_.dSizeV) / (BaseApi::FA_BYTE_BLOCK / sizeof(T));
        dataCopyParams.dstStride = 0;

        DataCopyPad(accumOutGm_[gmOffset], ubVec2Res, dataCopyParams);
    }

    __aicore__ inline void ProcessVec2Tile(const RunInfo& runInfo, uint32_t m, uint32_t statsBase, uint32_t expBase,
                                           uint32_t separateMm2Slot)
    {
        uint32_t mm2ResUbBufId;
        if constexpr (MM_RES_SEPARATE_BMM2) {
            mm2ResUbBufId = separateMm2Slot;
        } else {
            mm2ResUbBufId = NextCvSlot();
        }
        const uint32_t c2v2CrossCoreSyncIdx = MM2_FLAG_ID0 + mm2ResUbBufId;
        auto mm2ResUbTensor = ubMm2ResBuffers_[mm2ResUbBufId * UB_MM2_RES_BUF_BYTES].template ReinterpretCast<T>();
        const uint32_t stateId = UB_OUT_VEC2_RES_EVENT0 + m;
        auto state = ubVec2Res_[runInfo.vecMbaseIdx * dTemplateAlign64];
        const uint32_t statsOffset = statsBase + runInfo.vecMbaseIdx;
        const uint32_t expOffset = expBase + runInfo.vecMbaseIdx;

        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(c2v2CrossCoreSyncIdx);
        if (unlikely(runInfo.actVecMSize == 0)) {
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(c2v2CrossCoreSyncIdx);
            return;
        }
        ProcessVec2Nd(state, mm2ResUbTensor, runInfo, stateId, statsOffset, expOffset);
        // 后处理不再读取 MM2 结果，提前归还槽位供 FIX 复用。
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(c2v2CrossCoreSyncIdx);
        if (runInfo.isLastS2Loop) {
            Vec2PostProcess(state, runInfo, stateId, statsOffset);
        }
    }

    __aicore__ inline void ProcessVec2(const RunInfo& inputRunInfo)
    {
        if (inputRunInfo.actMSize == 0) {
            return;
        }
        std::conditional_t<M_TILES == 1U, const RunInfo&, RunInfo> runInfo = inputRunInfo;
        const uint32_t statsBase = StatsBaseOffset(runInfo);
        const uint32_t expBase = ExpBaseOffset(runInfo);
        uint32_t separateMm2Slot = 0U;
        if constexpr (MM_RES_SEPARATE_BMM2) {
            separateMm2Slot = runInfo.loop % UB_MM2_RES_BUFCNT;
        }
        for (uint32_t m = 0; m < M_TILES; ++m) {
            if constexpr (M_TILES > 1U) {
                if (m * baseM >= runInfo.actMSize) {
                    break;
                }
                SetVecMRange(runInfo, m);
            }
            ProcessVec2Tile(runInfo, m, statsBase, expBase, separateMm2Slot);
        }
    }

    __aicore__ inline void ProcessVec2Nd(LocalTensor<T>& state, LocalTensor<T>& mm2ResUbTensor, const RunInfo& runInfo,
                                         uint32_t stateId, uint32_t statsOffset, uint32_t expOffset)
    {
        Mutex::Lock<PIPE_V>(stateId);
        if (unlikely(runInfo.isFirstS2Loop)) {
            DataCopy(state, mm2ResUbTensor, runInfo.actVecMSize * dTemplateAlign64);
        } else {
            LocalTensor<T> expUb = softmaxExpBuf_[expOffset];
            LocalTensor<T> pScaleUb;
            if (!runInfo.isLastS2Loop) {
                FlashUpdateNew<T, INPUT_T, OUTPUT_T, dTemplateAlign64, false, false>(
                    state, mm2ResUbTensor, state, expUb, pScaleUb, runInfo.actVecMSize, dTemplateAlign64, 1.0, 1.0);
            } else {
                LocalTensor<float> sumUb = softmaxSumBuf_[statsOffset];
                FlashUpdateLastNew<T, INPUT_T, OUTPUT_T, dTemplateAlign64, false, false>(
                    state, mm2ResUbTensor, state, expUb, pScaleUb, sumUb, runInfo.actVecMSize, dTemplateAlign64, 1.0,
                    1.0);
            }
        }
        Mutex::Unlock<PIPE_V>(stateId);
    }

    __aicore__ inline void Vec2PostProcess(LocalTensor<T>& state, const RunInfo& runInfo, uint32_t stateId,
                                           uint32_t statsOffset)
    {
        if (unlikely(runInfo.isFirstS2Loop)) {
            Mutex::Lock<PIPE_V>(stateId);
            LocalTensor<float> sumUb = softmaxSumBuf_[statsOffset];
            LastDivNew<T, INPUT_T, OUTPUT_T, dTemplateAlign64, false>(state, state, sumUb, runInfo.actVecMSize,
                                                                      (uint16_t)dTemplateAlign64, 0.0F);
            Mutex::Unlock<PIPE_V>(stateId);
        }
        uint32_t mStartVec = 0;
        uint32_t mDealSize = runInfo.actVecMSize;
        bool isNeedFd = (constInfo_.enableFlashDecode && runInfo.isS2SplitCore);
        if (isNeedFd) {
            Mutex::Lock<PIPE_MTE3>(stateId);
            Bmm2ResForFDCopyOut(runInfo, state, mStartVec, mDealSize);
            Mutex::Unlock<PIPE_MTE3>(stateId);
        } else {
            LocalTensor<OUTPUT_T> attenOut;
            int64_t dSizeAligned64 = (int64_t)singleDv;

            attenOut.SetAddr(state.address_);

            Mutex::Lock<PIPE_V>(stateId);
            RowInvalid(state, mStartVec, mDealSize, runInfo, dSizeAligned64, statsOffset);
            Cast(attenOut, state, RoundMode::CAST_ROUND, mDealSize * dSizeAligned64);
            Mutex::Unlock<PIPE_V>(stateId);

            Mutex::Lock<PIPE_MTE3>(stateId);
            Bmm2DataCopyOutTrans(runInfo, attenOut, mStartVec, mDealSize);
            Mutex::Unlock<PIPE_MTE3>(stateId);
        }
    }

    __aicore__ inline void AttenMaskCopyIn(LocalTensor<uint8_t> attenMaskUb, uint32_t vecMIdx, uint32_t mDealSize,
                                           const RunInfo& runInfo)
    {
        const uint32_t bufIdx = runInfo.loop & (UB_MASK_BUFCNT - 1U);
        MaskInfoMerged maskInfo;
        maskInfo.gs1StartIdx = runInfo.gS1Idx + runInfo.vecMbaseIdx + vecMIdx;
        maskInfo.gs1dealNum = mDealSize;
        maskInfo.s1Size = runInfo.actS1Size;
        maskInfo.gSize = constInfo_.gSize;
        maskInfo.s2StartIdx = runInfo.s2Idx;
        maskInfo.s2dealNum = runInfo.actSingleLoopS2Size;
        maskInfo.s2Size = runInfo.actS2Size;
        maskInfo.preToken = constInfo_.preTokens;
        maskInfo.nextToken = constInfo_.nextTokens;
        maskInfo.maskMode = static_cast<FAMaskMode>(constInfo_.maskMode);
        maskInfo.attenMaskS1Stride = constInfo_.attenMaskS2Size;
        maskInfo.attenMaskDstStride = (singleS2 - AttentionCommon::Align(maskInfo.s2dealNum, 32U)) / 32;

        bool IsSkipMask = IsSkipAttentionmask<MASK_LAYOUT>(maskInfo);
        bool IsSkipMaskForPre = IsSkipAttentionmaskForPre<MASK_LAYOUT>(maskInfo);
        if (IsSkipMask && IsSkipMaskForPre) {
            Mutex::Lock<PIPE_V>(UB_IN_MASK_EVENT0 + bufIdx);
            Duplicate(attenMaskUb, static_cast<uint8_t>(0U), maskInfo.gs1dealNum * singleS2);
            Mutex::Unlock<PIPE_V>(UB_IN_MASK_EVENT0 + bufIdx);
            return;
        }

        if (!IsSkipMask) {
            const uint32_t mte2ToVId = UB_IN_MASK_EVENT0 + bufIdx;
            AttentionmaskCopyIn<uint8_t, MASK_LAYOUT, true, singleS2>(attenMaskUb, attenMaskGmInt_, maskInfo, false,
                                                                      mte2ToVId);
        } else {
            Mutex::Lock<PIPE_V>(UB_IN_MASK_EVENT0 + bufIdx);
            Duplicate(attenMaskUb, static_cast<uint8_t>(0U), maskInfo.gs1dealNum * singleS2);
            Mutex::Unlock<PIPE_V>(UB_IN_MASK_EVENT0 + bufIdx);
        }

        if (!IsSkipMaskForPre) {
            const uint32_t preBufId = bufIdx ^ 1U;
            const uint32_t preMte2ToVId = UB_IN_MASK_EVENT0 + preBufId;
            LocalTensor<uint8_t> attenMaskUbPre = ubMaskBuffers_[preBufId * UB_MASK_BUF_BYTES];
            AttentionmaskCopyIn<uint8_t, MASK_LAYOUT, true, singleS2>(attenMaskUbPre, attenMaskGmInt_, maskInfo, true,
                                                                      preMte2ToVId);
            Mutex::Lock<PIPE_V>(preMte2ToVId);
            MergeMask(attenMaskUb, attenMaskUbPre, maskInfo.gs1dealNum, singleS2);
            Mutex::Unlock<PIPE_V>(preMte2ToVId);
        }
    }
};

// AIC/AIV 分编译占位（Mix kernel 在 AIC 侧重编译时使用）
template <typename FA_T>
class FANoQuantGqaBlockVecDummyNd {
public:
    static constexpr FA_LAYOUT LAYOUT_T = FA_T::qLayout;
    static constexpr FA_LAYOUT LAYOUT_KV = FA_T::kvLayout;
    using SEQLEN_T = uint32_t;
    using ConstInfoX = ConstInfo_t;

    __aicore__ inline FANoQuantGqaBlockVecDummyNd(ConstInfoX& constInfo, SeqLensTool<LAYOUT_T, SEQLEN_T>& qSeqLensTool,
                                                  SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool){};
};

} // namespace FlashAttnKernel
#endif // FLASH_ATTENTION_BLOCK_VEC_ND_H_
