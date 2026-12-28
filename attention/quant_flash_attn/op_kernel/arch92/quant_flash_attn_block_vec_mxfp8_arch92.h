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
 * \file quant_flash_attn_block_vec_mxfp8_arch92.h
 * \brief
 */
#ifndef QUANT_FLASH_ATTN_BLOCK_VEC_MXFP8_ARCH92_H_
#define QUANT_FLASH_ATTN_BLOCK_VEC_MXFP8_ARCH92_H_

#include "../../../common/op_kernel/vector_common.h"
#include "../../../common/op_kernel/arch92/vf/vf_softmax_mxfp8_vtail_arch92.h"
#include "../../../common/op_kernel/arch35/flash_attention_score_common_regbase_arch35.h"
#include "../../../common/op_kernel/arch92/vf/vf_mul_sel_softmaxflashv2_cast_nz_mxfp8_arch92.h"
#include "../../../common/op_kernel/arch92/vf/vf_mul_sel_softmaxflashv2_cast_nz_dn_mxfp8_arch92.h"
#include "../../../common/op_kernel/arch35/vf/vf_flashupdate_new.h"
#include "../../../common/op_kernel/arch92/vf/vf_flashupdate_dn_arch92.h"
#include "../../../common/op_kernel/arch35/vf/vf_flash_decode_arch35.h"
#include "../arch35/memory_copy_arch35_quant_flash_attn.h"
#include "../../../common/op_kernel/arch35/attenmask_gs1_arch35.h"
#include "quant_flash_attn_common_def_arch92.h"

#include "kernel_operator.h"
#include "adv_api/activation/softmax.h"

using namespace AscendC;
using namespace FaVectorApi;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;
using namespace AttentionCommon;

/* ============确定bmm2ResBuffer的类型============= */
template <bool useDn, bool isFp8>
struct Bmm2ResBuffSel {
    using Type =
        std::conditional_t<(useDn && isFp8), BuffersPolicySingleBuffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>,
                           BuffersPolicyDB<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>>;
};

namespace BaseApi {
using ArchInfo::CV_RATIO;

template <bool useDn>
__simd_vf__ inline void UpdateMinCheckValueVF(__ubuf__ float* dstUb, const float minValue, const float scaleValue,
                                              const float pScale)
{
    RegTensor<float> vregMin;
    RegTensor<float> vregPScale;
    RegTensor<float> vregLnPScale;
    MaskReg pregAll = CreateMask<uint16_t, MaskPattern::ALL>();
    Duplicate(vregMin, minValue);
    Duplicate(vregPScale, pScale);
    Ln(vregLnPScale, vregPScale, pregAll);
    if constexpr (useDn) {
        Muls(vregMin, vregMin, scaleValue, pregAll);
    }
    Muls(vregMin, vregMin, INV_LN2, pregAll);
    Truncate<float, RoundMode::CAST_CEIL>(vregMin, vregMin, pregAll);
    Muls(vregMin, vregMin, LN2, pregAll);
    Sub(vregMin, vregMin, vregLnPScale, pregAll);
    StoreAlign<float, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ float*&)dstUb, vregMin, pregAll);
}

// Depth-1 VECOUT queue for the stage1 P FP8 slot. On arch92 a VECOUT TQue uses the hardware
// buffer-id credit protocol (GET_BUF/RLS_BUF). Keep exactly the same Get/Release sequence and
// buffer id, but skip the software TBufState scan used by the generic TQue bookkeeping; the
// queue is single-buffered, so its state is FREE before every Alloc and OCCUPIED after it.
class FastStage1OutQue : public TQue<QuePosition::VECOUT, 1> {
public:
    using Base = TQue<QuePosition::VECOUT, 1>;
    __aicore__ inline void FastAlloc()
    {
        auto ptr = reinterpret_cast<TBufType*>(this->bufStart);
        const uint8_t bufId = ptr->bufId;
        AscendC::GetBuffImpl<PIPE_V, false>(bufId);
        AscendC::ReleaseBuffImpl<PIPE_V, false>(bufId);
    }
    __aicore__ inline void FastEnQue()
    {
        auto ptr = reinterpret_cast<TBufType*>(this->bufStart);
        const uint8_t bufId = ptr->bufId;
        AscendC::GetBuffImpl<PIPE_V, true>(bufId);
        AscendC::ReleaseBuffImpl<PIPE_V, true>(bufId);
    }
    __aicore__ inline void FastDeQue()
    {
        auto ptr = reinterpret_cast<TBufType*>(this->bufStart);
        const uint8_t bufId = ptr->bufId;
        AscendC::GetBuffImpl<PIPE_MTE3, false>(bufId);
        AscendC::ReleaseBuffImpl<PIPE_MTE3, false>(bufId);
    }
    __aicore__ inline void FastFree()
    {
        auto ptr = reinterpret_cast<TBufType*>(this->bufStart);
        const uint8_t bufId = ptr->bufId;
        AscendC::GetBuffImpl<PIPE_MTE3, true>(bufId);
        AscendC::ReleaseBuffImpl<PIPE_MTE3, true>(bufId);
    }
    template <typename U>
    __aicore__ inline LocalTensor<U> FastTensor()
    {
        LocalTensor<U> tensor;
        tensor.SetAddr(this->GetBufferAddr(reinterpret_cast<TBufHandle>(this->bufStart)));
        return tensor;
    }
};

template <typename INPUT_T, typename T, typename OUTPUT_T, LayOutTypeEnum layout = LayOutTypeEnum::None,
          LayOutTypeEnum outLayout = LayOutTypeEnum::None, S1TemplateType s1TemplateType = S1TemplateType::Aligned128,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128,
          DTemplateType dTemplateType = DTemplateType::Aligned128,
          DTemplateType dVTemplateType = DTemplateType::Aligned128, bool hasAtten = false, uint8_t KvLayoutType = 0,
          bool isFd = false, bool useDn = false, bool isDAligned = true, bool hasVTail = false>
class QuantFlashAttnBlockVecMxfp8 {
public:
    /* =================编译期常量的基本块信息================= */
    static constexpr uint32_t mBaseSize = (uint32_t)s1TemplateType;
    static constexpr uint32_t s2BaseSize = (uint32_t)s2TemplateType;
    static constexpr uint32_t vec1S2CopyLenDn = s2BaseSize >> 1;
    static constexpr uint32_t vec1HalfS1BaseSize = mBaseSize;
    static constexpr uint32_t vec1S2CopyCountDn = mBaseSize >> 5;
    static constexpr uint32_t vec1S2strideDn = s2BaseSize * 8;
    static constexpr uint32_t vec1ScmBlock = mBaseSize * 8;
    static constexpr uint32_t vec1ScmBlockFp32 = mBaseSize * 4;
    static constexpr uint32_t vec1ScmBlockFp8 = mBaseSize * 16;
    static constexpr uint32_t vec1ResOffsetDn = s2BaseSize * 32 + 64;
    static constexpr uint32_t vec1Srcstride = mBaseSize + 1;
    static constexpr uint32_t dTemplateAlign64 = Align64Func((uint16_t)dVTemplateType);
    static constexpr bool isFp8 = IsSameType<INPUT_T, fp8_e5m2_t>::value || IsSameType<INPUT_T, fp8_e4m3fn_t>::value ||
                                  IsSameType<INPUT_T, hifloat8_t>::value;
    static constexpr uint32_t DB = 2;
    static constexpr uint32_t PRELOAD_N = 2; // C1 C1 C2
    // 一个 S2 tile 固定拆成 S2_SUB_LOOP_NUM 个 sub-loop
    static constexpr uint32_t S2_SUB_LOOP_NUM = 2U;
    static constexpr uint32_t s2SplitSize =
        (dTemplateAlign64 == static_cast<uint32_t>(DTemplateType::Aligned256)) ? 128U : 256U;
    static constexpr uint32_t MXFP_GROUP_SIZE = 32U;
    static constexpr bool HAS_MASK = hasAtten;
    static constexpr bool FLASH_DECODE = isFd;

    static constexpr uint32_t initOutputEventId = 0U; // attenOut和lse，刷无效行会用到剩余ub，需要加同步

    static constexpr ActualSeqLensMode Q_MODE = GetQActSeqMode<layout>();
    static constexpr MaskFormat MASK_LAYOUT = MaskFormat::SG;

    static constexpr bool USE_DN = useDn;
    // VEC2 输出也走 DN：[dV][mBaseSize]（mBaseSize==64，每 AIV 一个 64 行 tile）。
    // dV==256 时 s2SplitSize 降为 128，A=V^T 只有 256x128 fp8=32KB，L0A 双缓冲仍放得下；V-tail 沿用 ND。
    static constexpr bool V2_DN_ENABLE = true;
    static constexpr bool V2_DN =
        V2_DN_ENABLE && USE_DN && !hasVTail && (mBaseSize == 64U) && ((uint32_t)dVTemplateType <= 256U);
    static constexpr UbFormat OUT_UB_FORMAT = UbFormat::S1_ONLY;
    using OutGmCoord = std::conditional_t<USE_DN, GmCoordS1Only, GmCoordGs1Merge>;

    static constexpr bool POST_QUANT = !IsSameType<OUTPUT_T, half>::value && !IsSameType<OUTPUT_T, bfloat16_t>::value &&
                                       !IsSameType<OUTPUT_T, float>::value;
    using pseShiftType = half;

    static constexpr T BOOL_ATTEN_MASK_SCALAR_VALUE = -1000000000000.0; // 用于mask为bool类型
    uint32_t negativeIntScalar_ = *((uint32_t*)&BOOL_ATTEN_MASK_SCALAR_VALUE);

    using mm2ResPos = Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>;

    using attenMaskGmType = typename std::conditional<HAS_MASK, GlobalTensor<uint8_t>, int8_t>::type;
    using postQuantGmType = typename std::conditional<POST_QUANT, GlobalTensor<float>, int8_t>::type;
    using postQuantBf16GmType = typename std::conditional<POST_QUANT, GlobalTensor<bfloat16_t>, int8_t>::type;

    using flashdecodeGmType = typename std::conditional<FLASH_DECODE, GlobalTensor<float>, int8_t>::type;
    using quantGmType = typename std::conditional<(isFp8), GlobalTensor<float>, int8_t>::type;

    static constexpr bool HAS_V_TAIL = hasVTail;
    using ConstInfoX = std::conditional_t<HAS_V_TAIL, ConstInfoVTail_t, ConstInfo_t>;
    using RunInfoX = std::conditional_t<HAS_V_TAIL, RunInfoVTailX, ::RunInfoX>;
    __aicore__ inline float GetPScaleValue() const
    {
        return pScaleValue_;
    }

    using MM1_OUT_T = T;
    using MM2_OUT_T = T;
    using OUT_T = OUTPUT_T;

    // gm
    TPipe* tPipe_ = nullptr;
    GlobalTensor<OUTPUT_T> attentionOutGm_;
    GlobalTensor<half> attentionOutInitGm_;
    GlobalTensor<float> softmaxLseGm_;

    GlobalTensor<int32_t> actualSeqLengthsGmQ_;
    using QSeqParserType =
        typename std::conditional<(layout == LayOutTypeEnum::LAYOUT_TND), ActualSeqLensParser<Q_MODE, int32_t, true>,
                                  ActualSeqLensParser<Q_MODE, int32_t>>::type;
    QSeqParserType* qActSeqLensParser_ = nullptr;

    __aicore__ inline void SetCuSeqLensParser(QSeqParserType& qParser)
    {
        this->qActSeqLensParser_ = &qParser;
    }

    attenMaskGmType attenMaskGmInt_;

    postQuantGmType postQuantScaleGm_;
    postQuantGmType postQuantOffsetGm_;
    postQuantBf16GmType postQuantScaleBf16Gm_;
    postQuantBf16GmType postQuantOffsetBf16Gm_;
    quantGmType pScaleGm_;

    flashdecodeGmType accumOutGm_;
    flashdecodeGmType softmaxFDSumGm_;
    flashdecodeGmType softmaxFDMaxGm_;

    // ub
    TBuf<> commonTBuf_; // common的复用空间
    FastStage1OutQue stage1OutQue_[S2_SUB_LOOP_NUM];
    TBuf<> pairedPScale_[S2_SUB_LOOP_NUM];
    TQue<QuePosition::VECIN, 1> attenMaskInQue_[2];
    TBuf<> stage2OutBuf_;
    // V2_DN 尾轮转置中转：
    //   dV<=128：两个 mTile 各占一槽（64 行整块），尾轮两个 tile 可并行 VF/搬出；
    //   dV==256：两 tile 共用一槽 16KB（UB 放不下双份）：
    //     非 FD 输出 bf16：按列半区 [0,128)/[128,256) 分两次，各算 64 行 × 128 列（每次 8 个列组），
    //       ROW_GROUPS=8 写满全部 64 行；两半合计只做一次 16 组×64 行计算，不再按行重复。
    //     FD 输出 fp32 workspace 每行 1KB -> 仍按 16 行分段。
    static constexpr bool V2_DN_SEG = V2_DN && ((uint32_t)dVTemplateType > 128U);
    static constexpr uint32_t dnTransRows =
        V2_DN_SEG ? (FLASH_DECODE ? (mBaseSize / 4U) : (mBaseSize / 2U)) : mBaseSize;
    static constexpr uint32_t dnTransSlotBytes =
        dnTransRows * dTemplateAlign64 * (FLASH_DECODE ? sizeof(T) : sizeof(OUTPUT_T));
    // 尾轮散写要发出的 8 行组数：槽有几行就发几组（32 行 -> 4 组）
    static constexpr uint16_t transRowGroups = V2_DN_SEG ? 4U : 8U;
    TBuf<> dnTransBuf_[2];
    TEventID mte3ToVId_[2]; // 存放MTE3_V的eventId, 2份表示可能存在pingpong
    TEventID vToMte3Id_[2]; // 存放V_MTE3的eventId, 2份表示可能存在pingpong
    // V2_DN_SEG 双槽输出：第二半列直接写入本 tile 已被第一半列消费完的 acc 前半区，
    // 作为独立 MTE3 源；accOutToVId_ 按 mTileIdx 保护该区域在下一次 V2 覆写前完成搬出。
    TEventID accOutToVId_[2];
    TBuf<> softmaxMaxBuf_[PRELOAD_N + 1];
    TBuf<> softmaxSumBuf_[PRELOAD_N + 1];
    TBuf<> softmaxExpBuf_[PRELOAD_N + 1];
    TBuf<> preLoopMaxBuf_;
    TBuf<> preLoopSumBuf_;
    TBuf<> firstLoopSumBuf_;
    TBuf<> vselrIndexesBuf_[4];
    TBuf<> mm2InBuf_;
    /* 用来做Broadcast[S1,1]->[S2,8]的临时UB区域 */
    TQue<QuePosition::VECOUT, 1> maxBrdcst_;
    TQue<QuePosition::VECOUT, 1> sumBrdcst_;

    TBuf<> lseTmpBuff_;
    TQue<QuePosition::VECOUT, 1> softmaxLseQueue_;
    TQue<QuePosition::VECOUT, 1> FDResOutputQue_;
    TQue<QuePosition::VECIN, 1> accumOutInputQue_;
    TQue<QuePosition::VECIN, 1> postQuantScaleQue_;  // postQuant
    TQue<QuePosition::VECIN, 1> postQuantOffsetQue_; // postQuant

    // 128 行调度单位拆成两个 64 行计算 tile，每个 tile 的 softmax 状态各占 mBaseSize 个 float。
    static constexpr uint32_t mScheduleSize = 128U;
    // 每个 softmax 状态槽：mScheduleSize 行 FP32（两个 64 行 tile 各 256B）；sum/max/exp 及跨子循环临时槽共用。
    static constexpr uint32_t SOFTMAX_STATE_SLOT_BYTES = mScheduleSize * sizeof(float);
    // FD 广播槽：mScheduleSize 行，每行广播为 QFA_FD_BROADCAST_ELEMENTS 个 FP32（一个 32B block）。
    static constexpr uint32_t FD_BROADCAST_BUF_BYTES = mScheduleSize * QFA_FD_BROADCAST_ELEMENTS * sizeof(float);
    static __aicore__ inline uint32_t GetStateOffset(const RunInfoX& info)
    {
        return info.mTileIdx * mBaseSize;
    }
    static constexpr uint32_t MAIN_STAGE1_BYTES = ((s2SplitSize >> 2) | 1U) * 32U * 8U;
    static constexpr uint32_t FIRST_STAGE1_BYTES = HAS_V_TAIL &&
                                                           QFA_BF16_ELEMENT_BYTES * (mBaseSize + 1U) * QFA_VTAIL_SIZE >
                                                               MAIN_STAGE1_BYTES ?
                                                       QFA_BF16_ELEMENT_BYTES*(mBaseSize + 1U) * QFA_VTAIL_SIZE :
                                                       MAIN_STAGE1_BYTES;

    const ConstInfoX& constInfo_;
    T negativeFloatScalar_;
    float pScaleValue_{1.0f};
    bool isSkipMask_{false};
    uint32_t minValue_{NEGATIVE_MIN_VALUE_FP32_LN2};

    // LocalTensor views of fixed UB buffers, built once after InitBuffer. The buffer addresses
    // do not change afterwards, so V1 can reuse these descriptors instead of rebuilding TBuf
    // views (and rewriting their dataLen) on every call.
    LocalTensor<float> softmaxSumUbBase_[PRELOAD_N + 1];
    LocalTensor<float> softmaxMaxUbBase_[PRELOAD_N + 1];
    LocalTensor<T> softmaxExpUbBase_[PRELOAD_N + 1];
    LocalTensor<float> preLoopMaxUbBase_;
    LocalTensor<float> preLoopSumUbBase_;
    LocalTensor<float> firstLoopSumUbBase_;
    LocalTensor<uint8_t> vselrIndexesUbBase_;
    LocalTensor<fp8_e8m0_t> pairedPScaleUbBase_[S2_SUB_LOOP_NUM];

    // ==================== Functions ======================
    __aicore__ inline QuantFlashAttnBlockVecMxfp8(ConstInfoX& constInfo)
        : constInfo_(constInfo){};

    __aicore__ inline void InitVecBlock(TPipe* pipe, __gm__ uint8_t* actualSeqQlenAddr,
                                        __gm__ uint8_t* actualSeqKvlenAddr, __gm__ uint8_t* pScale,
                                        __gm__ uint8_t* attenMask, __gm__ uint8_t* softmaxLse,
                                        __gm__ uint8_t* attentionOut, __gm__ uint8_t* workspace)
    {
        tPipe_ = pipe;
        uint32_t negativeMinValueBits = NEGATIVE_MIN_VALUE_FP32_LN2;
        this->negativeFloatScalar_ = *((T*)&negativeMinValueBits);
        InitVecInput(actualSeqQlenAddr, actualSeqKvlenAddr, pScale, attenMask, softmaxLse, attentionOut, workspace);
    }

    __aicore__ inline void InitVecInput(__gm__ uint8_t* actualSeqQlenAddr, __gm__ uint8_t* actualSeqKvlenAddr,
                                        __gm__ uint8_t* pScale, __gm__ uint8_t* attenMask, __gm__ uint8_t* softmaxLse,
                                        __gm__ uint8_t* attentionOut, __gm__ uint8_t* workspace)
    {
        this->attentionOutGm_.SetGlobalBuffer((__gm__ OUTPUT_T*)attentionOut);
        if (constInfo_.isSoftmaxLseEnable) {
            softmaxLseGm_.SetGlobalBuffer((__gm__ float*)softmaxLse);
        }

        uint64_t actualLenQSize =
            (layout == LayOutTypeEnum::LAYOUT_TND) ? constInfo_.cuSeqLensQSize : constInfo_.seqUsedQSize;
        actualSeqLengthsGmQ_.SetGlobalBuffer((__gm__ int32_t*)actualSeqQlenAddr, actualLenQSize);

        if constexpr (HAS_MASK) {
            attenMaskGmInt_.SetGlobalBuffer((__gm__ uint8_t*)attenMask);
        }
        if constexpr (isFp8) {
            if (pScale != nullptr) {
                pScaleGm_.SetGlobalBuffer((__gm__ float*)pScale);
                pScaleValue_ = this->pScaleGm_.GetValue(0);
            }
        }

        if constexpr (FLASH_DECODE) {
            if (constInfo_.enableFlashDecode) {
                accumOutGm_.SetGlobalBuffer((__gm__ float*)workspace);
                softmaxFDSumGm_.SetGlobalBuffer((__gm__ float*)workspace + constInfo_.accumOutSize);
                softmaxFDMaxGm_.SetGlobalBuffer((__gm__ float*)workspace + constInfo_.accumOutSize +
                                                constInfo_.logSumExpSize);
            }
        }
    }

    __aicore__ inline void ProcessVec1(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD>& outputBuf,
                                       Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& bmm1ResBuf,
                                       const RunInfoX& runInfo, uint32_t subLoop)
    {
        bmm1ResBuf.WaitCrossCore();
        if (unlikely(runInfo.actVecMSize == 0)) {
            bmm1ResBuf.SetCrossCore();
            if (((runInfo.actSingleLoopS2Size > s2SplitSize) && (subLoop % S2_SUB_LOOP_NUM == 1)) ||
                (runInfo.actSingleLoopS2Size <= s2SplitSize)) {
                if (runInfo.isLastMTile) {
                    outputBuf.SetCrossCore();
                }
            }
            return;
        }
        if constexpr (HAS_V_TAIL) {
            if (runInfo.isVtailTask) {
                ProcessVec1Tail(outputBuf, bmm1ResBuf, runInfo);
                return;
            }
        }
        ProcessVec1Dn(outputBuf, bmm1ResBuf, runInfo, subLoop);
    }

    __aicore__ inline void ClearOutput()
    {
        if (IsInitAttentionOutGm()) {
            // SetFlag<AscendC::HardEvent::MTE3_V>(initOutputEventId); // 释放剩余ub
            InitOutputSingleCore();
            if (constInfo_.isSoftmaxLseEnable) {
                SyncAll();
                InitLseOutputSingleCore();
            }
            // SetFlag<AscendC::HardEvent::MTE3_V>(initOutputEventId); // 释放剩余ub
            SyncAll();
        }
    }

    __aicore__ inline bool IsInitAttentionOutGm()
    {
        return constInfo_.needInitOutput;
    }

    __aicore__ inline void InitOutputSingleCore()
    {
        int64_t tSize = constInfo_.bSize * constInfo_.s1Size;
        if constexpr (layout == LayOutTypeEnum::LAYOUT_TND || layout == LayOutTypeEnum::LAYOUT_NTD ||
                      layout == LayOutTypeEnum::LAYOUT_NTD_TND) {
            tSize = qActSeqLensParser_->GetTSize();
        }
        int64_t totalOutputSize = tSize * constInfo_.realN2Size * constInfo_.realGSize * constInfo_.dSizeV;
        if constexpr (POST_QUANT) {
            totalOutputSize /= 2; // 2 : post-quant output is 1 byte, init as half (2 bytes)
        }
        int64_t singleCoreSize = (totalOutputSize + constInfo_.coreNum - 1) / constInfo_.coreNum;
        int64_t tailSize = totalOutputSize - constInfo_.aivIdx * singleCoreSize;
        int64_t singleInitOutputSize = tailSize < singleCoreSize ? tailSize : singleCoreSize;

        if (singleInitOutputSize > 0) {
            // WaitFlag<AscendC::HardEvent::MTE3_V>(initOutputEventId);
            if constexpr (IsSameType<OUT_T, int8_t>::value) {
                GlobalTensor<half> attentionOutTmpGm;
                attentionOutTmpGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(attentionOutGm_.GetPhyAddr(0)));
                matmul::InitOutput<half>(attentionOutTmpGm[constInfo_.aivIdx * singleCoreSize], singleInitOutputSize,
                                         0);
            } else {
                matmul::InitOutput<OUT_T>(attentionOutGm_[constInfo_.aivIdx * singleCoreSize], singleInitOutputSize, 0);
            }
            // SetFlag<AscendC::HardEvent::MTE3_V>(initOutputEventId);
        }
    }

    __aicore__ inline void InitLseOutputSingleCore()
    {
        int64_t tSize = constInfo_.bSize * constInfo_.s1Size;
        if constexpr (layout == LayOutTypeEnum::LAYOUT_TND || layout == LayOutTypeEnum::LAYOUT_NTD ||
                      layout == LayOutTypeEnum::LAYOUT_NTD_TND) {
            tSize = qActSeqLensParser_->GetTSize();
        }
        int64_t totalOutputSize = tSize * constInfo_.realN2Size * constInfo_.realGSize;
        int64_t singleCoreSize = (totalOutputSize + constInfo_.coreNum - 1) / constInfo_.coreNum; // 2 means c:v = 1:2
        int64_t tailSize = totalOutputSize - constInfo_.aivIdx * singleCoreSize;
        int64_t singleInitOutputSize = tailSize < singleCoreSize ? tailSize : singleCoreSize;

        if (singleInitOutputSize > 0) {
            // WaitFlag<AscendC::HardEvent::MTE3_V>(initOutputEventId);
            matmul::InitOutput<float>(softmaxLseGm_[constInfo_.aivIdx * singleCoreSize], singleInitOutputSize,
                                      3e+99); // 3e+99: set the value of invalid batch to inf
            // SetFlag<AscendC::HardEvent::MTE3_V>(initOutputEventId);
        }
    }

    // =================================Private Functions=================================

    // 首轮 S2 前初始化 online-softmax 状态，使首块也统一走 Update VF。
    // sum/max 槽按 mloop 三轮转，两个 mTile 共享同一槽，仅重置当前 tile 的 mBaseSize 行。
    // max=negativeFloatScalar_、sum=0 使 Update 中 scale_old=exp(old_max-new_max) 下溢为 0、
    // new_sum=old_sum*scale_old+cur，与 NoUpdate 的结果逐位一致（也避免向向量单元送入 inf）。
    // preLoop/firstLoop 在 subLoop0 中先写后读。
    __aicore__ inline void ResetSoftmaxBuffer(const RunInfoX& runInfo)
    {
        constexpr uint32_t softmaxElemCount = mBaseSize;
        uint32_t slot = runInfo.mloop % (PRELOAD_N + 1);
        uint32_t offset = GetStateOffset(runInfo);
        LocalTensor<float> sumUb = this->softmaxSumUbBase_[slot][offset];
        LocalTensor<float> maxUb = this->softmaxMaxUbBase_[slot][offset];
        Duplicate<float>(sumUb, 0.0f, softmaxElemCount);
        Duplicate<float>(maxUb, static_cast<float>(negativeFloatScalar_), softmaxElemCount);
    }

    __aicore__ inline void ProcessVec1Dn(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD>& outputBuf,
                                         Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& bmm1ResBuf,
                                         const RunInfoX& runInfo, uint32_t subLoop)
    {
        int64_t maskLine = 0;
        int64_t maskLineRaw = 0;
        if constexpr (HAS_MASK) {
            maskLineRaw = ComputeMaskLineDN(runInfo, subLoop);
        }
        uint32_t softmaxBufIdx = runInfo.mloop % (PRELOAD_N + 1);
        uint32_t expBufIdx = runInfo.loop % (PRELOAD_N + 1);
        // 每个子循环独占一个槽，两个 M tile 复用同一组槽；复用时由队列等待上一次 P 搬出完成。
        const uint32_t stage1Offset = subLoop;

        const uint32_t stateOff = GetStateOffset(runInfo);
        LocalTensor<float> sumUb = this->softmaxSumUbBase_[softmaxBufIdx][stateOff];
        LocalTensor<float> maxUb = this->softmaxMaxUbBase_[softmaxBufIdx][stateOff];
        const LocalTensor<float>& preLoopMaxUb = this->preLoopMaxUbBase_;
        const LocalTensor<float>& preLoopSumUb = this->preLoopSumUbBase_;
        const LocalTensor<float>& firstLoopSumUb = this->firstLoopSumUbBase_;
        LocalTensor<T> expUb = this->softmaxExpUbBase_[expBufIdx][stateOff];

        LocalTensor<T> mmRes = bmm1ResBuf.template GetTensor<T>();
        auto& stage1OutQue = this->stage1OutQue_[stage1Offset];
        stage1OutQue.FastAlloc();
        LocalTensor<INPUT_T> stage1CastTensor = stage1OutQue.template FastTensor<INPUT_T>();
        const LocalTensor<fp8_e8m0_t>& pScaleSubLoop0Tensor = this->pairedPScaleUbBase_[stage1Offset];

        float descaleQK = 1.0;
        static constexpr int32_t s2BaseSizeCur = s2BaseSize >> 1;
        uint32_t s2CalcSize = runInfo.actSingleLoopS2Size;
        if (runInfo.actSingleLoopS2Size > s2SplitSize) {
            s2CalcSize = subLoop == 0 ? s2BaseSizeCur : runInfo.actSingleLoopS2Size - s2BaseSizeCur;
        }
        // 63/6: 向上对齐到 64（63 为掩码，6 为 log2(64)），与 64 元素寄存器的 LoadAlign/StoreAlign 粒度匹配
        const uint32_t mAlign64ForVf = (runInfo.actMSizeAlign32 + 63) >> 6 << 6;
        const uint32_t nVf = runInfo.actSingleLoopS2SizeAlign / S2_SUB_LOOP_NUM;
        const T scaleVf = static_cast<T>(constInfo_.scaleValue);
        const LocalTensor<uint8_t>& vselrIndexesUb = this->vselrIndexesUbBase_;
        if (unlikely(runInfo.isFirstS2Loop) && subLoop == 0) {
            ResetSoftmaxBuffer(runInfo);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (unlikely(!isSkipMask_)) {
            if constexpr (HAS_MASK) {
                // Saturate only when the masked VF is actually launched.
                maskLine = AttentionCommon::Min(AttentionCommon::Max(maskLineRaw, -static_cast<int64_t>(mBaseSize) - 1),
                                                static_cast<int64_t>(s2SplitSize) + 1);
            }
            FaVectorApi::ProcessVec1VfDnMxfp8<T, INPUT_T, true, hasAtten, s2BaseSizeCur>(
                stage1CastTensor, sumUb, maxUb, mmRes, expUb, vselrIndexesUb, pScaleSubLoop0Tensor, mAlign64ForVf, nVf,
                s2CalcSize, scaleVf, descaleQK, pScaleValue_, negativeFloatScalar_, 0.0F, preLoopMaxUb, preLoopSumUb,
                firstLoopSumUb, subLoop, maskLine);
        } else {
            FaVectorApi::ProcessVec1VfDnMxfp8<T, INPUT_T, true, false, s2BaseSizeCur>(
                stage1CastTensor, sumUb, maxUb, mmRes, expUb, vselrIndexesUb, pScaleSubLoop0Tensor, mAlign64ForVf, nVf,
                s2CalcSize, scaleVf, descaleQK, pScaleValue_, negativeFloatScalar_, 0.0F, preLoopMaxUb, preLoopSumUb,
                firstLoopSumUb, subLoop, maskLine);
        }
        bmm1ResBuf.SetCrossCore();

        stage1OutQue.FastEnQue();
        stage1OutQue.FastDeQue();
        //-------------------------Data copy to l1-------------------------
        constexpr uint32_t pHalfBytes = QfaPBufferLayout<mBaseSize, s2BaseSize, hasVTail>::SLOT_BYTES;
        const uint32_t pChildOffset = runInfo.mTileIdx * pHalfBytes;
        uint64_t pScaleL1Offset = mBaseSize * s2BaseSize; // PScale在L1P的偏移量（单位：元素）
        LocalTensor<fp8_e8m0_t> mm2AScaleL1Tensor =
            outputBuf.GetTensor<fp8_e8m0_t>(pChildOffset / sizeof(fp8_e8m0_t) + pScaleL1Offset);
        constexpr uint64_t pScaleDataLen = (mBaseSize >> 1) * s2BaseSizeCur / MXFP_GROUP_SIZE;
        constexpr uint16_t pScaleDstStride = s2BaseSizeCur / MXFP_GROUP_SIZE / 2 - 1;
        constexpr uint16_t copyTimes = s2BaseSizeCur / MXFP_GROUP_SIZE / 2;
        uint64_t vecOffset = constInfo_.subBlockIdx * pScaleDataLen;
        if ((runInfo.actSingleLoopS2Size > s2SplitSize) && (subLoop % S2_SUB_LOOP_NUM == 1)) {
            for (uint16_t i = 0; i < copyTimes; i++) {
                // 32: 目的地址偏移步长，BYTE_BLOCK（32B） / sizeof(fp8_e8m0_t) = 32
                DataCopy(mm2AScaleL1Tensor[vecOffset + i * 32], pScaleSubLoop0Tensor, {4, 1, 0, pScaleDstStride});
            }
        }
        LocalTensor<INPUT_T> mm2AL1Tensor = outputBuf.GetTensor<INPUT_T>(pChildOffset / sizeof(INPUT_T));
        int64_t subLoopOffset = s2BaseSizeCur * mBaseSize * subLoop;
        constexpr uint16_t elementSize = 32;
        constexpr uint32_t singleProcessSOuterSize = mBaseSize;
        constexpr uint32_t actCopyCount = (singleProcessSOuterSize + elementSize - 1) / elementSize;
        uint32_t s2RealSizeAlign = (((runInfo.actSingleLoopS2Size + 63) >> 6) << 6);
        // stage1 UB布局: 16行数据连续+32B间隙为一个superblock, 间距R*32B, R = s2BaseSizeCur/2+1,
        // 与VF侧 blockStride = ubN>>1|1 (ubN=s2BaseSizeCur) 保持一致: D<=128时R=65, D=256时R=33
        constexpr uint16_t stage1RowStride32B = (s2BaseSizeCur >> 2U) | 1U;
        constexpr uint32_t stage1RowStrideByte = stage1RowStride32B << 5;
        for (uint32_t i = 0; i < actCopyCount; i++) {
            uint32_t dstOffset = 32 * s2BaseSizeCur * i + subLoopOffset;
            uint32_t srcOffset = i * stage1RowStrideByte;
            DataCopy(mm2AL1Tensor[dstOffset], stage1CastTensor[srcOffset],
                     {4, s2BaseSizeCur / 4, s2BaseSizeCur / 4 + 2, 0});
        }
        //-----------------------------------------------------------------
        stage1OutQue.FastFree();

        if (((runInfo.actSingleLoopS2Size > s2SplitSize) && (subLoop % S2_SUB_LOOP_NUM == 1)) ||
            (runInfo.actSingleLoopS2Size <= s2SplitSize)) {
            if (runInfo.isLastMTile) {
                outputBuf.SetCrossCore();
            }
        }
        if (unlikely(runInfo.isLastS2Loop)) {
            SoftmaxDataCopyOut(runInfo, sumUb, maxUb);
        }
        return;
    }

    __aicore__ inline void CopyTailMask(LocalTensor<uint8_t>& maskUb, const RunInfoX& runInfo)
    {
        MaskInfo info;
        info.gs1StartIdx = runInfo.gS1Idx;
        info.gs1dealNum = runInfo.actMSize;
        info.s1Size = runInfo.actS1Size;
        info.gSize = constInfo_.realGSize;
        info.s2StartIdx = runInfo.s2Idx;
        info.s2dealNum = runInfo.kvTailLen;
        info.s2Size = runInfo.actS2Size;
        info.nBaseSize = QFA_VTAIL_SIZE;
        info.preToken = constInfo_.preTokens;
        info.nextToken = constInfo_.nextTokens;
        info.sparseMode = static_cast<SparseMode>(constInfo_.sparseMode);
        info.batchIdx = constInfo_.attenMaskBatch == 1 ? 0 : runInfo.bIdx;
        info.attenMaskBatchStride = constInfo_.attenMaskS1Size * constInfo_.attenMaskS2Size;
        info.attenMaskS1Stride = constInfo_.attenMaskS2Size;
        info.maskValue = negativeIntScalar_;
        info.maskFormat = MASK_LAYOUT;
        info.attenMaskType = MASK_BOOL;
        // 逐个逻辑查询行显式搬运；尤其是行跨度为 64 字节的 DN 路径，
        // 不能使用原来按 128/256 字节行宽复制的 MaskUbCopyS1G 向量函数。
        for (uint32_t row = 0; row < runInfo.actMSize; ++row) {
            uint32_t s1 = (runInfo.gS1Idx + row) / constInfo_.realGSize;
            uint64_t offset = ComputeAttenMaskOffset(info, s1, false);
            DataCopyExtParams copy;
            copy.blockCount = 1;
            copy.blockLen = runInfo.kvTailLen;
            copy.srcStride = 0;
            copy.dstStride = 0;
            // 掩码为 uint8_t：32U 按 32 字节补齐；四项为启用补值、左补 0 个、右补齐数量、补值 1（屏蔽）。
            DataCopyPadExtParams<uint8_t> pad{
                true, 0, static_cast<uint8_t>(AttentionCommon::Align(runInfo.kvTailLen, 32U) - runInfo.kvTailLen), 1U};
            // 每个查询行仍占 64 个掩码字节，真实搬入长度仅为 kvTailLen。
            DataCopyPad(maskUb[row * QFA_VTAIL_SIZE], attenMaskGmInt_[offset], copy, pad);
        }
        event_t ready = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(ready);
        WaitFlag<HardEvent::MTE2_V>(ready);
    }

    __aicore__ inline void ProcessVec1Tail(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD>& pSlot,
                                           Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& scoreSlot,
                                           const RunInfoX& runInfo)
    {
        // 2 为 BF16 每元素字节数；每个 16 列片在 UB 预留 M+1 行，64 为尾 P 对齐列数。
        // 非 D256 的第零槽保留 16640 字节；D256 尾槽在 InitBuffers 中按此 BF16 公式单独申请。
        // 下标 0 选择已有的输出队列，与 P 环形槽编号、批次或尾页号无关。
        auto storage = stage1OutQue_[0].template AllocTensor<INPUT_T>();
        LocalTensor<bfloat16_t> tailPUb = storage.template ReinterpretCast<bfloat16_t>();
        LocalTensor<uint8_t> maskUb;
        if constexpr (HAS_MASK) {
            maskUb = attenMaskInQue_[0].template AllocTensor<uint8_t>();
            CopyTailMask(maskUb, runInfo);
        }
        // PRELOAD_N+1=3 是状态环深度：sum/max 按输出块 mloop 复用，exp 按 S2 任务 loop 轮转。
        // 这三个状态槽与有尾路径的四个 P 槽用途不同。
        LocalTensor<float> sum =
            softmaxSumBuf_[runInfo.mloop % (PRELOAD_N + 1U)].template Get<float>()[GetStateOffset(runInfo)];
        LocalTensor<float> max =
            softmaxMaxBuf_[runInfo.mloop % (PRELOAD_N + 1U)].template Get<float>()[GetStateOffset(runInfo)];
        LocalTensor<float> exp =
            softmaxExpBuf_[runInfo.loop % (PRELOAD_N + 1U)].template Get<float>()[GetStateOffset(runInfo)];
        LocalTensor<float> scores = scoreSlot.template GetTensor<float>();
        float maskedScore = negativeFloatScalar_ * constInfo_.scaleValue;
        if (runInfo.isFirstS2Loop) {
            SoftmaxMxfp8VTail<mBaseSize, QFA_VTAIL_SIZE, false, HAS_MASK>(
                tailPUb, sum, max, scores, exp, maskUb, runInfo.actMSize, runInfo.kvTailLen, constInfo_.scaleValue,
                maskedScore, *reinterpret_cast<float*>(&minValue_), pScaleValue_);
        } else {
            SoftmaxMxfp8VTail<mBaseSize, QFA_VTAIL_SIZE, true, HAS_MASK>(
                tailPUb, sum, max, scores, exp, maskUb, runInfo.actMSize, runInfo.kvTailLen, constInfo_.scaleValue,
                maskedScore, *reinterpret_cast<float*>(&minValue_), pScaleValue_);
        }
        scoreSlot.SetCrossCore();
        if constexpr (HAS_MASK) {
            attenMaskInQue_[0].template FreeTensor(maskUb);
        }
        stage1OutQue_[0].template EnQue(storage);
        stage1OutQue_[0].template DeQue<INPUT_T>();
        // TAIL_OFFSET 以字节计；除以 2 后转换为 BF16 元素偏移。
        constexpr uint32_t tailOffset = QfaPBufferLayout<mBaseSize, s2BaseSize, hasVTail>::TAIL_OFFSET / 2U;
        LocalTensor<bfloat16_t> tailPL1 = pSlot.template GetTensor<bfloat16_t>(
            runInfo.mTileIdx * QfaPBufferLayout<mBaseSize, s2BaseSize, hasVTail>::SLOT_BYTES / sizeof(bfloat16_t) +
            tailOffset);
        // 15=16-1，按 16 行向上取整搬运；逻辑有效行数仍为 actMSize。
        uint16_t rows = (runInfo.actMSize + 15U) / 16U * 16U;
        // 64 列分成 4 组，每组 16 个 BF16（32 字节）；blockLen=rows，单位为 32 字节块。
        // 源跨度 M+1、目标跨度 M，减去已搬 rows 后的两个值分别是源/目的组间跳过块数。
        DataCopy(tailPL1, tailPUb, {4U, rows, (uint16_t)(mBaseSize + 1U - rows), (uint16_t)(mBaseSize - rows)});
        stage1OutQue_[0].template FreeTensor(storage);
        if (runInfo.isLastMTile) {
            pSlot.SetCrossCore();
        }
        if (runInfo.isLastS2Loop) {
            SoftmaxDataCopyOut(runInfo, sum, max);
        }
    }

    __aicore__ inline void SoftmaxDataCopyOut(const RunInfoX& runInfo, LocalTensor<float>& sumUb,
                                              LocalTensor<float>& maxUb)
    {
        if constexpr (FLASH_DECODE) {
            if (constInfo_.enableFlashDecode && runInfo.isS2SplitCore) {
                ComputeLogSumExpAndCopyToGm(runInfo, sumUb, maxUb);
            }
        }

        if constexpr (FLASH_DECODE) {
            if (!(constInfo_.enableFlashDecode && runInfo.isS2SplitCore) && constInfo_.isSoftmaxLseEnable) {
                SoftmaxLseCopyOut(sumUb, maxUb, runInfo);
            }
        } else {
            if (constInfo_.isSoftmaxLseEnable) {
                SoftmaxLseCopyOut(sumUb, maxUb, runInfo);
            }
        }
    }

    __aicore__ inline void UpdateMinCheckValue()
    {
        LocalTensor<float> minValueUb = commonTBuf_.template Get<float>();
        TEventID minCheckEventId = GetTPipePtr()->FetchEventID(HardEvent::V_S);
        UpdateMinCheckValueVF<USE_DN>((__ubuf__ float*)minValueUb.GetPhyAddr(), *((float*)&minValue_),
                                      constInfo_.scaleValue, pScaleValue_);
        SetFlag<HardEvent::V_S>(minCheckEventId);
        WaitFlag<HardEvent::V_S>(minCheckEventId);
        float min = minValueUb.GetValue(0);
        minValue_ = static_cast<uint32_t>(*reinterpret_cast<int32_t*>(&min));
    }

    __aicore__ inline void SoftmaxLseCopyOut(LocalTensor<float>& softmaxSumTmp, LocalTensor<float>& softmaxMaxTmp,
                                             const RunInfoX& runInfo)
    {
        if (unlikely(runInfo.actVecMSize == 0)) {
            return;
        }

        uint32_t vecMSize = runInfo.actVecMSize;
        uint32_t gmDealRowCount = runInfo.actVecMSize;
        if (gmDealRowCount == 0) {
            return;
        }

        uint32_t vecMIdx = runInfo.gS1Idx + runInfo.vecMbaseIdx;
        LocalTensor<float> lseUb = this->softmaxLseQueue_.template AllocTensor<float>();
        ComputeLseOutputVF(lseUb, softmaxSumTmp, softmaxMaxTmp, vecMSize, minValue_);
        softmaxLseQueue_.template EnQue(lseUb);
        softmaxLseQueue_.DeQue<float>();

        if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
            uint32_t prefixBS1 = qActSeqLensParser_->GetTBase(runInfo.bIdx);
            uint64_t bN2Offset = runInfo.realN2Idx * constInfo_.realGSize * constInfo_.t1Size + prefixBS1;
            DataCopySoftmaxLseTNDtoNTArch35NoGS1Merge<T, ConstInfoX>(softmaxLseGm_, lseUb, bN2Offset, vecMIdx,
                                                                     gmDealRowCount, constInfo_);
        } else if constexpr (layout == LayOutTypeEnum::LAYOUT_NTD) {
            uint32_t prefixBS1 = qActSeqLensParser_->GetTBase(runInfo.bIdx);
            uint32_t s1Size = qActSeqLensParser_->GetActualSeqLength(runInfo.bIdx);
            uint64_t bN2Offset = prefixBS1 * constInfo_.n2Size * constInfo_.gSize + runInfo.n2Idx * constInfo_.gSize;
            DataCopySoftmaxLseNTDArch35<T, ConstInfoX>(softmaxLseGm_, lseUb, bN2Offset, vecMIdx, gmDealRowCount,
                                                       constInfo_, s1Size);
        } else if constexpr (layout == LayOutTypeEnum::LAYOUT_BSH) {
            uint64_t bN2Offset =
                static_cast<uint64_t>(runInfo.bIdx) * constInfo_.realN2Size * constInfo_.realGSize * constInfo_.s1Size +
                static_cast<uint64_t>(runInfo.realN2Idx) * constInfo_.realGSize * constInfo_.s1Size;
            uint64_t qActSeqLens = qActSeqLensParser_->GetActualSeqLength(runInfo.bIdx);
            uint64_t s1LeftPaddingSize = 0;
            DataCopySoftmaxLseBSNDArch35<T, ConstInfoX>(softmaxLseGm_, lseUb, bN2Offset, vecMIdx, gmDealRowCount,
                                                        constInfo_, s1LeftPaddingSize);
        } else { // BNSD
            uint64_t bN2Offset =
                static_cast<uint64_t>(runInfo.bIdx) * constInfo_.realN2Size * constInfo_.realGSize * constInfo_.s1Size +
                static_cast<uint64_t>(runInfo.realN2Idx) * constInfo_.realGSize * constInfo_.s1Size;
            uint64_t qActSeqLens = qActSeqLensParser_->GetActualSeqLength(runInfo.bIdx);
            uint64_t s1LeftPaddingSize = 0;
            DataCopySoftmaxLseBNSDArch35<T, ConstInfoX>(softmaxLseGm_, lseUb, bN2Offset, vecMIdx, gmDealRowCount,
                                                        constInfo_, qActSeqLens, s1LeftPaddingSize);
        }

        softmaxLseQueue_.FreeTensor(lseUb);
    }

    __aicore__ inline void ProcessVec2OnUb(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& bmm2ResBuf,
                                           const RunInfoX& runInfo)
    {
        if (unlikely(runInfo.actVecMSize == 0)) {
            bmm2ResBuf.SetCrossCore();
            return;
        }

        uint32_t vecMSize = runInfo.actVecMSize;
        int64_t vec2CalcSize = vecMSize * dTemplateAlign64;
        constexpr float deSCaleVValue = 1.0f;

        LocalTensor<T> vec2ResUb =
            this->stage2OutBuf_.template Get<T>()[runInfo.mTileIdx * mBaseSize * dTemplateAlign64];
        LocalTensor<T> mmRes = bmm2ResBuf.template GetTensor<T>();
        // 两个 mTile 各自占 stage2OutBuf_ 的一半；尾轮转置中转 dnTransBuf_ 也按 mTileIdx 分开，
        // 因此 V2_DN 的 MTE3_V credit 按 mTileIdx 独立，tile1 的 VF 不必等 tile0 搬出。
        // V 排空（V_MTE3）是尾轮内自旋的 Set/Wait 对，两个 tile 共用一个 event 即可。
        TEventID mte3ToVId = mte3ToVId_[runInfo.mTileIdx];
        if constexpr (!V2_DN) {
            WaitFlag<HardEvent::MTE3_V>(mte3ToVId);
        }
        if constexpr (V2_DN) {
            bool accOutSet = false;
            if constexpr (V2_DN_SEG) {
                // 上一次尾轮第二半列从本 tile acc 前半区搬出完成前，不能覆写 vec2ResUb。
                WaitFlag<HardEvent::MTE3_V>(accOutToVId_[runInfo.mTileIdx]);
            }
            // DN 布局：acc[d * mBaseSize + m]，d 为 dV 列，m 为 64 行。
            uint16_t dnColumns = (uint16_t)(((constInfo_.dSizeV + 15U) >> 4) << 4);
            if (unlikely(runInfo.isFirstS2Loop)) {
                // 首轮仅搬运 DN 的 BMM2 结果
                DataCopy(vec2ResUb, mmRes, (uint32_t)dnColumns * mBaseSize);
            } else {
                LocalTensor<T> expUb = this->softmaxExpUbBase_[runInfo.loop % (PRELOAD_N + 1)][GetStateOffset(runInfo)];
                FlashUpdateDn(vec2ResUb, mmRes, expUb, vecMSize, dnColumns);
            }
            bmm2ResBuf.SetCrossCore();
            if (unlikely(runInfo.isLastS2Loop)) {
                LocalTensor<float> sumUb =
                    this->softmaxSumUbBase_[runInfo.mloop % (PRELOAD_N + 1)][GetStateOffset(runInfo)];
                uint32_t dealRowCount = runInfo.actVecMSize;
                bool isFdSplit = false;
                if constexpr (FLASH_DECODE) {
                    isFdSplit = constInfo_.enableFlashDecode && runInfo.isS2SplitCore;
                    if (isFdSplit && likely(dealRowCount > 0)) {
                        // FD 切分行：转置回 fp32 行主序写 workspace
                        if constexpr (V2_DN_SEG) {
                            // dV==256：两 tile 共用一槽，按 16 行分段写同一个 16KB 槽
                            LocalTensor<float> fdOutUb = dnTransBuf_[0].template Get<float>();
                            uint32_t segOffset = 0U;
                            do {
                                uint32_t segRest = dealRowCount - segOffset;
                                uint32_t segRows = (segRest > dnTransRows) ? dnTransRows : segRest;
                                // 等本槽上一段的 MTE3 搬出完成
                                WaitFlag<HardEvent::MTE3_V>(mte3ToVId_[0]);
                                FlashOutputDnWorkspace(fdOutUb, vec2ResUb[segOffset], sumUb[segOffset],
                                                       (uint16_t)segRows, (uint16_t)constInfo_.dSizeV,
                                                       (uint16_t)dTemplateAlign64);
                                Bmm2ResForFDCopyOut(runInfo, fdOutUb, segOffset, segRows);
                                SetFlag<HardEvent::MTE3_V>(mte3ToVId_[0]);
                                segOffset += segRows;
                            } while (segOffset < dealRowCount);
                        } else {
                            LocalTensor<float> fdOutUb = dnTransBuf_[runInfo.mTileIdx].template Get<float>();
                            // 每个 tile 独占一槽，只需等本 tile 上一次（上一个 Q block）的 MTE3 搬出完成
                            WaitFlag<HardEvent::MTE3_V>(mte3ToVId);
                            FlashOutputDnWorkspace(fdOutUb, vec2ResUb, sumUb, (uint16_t)vecMSize,
                                                   (uint16_t)constInfo_.dSizeV, (uint16_t)dTemplateAlign64);
                            Bmm2ResForFDCopyOut(runInfo, fdOutUb, 0, vecMSize);
                            SetFlag<HardEvent::MTE3_V>(mte3ToVId);
                        }
                    }
                }
                if (!isFdSplit && likely(dealRowCount > 0)) {
                    // 尾轮：归一 + Cast + 转置 + 搬出
                    LocalTensor<float> maxUb =
                        this->softmaxMaxUbBase_[runInfo.mloop % (PRELOAD_N + 1)][GetStateOffset(runInfo)];
                    constexpr uint16_t dBlocks = (uint16_t)(dTemplateAlign64 / 16U);
                    uint16_t groups = (uint16_t)(dnColumns / 16U);
                    if constexpr (V2_DN_SEG) {
                        // dV==256：保持 64 行整算，按列半区切分：每半 8 个列组 × 64 行，
                        // 输出 64 行 × 128 列 row-major（bf16 共 16KB），两半合起来恰好一次完整计算。
                        // 第一半列输出到 dnTransBuf_[0]；第二半列直接复用本 tile acc 已被第一半列
                        // 消费完的前半区（不新增 UB），因此第二半列 VF 无需等待第一半列 MTE3 搬出。
                        LocalTensor<OUTPUT_T> dnOutUb = dnTransBuf_[0].template Get<OUTPUT_T>();
                        LocalTensor<OUTPUT_T> dnOutUb1;
                        dnOutUb1.SetAddr(vec2ResUb.address_);
                        constexpr uint16_t halfDBlocks = 8U; // 128 列 = 8 个 16 列块/行
                        const uint16_t totalGroups = groups;
                        const bool needRowInvalid = NeedRowInvalid(runInfo);
                        {
                            // 半列 0：等 dnTransBuf_[0] 上一次（前一 tile 半列 0）MTE3 搬出完成
                            WaitFlag<HardEvent::MTE3_V>(mte3ToVId_[0]);
                            const uint32_t halfGroups = ((uint32_t)totalGroups > 8U) ? 8U : (uint32_t)totalGroups;
                            uint32_t dCols = ((uint32_t)constInfo_.dSizeV > 128U) ? 128U : (uint32_t)constInfo_.dSizeV;
                            if (needRowInvalid) {
                                FlashUpdateDnLastTrans<OUTPUT_T, true, 8U>(dnOutUb, vec2ResUb[0], sumUb, maxUb,
                                                                           dealRowCount, 1, halfDBlocks,
                                                                           (uint16_t)halfGroups, minValue_);
                            } else {
                                FlashUpdateDnLastTrans<OUTPUT_T, false, 8U>(dnOutUb, vec2ResUb[0], sumUb, maxUb,
                                                                            dealRowCount, 0, halfDBlocks,
                                                                            (uint16_t)halfGroups, minValue_);
                            }
                            SetFlag<HardEvent::V_MTE3>(vToMte3Id_[0]);
                            WaitFlag<HardEvent::V_MTE3>(vToMte3Id_[0]);
                            Bmm2DataCopyOutTransHalf(runInfo, dnOutUb, 0U, dealRowCount, dealRowCount, 0U, 128U, dCols);
                            SetFlag<HardEvent::MTE3_V>(mte3ToVId_[0]);
                        }
                        if ((uint32_t)totalGroups > 8U) {
                            // 半列 1：输入是 acc 后半区，输出覆盖已消费完的 acc 前半区，两者不重叠。
                            uint32_t halfGroups = (uint32_t)totalGroups - 8U;
                            if (halfGroups > 8U) {
                                halfGroups = 8U;
                            }
                            uint32_t dCols =
                                ((uint32_t)constInfo_.dSizeV > 128U) ? ((uint32_t)constInfo_.dSizeV - 128U) : 0U;
                            if (dCols > 128U) {
                                dCols = 128U;
                            }
                            if (needRowInvalid) {
                                FlashUpdateDnLastTrans<OUTPUT_T, true, 8U>(dnOutUb1, vec2ResUb[128U * mBaseSize], sumUb,
                                                                           maxUb, dealRowCount, 1, halfDBlocks,
                                                                           (uint16_t)halfGroups, minValue_);
                            } else {
                                FlashUpdateDnLastTrans<OUTPUT_T, false, 8U>(dnOutUb1, vec2ResUb[128U * mBaseSize],
                                                                            sumUb, maxUb, dealRowCount, 0, halfDBlocks,
                                                                            (uint16_t)halfGroups, minValue_);
                            }
                            SetFlag<HardEvent::V_MTE3>(vToMte3Id_[0]);
                            WaitFlag<HardEvent::V_MTE3>(vToMte3Id_[0]);
                            Bmm2DataCopyOutTransHalf(runInfo, dnOutUb1, 0U, dealRowCount, dealRowCount, 128U, 128U,
                                                     dCols);
                        }
                        // 两半列均已进入 MTE3 队列；第二半列搬出完成即释放本 tile acc 前半区。
                        SetFlag<HardEvent::MTE3_V>(accOutToVId_[runInfo.mTileIdx]);
                        accOutSet = true;
                    } else {
                        // dV<=128：每个 tile 独占一槽，整块一次写完
                        LocalTensor<OUTPUT_T> dnOutUb = dnTransBuf_[runInfo.mTileIdx].template Get<OUTPUT_T>();
                        WaitFlag<HardEvent::MTE3_V>(mte3ToVId);
                        if (NeedRowInvalid(runInfo)) {
                            FlashUpdateDnLastTrans<OUTPUT_T, true>(dnOutUb, vec2ResUb, sumUb, maxUb, vecMSize, 1,
                                                                   dBlocks, groups, minValue_);
                        } else {
                            FlashUpdateDnLastTrans<OUTPUT_T, false>(dnOutUb, vec2ResUb, sumUb, maxUb, vecMSize, 0,
                                                                    dBlocks, groups, minValue_);
                        }
                        SetFlag<HardEvent::V_MTE3>(vToMte3Id_[0]);
                        WaitFlag<HardEvent::V_MTE3>(vToMte3Id_[0]);
                        Bmm2DataCopyOutTrans(runInfo, dnOutUb, 0, vecMSize, dealRowCount);
                        SetFlag<HardEvent::MTE3_V>(mte3ToVId);
                    }
                }
            }
            if constexpr (V2_DN_SEG) {
                if (!accOutSet) {
                    SetFlag<HardEvent::MTE3_V>(accOutToVId_[runInfo.mTileIdx]);
                }
            }
            return;
        }
        if (unlikely(runInfo.isFirstS2Loop)) {
            DataCopy(vec2ResUb, mmRes, vec2CalcSize);
        } else {
            LocalTensor<T> expUb = this->softmaxExpUbBase_[runInfo.loop % (PRELOAD_N + 1)][GetStateOffset(runInfo)];
            LocalTensor<T> pScaleUb;

            constexpr float deSCalePreVValue = 1.0f;
            if (likely(!runInfo.isLastS2Loop)) {
                FlashUpdateNew<T, INPUT_T, OUTPUT_T, dTemplateAlign64, false, false>(
                    vec2ResUb, mmRes, vec2ResUb, expUb, pScaleUb, vecMSize, dTemplateAlign64, 1.0f, 1.0f);
            } else {
                LocalTensor<float> sumUb =
                    this->softmaxSumUbBase_[runInfo.mloop % (PRELOAD_N + 1)][GetStateOffset(runInfo)];
                FlashUpdateLastNew<T, INPUT_T, OUTPUT_T, dTemplateAlign64, false, false>(
                    vec2ResUb, mmRes, vec2ResUb, expUb, pScaleUb, sumUb, vecMSize, dTemplateAlign64, 1.0f, 1.0f);
            }
        }
        bmm2ResBuf.SetCrossCore();
        if (unlikely(runInfo.isLastS2Loop)) {
            if (unlikely(runInfo.isFirstS2Loop)) {
                LocalTensor<float> sumUb =
                    this->softmaxSumUbBase_[runInfo.mloop % (PRELOAD_N + 1)][GetStateOffset(runInfo)];
                LastDivNew<T, INPUT_T, OUTPUT_T, dTemplateAlign64, false>(vec2ResUb, vec2ResUb, sumUb, vecMSize,
                                                                          (uint16_t)dTemplateAlign64, deSCaleVValue);
            }
            uint32_t DealRowCount = runInfo.actVecMSize;
            if (DealRowCount == 0) {
                SetFlag<HardEvent::MTE3_V>(mte3ToVId);
                return;
            }
            CopyOutAttentionOut(runInfo, vec2ResUb, 0, vecMSize, DealRowCount);
        }
        SetFlag<HardEvent::MTE3_V>(mte3ToVId);
    }

    __aicore__ inline void Bmm2ResCastAndCopyOut(const RunInfoX& runInfo, LocalTensor<T>& vec2ResUb, uint32_t mStartVec,
                                                 uint32_t mDealSize, uint32_t gmDealRowCount)
    {
        LocalTensor<OUTPUT_T> attenOut;
        int64_t dSizeAligned64 = (int64_t)dVTemplateType;

        attenOut.SetAddr(vec2ResUb.address_);

        if constexpr (!POST_QUANT) {
            RowInvalid(vec2ResUb, mStartVec, mDealSize, runInfo, dSizeAligned64);
            Cast(attenOut, vec2ResUb, RoundMode::CAST_ROUND, mDealSize * dSizeAligned64);
        } else {
            PostQuant(runInfo, attenOut, vec2ResUb, mStartVec, mDealSize, dSizeAligned64);
            RowInvalid(vec2ResUb, mStartVec, mDealSize, runInfo, dSizeAligned64);
        }
        SetFlag<HardEvent::V_MTE3>(vToMte3Id_[0]);
        WaitFlag<HardEvent::V_MTE3>(vToMte3Id_[0]);

        Bmm2DataCopyOutTrans(runInfo, attenOut, mStartVec, mDealSize, gmDealRowCount);
    }

    template <typename VEC2_RES_T>
    __aicore__ inline void PostQuant(const RunInfoX& runInfo, LocalTensor<OUTPUT_T>& attenOut,
                                     LocalTensor<VEC2_RES_T>& vec2ResUb, int64_t mStartVec, int64_t mDealSize,
                                     int64_t dSizeAligned64)
    {
        return;
    }

    __aicore__ inline void CopyOutAttentionOut(const RunInfoX& runInfo, LocalTensor<T>& vec2ResUb, uint32_t mStartVec,
                                               uint32_t mDealSize, uint32_t gmDealRowCount)
    {
        if constexpr (FLASH_DECODE) {
            if (constInfo_.enableFlashDecode && runInfo.isS2SplitCore) {
                Bmm2ResForFDCopyOut(runInfo, vec2ResUb, mStartVec, mDealSize);
            } else {
                Bmm2ResCastAndCopyOut(runInfo, vec2ResUb, mStartVec, mDealSize, gmDealRowCount);
            }
        } else {
            Bmm2ResCastAndCopyOut(runInfo, vec2ResUb, mStartVec, mDealSize, gmDealRowCount);
        }
    }

    __aicore__ inline bool CalcBlockNeedRowInvalid(const RunInfoX& runInfo, int64_t s1FirstValidToken,
                                                   int64_t s1LastValidToken)
    {
        int32_t vecMStartIdx = runInfo.gS1Idx + runInfo.vecMbaseIdx;
        int32_t vecMEndIdx = vecMStartIdx + runInfo.actVecMSize - 1;
        int32_t s1StartTdx;
        int32_t s1EndTdx;
        bool ret = false;
        if constexpr (layout == LayOutTypeEnum::LAYOUT_BSH || layout == LayOutTypeEnum::LAYOUT_SBH ||
                      layout == LayOutTypeEnum::LAYOUT_TND) {
            // S1G layout
            s1StartTdx = vecMStartIdx / constInfo_.realGSize;
            s1EndTdx = vecMEndIdx / constInfo_.realGSize;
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
                // 跨多个G
                ret = (s1StartTdx < s1FirstValidToken);
                ret = ret || (s1EndTdx < s1FirstValidToken) || (s1EndTdx > s1LastValidToken);
            }
        }
        return ret;
    }

    __aicore__ inline bool NeedRowInvalid(const RunInfoX& runInfo)
    {
        if constexpr (!HAS_MASK) {
            return false;
        } else {
            int64_t s1FirstValidToken =
                AttentionCommon::Min(AttentionCommon::Max(-runInfo.nextTokensLeftUp, 0), runInfo.actS1Size);
            int64_t s1LastValidToken = AttentionCommon::Min(
                AttentionCommon::Max(runInfo.preTokensLeftUp + runInfo.actS2Size, 0), runInfo.actS1Size);
            s1LastValidToken = AttentionCommon::Max(s1LastValidToken - 1, 0);
            bool hasValidRow = (s1FirstValidToken > 0) || (s1LastValidToken < runInfo.actS1Size);
            bool batchNeedRowInvalid = ((constInfo_.sparseMode != SparseMode::LEFT_UP_CAUSAL) &&
                                        hasValidRow); // sparse = 0 or 3 or 4，preToekens or nextTokens负数
            if (!batchNeedRowInvalid) {
                return false;
            }
            return CalcBlockNeedRowInvalid(runInfo, s1FirstValidToken, s1LastValidToken);
        }
    }

    template <typename VEC2_RES_T>
    __aicore__ inline void RowInvalid(LocalTensor<VEC2_RES_T>& vec2ResUb, int64_t mStartVec, int64_t mDealSize,
                                      const RunInfoX& runInfo, int64_t dSizeAligned64)
    {
        if constexpr (HAS_MASK) {
            if (NeedRowInvalid(runInfo)) {
                LocalTensor<float> maxTensor =
                    this->softmaxMaxUbBase_[runInfo.mloop % (PRELOAD_N + 1)][GetStateOffset(runInfo)][mStartVec];
                if constexpr (!POST_QUANT) {
                    RowInvalidUpdateVF<float>(vec2ResUb, maxTensor, mDealSize, constInfo_.dSizeV,
                                              static_cast<uint32_t>(dSizeAligned64), minValue_);
                } else {
                    uint32_t dStride =
                        CeilDiv(static_cast<uint32_t>(static_cast<uint32_t>(dSizeAligned64)), sizeof(float));
                    uint16_t dSize = CeilDiv(constInfo_.dSizeV, sizeof(float)); // w8后量化后的处理长度
                    RowInvalidUpdateVF<float>(*((LocalTensor<float>*)&vec2ResUb), maxTensor, mDealSize, dSize, dStride,
                                              minValue_);
                }
            }
        }
    }

    __aicore__ inline void Bmm2DataCopyOutTrans(const RunInfoX& info, LocalTensor<OUTPUT_T>& attenOutUb,
                                                uint32_t vecMIdx, uint32_t dealRowCount, uint32_t gmDealRowCount)
    {
        // mxfp8 colCount 只能为64或者128，与dDealSize相等
        FaUbTensor<OUTPUT_T, !isDAligned> ubTensor{
            .tensor = attenOutUb, .rowCount = dealRowCount, .colCount = dTemplateAlign64};
        // DN分支下realGSize=1，gS1Idx即s1Idx，gIdx恒为0
        OutGmCoord gmCoord{.bIdx = info.bIdx,
                           .n2Idx = info.realN2Idx,
                           .gIdx = 0,
                           .s1Idx = info.gS1Idx + info.vecMbaseIdx + vecMIdx,
                           .dIdx = 0,
                           .s1DealSize = gmDealRowCount,
                           .dDealSize = (uint32_t)constInfo_.dSizeV};
        CopyAttentionOut(ubTensor, gmCoord);
    }

    __aicore__ inline void Bmm2DataCopyOutTransHalf(const RunInfoX& info, LocalTensor<OUTPUT_T>& attenOutUb,
                                                    uint32_t vecMIdx, uint32_t dealRowCount, uint32_t gmDealRowCount,
                                                    uint32_t colStart, uint32_t colWidth, uint32_t dDealSize)
    {
        // V2_DN_SEG 非 FD：UB 为 64 行 × 128 列 row-major；GM 从 colStart 列起写 dDealSize 列。
        FaUbTensor<OUTPUT_T, !isDAligned> ubTensor{
            .tensor = attenOutUb, .rowCount = dealRowCount, .colCount = colWidth};
        OutGmCoord gmCoord{.bIdx = info.bIdx,
                           .n2Idx = info.realN2Idx,
                           .gIdx = 0,
                           .s1Idx = info.gS1Idx + info.vecMbaseIdx + vecMIdx,
                           .dIdx = colStart,
                           .s1DealSize = gmDealRowCount,
                           .dDealSize = dDealSize};
        CopyAttentionOut(ubTensor, gmCoord);
    }

    __aicore__ inline void CopyAttentionOut(FaUbTensor<OUTPUT_T, !isDAligned>& ubTensor, OutGmCoord& gmCoord)
    {
        // 不改动 common 层：D 为最内层连续维，列偏移等价于 GM 基址平移 dIdx 个元素。
        const int64_t gmBaseOffset = static_cast<int64_t>(gmCoord.dIdx);
        gmCoord.dIdx = 0;
        if constexpr (outLayout == LayOutTypeEnum::LAYOUT_TND) {
            constexpr GmFormat OUT_FORMAT = GmFormat::TNGD;
            FaGmTensor<OUTPUT_T, OUT_FORMAT, int32_t, true> outGmTensor;
            outGmTensor.gmTensor = attentionOutGm_[gmBaseOffset];
            outGmTensor.offsetCalculator.Init(constInfo_.realN2Size, constInfo_.realGSize, constInfo_.dSizeV,
                                              *qActSeqLensParser_);
            CopyAttenOutUbToGm<OUTPUT_T, OUT_FORMAT, OUT_UB_FORMAT> copyAttenOutUbToGm;
            copyAttenOutUbToGm(outGmTensor, ubTensor, gmCoord);
        } else if constexpr (outLayout == LayOutTypeEnum::LAYOUT_NTD) {
            constexpr GmFormat OUT_FORMAT = GmFormat::NGTD;
            FaGmTensor<OUTPUT_T, OUT_FORMAT, int32_t, true> outGmTensor;
            outGmTensor.gmTensor = attentionOutGm_[gmBaseOffset];
            outGmTensor.offsetCalculator.Init(constInfo_.realN2Size, constInfo_.realGSize, constInfo_.dSizeV,
                                              *qActSeqLensParser_);
            CopyAttenOutUbToGm<OUTPUT_T, OUT_FORMAT, OUT_UB_FORMAT> copyAttenOutUbToGm;
            copyAttenOutUbToGm(outGmTensor, ubTensor, gmCoord);
        } else if constexpr (outLayout == LayOutTypeEnum::LAYOUT_BSH) {
            constexpr GmFormat OUT_FORMAT = GmFormat::BSNGD;
            FaGmTensor<OUTPUT_T, OUT_FORMAT, int32_t> outGmTensor;
            outGmTensor.gmTensor = attentionOutGm_[gmBaseOffset];
            outGmTensor.offsetCalculator.Init(constInfo_.bSize, constInfo_.realN2Size, constInfo_.realGSize,
                                              constInfo_.s1Size, constInfo_.dSizeV, *qActSeqLensParser_);
            CopyAttenOutUbToGm<OUTPUT_T, OUT_FORMAT, OUT_UB_FORMAT> copyAttenOutUbToGm;
            copyAttenOutUbToGm(outGmTensor, ubTensor, gmCoord);
        } else if constexpr (outLayout == LayOutTypeEnum::LAYOUT_BNSD) {
            constexpr GmFormat OUT_FORMAT = GmFormat::BNGSD;
            FaGmTensor<OUTPUT_T, OUT_FORMAT, int32_t> outGmTensor;
            outGmTensor.gmTensor = attentionOutGm_[gmBaseOffset];
            outGmTensor.offsetCalculator.Init(constInfo_.bSize, constInfo_.realN2Size, constInfo_.realGSize,
                                              constInfo_.s1Size, constInfo_.dSizeV, *qActSeqLensParser_);
            CopyAttenOutUbToGm<OUTPUT_T, OUT_FORMAT, OUT_UB_FORMAT> copyAttenOutUbToGm;
            copyAttenOutUbToGm(outGmTensor, ubTensor, gmCoord);
        }
    }

    __aicore__ inline void BroadCastAndCopyOut(const RunInfoX& runInfo, LocalTensor<float>& sumUb,
                                               LocalTensor<float>& maxUb, int64_t gmOffset, int64_t calculateSize)
    {
        // Copy sum to gm
        LocalTensor<float> sumOutTensor = sumBrdcst_.template AllocTensor<float>();
        BroadcastMaxSum(sumOutTensor, sumUb, runInfo.actVecMSize);
        sumBrdcst_.template EnQue(sumOutTensor);
        sumBrdcst_.template DeQue<float>();
        DataCopy(softmaxFDSumGm_[gmOffset], sumOutTensor, calculateSize);
        sumBrdcst_.template FreeTensor(sumOutTensor);

        // Copy max to gm
        LocalTensor<float> maxOutTensor = maxBrdcst_.template AllocTensor<float>();
        BroadcastMaxSum(maxOutTensor, maxUb, runInfo.actVecMSize);
        maxBrdcst_.template EnQue(maxOutTensor);
        maxBrdcst_.template DeQue<float>();
        DataCopy(softmaxFDMaxGm_[gmOffset], maxOutTensor, calculateSize);
        maxBrdcst_.template FreeTensor(maxOutTensor);
    }

    __aicore__ inline void ComputeLogSumExpAndCopyToGm(const RunInfoX& runInfo, LocalTensor<float>& sumUb,
                                                       LocalTensor<float>& maxUb)
    {
        if (unlikely(runInfo.actVecMSize == 0)) {
            return;
        }
        int64_t calculateSize = runInfo.actVecMSize * fp32BaseSize;
        // 是否要改成halfMRealSize
        int64_t gmOffset = runInfo.faTmpOutWsPos * mScheduleSize * fp32BaseSize +
                           (runInfo.mTileIdx * mBaseSize + runInfo.vecMbaseIdx) * fp32BaseSize;
        // flashDecodeS2Idx?nBufferStartM?
        // Copy sum to gm
        BroadCastAndCopyOut(runInfo, sumUb, maxUb, gmOffset, calculateSize);
    }

    __aicore__ inline void Bmm2ResForFDCopyOut(const RunInfoX& runInfo, LocalTensor<T>& vec2ResUb, uint32_t mStartVec,
                                               uint32_t mDealSize)
    {
        int64_t dSizeAligned64 = (int64_t)dVTemplateType;
        SetFlag<HardEvent::V_MTE3>(vToMte3Id_[0]);
        WaitFlag<HardEvent::V_MTE3>(vToMte3Id_[0]);
        uint64_t gmOffset = runInfo.faTmpOutWsPos * mScheduleSize * constInfo_.dSizeV +
                            (runInfo.mTileIdx * mBaseSize + runInfo.vecMbaseIdx + mStartVec) * constInfo_.dSizeV;

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = mDealSize;
        dataCopyParams.blockLen = constInfo_.dSizeV * sizeof(T);
        dataCopyParams.srcStride = (dSizeAligned64 - constInfo_.dSizeV) / (AttentionCommon::BYTE_BLOCK / sizeof(T));
        dataCopyParams.dstStride = 0;
        DataCopyPad(accumOutGm_[gmOffset], vec2ResUb, dataCopyParams);
    }

    __aicore__ inline void ProcessVec2(mm2ResPos& bmm2ResBuf, const RunInfoX& runInfo)
    {
        bmm2ResBuf.WaitCrossCore();
        ProcessVec2OnUb(bmm2ResBuf, runInfo);
        return;
    }

    __aicore__ inline void SoftmaxInitBuffer()
    {
        // 每槽 SOFTMAX_STATE_SLOT_BYTES 字节：sum/max/exp 各 PRELOAD_N+1 轮，再加三个跨子循环临时槽。
        for (uint32_t i = 0; i < PRELOAD_N + 1U; ++i) {
            tPipe_->InitBuffer(softmaxSumBuf_[i], SOFTMAX_STATE_SLOT_BYTES);
        }
        for (uint32_t i = 0; i < PRELOAD_N + 1U; ++i) {
            tPipe_->InitBuffer(softmaxMaxBuf_[i], SOFTMAX_STATE_SLOT_BYTES);
        }
        for (uint32_t i = 0; i < PRELOAD_N + 1U; ++i) {
            tPipe_->InitBuffer(softmaxExpBuf_[i], SOFTMAX_STATE_SLOT_BYTES);
        }

        tPipe_->InitBuffer(preLoopMaxBuf_, SOFTMAX_STATE_SLOT_BYTES);
        tPipe_->InitBuffer(preLoopSumBuf_, SOFTMAX_STATE_SLOT_BYTES);
        tPipe_->InitBuffer(firstLoopSumBuf_, SOFTMAX_STATE_SLOT_BYTES);

        if constexpr (FLASH_DECODE) {
            // 每行广播为 8 个 FP32，共 128×8×4=4096 字节；队列深度保持 1。
            tPipe_->InitBuffer(maxBrdcst_, 1, FD_BROADCAST_BUF_BYTES);
            tPipe_->InitBuffer(sumBrdcst_, 1, FD_BROADCAST_BUF_BYTES);
        }
    }

    __aicore__ inline void InitBuffers()
    {
        SoftmaxInitBuffer();
        // stage2 保持原来的 128 行 FP32 累计输出，后续各缓冲的申请顺序不变。
        tPipe_->InitBuffer(stage2OutBuf_, mScheduleSize * dTemplateAlign64 * sizeof(T));
        if constexpr (V2_DN) {
            constexpr uint32_t slotCount = V2_DN_SEG ? 1U : 2U;
            for (uint32_t i = 0; i < slotCount; ++i) {
                tPipe_->InitBuffer(dnTransBuf_[i], dnTransSlotBytes);
            }
        }
        // 每个子循环一个 stage1 / pScale 槽，两个 M tile 复用同一组槽。
        for (uint32_t i = 0; i < S2_SUB_LOOP_NUM; ++i) {
            tPipe_->InitBuffer(stage1OutQue_[i], 1, FIRST_STAGE1_BYTES);
        }
        for (uint32_t i = 0; i < S2_SUB_LOOP_NUM; ++i) {
            tPipe_->InitBuffer(pairedPScale_[i], 512U);
        }
        tPipe_->InitBuffer(commonTBuf_, 1024); // 1024：原有 1 KiB 临时计算槽，包含 DN 无效行判值。
        if constexpr (HAS_MASK && HAS_V_TAIL) {
            tPipe_->InitBuffer(attenMaskInQue_[0], 1, mBaseSize * QFA_VTAIL_SIZE); // V-tail 掩码槽
        }

        if (constInfo_.isSoftmaxLseEnable) {
            // 每行保存 8 个重复 FP32 LSE 元素，使行宽对齐 32 字节。
            tPipe_->InitBuffer(softmaxLseQueue_, 1, mBaseSize * sizeof(float) * 8);
        }
        if constexpr (isFp8) {
            // 原有 256 字节索引分为四路，每路 64 个元素；FD 不覆盖该索引表。
            tPipe_->InitBuffer(vselrIndexesBuf_[static_cast<int>(VselrIndexEnum::DN_INDEX)], 256);
            LocalTensor<uint8_t> vselrIndexesTensor =
                vselrIndexesBuf_[static_cast<int>(VselrIndexEnum::DN_INDEX)].template Get<uint8_t>();
            for (int i = 0; i < 4; i++) {              // 4: 256 字节索引分为四路
                for (int j = 0; j < (256 >> 2); j++) { // 256: 索引表的条目数，一次 Gather的索引向量长度
                    vselrIndexesTensor.SetValue(i * (256 >> 2) + j, i + (j << 2)); // 256：含义同上
                }
            }
            UpdateMinCheckValue();
        }
        for (uint32_t i = 0; i < PRELOAD_N + 1U; ++i) {
            softmaxSumUbBase_[i] = softmaxSumBuf_[i].template Get<float>();
            softmaxMaxUbBase_[i] = softmaxMaxBuf_[i].template Get<float>();
            softmaxExpUbBase_[i] = softmaxExpBuf_[i].template Get<T>();
        }
        preLoopMaxUbBase_ = preLoopMaxBuf_.template Get<float>();
        preLoopSumUbBase_ = preLoopSumBuf_.template Get<float>();
        firstLoopSumUbBase_ = firstLoopSumBuf_.template Get<float>();
        if constexpr (isFp8) {
            vselrIndexesUbBase_ = vselrIndexesBuf_[static_cast<int>(VselrIndexEnum::DN_INDEX)].template Get<uint8_t>();
        }
        for (uint32_t i = 0; i < S2_SUB_LOOP_NUM; ++i) {
            pairedPScaleUbBase_[i] = pairedPScale_[i].template Get<fp8_e8m0_t>();
        }
    }

    __aicore__ inline void ReleaseQueueEventsForFd()
    {
        // 每个 section 的队列均已出队并归还 Tensor；只释放事件，不重置 UB 地址。
        for (uint32_t i = 0; i < S2_SUB_LOOP_NUM; ++i) {
            stage1OutQue_[i].FreeAllEvent();
        }
        if (constInfo_.isSoftmaxLseEnable) {
            softmaxLseQueue_.FreeAllEvent();
        }
        if constexpr (HAS_MASK && HAS_V_TAIL) {
            attenMaskInQue_[0].FreeAllEvent();
        }
        if constexpr (FLASH_DECODE) {
            maxBrdcst_.FreeAllEvent();
            sumBrdcst_.FreeAllEvent();
        }
    }

    __aicore__ inline void AllocEventID()
    {
        mte3ToVId_[0] = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
        mte3ToVId_[1] = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
        vToMte3Id_[0] = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
        if constexpr (V2_DN_SEG) {
            accOutToVId_[0] = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
            accOutToVId_[1] = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
        }
        SetFlag<HardEvent::MTE3_V>(mte3ToVId_[0]);
        SetFlag<HardEvent::MTE3_V>(mte3ToVId_[1]);
        if constexpr (V2_DN_SEG) {
            SetFlag<HardEvent::MTE3_V>(accOutToVId_[0]);
            SetFlag<HardEvent::MTE3_V>(accOutToVId_[1]);
        }
    }

    __aicore__ inline void FreeEventID()
    {
        WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToVId_[0]);
        WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToVId_[1]);
        if constexpr (V2_DN_SEG) {
            WaitFlag<AscendC::HardEvent::MTE3_V>(accOutToVId_[0]);
            WaitFlag<AscendC::HardEvent::MTE3_V>(accOutToVId_[1]);
            GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(accOutToVId_[0]);
            GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(accOutToVId_[1]);
        }
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(mte3ToVId_[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(mte3ToVId_[1]);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(vToMte3Id_[0]);
    }

    // Right-down causal: k <= q + (S2 - S1), with query/key offsets local to this subtile.
    __aicore__ inline int64_t ComputeMaskLineDN(const RunInfoX& info, uint32_t subLoop)
    {
        const int64_t q = static_cast<int64_t>(info.gS1Idx) + info.vecMbaseIdx;
        const int64_t k = static_cast<int64_t>(info.s2Idx) + subLoop * s2SplitSize;
        const int64_t line = static_cast<int64_t>(info.actS2Size) - info.actS1Size + q - k;
        const int64_t columns = AttentionCommon::Min(
            static_cast<int64_t>(s2SplitSize), static_cast<int64_t>(info.actSingleLoopS2Size) - subLoop * s2SplitSize);
        isSkipMask_ = line >= columns - 1;
        // Return the raw line; the masked branch saturates it only when the masked VF is launched.
        return line;
    }
};

template <typename INPUT_T, typename T, typename OUTPUT_T, LayOutTypeEnum layout = LayOutTypeEnum::None,
          LayOutTypeEnum outLayout = LayOutTypeEnum::None, S1TemplateType s1TemplateType = S1TemplateType::Aligned128,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128,
          DTemplateType dTemplateType = DTemplateType::Aligned128,
          DTemplateType dVTemplateType = DTemplateType::Aligned128, bool hasAtten = false, uint8_t KvLayoutType = 0,
          bool isFd = false, bool useDn = false, bool hasVTail = false>
class QuantFlashAttnBlockVecMxfp8Dummy {
public:
    static constexpr bool HAS_MASK = hasAtten;
    static constexpr bool FLASH_DECODE = isFd;
    using OUT_T = OUTPUT_T;
    static constexpr bool HAS_V_TAIL = hasVTail;
    using ConstInfoX = std::conditional_t<HAS_V_TAIL, ConstInfoVTail_t, ConstInfo_t>;
    using RunInfoX = std::conditional_t<HAS_V_TAIL, RunInfoVTailX, ::RunInfoX>;
    __aicore__ inline QuantFlashAttnBlockVecMxfp8Dummy(ConstInfoX& constInfo){};
};
} // namespace BaseApi
#endif // QUANT_FLASH_ATTN_BLOCK_VEC_MXFP8_ARCH92_H_
