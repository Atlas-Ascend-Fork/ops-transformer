/* *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
  */

/*!
 * \file fia_block_vec_nonquant_arch31.h
 * \brief arch31 (KirinX90 / Kirin9030) Vector Stage 实现，使用MicroAPIO / RegBase。
 */
#ifndef FIA_BLOCK_VEC_NONQUANT_ARCH31_H
#define FIA_BLOCK_VEC_NONQUANT_ARCH31_H

#include "fia_public_define_arch31.h"

using namespace AttentionCommonArch31;
using AttentionCommon::Min;
using AttentionCommon::Max;
using AttentionCommon::CeilDiv;

namespace AttentionCommonArch31 {

template <typename FIAT>
class FiaBlockVecNonQuantArch31 {
public:
    using T = typename FIAT::computeType; // HP: fp16；legacy: fp32
    static constexpr bool kFp16Acc = std::is_same<T, half>::value;
    using Q_T = typename FIAT::queryType;
    using KV_T = typename FIAT::kvType;
    using OUT_T = typename FIAT::outputType;

    static constexpr uint32_t perVegNum = kFp16Acc ? ARCH31_PER_VEG_NUM_FP16 : ARCH31_PER_VEG_NUM_FP32;
    static constexpr uint32_t ONE_BLOCK_SIZE = 32U;
    // mask 每个 slot 的行跨度固定 128 元素（与 host Arch31UbPerRow 一致）：
    // 向量 mask load/store 以 128 lane 为粒度，Bc<128 时若行跨度只按 nDeal 计算，
    // 会跨行读取并在行尾越界，同时 u8 搬运转置的 dstStride 也会下溢。
    static constexpr uint32_t kMaskRowStride = ARCH31_N_BASE_UB;

    __aicore__ inline uint32_t HeadDim() const
    {
        return FIAT::headDim != 0U ? FIAT::headDim : static_cast<uint32_t>(constInfo.headDim);
    }

    template <typename U, TPosition Pos>
    static __aicore__ inline __ubuf__ U* GetUbAddr(TBuf<Pos>& buf)
    {
        LocalTensor<U> ts = buf.template Get<U>();
        return reinterpret_cast<__ubuf__ U*>(ts.GetPhyAddr());
    }

    __aicore__ inline uint64_t POutSlotElems() const
    {
        return static_cast<uint64_t>(constInfo.mBaseSize) * Max(constInfo.nBaseUb, constInfo.dInner);
    }

    __aicore__ inline uint64_t MaskSlotElems() const
    {
        return static_cast<uint64_t>(constInfo.mBaseSize) * kMaskRowStride;
    }

    // HP prefill 的在线 softmax 状态按 pp 双份（prefill 流水要求 Softmax(i+1) 与 AccO(i) 共存）；
    // rowSum / O_acc 仍为单份。
    static constexpr uint32_t kAccSlots = (FIAT::isHp && FIAT::isPrefill) ? 2U : 1U;

    // prefill 把 S/P 与 PV 拆成独立 UB：S/P 的释放不再依赖 AccO，下一 tile 的 Mm1 不被 PV/AccO 拖住。
    static constexpr bool kSplitSpPv = FIAT::isHp && FIAT::isPrefill;

    __aicore__ inline __ubuf__ T* RowMaxAddr(uint32_t slot)
    {
        return GetUbAddr<T>(rowMaxAccUb) + static_cast<uint64_t>(slot) * constInfo.mBaseSize;
    }

    __aicore__ inline __ubuf__ T* RowMaxPrevAddr(uint32_t slot)
    {
        return GetUbAddr<T>(rowMaxPrevUb) + static_cast<uint64_t>(slot) * constInfo.mBaseSize;
    }

    static __aicore__ inline uint8_t MaskId(uint32_t slot)
    {
        return slot == 0U ? ARCH31_EVENT_ID_MASK : ARCH31_EVENT_ID_MASK1;
    }

    __aicore__ inline LocalTensor<half> POutTensor(const RunInfoArch31& info)
    {
        return pOutFp16Ub.Get<half>()[static_cast<uint64_t>(info.pOutSlot) * POutSlotElems()];
    }

    __aicore__ inline __ubuf__ half* POutAddr(const RunInfoArch31& info)
    {
        return GetUbAddr<half>(pOutFp16Ub) + static_cast<uint64_t>(info.pOutSlot) * POutSlotElems();
    }

    // split 模式下：S/P 用 spFp16Ub（nBaseUb 列），PV/O 用 pvFp16Ub（dInner 列）；
    // 其余路径（HP_DECODE / legacy）仍复用 pOutFp16Ub。
    __aicore__ inline uint64_t SpSlotElems() const
    {
        return static_cast<uint64_t>(constInfo.mBaseSize) * constInfo.nBaseUb;
    }

    __aicore__ inline uint64_t PvSlotElems() const
    {
        return static_cast<uint64_t>(constInfo.mBaseSize) * constInfo.dInner;
    }

    __aicore__ inline LocalTensor<half> SpTensor(const RunInfoArch31& info)
    {
        if constexpr (kSplitSpPv) {
            return spFp16Ub.Get<half>()[static_cast<uint64_t>(info.pOutSlot) * SpSlotElems()];
        } else {
            return POutTensor(info);
        }
    }

    __aicore__ inline __ubuf__ half* SpAddr(const RunInfoArch31& info)
    {
        if constexpr (kSplitSpPv) {
            return GetUbAddr<half>(spFp16Ub) + static_cast<uint64_t>(info.pOutSlot) * SpSlotElems();
        } else {
            return POutAddr(info);
        }
    }

    __aicore__ inline LocalTensor<half> PvTensor(const RunInfoArch31& info)
    {
        if constexpr (kSplitSpPv) {
            return pvFp16Ub.Get<half>()[static_cast<uint64_t>(info.pOutSlot) * PvSlotElems()];
        } else {
            return POutTensor(info);
        }
    }

    __aicore__ inline __ubuf__ half* PvAddr(const RunInfoArch31& info)
    {
        if constexpr (kSplitSpPv) {
            return GetUbAddr<half>(pvFp16Ub) + static_cast<uint64_t>(info.pOutSlot) * PvSlotElems();
        } else {
            return POutAddr(info);
        }
    }

    static __aicore__ inline T NegInfT()
    {
        return kFp16Acc ? static_cast<T>(-65504.0f) : static_cast<T>(-3.0e+38f);
    }
    // fp16 mask 用 -65504 表示屏蔽；整行全屏蔽时 rowmax 约为 -65504，用该阈值在 Finalize 清零。
    static constexpr float FLOAT_MASK_ZERO_THRESHOLD = -60000.0f;
    static constexpr float FLOAT_MASK_NEG_MAX = -65504.0f;
#if defined(ORIG_DTYPE_ATTEN_MASK) && defined(DT_FLOAT16) && (ORIG_DTYPE_ATTEN_MASK == DT_FLOAT16)
    static constexpr bool kMaskIsFp16 = true;
#else
    static constexpr bool kMaskIsFp16 = false;
#endif

    static constexpr Reg::CastTrait castF32F16 = {
        Reg::RegLayout::ZERO,
        Reg::SatMode::SAT,
        Reg::MaskMergeMode::ZEROING,
        RoundMode::CAST_RINT,
    };
    static constexpr Reg::CastTrait castF16F32 = {
        Reg::RegLayout::ZERO,
        Reg::SatMode::UNKNOWN,
        Reg::MaskMergeMode::ZEROING,
        RoundMode::UNKNOWN,
    };

    __aicore__ inline FiaBlockVecNonQuantArch31() {}

    __aicore__ inline void Init(GlobalTensor<half> mm1ResGmIn, GlobalTensor<half> softmaxPFp16GmIn,
                                GlobalTensor<half> mm2ResGmIn, GlobalTensor<half> attentionOutGmIn,
                                GlobalTensor<uint8_t> attenMaskGmIn, __gm__ uint8_t* attenMaskPtrIn,
                                ConstInfoArch31 constInfoIn, TPipe* pipe)
    {
        mm1ResGm = mm1ResGmIn;
        softmaxPFp16Gm = softmaxPFp16GmIn;
        mm2ResGm = mm2ResGmIn;
        attentionOutGm = attentionOutGmIn;
        attenMaskGm = attenMaskGmIn;
        attenMaskPtr = attenMaskPtrIn;
        constInfo = constInfoIn;

        uint32_t scratchRows = constInfo.mBaseSize;
        uint32_t scratchCols = Max(constInfo.nBaseUb, constInfo.dInner);
        pipe->InitBuffer(s2ScratchUb, scratchRows * scratchCols * sizeof(T));
        if constexpr (kSplitSpPv) {
            // S/P 双 slot（nBaseUb 列）+ PV 双 slot（dInner 列），PV free 与 S free 解耦。
            pipe->InitBuffer(spFp16Ub, 2U * constInfo.mBaseSize * constInfo.nBaseUb * sizeof(half));
            pipe->InitBuffer(pvFp16Ub, 2U * constInfo.mBaseSize * constInfo.dInner * sizeof(half));
        } else {
            const uint32_t pOutSlots = FIAT::isHp ? 2U : 1U;
            pipe->InitBuffer(pOutFp16Ub, pOutSlots * scratchRows * scratchCols * sizeof(half));
        }
        pipe->InitBuffer(rowMaxAccUb, kAccSlots * constInfo.mBaseSize * sizeof(T));
        pipe->InitBuffer(rowMaxPrevUb, kAccSlots * constInfo.mBaseSize * sizeof(T));
        pipe->InitBuffer(rowSumAccUb, constInfo.mBaseSize * sizeof(T));
        pipe->InitBuffer(O_accUb, constInfo.mBaseSize * constInfo.dInner * sizeof(T));
        if (constInfo.attenMaskTensorFlag) {
            // mask 统一转成 fp16（0 / -65504）后再参与计算；HP 双 slot，legacy 单 slot
            const uint32_t maskSlots = FIAT::isHp ? 2U : 1U;
            pipe->InitBuffer(attenMaskUb, maskSlots * constInfo.mBaseSize * kMaskRowStride * sizeof(half));
            if constexpr (!kMaskIsFp16) {
                pipe->InitBuffer(maskU8Ub, maskSlots * constInfo.mBaseSize * kMaskRowStride * sizeof(uint8_t));
            }
        }
    }

    // 在线 softmax 累积初始化
    __aicore__ inline void InitAccumulators(uint32_t mDeal, uint32_t dInner)
    {
        __ubuf__ T* rowMaxAddr = GetUbAddr<T>(rowMaxAccUb);
        __ubuf__ T* rowMaxPrevAddr = GetUbAddr<T>(rowMaxPrevUb);
        __ubuf__ T* rowSumAddr = GetUbAddr<T>(rowSumAccUb);
        __ubuf__ T* oAccAddr = GetUbAddr<T>(O_accUb);
        InitAccumulatorsVf(rowMaxAddr, rowMaxPrevAddr, rowSumAddr, oAccAddr, mDeal, dInner, constInfo.mBaseSize,
                           kAccSlots);
    }

    static __simd_vf__ inline void InitAccumulatorsVf(__ubuf__ T* rowMaxAddr, __ubuf__ T* rowMaxPrevAddr,
                                                      __ubuf__ T* rowSumAddr, __ubuf__ T* oAccAddr, uint32_t mDeal,
                                                      uint32_t dInner, uint32_t mBaseSize, uint32_t accSlots)
    {
        Reg::RegTensor<T> negInfReg, zeroReg;
        Reg::Duplicate<T>(negInfReg, kFp16Acc ? static_cast<T>(-65504.0f) : static_cast<T>(-3.0e+38f));
        Reg::Duplicate<T>(zeroReg, static_cast<T>(0.0f));
        uint32_t totalMax = mDeal;
        uint32_t totalO = mDeal * dInner;
        uint16_t rowMaxLoopNum = static_cast<uint16_t>((totalMax + perVegNum - 1U) / perVegNum);
        for (uint32_t slot = 0; slot < accSlots; slot++) {
            uint64_t slotOff = static_cast<uint64_t>(slot) * mBaseSize;
            uint32_t remainingMax = totalMax;
            for (uint16_t i = 0; i < rowMaxLoopNum; i++) {
                Reg::MaskReg pregLoop = Reg::UpdateMask<T>(remainingMax);
                Reg::DataCopy(rowMaxAddr + slotOff + i * perVegNum, negInfReg, pregLoop);
                Reg::DataCopy(rowMaxPrevAddr + slotOff + i * perVegNum, negInfReg, pregLoop);
            }
        }
        {
            uint32_t remainingMax = totalMax;
            for (uint16_t i = 0; i < rowMaxLoopNum; i++) {
                Reg::MaskReg pregLoop = Reg::UpdateMask<T>(remainingMax);
                Reg::DataCopy(rowSumAddr + i * perVegNum, zeroReg, pregLoop);
            }
        }
        uint16_t oAccLoopNum = static_cast<uint16_t>((totalO + perVegNum - 1U) / perVegNum);
        uint32_t remainingO = totalO;
        for (uint16_t i = 0; i < oAccLoopNum; i++) {
            Reg::MaskReg pregLoop = Reg::UpdateMask<T>(remainingO);
            Reg::DataCopy(oAccAddr + i * perVegNum, zeroReg, pregLoop);
        }
    }

    __aicore__ inline void CopyMm1ResGmToUb(const RunInfoArch31& info)
    {
        uint32_t mDeal = info.mDeal;
        uint32_t nDeal = info.nDeal;
        uint64_t s2Stride = static_cast<uint64_t>(info.s2Stride);
        uint32_t nDealEff = Arch31NDealPad(nDeal);
        LocalTensor<half> mm1Ub = POutTensor(info);
        DataCopyParams mm1CopyParams;
        mm1CopyParams.blockCount = mDeal;
        mm1CopyParams.blockLen = nDealEff * sizeof(half) / ONE_BLOCK_SIZE;
        mm1CopyParams.srcStride = (s2Stride * sizeof(half) - nDealEff * sizeof(half)) / ONE_BLOCK_SIZE;
        mm1CopyParams.dstStride = 0;
        DataCopy(mm1Ub, mm1ResGm[info.mm1ResGmOffset], mm1CopyParams);
    }

    __aicore__ inline void CopyMm2ResGmToUb(const RunInfoArch31& info)
    {
        uint32_t mDeal = info.mDeal;
        uint32_t dInner = info.dInner;
        LocalTensor<half> mm2Ub = POutTensor(info);
        DataCopyParams mm2CopyParams;
        mm2CopyParams.blockCount = mDeal;
        mm2CopyParams.blockLen = dInner * sizeof(half) / ONE_BLOCK_SIZE;
        mm2CopyParams.srcStride = (constInfo.headDim * sizeof(half) - dInner * sizeof(half)) / ONE_BLOCK_SIZE;
        mm2CopyParams.dstStride = 0;
        DataCopy(mm2Ub, mm2ResGm[info.mm2ResGmOffset], mm2CopyParams);
    }

    __aicore__ inline void CopyMm1ResL1ToUb(const RunInfoArch31& info, LocalTensor<half> srcL1)
    {
        uint32_t mDeal = info.mDeal;
        uint32_t nDeal = info.nDeal;
        uint32_t nDealEff = Arch31NDealPad(nDeal);
        uint32_t nDealMax = constInfo.nDealMax != 0 ? constInfo.nDealMax : constInfo.nBaseSize;
        uint64_t qkFragCols = static_cast<uint64_t>(CeilDiv(nDealMax, 16U) * 16U);
        LocalTensor<half> mm1Ub = POutTensor(info);
        DataCopyParams mm1CopyParams;
        mm1CopyParams.blockCount = static_cast<uint16_t>(mDeal);
        mm1CopyParams.blockLen = static_cast<uint16_t>(nDealEff * sizeof(half) / ONE_BLOCK_SIZE);
        mm1CopyParams.srcStride =
            static_cast<uint16_t>((qkFragCols * sizeof(half) - nDealEff * sizeof(half)) / ONE_BLOCK_SIZE);
        mm1CopyParams.dstStride = 0;
        DataCopy(mm1Ub, srcL1, mm1CopyParams);
    }

    __aicore__ inline void CopyMm2ResL1ToUb(const RunInfoArch31& info, LocalTensor<half> srcL1)
    {
        uint32_t mDeal = info.mDeal;
        uint32_t dInner = info.dInner;
        uint32_t D = HeadDim();
        uint64_t pvFragCols = static_cast<uint64_t>(CeilDiv(D, 16U) * 16U);
        LocalTensor<half> mm2Ub = POutTensor(info);
        DataCopyParams mm2CopyParams;
        mm2CopyParams.blockCount = static_cast<uint16_t>(mDeal);
        mm2CopyParams.blockLen = static_cast<uint16_t>(dInner * sizeof(half) / ONE_BLOCK_SIZE);
        mm2CopyParams.srcStride =
            static_cast<uint16_t>((pvFragCols * sizeof(half) - dInner * sizeof(half)) / ONE_BLOCK_SIZE);
        mm2CopyParams.dstStride = 0;
        DataCopy(mm2Ub, srcL1, mm2CopyParams);
    }

    __aicore__ inline void CopySoftmaxPFp16UbToGm(const RunInfoArch31& info)
    {
        uint32_t mDeal = info.mDeal;
        uint32_t nDeal = info.nDeal;
        uint64_t s2Stride = static_cast<uint64_t>(info.s2Stride);
        uint32_t nDealEff = Arch31NDealPad(nDeal);
        LocalTensor<half> pFp16Ub = POutTensor(info);
        DataCopyParams pCopyParams;
        pCopyParams.blockCount = mDeal;
        pCopyParams.blockLen = nDealEff * sizeof(half) / ONE_BLOCK_SIZE;
        pCopyParams.srcStride = 0;
        pCopyParams.dstStride = (s2Stride * sizeof(half) - nDealEff * sizeof(half)) / ONE_BLOCK_SIZE;
        DataCopy(softmaxPFp16Gm[info.pGmOffset], pFp16Ub, pCopyParams);
    }

    __aicore__ inline void CopyOutFp16UbToGm(const RunInfoArch31& info)
    {
        uint32_t mDeal = info.mDeal;
        uint32_t dInner = info.dInner;
        constexpr bool isBnsdLayout = (FIAT::layout == FIA_LAYOUT_ARCH31::BNSD);
        uint64_t outRowStride = isBnsdLayout ? constInfo.headDim : constInfo.qHeadNum * constInfo.headDim;
        LocalTensor<half> outUb = PvTensor(info);
        DataCopyParams outCopyParams;
        outCopyParams.blockCount = mDeal;
        outCopyParams.blockLen = dInner * sizeof(half) / ONE_BLOCK_SIZE;
        outCopyParams.srcStride = 0;
        outCopyParams.dstStride =
            static_cast<uint16_t>((outRowStride * sizeof(half) - dInner * sizeof(half)) / ONE_BLOCK_SIZE);
        DataCopy(attentionOutGm[info.outGmOffset], outUb, outCopyParams);
    }

    __aicore__ inline void CopyPUbToL1Nd2Nz(const RunInfoArch31& info, LocalTensor<half> dstL1)
    {
        uint32_t mDeal = info.mDeal;
        uint32_t nDeal = info.nDeal;
        uint32_t nDealEff = Arch31NDealPad(nDeal);
        LocalTensor<half> srcUb = SpTensor(info);
        Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        nd2nzParams.nValue = static_cast<uint16_t>(mDeal);
        nd2nzParams.dValue = static_cast<uint16_t>(nDealEff);
        nd2nzParams.srcNdMatrixStride = 0;
        nd2nzParams.srcDValue = static_cast<uint16_t>(nDealEff);
        nd2nzParams.dstNzC0Stride = static_cast<uint16_t>(CeilDiv(mDeal, 16U) * 16U);
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dstNzMatrixStride = 0;
        DataCopy(dstL1, srcUb, nd2nzParams);
    }

    // fp16 mask：0 保留 / -65504 屏蔽，作为加性 bias 载入。
    __aicore__ inline void CopyAttenMaskFp16Impl(const RunInfoArch31& info)
    {
        uint32_t mDeal = info.mDeal;
        uint32_t mRows = mDeal;
        if (constInfo.maskMDeal != 0 && mDeal > constInfo.maskMDeal) {
            mRows = constInfo.maskMDeal;
        }
        uint32_t nDeal = info.nDeal;
        uint32_t nDealAligned = (nDeal + 15U) & ~15U;
        GlobalTensor<half> maskGm;
        maskGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(attenMaskPtr));
        LocalTensor<half> maskUb = attenMaskUb.Get<half>()[static_cast<uint64_t>(info.maskSlot) * MaskSlotElems()];
        DataCopyExtParams extParams;
        extParams.blockCount = static_cast<uint16_t>(mRows);
        extParams.blockLen = nDeal * static_cast<uint32_t>(sizeof(half));
        extParams.srcStride =
            (static_cast<uint32_t>(constInfo.kvSeqSize) - nDeal) * static_cast<uint32_t>(sizeof(half));
        extParams.dstStride = ((kMaskRowStride - nDealAligned) * static_cast<uint32_t>(sizeof(half))) / ONE_BLOCK_SIZE;
        DataCopyPadExtParams<half> padExtParams(true, 0, 0, static_cast<half>(0));
        DataCopyPad(maskUb, maskGm[info.attenMaskGmOffset], extParams, padExtParams);
    }

    __aicore__ inline void CopyAttenMaskU8Impl(const RunInfoArch31& info)
    {
        uint32_t mDeal = info.mDeal;
        uint32_t mRows = mDeal;
        if (constInfo.maskMDeal != 0 && mDeal > constInfo.maskMDeal) {
            mRows = constInfo.maskMDeal;
        }
        uint32_t nDeal = info.nDeal;
        LocalTensor<uint8_t> maskUb = maskU8Ub.Get<uint8_t>()[static_cast<uint64_t>(info.maskSlot) * MaskSlotElems()];
        if (nDeal % ONE_BLOCK_SIZE != 0) {
            uint32_t maskNDealAligned = (nDeal + ONE_BLOCK_SIZE - 1) / ONE_BLOCK_SIZE * ONE_BLOCK_SIZE;
            DataCopyExtParams extParams;
            extParams.blockCount = static_cast<uint16_t>(mRows);
            extParams.blockLen = nDeal;
            extParams.srcStride = static_cast<uint32_t>(constInfo.kvSeqSize) - nDeal;
            extParams.dstStride = (kMaskRowStride - maskNDealAligned) / ONE_BLOCK_SIZE;
            DataCopyPadExtParams<uint8_t> padExtParams(true, 0, 0, 0);
            DataCopyPad(maskUb, attenMaskGm[info.attenMaskGmOffset], extParams, padExtParams);
            return;
        }
        DataCopyParams maskCopyParams;
        maskCopyParams.blockCount = mRows;
        maskCopyParams.blockLen = nDeal / ONE_BLOCK_SIZE;
        maskCopyParams.srcStride = (static_cast<uint32_t>(constInfo.kvSeqSize) - nDeal) / ONE_BLOCK_SIZE;
        maskCopyParams.dstStride = (kMaskRowStride - nDeal) / ONE_BLOCK_SIZE;
        DataCopy(maskUb, attenMaskGm[info.attenMaskGmOffset], maskCopyParams);
    }

    // 统一入口：mask 拷贝的 wait/set 收敛到这里（每 tile 一次，无条件），保证严格配对。
    __aicore__ inline void CopyAttenMaskGmToUb(const RunInfoArch31& info)
    {
        if (!constInfo.attenMaskTensorFlag || attenMaskPtr == nullptr) {
            return;
        }
        const uint8_t maskId = MaskId(info.maskSlot);
        WaitFlag<HardEvent::V_MTE2>(maskId);
        if constexpr (kMaskIsFp16) {
            CopyAttenMaskFp16Impl(info);
        } else {
            CopyAttenMaskU8Impl(info);
        }
        SetFlag<HardEvent::MTE2_V>(maskId);
    }

    // 非 fp16 mask（bool/int8/uint8）：非0=屏蔽、0=保留，先转成 fp16 掩码（0 保留 / -65504 屏蔽）。
    __aicore__ inline void ConvertMaskToFp16(const RunInfoArch31& info)
    {
        uint32_t mDeal = info.mDeal;
        uint32_t mRows = mDeal;
        if (constInfo.maskMDeal != 0 && mDeal > constInfo.maskMDeal) {
            mRows = constInfo.maskMDeal;
        }
        uint32_t nDeal = info.nDeal;
        const uint64_t slotOff = static_cast<uint64_t>(info.maskSlot) * MaskSlotElems();
        __ubuf__ uint8_t* src = GetUbAddr<uint8_t>(maskU8Ub) + slotOff;
        __ubuf__ half* dst = GetUbAddr<half>(attenMaskUb) + slotOff;
        ConvertMaskToFp16Vf(src, dst, mRows, nDeal, kMaskRowStride);
    }

    static __simd_vf__ inline void ConvertMaskToFp16Vf(__ubuf__ uint8_t* src, __ubuf__ half* dst, uint32_t mRows,
                                                       uint32_t nDeal, uint32_t rowStride)
    {
        constexpr uint32_t kHalfLanes = ARCH31_PER_VEG_NUM_FP16;
        uint16_t repeat = static_cast<uint16_t>((nDeal + kHalfLanes - 1U) / kHalfLanes);
        Reg::RegTensor<half> negMaxReg, zeroReg;
        Reg::Duplicate<half>(negMaxReg, static_cast<half>(FLOAT_MASK_NEG_MAX));
        Reg::Duplicate<half>(zeroReg, static_cast<half>(0.0f));
        for (uint16_t r = 0; r < static_cast<uint16_t>(mRows); r++) {
            for (uint16_t c = 0; c < repeat; c++) {
                uint32_t cnt = nDeal - static_cast<uint32_t>(c) * kHalfLanes;
                if (cnt > kHalfLanes) {
                    cnt = kHalfLanes;
                }
                Reg::MaskReg preg = Reg::UpdateMask<uint16_t>(cnt);
                uint32_t off = static_cast<uint32_t>(r) * rowStride + static_cast<uint32_t>(c) * kHalfLanes;
                Reg::RegTensor<uint8_t> u8Reg;
                Reg::RegTensor<half> hReg, hbReg;
                Reg::DataCopy<uint8_t, Reg::LoadDist::DIST_UNPACK_B8>(u8Reg, src + off);
                Reg::Cast<half, uint8_t, layoutZMrgZ>(hReg, u8Reg, preg);
                Reg::MaskReg maskedReg;
                Reg::CompareScalar<half, CMPMODE::NE>(maskedReg, hReg, static_cast<half>(0.0f), preg);
                Reg::Select<half>(hbReg, negMaxReg, zeroReg, maskedReg);
                Reg::DataCopy<half, Reg::StoreDist::DIST_NORM_B16>(dst + off, hbReg, preg);
            }
        }
    }

    // 统一入口：S(fp16) * scale + mask(fp16) -> Cast(fp32) 写入 s2ScratchUb。行内 64-lane 分块。
    __aicore__ inline void AddMaskBiasToScratch(const RunInfoArch31& info)
    {
        uint32_t nDeal = info.nDeal;
        uint32_t nDealEff = Arch31NDealPad(nDeal);
        uint32_t perRowLoop = CeilDiv(nDealEff, perVegNum);
        uint32_t mRows =
            (constInfo.maskMDeal != 0 && info.mDeal > constInfo.maskMDeal) ? constInfo.maskMDeal : info.mDeal;
        __ubuf__ half* sHalfAddr = SpAddr(info);
        __ubuf__ half* maskBase = GetUbAddr<half>(attenMaskUb) + static_cast<uint64_t>(info.maskSlot) * MaskSlotElems();
        __ubuf__ T* outAddr = GetUbAddr<T>(s2ScratchUb);
        AddMaskBiasToScratchVf(sHalfAddr, maskBase, outAddr, info.mDeal, nDealEff, mRows, kMaskRowStride,
                               static_cast<half>(constInfo.scaleValue));
    }

    static __simd_vf__ inline void AddMaskBiasToScratchVf(__ubuf__ half* sHalf, __ubuf__ half* maskBase,
                                                          __ubuf__ T* outAddr, uint32_t mDeal, uint32_t nDealEff,
                                                          uint32_t mRows, uint32_t maskRowStride, half scale)
    {
        uint16_t perRowLoop = static_cast<uint16_t>((nDealEff + perVegNum - 1U) / perVegNum);
        for (uint16_t r = 0; r < static_cast<uint16_t>(mDeal); r++) {
#pragma unroll 2
            for (uint16_t c = 0; c < perRowLoop; c++) {
                uint32_t cnt = nDealEff - static_cast<uint32_t>(c) * perVegNum;
                if (cnt > perVegNum) {
                    cnt = perVegNum;
                }
                Reg::MaskReg preg = Reg::UpdateMask<T>(cnt);
                uint32_t elemBase = static_cast<uint32_t>(r) * nDealEff + static_cast<uint32_t>(c) * perVegNum;
                uint32_t rMask = (static_cast<uint32_t>(r) < mRows) ? static_cast<uint32_t>(r) : (mRows - 1U);
                uint32_t maskBaseOff = rMask * maskRowStride + static_cast<uint32_t>(c) * perVegNum;
                Reg::RegTensor<half> sHalfReg, sumHalfReg;
                if constexpr (kFp16Acc) {
                    Reg::DataCopy<half>(sHalfReg, sHalf + elemBase);
                    Reg::DataCopy<half>(sumHalfReg, maskBase + maskBaseOff);
                } else {
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(sHalfReg, sHalf + elemBase);
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(sumHalfReg, maskBase + maskBaseOff);
                }
                // sumHalf = mask + S * scale（Axpy 融合 Muls+Add）
                Reg::Axpy(sumHalfReg, sHalfReg, scale, preg);
                if constexpr (kFp16Acc) {
                    Reg::DataCopy(outAddr + elemBase, sumHalfReg, preg);
                } else {
                    Reg::RegTensor<T> dstReg;
                    Reg::Cast<T, half, castF16F32>(dstReg, sumHalfReg, preg);
                    Reg::DataCopy(outAddr + elemBase, dstReg, preg);
                }
            }
        }
    }

    __aicore__ inline void ComputeVec1OnlineSoftmax(const RunInfoArch31& info)
    {
        uint32_t mDeal = info.mDeal;
        uint32_t nDeal = info.nDeal;
        uint32_t nDealEff = Arch31NDealPad(nDeal);
        uint32_t total = mDeal * nDealEff;

        __ubuf__ T* mm1Addr = GetUbAddr<T>(s2ScratchUb);
        __ubuf__ half* mm1HalfAddr = SpAddr(info);
        __ubuf__ T* expAddr = mm1Addr;
        const uint32_t mSlot = info.mSlot;
        const uint32_t prevMSlot = (kAccSlots == 2U) ? (mSlot ^ 1U) : 0U;
        __ubuf__ T* rowMaxAddr = RowMaxAddr(mSlot);
        __ubuf__ T* rowMaxPrevAddr = RowMaxPrevAddr(mSlot);
        __ubuf__ T* rowMaxPrevSrc = RowMaxAddr(prevMSlot);
        __ubuf__ T* rowSumAddr = GetUbAddr<T>(rowSumAccUb);
        __ubuf__ half* pFp16Addr = SpAddr(info);
        const uint8_t maskId = MaskId(info.maskSlot);
        if (constInfo.attenMaskTensorFlag && attenMaskPtr != nullptr) {
            WaitFlag<HardEvent::MTE2_V>(maskId);
        }
        bool maskBiasPreApplied = false;
        if (constInfo.attenMaskTensorFlag && attenMaskPtr != nullptr) {
            // tensor mask 统一走 fp16：非 fp16 先转换，再做 Muls(half) -> Add(half) -> Cast(fp32)
            if constexpr (!kMaskIsFp16) {
                ConvertMaskToFp16(info);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AddMaskBiasToScratch(info);
            maskBiasPreApplied = true;
        }

        CopyRowMaxPrevVf(rowMaxPrevSrc, rowMaxPrevAddr, mDeal);

        if (!maskBiasPreApplied) {
            ScaleSInPlaceVf(mm1Addr, mm1HalfAddr, total, constInfo.scaleValue);
        }
        if (constInfo.attenMaskTensorFlag && attenMaskPtr != nullptr) {
            SetFlag<HardEvent::V_MTE2>(maskId);
        }

        if (nDealEff != nDeal) {
            PadTailNegInfVf(mm1Addr, mDeal, nDeal, nDealEff);
        }

        RowReduceMaxVf(rowMaxAddr, rowMaxPrevAddr, mm1Addr, mDeal, nDealEff);
        SoftmaxExpVf(expAddr, mm1Addr, rowMaxAddr, mDeal, nDealEff);

        if (!info.isFirstS2Loop) {
            RescaleRowSumVf(rowSumAddr, rowMaxPrevAddr, rowMaxAddr, mDeal);
        }

        RowReduceSumVf(rowSumAddr, expAddr, mDeal, nDealEff);

        CastPToFp16Vf(pFp16Addr, expAddr, total);
    }

    static __simd_vf__ inline void CopyRowMaxPrevVf(__ubuf__ T* rowMax, __ubuf__ T* rowMaxPrev, uint32_t mDeal)
    {
        uint32_t remaining = mDeal;
        uint16_t loopNum = static_cast<uint16_t>((mDeal + perVegNum - 1U) / perVegNum);
        for (uint16_t i = 0; i < loopNum; i++) {
            Reg::MaskReg preg = Reg::UpdateMask<T>(remaining);
            Reg::RegTensor<T> prevReg;
            Reg::DataCopy(prevReg, rowMax + i * perVegNum);
            Reg::DataCopy(rowMaxPrev + i * perVegNum, prevReg, preg);
        }
    }

    static __simd_vf__ inline void ScaleSInPlaceVf(__ubuf__ T* mm1, __ubuf__ half* srcHalf, uint32_t total, float scale)
    {
        uint32_t remaining = total;
        uint16_t loopNum = static_cast<uint16_t>((total + perVegNum - 1U) / perVegNum);
#pragma unroll 2
        for (uint16_t i = 0; i < loopNum; i++) {
            Reg::MaskReg preg = Reg::UpdateMask<T>(remaining);
            Reg::RegTensor<half> srcHalfReg;
            if constexpr (kFp16Acc) {
                Reg::DataCopy<half>(srcHalfReg, srcHalf + i * perVegNum);
                Reg::Muls<half, half>(srcHalfReg, srcHalfReg, static_cast<half>(scale), preg);
                Reg::DataCopy(mm1 + i * perVegNum, srcHalfReg, preg);
            } else {
                Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(srcHalfReg, srcHalf + i * perVegNum);
                Reg::RegTensor<T> srcReg, dstReg;
                Reg::Cast<T, half, castF16F32>(srcReg, srcHalfReg, preg);
                Reg::Muls<T, T>(dstReg, srcReg, scale, preg);
                Reg::DataCopy(mm1 + i * perVegNum, dstReg, preg);
            }
        }
    }

    static __simd_vf__ inline void PadTailNegInfVf(__ubuf__ T* mm1, uint32_t mDeal, uint32_t nDeal, uint32_t nDealEff)
    {
        Reg::RegTensor<T> negInfReg, winReg;
        Reg::Duplicate<T>(negInfReg, kFp16Acc ? static_cast<T>(-65504.0f) : static_cast<T>(-3.0e+38f));
        uint32_t winBaseCol = nDeal & ~7U;
        uint32_t realInWin = nDeal - winBaseCol;
        for (uint16_t r = 0; r < static_cast<uint16_t>(mDeal); r++) {
            uint32_t winLanes = 8U;
            Reg::MaskReg pregWin = Reg::UpdateMask<T>(winLanes);
            if (realInWin > 0U) {
                Reg::DataCopy(winReg, mm1 + r * nDealEff + winBaseCol);
                uint32_t realLanes = realInWin;
                Reg::MaskReg pregReal = Reg::UpdateMask<T>(realLanes);
                Reg::Select<T>(winReg, winReg, negInfReg, pregReal);
                Reg::DataCopy(mm1 + r * nDealEff + winBaseCol, winReg, pregWin);
            } else {
                Reg::DataCopy(mm1 + r * nDealEff + winBaseCol, negInfReg, pregWin);
            }
            for (uint16_t w = static_cast<uint16_t>(winBaseCol + 8U); w < static_cast<uint16_t>(nDealEff); w += 8U) {
                Reg::DataCopy(mm1 + r * nDealEff + w, negInfReg, pregWin);
            }
        }
    }

    static __simd_vf__ inline void SoftmaxExpVf(__ubuf__ T* expAddr, __ubuf__ T* mm1, __ubuf__ T* rowMax,
                                                uint32_t mDeal, uint32_t nDealEff)
    {
        uint16_t mRows = static_cast<uint16_t>(mDeal);
        uint16_t perRowLoopNum = static_cast<uint16_t>((nDealEff + perVegNum - 1U) / perVegNum);
        for (uint16_t rowIdx = 0; rowIdx < mRows; rowIdx++) {
            uint32_t remaining = nDealEff;
            Reg::RegTensor<T> srcReg, maxReg, expReg;
            if constexpr (kFp16Acc) {
                Reg::DataCopy<T, Reg::LoadDist::DIST_BRC_B16>(maxReg, rowMax + rowIdx);
            } else {
                Reg::DataCopy<T, Reg::LoadDist::DIST_BRC_B32>(maxReg, rowMax + rowIdx);
            }
            for (uint16_t j = 0; j < perRowLoopNum; j++) {
                Reg::MaskReg preg = Reg::UpdateMask<T>(remaining);
                Reg::DataCopy(srcReg, mm1 + rowIdx * nDealEff + j * perVegNum);
                Reg::FusedExpSub<T>(expReg, srcReg, maxReg, preg);
                Reg::DataCopy(expAddr + rowIdx * nDealEff + j * perVegNum, expReg, preg);
            }
        }
    }

    static __simd_vf__ inline void RescaleRowSumVf(__ubuf__ T* rowSum, __ubuf__ T* rowMaxPrev, __ubuf__ T* rowMax,
                                                   uint32_t mDeal)
    {
        uint32_t remaining = mDeal;
        uint16_t loopNum = static_cast<uint16_t>((mDeal + perVegNum - 1U) / perVegNum);
#pragma unroll 2
        for (uint16_t i = 0; i < loopNum; i++) {
            Reg::MaskReg preg = Reg::UpdateMask<T>(remaining);
            Reg::RegTensor<T> prevReg, curReg, diffReg, scaleReg, sumReg;
            Reg::DataCopy(prevReg, rowMaxPrev + i * perVegNum);
            Reg::DataCopy(curReg, rowMax + i * perVegNum);
            Reg::Sub<T>(diffReg, prevReg, curReg, preg);
            Reg::Exp<T>(scaleReg, diffReg, preg);
            Reg::DataCopy(sumReg, rowSum + i * perVegNum);
            Reg::Mul<T>(sumReg, sumReg, scaleReg, preg);
            Reg::DataCopy(rowSum + i * perVegNum, sumReg, preg);
        }
    }

    static __simd_vf__ inline void CastPToFp16Vf(__ubuf__ half* pFp16, __ubuf__ T* expAddr, uint32_t total)
    {
        uint32_t remaining = total;
        uint16_t loopNum = static_cast<uint16_t>((total + perVegNum - 1U) / perVegNum);
        for (uint16_t i = 0; i < loopNum; i++) {
            Reg::MaskReg preg = Reg::UpdateMask<T>(remaining);
            Reg::RegTensor<T> pReg;
            Reg::DataCopy(pReg, expAddr + i * perVegNum);
            if constexpr (kFp16Acc) {
                Reg::DataCopy<half, Reg::StoreDist::DIST_NORM_B16>(pFp16 + i * perVegNum, pReg, preg);
            } else {
                Reg::RegTensor<half> pFp16Reg;
                Reg::Cast<half, T, castF32F16>(pFp16Reg, pReg, preg);
                Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(pFp16 + i * perVegNum, pFp16Reg, preg);
            }
        }
    }

    __aicore__ inline void AccumulateO(const RunInfoArch31& info)
    {
        uint32_t mDeal = info.mDeal;
        uint32_t dInner = info.dInner;

        __ubuf__ T* oAccAddr = GetUbAddr<T>(O_accUb);
        __ubuf__ half* mm2HalfAddr = PvAddr(info);
        __ubuf__ T* rowMaxPrevAddr = RowMaxPrevAddr(info.mSlot);
        __ubuf__ T* rowMaxAddr = RowMaxAddr(info.mSlot);

        AccumulateOVf(oAccAddr, mm2HalfAddr, rowMaxPrevAddr, rowMaxAddr, dInner, mDeal, info.isFirstS2Loop);
    }

    // 按行分块：每个向量 chunk 只覆盖同一行内的 dInner 个元素。
    // 若按 total 连续分块，dInner < perVegNum（或不是其整数倍）时一个 chunk 会跨多行，
    // 却共用同一份 m/l 标量，导致行与行之间用错重标定系数。
    static __simd_vf__ inline void AccumulateOVf(__ubuf__ T* oAcc, __ubuf__ half* mm2Half, __ubuf__ T* rowMaxPrev,
                                                 __ubuf__ T* rowMax, uint32_t dInner, uint32_t mDeal, bool isFirst)
    {
        uint32_t chunksPerRow = (dInner + perVegNum - 1U) / perVegNum;
        for (uint32_t rowIdx = 0; rowIdx < mDeal; rowIdx++) {
            uint32_t remaining = dInner;
            uint32_t rowOff = rowIdx * dInner;
            Reg::RegTensor<T> prevReg, curReg, diffReg, scaleReg;
            if (!isFirst) {
                // 行标量只与该行有关，提到 chunk 循环外，每行广播一次。
                Reg::MaskReg pregAll = Reg::CreateMask<T>();
                if constexpr (kFp16Acc) {
                    Reg::DataCopy<T, Reg::LoadDist::DIST_BRC_B16>(prevReg, rowMaxPrev + rowIdx);
                    Reg::DataCopy<T, Reg::LoadDist::DIST_BRC_B16>(curReg, rowMax + rowIdx);
                } else {
                    Reg::DataCopy<T, Reg::LoadDist::DIST_BRC_B32>(prevReg, rowMaxPrev + rowIdx);
                    Reg::DataCopy<T, Reg::LoadDist::DIST_BRC_B32>(curReg, rowMax + rowIdx);
                }
                Reg::Sub<T>(diffReg, prevReg, curReg, pregAll);
                Reg::Exp<T>(scaleReg, diffReg, pregAll);
            }
            for (uint32_t c = 0; c < chunksPerRow; c++) {
                uint32_t off = rowOff + c * perVegNum;
                Reg::MaskReg preg = Reg::UpdateMask<T>(remaining);
                Reg::RegTensor<T> oReg, mm2Reg;
                Reg::DataCopy(oReg, oAcc + off);
                if constexpr (kFp16Acc) {
                    Reg::DataCopy(mm2Reg, mm2Half + off);
                } else {
                    Reg::RegTensor<half> mm2HalfReg;
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(mm2HalfReg, mm2Half + off);
                    Reg::Cast<T, half, castF16F32>(mm2Reg, mm2HalfReg, preg);
                }
                if (!isFirst) {
                    Reg::Mul<T>(oReg, oReg, scaleReg, preg);
                }
                Reg::Add<T, Reg::MaskMergeMode::ZEROING>(oReg, oReg, mm2Reg, preg);
                Reg::DataCopy(oAcc + off, oReg, preg);
            }
        }
    }

    __aicore__ inline void FinalizeAndCopyOut(const RunInfoArch31& info)
    {
        uint32_t mDeal = info.mDeal;
        uint32_t dInner = info.dInner;

        __ubuf__ T* oAccAddr = GetUbAddr<T>(O_accUb);
        __ubuf__ T* rowSumAddr = GetUbAddr<T>(rowSumAccUb);
        __ubuf__ T* rowMaxAddr = RowMaxAddr(info.mSlot);
        __ubuf__ half* outAddr = PvAddr(info);

        FinalizeAndCopyOutVf(oAccAddr, rowSumAddr, rowMaxAddr, outAddr, dInner, mDeal);
    }

    // 与 AccumulateOVf 相同：按行分块，保证 rowSum/rowMax 广播到正确的行。
    static __simd_vf__ inline void FinalizeAndCopyOutVf(__ubuf__ T* oAcc, __ubuf__ T* rowSum, __ubuf__ T* rowMax,
                                                        __ubuf__ half* outAddr, uint32_t dInner, uint32_t mDeal)
    {
        uint32_t chunksPerRow = (dInner + perVegNum - 1U) / perVegNum;
        for (uint32_t rowIdx = 0; rowIdx < mDeal; rowIdx++) {
            uint32_t remaining = dInner;
            uint32_t rowOff = rowIdx * dInner;
            Reg::RegTensor<T> sumReg, curReg;
            if constexpr (kFp16Acc) {
                Reg::DataCopy<T, Reg::LoadDist::DIST_BRC_B16>(sumReg, rowSum + rowIdx);
                Reg::DataCopy<T, Reg::LoadDist::DIST_BRC_B16>(curReg, rowMax + rowIdx);
            } else {
                Reg::DataCopy<T, Reg::LoadDist::DIST_BRC_B32>(sumReg, rowSum + rowIdx);
                Reg::DataCopy<T, Reg::LoadDist::DIST_BRC_B32>(curReg, rowMax + rowIdx);
            }
            Reg::RegTensor<T> zeroReg;
            Reg::Duplicate<T>(zeroReg, static_cast<T>(0.0f));
            for (uint32_t c = 0; c < chunksPerRow; c++) {
                uint32_t off = rowOff + c * perVegNum;
                Reg::MaskReg preg = Reg::UpdateMask<T>(remaining);
                Reg::RegTensor<T> oReg, divReg;
                Reg::DataCopy(oReg, oAcc + off);
                Reg::MaskReg zeroMask;
                Reg::CompareScalar<T, CMPMODE::LT>(zeroMask, curReg, static_cast<T>(FLOAT_MASK_ZERO_THRESHOLD), preg);
                Reg::Div<T>(divReg, oReg, sumReg, preg);
                Reg::Select<T>(divReg, zeroReg, divReg, zeroMask);
                if constexpr (kFp16Acc) {
                    Reg::DataCopy<half, Reg::StoreDist::DIST_NORM_B16>(outAddr + off, divReg, preg);
                } else {
                    Reg::RegTensor<half> outReg;
                    Reg::Cast<half, T, castF32F16>(outReg, divReg, preg);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(outAddr + off, outReg, preg);
                }
            }
        }
    }

protected:
    static __simd_vf__ inline void RowReduceMaxVf(__ubuf__ T* accAddr, __ubuf__ T* prevAccAddr, __ubuf__ T* srcAddr,
                                                  uint32_t mDeal, uint32_t nDeal)
    {
        Reg::RegTensor<T> tmpReg, accReg, scalarReg;
        Reg::MaskReg pregAll = Reg::CreateMask<T>();
        Reg::MaskReg pregOne = Reg::CreateMask<T, Reg::MaskPattern::VL1>();
        uint16_t perRowLoopNum = static_cast<uint16_t>((nDeal + perVegNum - 1U) / perVegNum);
        uint16_t mRows = static_cast<uint16_t>(mDeal);
        for (uint16_t rowIdx = 0; rowIdx < mRows; rowIdx++) {
            Reg::Duplicate<T>(tmpReg, kFp16Acc ? static_cast<T>(-65504.0f) : static_cast<T>(-3.0e+38f));
            uint32_t remaining = nDeal;
            for (uint16_t j = 0; j < perRowLoopNum; j++) {
                Reg::MaskReg preg = Reg::UpdateMask<T>(remaining);
                Reg::RegTensor<T> srcReg;
                Reg::DataCopy(srcReg, srcAddr + rowIdx * nDeal + j * perVegNum);
                Reg::Max<T, Reg::MaskMergeMode::MERGING>(tmpReg, tmpReg, srcReg, preg);
            }
            Reg::ReduceMax<T, Reg::MaskMergeMode::ZEROING>(scalarReg, tmpReg, pregAll);
            if constexpr (kFp16Acc) {
                Reg::DataCopy<T, Reg::LoadDist::DIST_BRC_B16>(accReg, prevAccAddr + rowIdx);
            } else {
                Reg::DataCopy<T, Reg::LoadDist::DIST_BRC_B32>(accReg, prevAccAddr + rowIdx);
            }
            Reg::Max<T, Reg::MaskMergeMode::MERGING>(accReg, accReg, scalarReg, pregAll);
            if constexpr (kFp16Acc) {
                Reg::DataCopy<T, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(accAddr + rowIdx, accReg, pregOne);
            } else {
                Reg::DataCopy<T, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(accAddr + rowIdx, accReg, pregOne);
            }
        }
    }

    static __simd_vf__ inline void RowReduceSumVf(__ubuf__ T* accAddr, __ubuf__ T* srcAddr, uint32_t mDeal,
                                                  uint32_t nDeal)
    {
        Reg::RegTensor<T> tmpReg, accReg, scalarReg;
        Reg::MaskReg pregAll = Reg::CreateMask<T>();
        Reg::MaskReg pregOne = Reg::CreateMask<T, Reg::MaskPattern::VL1>();
        uint16_t perRowLoopNum = static_cast<uint16_t>((nDeal + perVegNum - 1U) / perVegNum);
        uint16_t mRows = static_cast<uint16_t>(mDeal);
        for (uint16_t rowIdx = 0; rowIdx < mRows; rowIdx++) {
            Reg::Duplicate<T>(tmpReg, static_cast<T>(0.0f));
            uint32_t remaining = nDeal;
            for (uint16_t j = 0; j < perRowLoopNum; j++) {
                Reg::MaskReg preg = Reg::UpdateMask<T>(remaining);
                Reg::RegTensor<T> srcReg;
                Reg::DataCopy(srcReg, srcAddr + rowIdx * nDeal + j * perVegNum);
                Reg::Add<T, Reg::MaskMergeMode::MERGING>(tmpReg, tmpReg, srcReg, preg);
            }
            Reg::ReduceSum<T, T, Reg::MaskMergeMode::ZEROING>(scalarReg, tmpReg, pregAll);
            if constexpr (kFp16Acc) {
                Reg::DataCopy<T, Reg::LoadDist::DIST_BRC_B16>(accReg, accAddr + rowIdx);
            } else {
                Reg::DataCopy<T, Reg::LoadDist::DIST_BRC_B32>(accReg, accAddr + rowIdx);
            }
            Reg::Add<T, Reg::MaskMergeMode::MERGING>(accReg, accReg, scalarReg, pregAll);
            if constexpr (kFp16Acc) {
                Reg::DataCopy<T, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(accAddr + rowIdx, accReg, pregOne);
            } else {
                Reg::DataCopy<T, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(accAddr + rowIdx, accReg, pregOne);
            }
        }
    }

protected:
    GlobalTensor<half> mm1ResGm;
    GlobalTensor<half> softmaxPFp16Gm;
    GlobalTensor<half> mm2ResGm;
    GlobalTensor<half> attentionOutGm;
    GlobalTensor<uint8_t> attenMaskGm;
    __gm__ uint8_t* attenMaskPtr = nullptr;

    TBuf<TPosition::VECIN> s2ScratchUb;
    TBuf<TPosition::VECOUT> pOutFp16Ub;
    TBuf<TPosition::VECOUT> spFp16Ub;
    TBuf<TPosition::VECOUT> pvFp16Ub;
    TBuf<TPosition::VECCALC> rowMaxAccUb;
    TBuf<TPosition::VECCALC> rowMaxPrevUb;
    TBuf<TPosition::VECCALC> rowSumAccUb;
    TBuf<TPosition::VECCALC> O_accUb;
    TBuf<TPosition::VECIN> attenMaskUb;
    TBuf<TPosition::VECIN> maskU8Ub;

    ConstInfoArch31 constInfo{};
};

} // namespace AttentionCommonArch31

#endif // FIA_BLOCK_VEC_NONQUANT_ARCH31_H
