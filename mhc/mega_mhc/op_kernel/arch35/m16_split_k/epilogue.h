/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_M16_SPLIT_K_EPILOGUE_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_M16_SPLIT_K_EPILOGUE_H

#include "layout.h"
#include "../mega_mhc_common.h"
#include "../compute/mega_mhc_sinkhorn.h"
#include "../compute/mega_mhc_mx_quant.h"

namespace MegaMhc::Schedule::M16SplitK {

__simd_vf__ inline void ZeroRowTailVf(__ubuf__ bfloat16_t* tail)
{
    using namespace AscendC;
    Reg::MaskReg allBf16 = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<bfloat16_t> zeros;
    Reg::Duplicate(zeros, static_cast<bfloat16_t>(0.0f), allBf16);
    Reg::StoreAlign(tail, zeros, allBf16);
}

__simd_vf__ inline void ZeroMxScratchVf(__ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* halfScaleAddr,
                                        uint16_t zeroVecs)
{
    using namespace AscendC;
    namespace MxQ = MegaMhc::Compute::MxQuant;
    Reg::MaskReg allU16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint16_t> zeros;
    Reg::Duplicate(zeros, uint16_t(0), allU16);
    for (uint16_t i = 0U; i < zeroVecs; ++i) {
        Reg::StoreAlign(maxExpAddr + static_cast<uint32_t>(i) * MxQ::kB16VectorElements, zeros, allU16);
        Reg::StoreAlign(halfScaleAddr + static_cast<uint32_t>(i) * MxQ::kB16VectorElements, zeros, allU16);
    }
}

// Exact OCP MXFP8 quantization matching MegaMhc::Compute::MxQuant.
__aicore__ inline void QuantizeRow(__ubuf__ bfloat16_t* row, __ubuf__ uint8_t* payload, __ubuf__ uint8_t* scale,
                                   __ubuf__ uint8_t* scratch, uint32_t d)
{
    using namespace AscendC;
    namespace MxQ = MegaMhc::Compute::MxQuant;
    const uint32_t paddedD = AlignUpBytes(d, MxQ::kInputElementsPerStep);
    if (paddedD != d) {
        asc_vf_call<ZeroRowTailVf>(row + d);
    }
    const uint32_t groups = paddedD >> 5U;
    const uint16_t dataLoops = static_cast<uint16_t>(paddedD / MxQ::kInputElementsPerStep);
    const uint16_t scaleLoops =
        static_cast<uint16_t>((groups + MxQ::kB16VectorElements - 1U) / MxQ::kB16VectorElements);
    auto* maxExpAddr = reinterpret_cast<__ubuf__ uint16_t*>(scratch);
    auto* halfScaleAddr = maxExpAddr + AlignUpBytes(groups, MxQ::kB16VectorElements);
    auto* scaleOutAddr = reinterpret_cast<__ubuf__ uint16_t*>(scale);

    const uint16_t zeroVecs = static_cast<uint16_t>(scaleLoops);
    asc_vf_call<ZeroMxScratchVf>(maxExpAddr, halfScaleAddr, zeroVecs);

    const int64_t overflow = GetCtrlSpr<60, 60>();
    SetCtrlSpr<60, 60>(0);
    MxQ::ComputeMaxExpOCP<bfloat16_t>(row, maxExpAddr, paddedD, dataLoops);
    MxQ::ComputeScaleOCP<bfloat16_t, fp8_e4m3fn_t>(maxExpAddr, scaleOutAddr, halfScaleAddr, groups, scaleLoops);
    MxQ::ComputeData<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT, bfloat16_t, fp8_e4m3fn_t>(
        row, halfScaleAddr, reinterpret_cast<__ubuf__ int8_t*>(payload), paddedD, dataLoops);
    SetCtrlSpr<60, 60>(overflow);
}

// Pair readout with a gate for small batches. At full occupancy, assign Sinkhorn lanes from the high end.
template <bool COMPACT, bool LOCAL, bool STATIC_WIDTH = false>
class Epilogue {
public:
    __aicore__ inline void Init(GM_ADDR newResidual, GM_ADDR mixScales, GM_ADDR mixBases, GM_ADDR rmsNorm1Weight,
                                GM_ADDR newPostMix, GM_ADDR newCombResMix, GM_ADDR y, GM_ADDR yQuant, GM_ADDR yScale,
                                __gm__ uint8_t* userWorkspace, __gm__ const MegaMhcTilingData* t)
    {
        if ASCEND_IS_AIV {
            const uint64_t partialMmOffset = PartialOffset<COMPACT>(t);
            newResidualGm_ = reinterpret_cast<__gm__ bfloat16_t*>(newResidual);
            partialMmGm_ = reinterpret_cast<__gm__ float*>(userWorkspace + partialMmOffset);
            mixScalesGm_ = reinterpret_cast<__gm__ float*>(mixScales);
            mixBasesGm_ = reinterpret_cast<__gm__ float*>(mixBases);
            gamma1Gm_ = reinterpret_cast<__gm__ float*>(rmsNorm1Weight);
            newPostMixGm_ = reinterpret_cast<__gm__ float*>(newPostMix);
            newCombResMixGm_ = reinterpret_cast<__gm__ float*>(newCombResMix);
            yGm_ = reinterpret_cast<__gm__ bfloat16_t*>(y);
            yQuantGm_ = reinterpret_cast<__gm__ uint8_t*>(yQuant);
            yScaleGm_ = reinterpret_cast<__gm__ uint8_t*>(yScale);
            tiling_ = t;

            const uint32_t totalRows = t->totalRows;
            const uint32_t hiddenDim = t->d;
            constexpr uint32_t activeAiv = CoreCount * AIV_PER_AIC;
            const bool splitGates = COMPACT || totalRows <= CoreCount;
            hiddenDim_ = static_cast<uint16_t>(hiddenDim);

            const uint32_t aicIdx = GetMixCoreIndex();
            const uint32_t subIdx = static_cast<uint32_t>(AscendC::GetSubBlockIdx());
            const uint32_t globalAivIdx = (aicIdx << 1U) + subIdx;

            uint32_t tokenStart = 0U;
            uint32_t tokenCount = 0U;
            doReadoutAndPost_ = true;
            doSinkhornRes_ = true;
            if (splitGates) {
                tokenStart = aicIdx;
                tokenCount = (aicIdx < totalRows) ? 1U : 0U;
                doReadoutAndPost_ = (subIdx == 0U);
                doSinkhornRes_ = (subIdx == 1U);
            } else if (t->m16SplitK.sinkRows != 0U) {
                doReadoutAndPost_ = globalAivIdx * t->m16SplitK.readRows < totalRows;
                doSinkhornRes_ = !doReadoutAndPost_;
                const uint32_t rows = doReadoutAndPost_ ? t->m16SplitK.readRows : t->m16SplitK.sinkRows;
                tokenStart = (doReadoutAndPost_ ? globalAivIdx : activeAiv - 1U - globalAivIdx) * rows;
                tokenCount = ClampExtent(tokenStart, rows, totalRows);
            } else {
                const uint32_t basePerAiv = totalRows / activeAiv;
                const uint32_t remAivs = totalRows % activeAiv;
                if (globalAivIdx < remAivs) {
                    tokenCount = basePerAiv + 1U;
                    tokenStart = globalAivIdx * (basePerAiv + 1U);
                } else {
                    tokenCount = basePerAiv;
                    tokenStart = remAivs * (basePerAiv + 1U) + (globalAivIdx - remAivs) * basePerAiv;
                }
            }
            tokenStart_ = static_cast<uint16_t>(tokenStart);
            tokenCount_ = static_cast<uint16_t>(tokenCount);

            const uint32_t ubEpiAlphaBase = AlignUpBytes(hiddenDim * 4U, UbAlign);
            const uint32_t ubEpiPartialsBase = ubEpiAlphaBase + MixBytes;
            const uint32_t partialsTotalBytes = AlignUpBytes(tokenCount * CoreCount * PacketFloats * 4U, UbAlign);
            const uint32_t ubEpiHPostInBase = ubEpiPartialsBase + partialsTotalBytes;
            ubEpiAlphaBase_ = static_cast<uint16_t>(ubEpiAlphaBase);
            ubEpiHPostInBase_ = static_cast<uint16_t>(ubEpiHPostInBase);
            ubEpiX2ReadBase_ = static_cast<uint16_t>(ubEpiHPostInBase + GateBytes);
        }
    }

    __aicore__ inline void IssuePersistentWeightsLoad(const VectorEvents& events)
    {
        if ASCEND_IS_AIV {
            if (tokenCount_ == 0U) {
                return;
            }
            const uint32_t ubEpiAlphaBase = ubEpiAlphaBase_;
            __ubuf__ float* gamma1Ub = reinterpret_cast<__ubuf__ float*>(0ULL);
            __ubuf__ float* alphaRawUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubEpiAlphaBase));
            __ubuf__ float* biasUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubEpiAlphaBase + 256U));
            if (doReadoutAndPost_) {
                CopyGmToUb(gamma1Ub, gamma1Gm_, 1U, static_cast<uint32_t>(hiddenDim_) * 4U);
            }
            CopyGmToUb(alphaRawUb, mixScalesGm_, 1U, ALPHA_COUNT * 4U);
            CopyGmToUb(biasUb, mixBasesGm_, 1U, kProjectionColumns * 4U);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(events.eventIdMte2ToVAux);
        }
    }

    __aicore__ inline void PreloadFirstTokenNewResidual(const VectorEvents& events)
    {
        if ASCEND_IS_AIV {
            if (tokenCount_ == 0U || !doReadoutAndPost_) {
                return;
            }
            const uint32_t flattenedK = static_cast<uint32_t>(hiddenDim_) << 2U;
            __ubuf__ bfloat16_t* x2ReadUb0 = reinterpret_cast<__ubuf__ bfloat16_t*>(uint64_t(ubEpiX2ReadBase_));
            CopyGmToUb(x2ReadUb0, newResidualGm_ + static_cast<uint64_t>(tokenStart_) * flattenedK, 1U,
                       flattenedK * 2U);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(events.mte2ToV[0]);
        }
    }

    __aicore__ inline void Process(const VectorEvents& events)
    {
        if ASCEND_IS_AIV {
            const uint32_t tokenCount = tokenCount_;
            if (tokenCount == 0U) {
                return;
            }
            __gm__ const MegaMhcTilingData* t = tiling_;
            const float normEps = t->normEps;
            const float mhcPreNormEps = t->mhcPreNormEps;
            const float hcEps = t->hcEps;
            const float hcPostScale = t->hcPostScale;
            const float sinkhornEps = t->sinkhornEps;
            const uint32_t numSinkhornIters = t->numSinkhornIters;

            const uint32_t hiddenDim = hiddenDim_;
            const uint32_t tokenStart = tokenStart_;
            const float invHiddenDim = 1.0f / static_cast<float>(hiddenDim);
            const float invFlattenedK = 0.25f * invHiddenDim;

            ExecuteEpilogueTokenChunk(events, tokenStart, COMPACT ? 1U : tokenCount, invHiddenDim, invFlattenedK,
                                      normEps, mhcPreNormEps, hcEps, hcPostScale, sinkhornEps, numSinkhornIters);
        }
    }

private:
    __aicore__ inline void ExecuteEpilogueTokenChunk(const VectorEvents& events, uint32_t chunkStart,
                                                     uint32_t chunkCount, float invHiddenDim, float invFlattenedK,
                                                     float normEps, float mhcPreNormEps, float hcEps, float hcPostScale,
                                                     float sinkhornEps, uint32_t numSinkhornIters)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(events.eventIdMte2ToVAux);
        const uint32_t kGrid = LOCAL ? PanelRows : CoreCount;
        const uint32_t ubEpiPartialsBase = static_cast<uint32_t>(ubEpiAlphaBase_) + MixBytes;
        __ubuf__ float* partialsUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubEpiPartialsBase));
        const uint64_t srcOffset = static_cast<uint64_t>(chunkStart) * kGrid * PacketFloats;
        const uint32_t copyBytes = chunkCount * kGrid * PacketFloats * 4U;
        CopyGmToUb(partialsUb, partialMmGm_ + srcOffset, 1U, copyBytes);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(events.eventIdMte2ToVAux);

        const bool doReadoutAndPost = doReadoutAndPost_;
        const bool doSinkhornRes = doSinkhornRes_;
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(events.eventIdMte2ToVAux);
        if (!doReadoutAndPost) {
            ReduceChunkPartialsAndGates<false, true>(chunkCount, invFlattenedK, mhcPreNormEps, hcEps, hcPostScale);
        } else if (!doSinkhornRes) {
            ReduceChunkPartialsAndGates<true, false>(chunkCount, invFlattenedK, mhcPreNormEps, hcEps, hcPostScale);
        } else {
            ReduceChunkPartialsAndGates<true, true>(chunkCount, invFlattenedK, mhcPreNormEps, hcEps, hcPostScale);
        }

        const uint32_t ubEpiHPostInBase = ubEpiHPostInBase_;
        const uint32_t ubEpiHPostOutBase = ubEpiHPostInBase + 1280U;
        const uint32_t ubEpiHResOutBase = ubEpiHPostInBase + ResGateOffset;
        if (doSinkhornRes) {
            __ubuf__ float* hResOutUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubEpiHResOutBase));
            MegaMhc::Compute::ComputeSinkhorn4x4Rows<MegaMhc::Compute::kHeadMatrixElements, COMPACT>(
                hResOutUb, chunkCount, sinkhornEps, numSinkhornIters);
        }

        FenceId<AscendC::HardEvent::V_MTE3>(events.eventIdVToMte3Aux);
        if (doSinkhornRes) {
            __ubuf__ float* hResOutUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubEpiHResOutBase));
            CopyUbToGm(newCombResMixGm_ + static_cast<uint64_t>(chunkStart) * 16U, hResOutUb, 1U,
                       chunkCount * 16U * 4U);
        }
        if (doReadoutAndPost) {
            __ubuf__ float* hPostOutUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubEpiHPostOutBase));
            CopyUbToGm(newPostMixGm_ + static_cast<uint64_t>(chunkStart) * HEAD_COUNT, hPostOutUb, 1U,
                       chunkCount * HEAD_COUNT * 4U);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(events.mte3ToVAux[0]);
        if (doReadoutAndPost) {
            RunPipelinedReadoutRms1AndOutput(events, chunkStart, chunkCount, invHiddenDim, normEps);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(events.mte3ToVAux[0]);
    }

    template <bool READOUT, bool COMBINE>
    __simd_vf__ static inline void ReduceChunkPartialsAndGatesVf(__ubuf__ float* partialsUb, __ubuf__ float* alphaRaw,
                                                                 __ubuf__ float* biasUb, __ubuf__ float* hPreUb,
                                                                 __ubuf__ float* hPostOutUb, __ubuf__ float* hResOutUb,
                                                                 uint32_t kGrid, uint16_t pairCount16,
                                                                 uint16_t chunkCount16, float invFlattenedK,
                                                                 float mhcPreNormEps, float hcEps, float hcPostScale)
    {
        using namespace AscendC;
        uint32_t lanes64 = 64U;
        uint32_t u32Lanes64 = 64U;
        uint32_t lanes32 = PacketFloats;
        uint32_t lanes24 = kProjectionColumns;
        uint32_t lanes16 = 16U;
        uint32_t lanes4 = 4U;
        Reg::MaskReg mask64 = Reg::UpdateMask<float>(lanes64);
        Reg::MaskReg maskU32 = Reg::UpdateMask<uint32_t>(u32Lanes64);
        Reg::MaskReg mask32 = Reg::UpdateMask<float>(lanes32);
        Reg::MaskReg mask24 = Reg::UpdateMask<float>(lanes24);
        Reg::MaskReg mask16 = Reg::UpdateMask<float>(lanes16);
        Reg::MaskReg mask4 = Reg::UpdateMask<float>(lanes4);

        Reg::RegTensor<float> alphaVec, biasVec, ones24;
        Reg::RegTensor<int32_t> idxSeq;
        Reg::Arange(idxSeq, 0);
        auto& laneIdx = reinterpret_cast<Reg::RegTensor<uint32_t>&>(idxSeq);
        if constexpr (!READOUT) {
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(alphaVec, alphaRaw + 2U);
        } else {
            Reg::RegTensor<uint32_t> alphaIdx, maxIdx;
            Reg::Duplicate(maxIdx, 2U, mask24);
            Reg::ShiftRights(alphaIdx, laneIdx, static_cast<int16_t>(2), mask24);
            Reg::Min(alphaIdx, alphaIdx, maxIdx, mask24);
            Reg::Gather(alphaVec, alphaRaw, alphaIdx, mask24);
        }
        Reg::LoadAlign(biasVec, biasUb);
        Reg::Duplicate(ones24, 1.0f, mask24);
        Reg::RegTensor<uint32_t> xor32Const, perm32Idx, resIdx, postIdx;
        Reg::Duplicate(xor32Const, 32U, maskU32);
        Reg::Xor(perm32Idx, laneIdx, xor32Const, maskU32);
        Reg::Adds(resIdx, laneIdx, 8U, maskU32);
        Reg::Adds(postIdx, laneIdx, 4U, maskU32);

        for (uint16_t localTok = 0U; localTok < chunkCount16; ++localTok) {
            __ubuf__ float* tokPartials = partialsUb + static_cast<uint32_t>(localTok) * kGrid * PacketFloats;

            Reg::RegTensor<float> gramSqVec;
            if constexpr (!LOCAL) {
                Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(gramSqVec, tokPartials + PARTIAL_GRAM_COL);
                Reg::Muls(gramSqVec, gramSqVec, invFlattenedK, mask24);
                Reg::Adds(gramSqVec, gramSqVec, mhcPreNormEps, mask24);
                Reg::Sqrt(gramSqVec, gramSqVec, mask24);
                Reg::Div(gramSqVec, ones24, gramSqVec, mask24);
            }
            Reg::RegTensor<float> pairAcc;
            Reg::LoadAlign(pairAcc, tokPartials);
            for (uint16_t pairIdx = 1U; pairIdx < pairCount16; ++pairIdx) {
                Reg::RegTensor<float> pairVal;
                Reg::LoadAlign(pairVal, tokPartials + static_cast<uint32_t>(pairIdx) * 64U);
                Reg::Add(pairAcc, pairAcc, pairVal, mask64);
            }

            Reg::RegTensor<float> hiVec, oddSplitVec;
            Reg::Gather(oddSplitVec, pairAcc, perm32Idx);
            Reg::Add(hiVec, pairAcc, oddSplitVec, mask32);

            if constexpr (LOCAL) {
                Reg::RegTensor<uint32_t> idx;
                Reg::Duplicate(idx, PARTIAL_GRAM_COL, maskU32);
                Reg::Gather(gramSqVec, hiVec, idx);
                Reg::Muls(gramSqVec, gramSqVec, invFlattenedK, mask24);
                Reg::Adds(gramSqVec, gramSqVec, mhcPreNormEps, mask24);
                Reg::Sqrt(gramSqVec, gramSqVec, mask24);
                Reg::Div(gramSqVec, ones24, gramSqVec, mask24);
            }

            Reg::Mul(hiVec, hiVec, gramSqVec, mask24);
            Reg::Mul(hiVec, hiVec, alphaVec, mask24);
            Reg::Add(hiVec, hiVec, biasVec, mask24);

            if constexpr (COMBINE) {
                Reg::RegTensor<float> resLogits;
                Reg::Gather(resLogits, hiVec, resIdx);
                Reg::StoreAlign(hResOutUb + localTok * 16U, resLogits, mask16);
            }

            if constexpr (READOUT) {
                Reg::RegTensor<float> negGate;
                Reg::Muls(negGate, hiVec, -1.0f, mask24);
                Reg::Exp(negGate, negGate, mask24);
                Reg::Adds(negGate, negGate, 1.0f, mask24);
                Reg::Div(negGate, ones24, negGate, mask24);

                Reg::RegTensor<float> preGate;
                Reg::Adds(preGate, negGate, hcEps, mask4);
                Reg::StoreAlign(hPreUb + localTok * 8U, preGate, mask4);

                Reg::RegTensor<float> postGate;
                Reg::Gather(postGate, negGate, postIdx);
                Reg::Muls(postGate, postGate, hcPostScale, mask4);
                Reg::Store<float>(hPostOutUb + static_cast<uint32_t>(localTok) * HEAD_COUNT, postGate, HEAD_COUNT);
            }
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }

    template <bool READOUT, bool COMBINE>
    __aicore__ inline void ReduceChunkPartialsAndGates(uint32_t chunkCount, float invFlattenedK, float mhcPreNormEps,
                                                       float hcEps, float hcPostScale)
    {
        const uint32_t ubEpiAlphaBase = ubEpiAlphaBase_;
        const uint32_t ubEpiHPostInBase = ubEpiHPostInBase_;
        __ubuf__ float* partialsUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubEpiAlphaBase + MixBytes));
        __ubuf__ float* alphaRaw = reinterpret_cast<__ubuf__ float*>(uint64_t(ubEpiAlphaBase));
        __ubuf__ float* biasUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubEpiAlphaBase + 256U));
        __ubuf__ float* hPreUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubEpiHPostInBase + 1024U));
        __ubuf__ float* hPostOutUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubEpiHPostInBase + 1280U));
        __ubuf__ float* hResOutUb = reinterpret_cast<__ubuf__ float*>(uint64_t(ubEpiHPostInBase + ResGateOffset));

        const uint32_t kGrid = LOCAL ? PanelRows : CoreCount;
        const uint16_t pairCount16 = static_cast<uint16_t>(kGrid >> 1U);
        const uint16_t chunkCount16 = static_cast<uint16_t>(chunkCount);
        asc_vf_call<ReduceChunkPartialsAndGatesVf<READOUT, COMBINE>>(partialsUb, alphaRaw, biasUb, hPreUb, hPostOutUb,
                                                                     hResOutUb, kGrid, pairCount16, chunkCount16,
                                                                     invFlattenedK, mhcPreNormEps, hcEps, hcPostScale);
    }

    __simd_vf__ static inline void ComputeReadoutRms1RowVf(__ubuf__ bfloat16_t* x2ReadUb, __ubuf__ float* hPreTokUb,
                                                           __ubuf__ float* gamma1Ub, __ubuf__ bfloat16_t* hInBf16Ub,
                                                           __ubuf__ bfloat16_t* yBf16Ub, __ubuf__ uint8_t* mxScratchUb,
                                                           uint32_t hiddenDim, uint16_t fullChunks16,
                                                           float invHiddenDim, float normEps)
    {
        using namespace AscendC;
        uint32_t lanes64 = 64U;
        uint32_t u32Lanes64 = 64U;
        Reg::MaskReg full = Reg::UpdateMask<float>(lanes64);
        Reg::MaskReg fullU32 = Reg::UpdateMask<uint32_t>(u32Lanes64);
        Reg::MaskReg allBf16 = Reg::CreateMask<bfloat16_t, Reg::MaskPattern::ALL>();

        Reg::RegTensor<float> w0, w1, w2, w3;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(w0, hPreTokUb + 0U);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(w1, hPreTokUb + 1U);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(w2, hPreTokUb + 2U);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(w3, hPreTokUb + 3U);

        Reg::RegTensor<float> sqAccEven, sqAccOdd;
        Reg::Duplicate(sqAccEven, 0.0f, full);
        Reg::Duplicate(sqAccOdd, 0.0f, full);

        for (uint16_t blk = 0U; blk < fullChunks16; ++blk) {
            const uint32_t col = static_cast<uint32_t>(blk) * 128U;
            Reg::RegTensor<bfloat16_t> b0, b1, b2, b3;
            Reg::LoadAlign(b0, x2ReadUb + 0U * hiddenDim + col);
            Reg::LoadAlign(b1, x2ReadUb + 1U * hiddenDim + col);
            Reg::LoadAlign(b2, x2ReadUb + 2U * hiddenDim + col);
            Reg::LoadAlign(b3, x2ReadUb + 3U * hiddenDim + col);

            Reg::RegTensor<float> f0Even, f1Even, f2Even, f3Even;
            Reg::Cast<float, bfloat16_t, CAST_EVEN_TO_F32>(f0Even, b0, allBf16);
            Reg::Cast<float, bfloat16_t, CAST_EVEN_TO_F32>(f1Even, b1, allBf16);
            Reg::Cast<float, bfloat16_t, CAST_EVEN_TO_F32>(f2Even, b2, allBf16);
            Reg::Cast<float, bfloat16_t, CAST_EVEN_TO_F32>(f3Even, b3, allBf16);
            Reg::Mul(f0Even, f0Even, w0, full);
            Reg::MulAddDst(f0Even, f1Even, w1, full);
            Reg::MulAddDst(f0Even, f2Even, w2, full);
            Reg::MulAddDst(f0Even, f3Even, w3, full);

            Reg::RegTensor<bfloat16_t> hEvenHigh, hEvenLow;
            Reg::Cast<bfloat16_t, float, CAST_F32_TO_ODD>(hEvenHigh, f0Even, full);
            auto& hEvenRounded = reinterpret_cast<Reg::RegTensor<float>&>(hEvenHigh);
            Reg::MulAddDst(sqAccEven, hEvenRounded, hEvenRounded, full);
            Reg::Cast<bfloat16_t, float, CAST_F32_TO_EVEN>(hEvenLow, f0Even, full);

            Reg::RegTensor<float> f0Odd, f1Odd, f2Odd, f3Odd;
            Reg::Cast<float, bfloat16_t, CAST_ODD_TO_F32>(f0Odd, b0, allBf16);
            Reg::Cast<float, bfloat16_t, CAST_ODD_TO_F32>(f1Odd, b1, allBf16);
            Reg::Cast<float, bfloat16_t, CAST_ODD_TO_F32>(f2Odd, b2, allBf16);
            Reg::Cast<float, bfloat16_t, CAST_ODD_TO_F32>(f3Odd, b3, allBf16);
            Reg::Mul(f0Odd, f0Odd, w0, full);
            Reg::MulAddDst(f0Odd, f1Odd, w1, full);
            Reg::MulAddDst(f0Odd, f2Odd, w2, full);
            Reg::MulAddDst(f0Odd, f3Odd, w3, full);

            Reg::RegTensor<bfloat16_t> hOddHigh;
            Reg::Cast<bfloat16_t, float, CAST_F32_TO_ODD>(hOddHigh, f0Odd, full);
            auto& hOddRounded = reinterpret_cast<Reg::RegTensor<float>&>(hOddHigh);
            Reg::MulAddDst(sqAccOdd, hOddRounded, hOddRounded, full);

            auto& packedU32 = reinterpret_cast<Reg::RegTensor<uint32_t>&>(hEvenLow);
            auto& oddU32 = reinterpret_cast<Reg::RegTensor<uint32_t>&>(hOddHigh);
            Reg::Or(packedU32, packedU32, oddU32, fullU32);
            Reg::StoreAlign(hInBf16Ub + col, hEvenLow, allBf16);
        }

        Reg::Add(sqAccEven, sqAccEven, sqAccOdd, full);

        __ubuf__ float* rstdScratch = reinterpret_cast<__ubuf__ float*>(mxScratchUb);
        uint32_t lane1 = 1U;
        Reg::MaskReg maskOne = Reg::UpdateMask<float>(lane1);
        Reg::RegTensor<float> sumSq, invRms1, ones;
        Reg::Duplicate(ones, 1.0f, maskOne);
        Reg::Reduce<AscendC::ReduceType::SUM>(sumSq, sqAccEven, full);
        Reg::Muls(invRms1, sumSq, invHiddenDim, maskOne);
        Reg::Adds(invRms1, invRms1, normEps, maskOne);
        Reg::Sqrt(invRms1, invRms1, maskOne);
        Reg::Div(invRms1, ones, invRms1, maskOne);
        Reg::Store<float>(rstdScratch, invRms1, 1U);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

        Reg::RegTensor<float> rstdVec;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(rstdVec, rstdScratch);

        const uint16_t repeats = fullChunks16 * 2U;
        Reg::RegTensor<float> h, gamma;
        Reg::RegTensor<bfloat16_t> y;
        for (uint16_t blk = 0U; blk < repeats; ++blk) {
            const uint32_t col = static_cast<uint32_t>(blk) * 64U;
            MegaMhc::Compute::LoadActivation<bfloat16_t>(h, hInBf16Ub + col, full);
            Reg::LoadAlign(gamma, gamma1Ub + col);
            Reg::Mul(h, h, rstdVec, full);
            Reg::Mul(h, h, gamma, full);
            Reg::Cast<bfloat16_t, float, CAST_F32_TO_EVEN>(y, h, full);
            Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(yBf16Ub + col, y, full);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }

    __aicore__ inline void ComputeReadoutRms1Row(__ubuf__ bfloat16_t* x2ReadUb, __ubuf__ float* hPreTokUb,
                                                 __ubuf__ float* gamma1Ub, __ubuf__ bfloat16_t* hInBf16Ub,
                                                 __ubuf__ bfloat16_t* yBf16Ub, __ubuf__ uint8_t* mxScratchUb,
                                                 float invHiddenDim, float normEps)
    {
        const uint32_t hiddenDim = hiddenDim_;
        const uint16_t fullChunks16 = static_cast<uint16_t>(hiddenDim >> 7U);
        asc_vf_call<ComputeReadoutRms1RowVf>(x2ReadUb, hPreTokUb, gamma1Ub, hInBf16Ub, yBf16Ub, mxScratchUb, hiddenDim,
                                             fullChunks16, invHiddenDim, normEps);
    }

    __aicore__ inline void RunPipelinedReadoutRms1AndOutput(const VectorEvents& events, uint32_t chunkStart,
                                                            uint32_t chunkCount, float invHiddenDim, float normEps)
    {
        const uint32_t hiddenDim = hiddenDim_;
        const uint32_t flattenedK = hiddenDim << 2U;
        const uint32_t outputMode = tiling_->outputMode;
        const uint32_t mxBlocks = hiddenDim >> 5U;
        const uint32_t paddedYElems = AlignUpBytes(hiddenDim, 256U);
        const uint32_t ubEpiX2ReadBase = ubEpiX2ReadBase_;
        const uint32_t ubEpiX2ReadBankBytes = AlignUpBytes(flattenedK * 2U, UbAlign);
        const uint32_t ubEpiHinBf16Base = ubEpiX2ReadBase + 2U * ubEpiX2ReadBankBytes;
        const uint32_t hinBytes = AlignUpBytes(hiddenDim * 2U, UbAlign);
        const uint32_t ubEpiYBf16Base = ubEpiHinBf16Base + hinBytes;
        const uint32_t ubEpiYBf16BankBytes = AlignUpBytes(paddedYElems * 2U, UbAlign);
        const uint32_t ubEpiYQuantBase = ubEpiYBf16Base + 2U * ubEpiYBf16BankBytes;
        const uint32_t ubEpiYQuantBankBytes = AlignUpBytes(paddedYElems, UbAlign);
        const uint32_t ubEpiYScaleBase = ubEpiYQuantBase + 2U * ubEpiYQuantBankBytes;
        const uint32_t ubEpiYScaleBankBytes = AlignUpBytes(paddedYElems >> 5U, UbAlign);
        const uint32_t ubEpiMxScratchBase = ubEpiYScaleBase + 2U * ubEpiYScaleBankBytes;

        __ubuf__ float* gamma1Ub = reinterpret_cast<__ubuf__ float*>(0ULL);
        __ubuf__ float* hPreBaseUb =
            reinterpret_cast<__ubuf__ float*>(uint64_t(static_cast<uint32_t>(ubEpiHPostInBase_) + 1024U));
        __ubuf__ bfloat16_t* hInBf16Ub = reinterpret_cast<__ubuf__ bfloat16_t*>(uint64_t(ubEpiHinBf16Base));
        __ubuf__ uint8_t* mxScratchUb = reinterpret_cast<__ubuf__ uint8_t*>(uint64_t(ubEpiMxScratchBase));

        for (uint32_t localTok = 0U; localTok < chunkCount; ++localTok) {
            const uint32_t tokenIdx = chunkStart + localTok;
            const uint32_t epiPingPongIndex = localTok & 1U;
            if (localTok + 1U < chunkCount) {
                const uint32_t nextEpiPingPongIndex = (localTok + 1U) & 1U;
                const uint32_t nextTokenIdx = chunkStart + localTok + 1U;
                if (localTok >= 1U) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(events.vToMte2[nextEpiPingPongIndex]);
                }
                __ubuf__ bfloat16_t* x2NextUb = reinterpret_cast<__ubuf__ bfloat16_t*>(
                    uint64_t(ubEpiX2ReadBase + nextEpiPingPongIndex * ubEpiX2ReadBankBytes));
                CopyGmToUb(x2NextUb, newResidualGm_ + static_cast<uint64_t>(nextTokenIdx) * flattenedK, 1U,
                           flattenedK * 2U);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(events.mte2ToV[nextEpiPingPongIndex]);
            }

            const AscendC::TEventID curMte2ToV = events.mte2ToV[epiPingPongIndex];
            const AscendC::TEventID curVToMte2 = events.vToMte2[epiPingPongIndex];
            const AscendC::TEventID curVToMte3 = events.vToMte3[epiPingPongIndex];
            const AscendC::TEventID curMte3ToV = events.mte3ToV[epiPingPongIndex];
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(curMte2ToV);
            if (localTok >= 2U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(curMte3ToV);
            }
            __ubuf__ bfloat16_t* x2CurUb = reinterpret_cast<__ubuf__ bfloat16_t*>(
                uint64_t(ubEpiX2ReadBase + epiPingPongIndex * ubEpiX2ReadBankBytes));
            __ubuf__ bfloat16_t* yBf16CurUb = reinterpret_cast<__ubuf__ bfloat16_t*>(
                uint64_t(ubEpiYBf16Base + epiPingPongIndex * ubEpiYBf16BankBytes));
            __ubuf__ uint8_t* yQuantCurUb = reinterpret_cast<__ubuf__ uint8_t*>(
                uint64_t(ubEpiYQuantBase + epiPingPongIndex * ubEpiYQuantBankBytes));
            __ubuf__ uint8_t* yScaleCurUb = reinterpret_cast<__ubuf__ uint8_t*>(
                uint64_t(ubEpiYScaleBase + epiPingPongIndex * ubEpiYScaleBankBytes));

            ComputeReadoutRms1Row(x2CurUb, hPreBaseUb + localTok * 8U, gamma1Ub, hInBf16Ub, yBf16CurUb, mxScratchUb,
                                  invHiddenDim, normEps);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(curVToMte2);

            if (Kernel::HasUnquantizedOutput(outputMode)) {
                FenceId<AscendC::HardEvent::V_MTE3>(curVToMte3);
                CopyUbToGm(yGm_ + static_cast<uint64_t>(tokenIdx) * hiddenDim, yBf16CurUb, 1U, hiddenDim * 2U);
            }
            if (Kernel::HasMxFp8Output(outputMode)) {
                QuantizeRow(yBf16CurUb, yQuantCurUb, yScaleCurUb, mxScratchUb, hiddenDim);
                FenceId<AscendC::HardEvent::V_MTE3>(curVToMte3);
                CopyUbToGm(yQuantGm_ + static_cast<uint64_t>(tokenIdx) * hiddenDim, yQuantCurUb, 1U, hiddenDim);
                CopyUbToGm(yScaleGm_ + static_cast<uint64_t>(tokenIdx) * mxBlocks, yScaleCurUb, 1U, mxBlocks);
            }

            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(curMte3ToV);
        }

        if (chunkCount >= 1U) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(events.mte3ToV[0]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(events.vToMte2[0]);
        }
        if (chunkCount >= 2U) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(events.mte3ToV[1]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(events.vToMte2[1]);
        }
    }

    __gm__ bfloat16_t* newResidualGm_;
    __gm__ float* partialMmGm_;
    __gm__ float* mixScalesGm_;
    __gm__ float* mixBasesGm_;
    __gm__ float* gamma1Gm_;
    __gm__ float* newPostMixGm_;
    __gm__ float* newCombResMixGm_;
    __gm__ bfloat16_t* yGm_;
    __gm__ uint8_t* yQuantGm_;
    __gm__ uint8_t* yScaleGm_;
    __gm__ const MegaMhcTilingData* tiling_;

    uint16_t hiddenDim_;
    uint16_t tokenStart_;
    uint16_t tokenCount_;
    uint16_t ubEpiAlphaBase_;
    uint16_t ubEpiHPostInBase_;
    uint16_t ubEpiX2ReadBase_;
    bool doReadoutAndPost_;
    bool doSinkhornRes_;
};

} // namespace MegaMhc::Schedule::M16SplitK

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_M16_SPLIT_K_EPILOGUE_H
