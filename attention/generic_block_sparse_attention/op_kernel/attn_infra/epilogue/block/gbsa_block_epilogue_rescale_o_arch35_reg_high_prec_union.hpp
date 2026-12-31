/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EPILOGUE_BLOCK_BLOCK_EPILOGUE_RESCALE_O_ARCH35_REG_HIGH_PREC_UNION
#define EPILOGUE_BLOCK_BLOCK_EPILOGUE_RESCALE_O_ARCH35_REG_HIGH_PREC_UNION

// Included inside the A5 high-precision rescaleO epilogue. Regular methods stay in the companion header.
// Union-only RescaleO entry points and helpers. Keep Regular operator()/SubCoreCompute untouched.
static constexpr uint32_t MAX_ROW_VECTORS = 4U;

__aicore__ inline void BindUnionStatistics(Arch::Resource<ArchTag>& resource, uint32_t max, uint32_t sum)
{
    gmUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(max);
    glUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(sum);
}

__aicore__ inline void SetUnionOutputLayout(uint32_t groupSize, uint64_t tokenStride, uint64_t headStride,
                                            uint32_t lseTokenStride, uint32_t lseHeadStride)
{
    if constexpr (DispatchPolicy::SPLIT32) {
        copyUbToGmO.groupSize = groupSize;
        copyUbToGmO.tokenStride = tokenStride;
        copyUbToGmO.headStride = headStride;
        copyUbToGmO.lseTokenStride = lseTokenStride;
        copyUbToGmO.lseHeadStride = lseHeadStride;
    }
}

template <bool Final, bool HasPrevious, uint32_t Vectors>
static __simd_vf__ inline void ProcessUnionRowsVf(__ubuf__ float* go, __ubuf__ float* lo, __ubuf__ float* dm,
                                                  __ubuf__ float* gl, uint32_t rows, float pDequantScale)
{
    using namespace AscendC::Reg;
    static constexpr bool FP8_UNION = std::is_base_of_v<Epilogue::Tile::Fp8UnionRescaleTag, TileCopy_>;
    static constexpr auto rounding =
        std::is_same_v<ElementO, bfloat16_t> ? AscendC::RoundMode::CAST_RINT : AscendC::RoundMode::CAST_NONE;
    static constexpr CastTrait cast{RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, rounding};
    auto full = CreateMask<float, MaskPattern::ALL>();
    constexpr uint32_t columns = Vectors * RESCALE_VREG_SIZE;
    auto* out = reinterpret_cast<__ubuf__ ElementO*>(go);
    for (uint32_t row = 0; row < rows; ++row) {
        RegTensor<float> factor, rescale;
        if constexpr (Final) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(factor, gl + row);
        }
        if constexpr (HasPrevious) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rescale, dm + row);
        }
#pragma unroll
        for (uint32_t col = 0; col < columns; col += RESCALE_VREG_SIZE) {
            const uint32_t offset = row * columns + col;
            RegTensor<float> value, previous;
            LoadAlign(value, lo + offset);
            if constexpr (HasPrevious) {
                LoadAlign(previous, go + offset);
                Mul(previous, previous, rescale, full);
                Add(value, previous, value, full);
            }
            if constexpr (Final) {
                Div(value, value, factor, full);
                if constexpr (FP8_UNION) {
                    Muls(value, value, pDequantScale, full);
                }
                RegTensor<ElementO> packed;
                Cast<ElementO, float, cast>(packed, value, full);
                // Walk GO in increasing order before overwriting its packed view.
                StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(out + offset, packed, full);
            } else {
                StoreAlign(go + offset, value, full);
            }
        }
    }
}

template <bool Final, bool HasPrevious, uint32_t Vectors = MAX_ROW_VECTORS>
__aicore__ inline void ProcessUnionRows(__ubuf__ float* go, __ubuf__ float* lo, __ubuf__ float* dm, __ubuf__ float* gl,
                                        uint32_t rows, uint32_t vectors, float pDequantScale)
{
    if constexpr (Vectors > 1U) {
        if (vectors < Vectors) {
            ProcessUnionRows<Final, HasPrevious, Vectors - 1U>(go, lo, dm, gl, rows, vectors, pDequantScale);
            return;
        }
    }
    ProcessUnionRowsVf<Final, HasPrevious, Vectors>(go, lo, dm, gl, rows, pDequantScale);
}

template <bool PIPELINE_OPT, class TensorO, class TensorLse>
__aicore__ inline void SubCoreComputeUnion(TensorO& gOTensorTlaTile, TensorLse& gLseTensorTlaTile, uint32_t curTileMod,
                                           uint32_t ubOTmpBufId, bool isFirstKvSTile, bool isLastKvSTile,
                                           uint32_t colStrideCurSubCore, Arch::CrossCoreFlag mm2ToReFlag)
{
    constexpr bool FP8_UNION = std::is_base_of_v<Epilogue::Tile::Fp8UnionRescaleTag, TileCopy_>;
    constexpr bool UNION_ROW_RESCALE = PIPELINE_OPT || FP8_UNION;

    uint32_t rowNumCurSubCore = tla::get<0>(gOTensorTlaTile.shape());
    uint32_t colNumCurSubCore = tla::get<1>(gOTensorTlaTile.shape());
    uint32_t vlElemNum = AscendC::GetVecLen() / sizeof(ElementOTmp);
    uint32_t colTail = (colNumCurSubCore - 1) % vlElemNum + 1;
    uint16_t mLoop = rowNumCurSubCore / 2U;
    uint16_t nLoop = colNumCurSubCore / vlElemNum;
    uint16_t hasMTail = rowNumCurSubCore % 2U;
    uint16_t hasNTail = colNumCurSubCore % vlElemNum != 0U;

    __ubuf__ ElementOTmp* goUb = (__ubuf__ ElementOTmp*)goUbTensor32.GetPhyAddr();
    __ubuf__ ElementOTmp* loUb = (__ubuf__ ElementOTmp*)loUbTensor[ubOTmpBufId].GetPhyAddr();
    __ubuf__ ElementOTmp* glUb = (__ubuf__ ElementOTmp*)glUbTensor32.GetPhyAddr();
    __ubuf__ ElementOTmp* dmUb =
        (__ubuf__ ElementOTmp*)dmUbTensor32[curTileMod * RESCALE_ROW_MAX_ELEM_NUM].GetPhyAddr();
    __ubuf__ float* gmUb = (__ubuf__ float*)gmUbTensor32.GetPhyAddr();
    __ubuf__ float* lseUb = (__ubuf__ float*)lseUbTensor32.GetPhyAddr();

    WaitCrossCoreSync<4, PIPE_V>(mm2ToReFlag);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);

    const uint32_t vectors = colStrideCurSubCore / RESCALE_VREG_SIZE;
    const bool fullUnionRows = vectors != 0U && vectors <= MAX_ROW_VECTORS && UNION_ROW_RESCALE &&
                               (!FULL_QUANT_FP8 || FP8_UNION) && !loGmTransit && vlElemNum == RESCALE_VREG_SIZE &&
                               rowNumCurSubCore <= RESCALE_ROW_MAX_ELEM_NUM && !hasNTail &&
                               colNumCurSubCore == colStrideCurSubCore;
    const bool fuseNormalizeAndCast =
        fullUnionRows && isLastKvSTile && (std::is_same_v<ElementO, bfloat16_t> || std::is_same_v<ElementO, half>);
    if (fuseNormalizeAndCast) {
        if (isFirstKvSTile) {
            ProcessUnionRows<true, false>(goUb, loUb, dmUb, glUb, rowNumCurSubCore, vectors, MAX_VALUE_RECIPROCAL_FP8);
        } else {
            ProcessUnionRows<true, true>(goUb, loUb, dmUb, glUb, rowNumCurSubCore, vectors, MAX_VALUE_RECIPROCAL_FP8);
        }
    } else if (isFirstKvSTile) {
        if (!isLastKvSTile) {
            uint32_t totalCopyElems = rowNumCurSubCore * colStrideCurSubCore;
            AscendC::DataCopy(goUbTensor32, loUbTensor[ubOTmpBufId], totalCopyElems);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            DivFuncLastAndFirst(goUb, loUb, glUb, colStrideCurSubCore, colTail, vlElemNum, mLoop, nLoop, hasMTail,
                                hasNTail);
        }
    } else if (fullUnionRows && !isLastKvSTile) {
        ProcessUnionRows<false, true>(goUb, loUb, dmUb, glUb, rowNumCurSubCore, vectors, MAX_VALUE_RECIPROCAL_FP8);
    } else if (!isLastKvSTile) {
        RescaleFunc(goUb, loUb, dmUb, colStrideCurSubCore, colTail, vlElemNum, mLoop, nLoop, hasMTail, hasNTail);
    } else {
        RescaleFuncLastNotFirst(goUb, loUb, dmUb, glUb, colStrideCurSubCore, colTail, vlElemNum, mLoop, nLoop, hasMTail,
                                hasNTail);
    }
    SetCrossCoreSync<4, PIPE_V>(mm2ToReFlag);
    if (isLastKvSTile) {
        if constexpr (DispatchPolicy::LSE_MODE == LseMode::OUT_ONLY) {
            uint32_t colNumLseUb = 0;
            uint32_t colStrideLseUb = 0;
            if constexpr ((DispatchPolicy::LSE_FORMAT == LseFormat::TN1) ||
                          (DispatchPolicy::LSE_FORMAT == LseFormat::BSN1)) {
                LogSumExpFuncQSAxisIncontinuous(gmUb, glUb, lseUb, rowNumCurSubCore);
                colNumLseUb = 8;
                colStrideLseUb = 8;
            } else if constexpr (DispatchPolicy::LSE_FORMAT == LseFormat::BNS1) {
                LogSumExpFuncQSAxisContinuous(gmUb, glUb, lseUb, rowNumCurSubCore);
                colNumLseUb = 1;
                colStrideLseUb = 1;
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            auto ubLseLayoutTla = tla::MakeLayout(tla::MakeShape(rowNumCurSubCore, colNumLseUb),
                                                  tla::MakeStride(colStrideLseUb, tla::Int<1>{}));
            if constexpr (DispatchPolicy::SPLIT32) {
                if (copyUbToGmO.groupSize != 0U) {
                    copyUbToGmO.StoreLse(gLseTensorTlaTile, lseUbTensor32);
                } else {
                    auto ubLseTensorTla = tla::MakeTensor(lseUbTensor32, ubLseLayoutTla, Arch::PositionUB{});
                    CopyUbToGmLse(gLseTensorTlaTile, ubLseTensorTla);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        if (!fuseNormalizeAndCast) {
            constexpr auto rounding =
                std::is_same_v<ElementO, bfloat16_t> ? AscendC::RoundMode::CAST_RINT : AscendC::RoundMode::CAST_NONE;
            AscendC::Cast(goUbTensor16, goUbTensor32, rounding, rowNumCurSubCore * colStrideCurSubCore);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        auto ubOLayoutTla = tla::MakeLayout(tla::MakeShape(rowNumCurSubCore, colNumCurSubCore),
                                            tla::MakeStride(colStrideCurSubCore, tla::Int<1>{}));
        auto ubOTensorTla = tla::MakeTensor(goUbTensor16, ubOLayoutTla, Arch::PositionUB{});
        copyUbToGmO(gOTensorTlaTile, ubOTensorTla);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
}

template <bool PIPELINE_OPT, class TensorO, class TensorLse>
__aicore__ inline void RunUnion(TensorO& gOTensor, TensorLse& gLseTensor, GemmCoord actualOriShape, uint32_t curTileMod,
                                uint32_t gatheredKvSTileIdx, bool isFirstKvSTile, bool isLastKvSTile,
                                Arch::CrossCoreFlag mm2ToReFlag)
{
    uint32_t rowNumOri = actualOriShape[0];
    uint32_t colNumOri = actualOriShape[1];
    uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
    uint32_t colNumOriAligned16 = RoundUp(colNumOri, 16);
    uint32_t rowNumSplit = RowNumSplit(rowNumOri);
    rowNumSplit = (rowNumOri < rowNumSplit) ? rowNumOri : rowNumSplit;
    uint32_t rowNumCurSubCore = (subBlockIdx == 0) ? rowNumSplit : (rowNumOri - rowNumSplit);
    uint32_t rowOffsetCurSubCore = rowNumSplit * subBlockIdx;
    uint32_t colNumCurSubCore = colNumOri;
    uint32_t colStrideCurSubCore = colNumOriAligned16;

    auto gOTensorTlaTile =
        GetTile(gOTensor, tla::MakeCoord(rowOffsetCurSubCore, 0), tla::MakeShape(rowNumCurSubCore, colNumCurSubCore));
    auto gLseTensorTlaTile =
        GetTile(gLseTensor, tla::MakeCoord(rowOffsetCurSubCore, 0), tla::MakeShape(rowNumCurSubCore, 1));
    uint32_t ubOTmpBufId = gatheredKvSTileIdx % loUbBufNum;

    if (rowNumCurSubCore > 0) {
        SubCoreComputeUnion<PIPELINE_OPT>(gOTensorTlaTile, gLseTensorTlaTile, curTileMod, ubOTmpBufId, isFirstKvSTile,
                                          isLastKvSTile, colStrideCurSubCore, mm2ToReFlag);
    } else {
        Arch::CrossCoreWaitFlag<4, PIPE_V>(mm2ToReFlag);
        Arch::CrossCoreSetFlag<4, PIPE_V>(mm2ToReFlag);
    }
}

#endif // EPILOGUE_BLOCK_BLOCK_EPILOGUE_RESCALE_O_ARCH35_REG_HIGH_PREC_UNION
