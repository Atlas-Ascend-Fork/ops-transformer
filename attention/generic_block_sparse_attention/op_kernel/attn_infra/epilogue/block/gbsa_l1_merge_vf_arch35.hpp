/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_L1_MERGE_VF_ARCH35_HPP
#define GBSA_L1_MERGE_VF_ARCH35_HPP

#include "kernel_operator.h"

// Shared Arch35 Vector Functions for L1 streaming 2-way online-softmax merge.
namespace NpuArch::Epilogue::Block::GbsaL1MergeVF {
using namespace AscendC;
using namespace AscendC::Reg;

constexpr float EMPTY_LSE = -3.402823466e+38f;
constexpr CastTrait MERGE_RINT = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

__simd_vf__ inline void FillNeutralStats(__ubuf__ float* lse, uint32_t rows)
{
    RegTensor<float> empty;
    Duplicate(empty, EMPTY_LSE);
    uint32_t remRows = rows;
    MaskReg rowMask = UpdateMask<float>(remRows);
    StoreAlign(lse, empty, rowMask);
}

__aicore__ inline void FillNeutralStatsCallVF(const LocalTensor<float>& lse, uint32_t rows)
{
    FillNeutralStats(reinterpret_cast<__ubuf__ float*>(lse.GetPhyAddr()), rows);
}

// Compute 2-way online softmax merge weights and updated LSE in FP32.
// wAcc may alias accLse and newLse may alias curLse.
__simd_vf__ inline void PrepareMergeWeights(__ubuf__ float* wAcc, __ubuf__ float* wCur, __ubuf__ float* newLse,
                                            __ubuf__ float* accLse, __ubuf__ float* curLse, uint32_t rows)
{
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    uint32_t rem = rows;
    MaskReg mask = UpdateMask<float>(rem);
    MaskReg validAcc, validCur, validAny;
    RegTensor<float> a, c, m, ta, tc, s, safeS, out, zero, one, empty;
    Duplicate(zero, 0.0f);
    Duplicate(one, 1.0f);
    Duplicate(empty, EMPTY_LSE);
    LoadAlign(a, accLse);
    LoadAlign(c, curLse);
    Compares<float, CMPMODE::GT>(validAcc, a, EMPTY_LSE, mask);
    Compares<float, CMPMODE::GT>(validCur, c, EMPTY_LSE, mask);
    Select(a, a, empty, validAcc);
    Select(c, c, empty, validCur);
    Max(m, a, c, mask);
    Sub(ta, a, m, mask);
    Exp(ta, ta, mask);
    Select(ta, ta, zero, validAcc);
    Sub(tc, c, m, mask);
    Exp(tc, tc, mask);
    Select(tc, tc, zero, validCur);
    Add(s, ta, tc, mask);
    Compares<float, CMPMODE::GT>(validAny, s, 0.0f, mask);
    Select(safeS, s, one, validAny);
    Ln(out, safeS, mask);
    Add(out, out, m, mask);
    Select(out, out, empty, validAny);
    StoreAlign(newLse, out, mask);
    Div(ta, ta, safeS, mask);
    Select(ta, ta, zero, validAcc);
    Div(tc, tc, safeS, mask);
    Select(tc, tc, zero, validCur);
    StoreAlign(wAcc, ta, mask);
    StoreAlign(wCur, tc, mask);
}

__aicore__ inline void PrepareMergeWeightsCallVF(const LocalTensor<float>& wAcc, const LocalTensor<float>& wCur,
                                                 const LocalTensor<float>& newLse, const LocalTensor<float>& accLse,
                                                 const LocalTensor<float>& curLse, uint32_t rows)
{
    PrepareMergeWeights(
        reinterpret_cast<__ubuf__ float*>(wAcc.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(wCur.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(newLse.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(accLse.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(curLse.GetPhyAddr()), rows);
}

// Fuse current-chunk FP32 normalization with 2-way merge against GM accumulator in UB.
// Masking acc before Mul prevents NaN * 0 when splitIdx==0 left partialO unwritten.
template <class OutputT>
__simd_vf__ inline void MergeNormalize(__ubuf__ OutputT* output, __ubuf__ float* accBuf, __ubuf__ float* numerator,
                                       __ubuf__ float* sum, __ubuf__ float* wAcc, __ubuf__ float* wCur,
                                       uint16_t firstRow, uint16_t rows, uint16_t dim)
{
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> denominator, value, acc, wa, wc, zero, unit;
    Duplicate(zero, 0.0f);
    Duplicate(unit, 1.0f);
    for (uint16_t row = 0; row < rows; ++row) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(wa, wAcc + firstRow + row);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(wc, wCur + firstRow + row);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(denominator, sum + firstRow + row);
        MaskReg useAcc, useCur;
        Compares<float, CMPMODE::GT>(useAcc, wa, 0.0f, all);
        Compares<float, CMPMODE::GT>(useCur, denominator, 0.0f, all);
        Select(denominator, denominator, unit, useCur);
        for (uint16_t column = 0; column < dim; column += 64U) {
            LoadAlign(value, numerator + (firstRow + row) * dim + column);
            Div(value, value, denominator, all);
            Select(value, value, zero, useCur);
            Mul(value, value, wc, all);
            LoadAlign(acc, accBuf + row * dim + column);
            Select(acc, acc, zero, useAcc);
            Mul(acc, acc, wa, all);
            Add(value, value, acc, all);
            if constexpr (AscendC::IsSameType<OutputT, float>::value) {
                StoreAlign(output + row * dim + column, value, all);
            } else {
                RegTensor<OutputT> converted;
                Cast<OutputT, float, MERGE_RINT>(converted, value, all);
                StoreAlign<OutputT, StoreDist::DIST_PACK_B32>(output + row * dim + column, converted, all);
            }
        }
    }
}

template <class OutputT>
__aicore__ inline void MergeNormalizeCallVF(const LocalTensor<OutputT>& dst, const LocalTensor<float>& accBuf,
                                            const LocalTensor<float>& numerator, const LocalTensor<float>& sum,
                                            const LocalTensor<float>& wAcc, const LocalTensor<float>& wCur,
                                            uint16_t firstRow, uint16_t rows, uint16_t dim)
{
    MergeNormalize<OutputT>(
        reinterpret_cast<__ubuf__ OutputT*>(dst.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(accBuf.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(numerator.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(wAcc.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(wCur.GetPhyAddr()),
        firstRow, rows, dim);
}

// Convert accumulated FP32 partial rows to OutputT for an empty final L1 chunk,
// zeroing rows whose accLse indicates all preceding chunks were empty.
template <class OutputT>
__simd_vf__ inline void CastFromPartial(__ubuf__ OutputT* output, __ubuf__ float* accBuf, __ubuf__ float* accLse,
                                        uint16_t firstRow, uint16_t rows, uint16_t dim)
{
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> lseVal, acc, zero;
    Duplicate(zero, 0.0f);
    for (uint16_t row = 0; row < rows; ++row) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(lseVal, accLse + firstRow + row);
        MaskReg validAcc;
        Compares<float, CMPMODE::GT>(validAcc, lseVal, EMPTY_LSE, all);
        for (uint16_t column = 0; column < dim; column += 64U) {
            LoadAlign(acc, accBuf + row * dim + column);
            Select(acc, acc, zero, validAcc);
            if constexpr (AscendC::IsSameType<OutputT, float>::value) {
                StoreAlign(output + row * dim + column, acc, all);
            } else {
                RegTensor<OutputT> converted;
                Cast<OutputT, float, MERGE_RINT>(converted, acc, all);
                StoreAlign<OutputT, StoreDist::DIST_PACK_B32>(output + row * dim + column, converted, all);
            }
        }
    }
}

template <class OutputT>
__aicore__ inline void CastFromPartialCallVF(const LocalTensor<OutputT>& dst, const LocalTensor<float>& accBuf,
                                             const LocalTensor<float>& accLse, uint16_t firstRow, uint16_t rows,
                                             uint16_t dim)
{
    CastFromPartial<OutputT>(reinterpret_cast<__ubuf__ OutputT*>(dst.GetPhyAddr()),
                             reinterpret_cast<__ubuf__ float*>(accBuf.GetPhyAddr()),
                             reinterpret_cast<__ubuf__ float*>(accLse.GetPhyAddr()), firstRow, rows, dim);
}

// Merge already-normalized FP32 current output in-place with FP32 accumulator from GM.
// Supports arbitrary headDim with colStride = AlignUp(dim, 16) and zeroes row tail padding.
__simd_vf__ inline void MergeNormalized(__ubuf__ float* curAndDst, __ubuf__ float* accBuf, __ubuf__ float* wAcc,
                                        __ubuf__ float* wCur, uint32_t rows, uint32_t dim, uint32_t colStride)
{
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    constexpr uint32_t lanes = 64U;
    const uint32_t fullCols = (dim / lanes) * lanes;
    const uint32_t tailCols = dim - fullCols;
    const uint32_t paddedCols = colStride - fullCols;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg tailMask, storeMask;
    if (tailCols != 0U) {
        uint32_t remTail = tailCols;
        uint32_t remPad = paddedCols;
        tailMask = UpdateMask<float>(remTail);
        storeMask = UpdateMask<float>(remPad);
    }
    RegTensor<float> cur, acc, wa, wc, zero;
    Duplicate(zero, 0.0f);
    for (uint32_t row = 0U; row < rows; ++row) {
        const uint32_t rowBase = row * colStride;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(wa, wAcc + row);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(wc, wCur + row);
        MaskReg useAcc, useCur;
        Compares<float, CMPMODE::GT>(useAcc, wa, 0.0f, all);
        Compares<float, CMPMODE::GT>(useCur, wc, 0.0f, all);
        for (uint32_t col = 0U; col < fullCols; col += lanes) {
            const uint32_t off = rowBase + col;
            LoadAlign(cur, curAndDst + off);
            Select(cur, cur, zero, useCur);
            Mul(cur, cur, wc, all);
            LoadAlign(acc, accBuf + off);
            Select(acc, acc, zero, useAcc);
            Mul(acc, acc, wa, all);
            Add(cur, cur, acc, all);
            StoreAlign(curAndDst + off, cur, all);
        }
        if (tailCols != 0U) {
            const uint32_t off = rowBase + fullCols;
            LoadAlign(cur, curAndDst + off);
            Select(cur, cur, zero, useCur);
            Mul(cur, cur, wc, tailMask);
            LoadAlign(acc, accBuf + off);
            Select(acc, acc, zero, useAcc);
            Mul(acc, acc, wa, tailMask);
            Add(cur, cur, acc, tailMask);
            Select(cur, cur, zero, tailMask);
            StoreAlign(curAndDst + off, cur, storeMask);
        }
    }
}

__aicore__ inline void MergeNormalizedCallVF(const LocalTensor<float>& curAndDst, const LocalTensor<float>& accBuf,
                                             const LocalTensor<float>& wAcc, const LocalTensor<float>& wCur,
                                             uint32_t rows, uint32_t dim, uint32_t colStride)
{
    MergeNormalized(reinterpret_cast<__ubuf__ float*>(curAndDst.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float*>(accBuf.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float*>(wAcc.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float*>(wCur.GetPhyAddr()), rows, dim, colStride);
}

// Zero rows in dst whose accLse indicates all preceding L1 chunks were empty, and zero row tail padding.
__simd_vf__ inline void ZeroEmptyPartialRows(__ubuf__ float* dst, __ubuf__ float* accLse, uint32_t rows, uint32_t dim,
                                             uint32_t colStride)
{
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    constexpr uint32_t lanes = 64U;
    const uint32_t fullCols = (dim / lanes) * lanes;
    const uint32_t tailCols = dim - fullCols;
    const uint32_t paddedCols = colStride - fullCols;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg tailMask, storeMask;
    if (tailCols != 0U) {
        uint32_t remTail = tailCols;
        uint32_t remPad = paddedCols;
        tailMask = UpdateMask<float>(remTail);
        storeMask = UpdateMask<float>(remPad);
    }
    RegTensor<float> lseVal, val, zero;
    Duplicate(zero, 0.0f);
    for (uint32_t row = 0U; row < rows; ++row) {
        const uint32_t rowBase = row * colStride;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(lseVal, accLse + row);
        MaskReg validAcc;
        Compares<float, CMPMODE::GT>(validAcc, lseVal, EMPTY_LSE, all);
        for (uint32_t col = 0U; col < fullCols; col += lanes) {
            const uint32_t off = rowBase + col;
            LoadAlign(val, dst + off);
            Select(val, val, zero, validAcc);
            StoreAlign(dst + off, val, all);
        }
        if (tailCols != 0U) {
            const uint32_t off = rowBase + fullCols;
            LoadAlign(val, dst + off);
            Select(val, val, zero, validAcc);
            Select(val, val, zero, tailMask);
            StoreAlign(dst + off, val, storeMask);
        }
    }
}

__aicore__ inline void ZeroEmptyPartialRowsCallVF(const LocalTensor<float>& dst, const LocalTensor<float>& accLse,
                                                  uint32_t rows, uint32_t dim, uint32_t colStride)
{
    ZeroEmptyPartialRows(reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ float*>(accLse.GetPhyAddr()), rows, dim, colStride);
}

// Scatter contiguous FP32 LSE values to 32-byte-strided slots for TN1/BSN1 CopyUbToGmLse.
__simd_vf__ inline void PackLseStride8(__ubuf__ float* dst, __ubuf__ float* src, uint32_t rows)
{
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    uint32_t rem = rows;
    MaskReg mask = UpdateMask<float>(rem);
    RegTensor<float> val;
    RegTensor<uint32_t> indices;
    LoadAlign(val, src);
    Arange(reinterpret_cast<RegTensor<int32_t>&>(indices), 0);
    Muls(indices, indices, uint32_t(8), mask);
    Scatter(dst, val, indices, mask);
}

__aicore__ inline void PackLseStride8CallVF(const LocalTensor<float>& dst, const LocalTensor<float>& src, uint32_t rows)
{
    PackLseStride8(reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr()),
                   reinterpret_cast<__ubuf__ float*>(src.GetPhyAddr()), rows);
}

} // namespace NpuArch::Epilogue::Block::GbsaL1MergeVF

#endif // GBSA_L1_MERGE_VF_ARCH35_HPP
