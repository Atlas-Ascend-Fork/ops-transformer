/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "basic_api/kernel_tensor.h"
#include "../../arch35/vf/chunk_gated_delta_rule_stage1_vf.h"

namespace ChunkGatedDeltaRuleArch92 {
using namespace AscendC;
using namespace Reg;

// A6 v1 keeps the physical chunk at 64 tokens and features at 128.
// Fixed scalar slots and full-register LoadAlign operations require 64 FP32 lanes.
// Store masks alone do not make wider loads safe at the end of a Stage buffer.
static_assert(VECTOR_REG_WIDTH == 64 * sizeof(float), "arch92 v1 requires 64 FP32 register lanes");

// Shared gate preparation for paired and unsplit chunks. The caller keeps the
// existing Gather layouts and tail/no-g initialization, and publishes these
// outputs with its PIPE_V barrier before any key/value preparation reads them.
// Keep the exact six-round scan and FP32 Sub -> Exp Kg coefficient sequence.
template <bool hasGamma>
__simd_vf__ inline void PrepareGateScalarsVF(__ubuf__ bfloat16_t* betaCompactAddr, __ubuf__ float* betaFp32Addr,
                                             __ubuf__ float* gCumAddr, __ubuf__ float* gExpAddr,
                                             __ubuf__ float* kgDecayAddr)
{
    constexpr uint16_t chunkSize = 64;
    static constexpr CastTrait castBf16ToFp32 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                                 RoundMode::UNKNOWN};
    uint32_t validCount = chunkSize;
    MaskReg validMask = UpdateMask<float>(validCount);

    // Fold the exact BF16 -> FP32 cast into this VF; retain its required UB output.
    // End these register lifetimes before the scan and coefficient preparation.
    {
        RegTensor<bfloat16_t> betaCompactReg;
        RegTensor<float> betaReg;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(betaCompactReg, betaCompactAddr);
        Cast<float, bfloat16_t, castBf16ToFp32>(betaReg, betaCompactReg, validMask);
        StoreAlign<float, StoreDist::DIST_NORM>(betaFp32Addr, betaReg, validMask);
    }

    // G is already zero-filled for a tail, or entirely zero when g is absent.
    RegTensor<float> gCumReg;
    RegTensor<float> workReg;
    LoadAlign<float, LoadDist::DIST_NORM>(gCumReg, gCumAddr);
    if constexpr (hasGamma) {
        RegTensor<int32_t> laneIndexReg;
        RegTensor<int32_t> gatherIndexReg;
        MaskReg allMask = CreateMask<int32_t, MaskPattern::ALL>();
        MaskReg addMask;
        Arange(laneIndexReg, static_cast<int32_t>(0));
        for (int32_t stride = 1; stride < static_cast<int32_t>(chunkSize); stride <<= 1) {
            Adds<int32_t>(gatherIndexReg, laneIndexReg, -stride, allMask);
            Maxs<int32_t>(gatherIndexReg, gatherIndexReg, static_cast<int32_t>(0), allMask);
            Gather<float, uint32_t>(workReg, gCumReg, reinterpret_cast<RegTensor<uint32_t>&>(gatherIndexReg));
            Compares<int32_t, CMPMODE::GE>(addMask, laneIndexReg, stride, validMask);
            Add<float, MaskMergeMode::MERGING>(gCumReg, gCumReg, workReg, addMask);
        }

        Exp<float, MaskMergeMode::ZEROING>(workReg, gCumReg, validMask);
        StoreAlign<float, StoreDist::DIST_NORM>(gCumAddr, gCumReg, validMask);
        StoreAlign<float, StoreDist::DIST_NORM>(gExpAddr, workReg, validMask);
    }

    // Broadcast the physical final prefix directly from its register. This
    // deliberately remains lane 63, not validRows-1, for zero-padded tails.
    // No G reload or intra-key-VF store/load barrier is needed any longer.
    RegTensor<uint32_t> lastIndexReg;
    Duplicate(lastIndexReg, static_cast<uint32_t>(63));
    Gather<float, uint32_t>(workReg, gCumReg, lastIndexReg);
    Sub(workReg, workReg, gCumReg, validMask);
    Exp<float, MaskMergeMode::ZEROING>(workReg, workReg, validMask);
    StoreAlign<float, StoreDist::DIST_NORM>(kgDecayAddr, workReg, validMask);
}

// The FP32 mask selects valid values; the packed BF16 mask covers the NZ write (including tail padding).
__simd_callee__ inline void StoreBf16Nz(__ubuf__ bfloat16_t* dst, RegTensor<float>& value, uint16_t fullRows,
                                        MaskReg& valueMask, MaskReg& packedMask)
{
    static constexpr CastTrait toBf16 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                         RoundMode::CAST_RINT};
    RegTensor<bfloat16_t> bf16;
    RegTensor<uint16_t> packed;
    Cast<bfloat16_t, float, toBf16>(bf16, value, valueMask);
    Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(packed, reinterpret_cast<RegTensor<uint32_t>&>(bf16));
    StoreAlign<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(reinterpret_cast<__ubuf__ uint16_t*>(dst), packed, fullRows,
                                                        packedMask);
}

/*
 * [2b] A6完整chunk的 Dk=Dv=128 常用维度特化；调用方传完整64行。
 * 同一固定宽度循环加载 Q/K/V，在 FP32 寄存器中生成四个 BF16 矩阵：
 * rawKcd=-beta*exp(G)*K，vBeta=beta*V，qPrime=scale*exp(G)*Q，kg=exp(G_last-G)*K。
 * 缩放、类型转换和 compact zN 写出融合在一次 VF 内，省去多个中间 UB 张量和独立的格式转换。
 */
__simd_vf__ inline void PrepareStage1FullDimSliceVF(__ubuf__ bfloat16_t* qAddr, __ubuf__ bfloat16_t* kAddr,
                                                    __ubuf__ bfloat16_t* vAddr, __ubuf__ bfloat16_t* rawKcdZnAddr,
                                                    __ubuf__ bfloat16_t* vBetaZnAddr, __ubuf__ bfloat16_t* qPrimeZnAddr,
                                                    __ubuf__ bfloat16_t* kgZnAddr, __ubuf__ float* betaAddr,
                                                    __ubuf__ float* gCumAddr, __ubuf__ float* gExpAddr,
                                                    __ubuf__ float* kgDecayAddr, float scale, uint16_t rowStart,
                                                    uint16_t rowCount, uint16_t dim, uint16_t dstRowStart,
                                                    uint16_t dstFullRows)
{
    constexpr uint32_t elementsPerRepeat = VECTOR_REG_WIDTH / sizeof(float);
    constexpr uint32_t elementsPerBlock = 32 / sizeof(bfloat16_t);
    static constexpr CastTrait castBf16ToFp32 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                                 RoundMode::UNKNOWN};
    RegTensor<bfloat16_t> qBf16Reg;
    RegTensor<bfloat16_t> kBf16Reg;
    RegTensor<bfloat16_t> vBf16Reg;
    RegTensor<float> qReg;
    RegTensor<float> kReg;
    RegTensor<float> vReg;
    RegTensor<float> betaReg;
    RegTensor<float> gExpReg;
    RegTensor<float> tmpReg;
    RegTensor<float> rawKcdReg;

    const uint16_t repeats = static_cast<uint16_t>((dim + elementsPerRepeat - 1) / elementsPerRepeat);
    for (uint16_t row = 0; row < rowCount; ++row) {
        DataCopy<float, LoadDist::DIST_BRC_B32>(betaReg, betaAddr + row);
        DataCopy<float, LoadDist::DIST_BRC_B32>(gExpReg, gExpAddr + rowStart + row);
        DataCopy<float, LoadDist::DIST_BRC_B32>(tmpReg, kgDecayAddr + rowStart + row);

        for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
            const uint32_t offset = static_cast<uint32_t>(row) * dim + repeat * elementsPerRepeat;
            const uint32_t znOffset = static_cast<uint32_t>(repeat) * (elementsPerRepeat / elementsPerBlock) *
                                          dstFullRows * elementsPerBlock +
                                      static_cast<uint32_t>(dstRowStart + row) * elementsPerBlock;
            uint32_t remaining = dim - static_cast<uint32_t>(repeat) * elementsPerRepeat;
            uint32_t packedCount = remaining < elementsPerRepeat ? remaining : elementsPerRepeat;
            MaskReg packedMask = UpdateMask<uint16_t>(packedCount);
            MaskReg mask = UpdateMask<float>(remaining);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(qBf16Reg, qAddr + offset);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(kBf16Reg, kAddr + offset);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(vBf16Reg, vAddr + offset);
            Cast<float, bfloat16_t, castBf16ToFp32>(qReg, qBf16Reg, mask);
            Cast<float, bfloat16_t, castBf16ToFp32>(kReg, kBf16Reg, mask);
            Cast<float, bfloat16_t, castBf16ToFp32>(vReg, vBf16Reg, mask);

            // [2b] rawKcd_i=-beta_i*exp(G_i)*K_i；负号用于 [6a] 的残差相加。
            Mul(rawKcdReg, betaReg, gExpReg, mask);
            Muls(rawKcdReg, rawKcdReg, static_cast<float>(-1.0f), mask);
            Mul(rawKcdReg, kReg, rawKcdReg, mask);
            StoreBf16Nz(rawKcdZnAddr + znOffset, rawKcdReg, dstFullRows, mask, packedMask);

            // [2b] Kg_i=exp(G_last-G_i)*K_i，供 [7] 累积块末状态增量。
            Mul(kReg, kReg, tmpReg, mask);
            StoreBf16Nz(kgZnAddr + znOffset, kReg, dstFullRows, mask, packedMask);

            // [2b] Q'_i=scale*exp(G_i)*Q_i，供 [6b] 计算初态对输出的贡献。
            Muls(qReg, qReg, scale, mask);
            Mul(qReg, qReg, gExpReg, mask);
            StoreBf16Nz(qPrimeZnAddr + znOffset, qReg, dstFullRows, mask, packedMask);

            // [2b] vBeta_i=beta_i*V_i，供 [5b] 计算 U。
            Mul(vReg, vReg, betaReg, mask);
            StoreBf16Nz(vBetaZnAddr + znOffset, vReg, dstFullRows, mask, packedMask);
        }
    }
}

/*
 * [2b] 上述四个矩阵的通用维度版本：Q/K 与 V 分别按 Dk/Dv 建掩码，只处理有效特征。
 * 输入为物理行跨度128的行主序，输出按完整64行父矩阵的 compact zN 步长写入。
 * 未切片的小维度由调用方清零未写 padding，供固定128维 Cube 路径读取。
 * Dv切片时只消费前64个 value 列；完整写入的 key 矩阵和这64列无需额外清零。
 */
__simd_vf__ inline void PrepareStage1SliceVF(__ubuf__ bfloat16_t* qAddr, __ubuf__ bfloat16_t* kAddr,
                                             __ubuf__ bfloat16_t* vAddr, __ubuf__ bfloat16_t* rawKcdZnAddr,
                                             __ubuf__ bfloat16_t* vBetaZnAddr, __ubuf__ bfloat16_t* qPrimeZnAddr,
                                             __ubuf__ bfloat16_t* kgZnAddr, __ubuf__ float* betaAddr,
                                             __ubuf__ float* gCumAddr, __ubuf__ float* gExpAddr,
                                             __ubuf__ float* kgDecayAddr, float scale, uint16_t rowStart,
                                             uint16_t rowCount, uint16_t dk, uint16_t dv, uint16_t dkRowStride,
                                             uint16_t dvRowStride, uint16_t dstRowStart, uint16_t dstFullRows)
{
    constexpr uint32_t elementsPerRepeat = VECTOR_REG_WIDTH / sizeof(float);
    constexpr uint32_t elementsPerBlock = 32 / sizeof(bfloat16_t);
    static constexpr CastTrait castBf16ToFp32 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                                 RoundMode::UNKNOWN};
    RegTensor<bfloat16_t> qBf16Reg;
    RegTensor<bfloat16_t> kBf16Reg;
    RegTensor<bfloat16_t> vBf16Reg;
    RegTensor<float> qReg;
    RegTensor<float> kReg;
    RegTensor<float> vReg;
    RegTensor<float> betaReg;
    RegTensor<float> gExpReg;
    RegTensor<float> tmpReg;
    RegTensor<float> rawKcdReg;

    const uint16_t maxDim = dk > dv ? dk : dv;
    const uint16_t repeats = static_cast<uint16_t>((maxDim + elementsPerRepeat - 1) / elementsPerRepeat);
    for (uint16_t row = 0; row < rowCount; ++row) {
        DataCopy<float, LoadDist::DIST_BRC_B32>(betaReg, betaAddr + row);
        DataCopy<float, LoadDist::DIST_BRC_B32>(gExpReg, gExpAddr + rowStart + row);
        DataCopy<float, LoadDist::DIST_BRC_B32>(tmpReg, kgDecayAddr + rowStart + row);

        for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
            const uint32_t featureBegin = static_cast<uint32_t>(repeat) * elementsPerRepeat;
            // arch92 publishes a physical [64,128] tile even when Dk/Dv are smaller.
            // Only the remaining valid features may write NZ column bands.
            constexpr uint32_t physicalDim = 128;
            const uint32_t physicalRemaining = physicalDim - featureBegin;
            uint32_t packedCount = physicalRemaining < elementsPerRepeat ? physicalRemaining : elementsPerRepeat;
            MaskReg packedMask = UpdateMask<uint16_t>(packedCount);
            const uint32_t znOffset = static_cast<uint32_t>(repeat) * (elementsPerRepeat / elementsPerBlock) *
                                          dstFullRows * elementsPerBlock +
                                      static_cast<uint32_t>(dstRowStart + row) * elementsPerBlock;
            if (featureBegin < dk) {
                const uint32_t qkOffset = static_cast<uint32_t>(row) * dkRowStride + featureBegin;
                uint32_t qkRemaining = dk - featureBegin;
                MaskReg qkMask = UpdateMask<float>(qkRemaining);
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(qBf16Reg, qAddr + qkOffset);
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(kBf16Reg, kAddr + qkOffset);
                Cast<float, bfloat16_t, castBf16ToFp32>(qReg, qBf16Reg, qkMask);
                Cast<float, bfloat16_t, castBf16ToFp32>(kReg, kBf16Reg, qkMask);

                Mul(rawKcdReg, betaReg, gExpReg, qkMask);
                Muls(rawKcdReg, rawKcdReg, static_cast<float>(-1.0f), qkMask);
                Mul(rawKcdReg, kReg, rawKcdReg, qkMask);
                StoreBf16Nz(rawKcdZnAddr + znOffset, rawKcdReg, dstFullRows, qkMask, packedMask);

                Mul(kReg, kReg, tmpReg, qkMask);
                StoreBf16Nz(kgZnAddr + znOffset, kReg, dstFullRows, qkMask, packedMask);

                Muls(qReg, qReg, scale, qkMask);
                Mul(qReg, qReg, gExpReg, qkMask);
                StoreBf16Nz(qPrimeZnAddr + znOffset, qReg, dstFullRows, qkMask, packedMask);
            }

            if (featureBegin < dv) {
                const uint32_t vOffset = static_cast<uint32_t>(row) * dvRowStride + featureBegin;
                uint32_t vRemaining = dv - featureBegin;
                MaskReg vMask = UpdateMask<float>(vRemaining);
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(vBf16Reg, vAddr + vOffset);
                Cast<float, bfloat16_t, castBf16ToFp32>(vReg, vBf16Reg, vMask);
                Mul(vReg, vReg, betaReg, vMask);
                StoreBf16Nz(vBetaZnAddr + znOffset, vReg, dstFullRows, vMask, packedMask);
            }
        }
    }
}

// Paired D128 path: Q/K inputs contain only this group's 32 token rows,
// while gates retain their full 64-token indexing. All three outputs are
// compact NZ [128/16,32,16]. Keep the FP32 operation order and final BF16
// CAST_RINT boundary identical to PrepareStage1FullDimSliceVF.
__simd_vf__ inline void PreparePairedKeyInputsVF(__ubuf__ bfloat16_t* qAddr, __ubuf__ bfloat16_t* kAddr,
                                                 __ubuf__ bfloat16_t* rawKcdZnAddr, __ubuf__ bfloat16_t* qPrimeZnAddr,
                                                 __ubuf__ bfloat16_t* kgZnAddr, __ubuf__ float* betaAddr,
                                                 __ubuf__ float* gCumAddr, __ubuf__ float* gExpAddr,
                                                 __ubuf__ float* kgDecayAddr, float scale, uint16_t rowStart)
{
    static constexpr CastTrait toFp32 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    RegTensor<bfloat16_t> qBf16, kBf16;
    RegTensor<float> q, k, beta, expG, decay, raw;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    uint32_t packedCount = 64;
    MaskReg packedMask = UpdateMask<uint16_t>(packedCount);
    for (uint16_t row = 0; row < 32; ++row) {
        const uint16_t globalRow = rowStart + row;
        DataCopy<float, LoadDist::DIST_BRC_B32>(beta, betaAddr + globalRow);
        DataCopy<float, LoadDist::DIST_BRC_B32>(expG, gExpAddr + globalRow);
        DataCopy<float, LoadDist::DIST_BRC_B32>(decay, kgDecayAddr + globalRow);
        for (uint16_t repeat = 0; repeat < 2; ++repeat) {
            const uint32_t inputOffset = static_cast<uint32_t>(row) * 128 + repeat * 64;
            const uint32_t outputOffset = static_cast<uint32_t>(repeat) * 4 * 32 * 16 + row * 16;
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(qBf16, qAddr + inputOffset);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(kBf16, kAddr + inputOffset);
            Cast<float, bfloat16_t, toFp32>(q, qBf16, mask);
            Cast<float, bfloat16_t, toFp32>(k, kBf16, mask);

            Mul(raw, beta, expG, mask);
            Muls(raw, raw, static_cast<float>(-1.0f), mask);
            Mul(raw, k, raw, mask);
            StoreBf16Nz(rawKcdZnAddr + outputOffset, raw, 32, mask, packedMask);

            Mul(k, k, decay, mask);
            StoreBf16Nz(kgZnAddr + outputOffset, k, 32, mask, packedMask);

            Muls(q, q, scale, mask);
            Mul(q, q, expG, mask);
            StoreBf16Nz(qPrimeZnAddr + outputOffset, q, 32, mask, packedMask);
        }
    }
}

// Token partition and value partition are independent: each group still needs
// beta_i*V_i for ALL 64 tokens, but only its own 64 value features. Input rows
// retain stride128; the output is compact NZ [64/16,64,16].
__simd_vf__ inline void PreparePairedValueInputVF(__ubuf__ bfloat16_t* vAddr, __ubuf__ bfloat16_t* vBetaZnAddr,
                                                  __ubuf__ float* betaAddr)
{
    static constexpr CastTrait toFp32 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    RegTensor<bfloat16_t> input;
    RegTensor<float> value, beta;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    uint32_t packedCount = 64;
    MaskReg packedMask = UpdateMask<uint16_t>(packedCount);
    for (uint16_t row = 0; row < 64; ++row) {
        DataCopy<float, LoadDist::DIST_BRC_B32>(beta, betaAddr + row);
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(input, vAddr + static_cast<uint32_t>(row) * 128);
        Cast<float, bfloat16_t, toFp32>(value, input, mask);
        Mul(value, value, beta, mask);
        StoreBf16Nz(vBetaZnAddr + row * 16, value, 64, mask, packedMask);
    }
}

/*
 * [3a] L_ij=beta_i*KKT_ij*exp(G_i-G_j) (j<i)，M_ij=scale*QKT_ij*exp(G_i-G_j) (j<=i)。
 * 处理 rowStart 起的 rowCount 行；lowerAddr/inverseAddr 指向本片首行，行跨度 rowStride=64，
 * betaAddr 同样指向本片首个 beta；gCumAddr 始终指向完整64项前缀和。P 输出 compact NZ，父行数为 rowCount。
 * 非成对路径为完整[64,64]；成对路径为本组[32,64]。lowerAddr 存 L，inverseAddr 暂存 -L。
 * 一次计算 exp(G_i-G_j)，同时用于严格下三角 KKT（L，求逆输入）和含对角线的 QKT（输出注意力）。
 * 前者必须排除当前 token，后者必须包含当前 token；两种 mask 不可混用。
 * 直接对前缀和之差取 exp，避免先算 exp(G_i)/exp(G_j) 时的小数相除；上三角在取 exp 前置零，
 * 随后通过乘法掩码清零。inverse 初始化为 -L，两个对角块稍后被各自的 (I+L_diag)^(-1) 覆盖。
 */
// Reuse only the identical arithmetic VF; A6 keeps its own buffers and scheduling.
using ChunkGatedDeltaRule::BuildLowerAndMaskedQktExactSliceVF;

/*
 * 32x32 unit-lower inverse, eight-row panels, sequential j accumulation.
 * Unit rows are generated from LOCAL columns 0..31; no identity UB allocation.
 * Retain MulAddDst and the panel store/load barrier from the A5 numerical path.
 */
__simd_vf__ inline void InverseDiagonalBlock32VFImpl(__ubuf__ float* lowerBase, __ubuf__ float* inverseBase,
                                                     uint32_t blockBegin, uint32_t parentRowStride)
{
    // Both arguments are full [64,64] bases. Apply the row and column offsets exactly once.
    auto lowerUb = lowerBase + blockBegin * parentRowStride;
    auto invResUb = inverseBase + blockBegin * parentRowStride;
    const uint32_t offset = blockBegin;
    const uint32_t chunkSize = parentRowStride;
    constexpr uint16_t inverseSize = 32;
    constexpr uint16_t panelRows = 8;
    uint32_t maskLen = inverseSize;
    MaskReg mask = UpdateMask<float>(maskLen);
    RegTensor<float> acc[panelRows];
    RegTensor<float> solvedRow;
    RegTensor<float> previousInv;
    RegTensor<float> coefficient0, coefficient1, coefficient2, coefficient3;
    RegTensor<int32_t> localColumn;
    RegTensor<float> unitOne;
    RegTensor<float> unitZero;
    MaskReg unitMask;
    Arange(localColumn, static_cast<int32_t>(0));
    Duplicate(unitOne, static_cast<float>(1.0f));
    Duplicate(unitZero, static_cast<float>(0.0f));

#define CGDR_ARCH92_INVERSE_LOAD(coefficientReg, row, col) \
    DataCopy<float, LoadDist::DIST_BRC_B32>((coefficientReg), \
                                            lowerUb + offset + static_cast<uint32_t>(row) * chunkSize + (col))
#define CGDR_ARCH92_INVERSE_FMA(accIndex, sourceRow, coefficientReg) \
    MulAddDst(acc[(accIndex)], (sourceRow), (coefficientReg), mask)

    // Independent broadcasts precede their dependent FMAs. All acc indices
    // below are compile-time literals after macro expansion, not VF indexing.
#define CGDR_ARCH92_INVERSE_UPDATE4(firstAcc, col, sourceRow) \
    CGDR_ARCH92_INVERSE_LOAD(coefficient0, panel + (firstAcc), (col)); \
    CGDR_ARCH92_INVERSE_LOAD(coefficient1, panel + (firstAcc) + 1, (col)); \
    CGDR_ARCH92_INVERSE_LOAD(coefficient2, panel + (firstAcc) + 2, (col)); \
    CGDR_ARCH92_INVERSE_LOAD(coefficient3, panel + (firstAcc) + 3, (col)); \
    CGDR_ARCH92_INVERSE_FMA((firstAcc), (sourceRow), coefficient0); \
    CGDR_ARCH92_INVERSE_FMA((firstAcc) + 1, (sourceRow), coefficient1); \
    CGDR_ARCH92_INVERSE_FMA((firstAcc) + 2, (sourceRow), coefficient2); \
    CGDR_ARCH92_INVERSE_FMA((firstAcc) + 3, (sourceRow), coefficient3)
#define CGDR_ARCH92_INVERSE_UPDATE3(firstAcc, col, sourceRow) \
    CGDR_ARCH92_INVERSE_LOAD(coefficient0, panel + (firstAcc), (col)); \
    CGDR_ARCH92_INVERSE_LOAD(coefficient1, panel + (firstAcc) + 1, (col)); \
    CGDR_ARCH92_INVERSE_LOAD(coefficient2, panel + (firstAcc) + 2, (col)); \
    CGDR_ARCH92_INVERSE_FMA((firstAcc), (sourceRow), coefficient0); \
    CGDR_ARCH92_INVERSE_FMA((firstAcc) + 1, (sourceRow), coefficient1); \
    CGDR_ARCH92_INVERSE_FMA((firstAcc) + 2, (sourceRow), coefficient2)
#define CGDR_ARCH92_INVERSE_UPDATE2(firstAcc, col, sourceRow) \
    CGDR_ARCH92_INVERSE_LOAD(coefficient0, panel + (firstAcc), (col)); \
    CGDR_ARCH92_INVERSE_LOAD(coefficient1, panel + (firstAcc) + 1, (col)); \
    CGDR_ARCH92_INVERSE_FMA((firstAcc), (sourceRow), coefficient0); \
    CGDR_ARCH92_INVERSE_FMA((firstAcc) + 1, (sourceRow), coefficient1)
#define CGDR_ARCH92_INVERSE_UPDATE1(firstAcc, col, sourceRow) \
    CGDR_ARCH92_INVERSE_LOAD(coefficient0, panel + (firstAcc), (col)); \
    CGDR_ARCH92_INVERSE_FMA((firstAcc), (sourceRow), coefficient0)
#define CGDR_ARCH92_INVERSE_SOLVE_ROW(localRow) \
    Compares<int32_t, CMPMODE::EQ>(unitMask, localColumn, static_cast<int32_t>(panel + (localRow)), mask); \
    Select(solvedRow, unitOne, unitZero, unitMask); \
    Sub(solvedRow, solvedRow, acc[(localRow)], mask); \
    StoreAlign<float, StoreDist::DIST_NORM_B32>( \
        invResUb + offset + static_cast<uint32_t>(panel + (localRow)) * chunkSize, solvedRow, mask)

    for (uint16_t panel = 0; panel < inverseSize; panel += panelRows) {
        Duplicate(acc[0], static_cast<float>(0.0f));
        Duplicate(acc[1], static_cast<float>(0.0f));
        Duplicate(acc[2], static_cast<float>(0.0f));
        Duplicate(acc[3], static_cast<float>(0.0f));
        Duplicate(acc[4], static_cast<float>(0.0f));
        Duplicate(acc[5], static_cast<float>(0.0f));
        Duplicate(acc[6], static_cast<float>(0.0f));
        Duplicate(acc[7], static_cast<float>(0.0f));

        for (uint16_t j = 0; j < panel; ++j) {
            LoadAlign(previousInv, invResUb + offset + static_cast<uint32_t>(j) * chunkSize);
            CGDR_ARCH92_INVERSE_UPDATE4(0, j, previousInv);
            CGDR_ARCH92_INVERSE_UPDATE4(4, j, previousInv);
        }

        // The 32 active lanes are local block columns. For A11 this is still
        // e_panel, not e_(32+panel). Every store below uses the same 32-lane mask.
        // Right-looking within the panel: each completed row immediately
        // updates every future acc. Each acc still receives j=0..row-1 in
        // exactly the original order; only independent rows are interleaved.
        // solvedRow can then be reused instead of retaining eight invRows.
        CGDR_ARCH92_INVERSE_SOLVE_ROW(0);
        CGDR_ARCH92_INVERSE_UPDATE4(1, panel, solvedRow);
        CGDR_ARCH92_INVERSE_UPDATE3(5, panel, solvedRow);

        CGDR_ARCH92_INVERSE_SOLVE_ROW(1);
        CGDR_ARCH92_INVERSE_UPDATE4(2, panel + 1, solvedRow);
        CGDR_ARCH92_INVERSE_UPDATE2(6, panel + 1, solvedRow);

        CGDR_ARCH92_INVERSE_SOLVE_ROW(2);
        CGDR_ARCH92_INVERSE_UPDATE4(3, panel + 2, solvedRow);
        CGDR_ARCH92_INVERSE_UPDATE1(7, panel + 2, solvedRow);

        CGDR_ARCH92_INVERSE_SOLVE_ROW(3);
        CGDR_ARCH92_INVERSE_UPDATE4(4, panel + 3, solvedRow);

        CGDR_ARCH92_INVERSE_SOLVE_ROW(4);
        CGDR_ARCH92_INVERSE_UPDATE3(5, panel + 4, solvedRow);

        CGDR_ARCH92_INVERSE_SOLVE_ROW(5);
        CGDR_ARCH92_INVERSE_UPDATE2(6, panel + 5, solvedRow);

        CGDR_ARCH92_INVERSE_SOLVE_ROW(6);
        CGDR_ARCH92_INVERSE_UPDATE1(7, panel + 6, solvedRow);

        CGDR_ARCH92_INVERSE_SOLVE_ROW(7);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }

#undef CGDR_ARCH92_INVERSE_SOLVE_ROW
#undef CGDR_ARCH92_INVERSE_UPDATE1
#undef CGDR_ARCH92_INVERSE_UPDATE2
#undef CGDR_ARCH92_INVERSE_UPDATE3
#undef CGDR_ARCH92_INVERSE_UPDATE4
#undef CGDR_ARCH92_INVERSE_FMA
#undef CGDR_ARCH92_INVERSE_LOAD
}

/*
 * Full [64,64] bases, blockBegin=0 or 32, parentRowStride=64.
 * Only the selected 32 columns of the selected 32 rows are written.
 * In particular A11 leaves inverse[32:64,0:32] == -L10 untouched.
 * The VF itself keeps each panel's VEC_STORE -> VEC_LOAD barrier.
 */
__aicore__ inline void InverseDiagonalBlock32(const LocalTensor<float>& lower, const LocalTensor<float>& inverse,
                                              uint32_t blockBegin, uint32_t parentRowStride = 64)
{
    auto lowerAddr = reinterpret_cast<__ubuf__ float*>(lower.GetPhyAddr());
    auto inverseAddr = reinterpret_cast<__ubuf__ float*>(inverse.GetPhyAddr());
    InverseDiagonalBlock32VFImpl(lowerAddr, inverseAddr, blockBegin, parentRowStride);
}

} // namespace ChunkGatedDeltaRuleArch92
