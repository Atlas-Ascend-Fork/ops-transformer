/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_RESIDENT_UB_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_RESIDENT_UB_H

#include "mega_mhc_tiling_utils.h"

namespace optiling::mega_mhc::producer_resident_external_mix {
struct ResidentUbSizes {
    uint64_t single;
    uint64_t staged;
    uint64_t wave;
};

/** Match the padded single-row, staged and wave Producer allocations. */
inline ResidentUbSizes CalcResidentUbSizes(uint32_t d, uint32_t k)
{
    constexpr uint32_t kInputSlots = 2U;
    constexpr uint32_t kStagedResidualSlots = 3U;
    constexpr uint32_t kWaveResidualSlots = 2U;
    constexpr uint32_t kCoefficientSlots = 2U;
    constexpr uint32_t kCoefficientSlotElements = 128U;
    const uint64_t inputBytes = static_cast<uint64_t>(d) * kInputElementBytes;
    const uint64_t residualBytes = static_cast<uint64_t>(k) * kInputElementBytes;
    const uint64_t gammaBytes = CalcUbAllocSize(static_cast<uint64_t>(d) * kMemoryFp32Bytes);
    const uint64_t coefficientBytes = CalcUbAllocSize(kCoefficientSlots * kCoefficientSlotElements * kMemoryFp32Bytes);
    const uint64_t singleCoefficientBytes = CalcUbAllocSize(kCoefficientSlotElements * kMemoryFp32Bytes);
    const uint64_t statsBytes = kUbAlignmentBytes;
    const uint64_t doubleInputBytes = CalcUbAllocSize(kInputSlots * inputBytes);
    return {
        CalcUbAllocSize(inputBytes) + CalcUbAllocSize(residualBytes) + gammaBytes + singleCoefficientBytes + statsBytes,
        doubleInputBytes + CalcUbAllocSize(kStagedResidualSlots * residualBytes) + gammaBytes + coefficientBytes +
            statsBytes,
        doubleInputBytes + CalcUbAllocSize(kWaveResidualSlots * residualBytes) + gammaBytes + coefficientBytes +
            statsBytes};
}

/** Select a Resident allocation, independently of the generic producer and epilogue.
 * D tiles retain Post in UB until external-mix HIn and its square sum are computed.
 * Only HIn is staged for the second normalization pass; Post is never reread here.
 */
inline RowTilingInfo CalcResidentRowTiling(uint32_t d, uint64_t availableUb, bool quantOutput, bool singleRow)
{
    if (d == 0U) {
        return {};
    }
    const auto sizes = CalcResidentUbSizes(d, kHeadCount * d);
    if ((singleRow ? sizes.single : sizes.staged) + CalcQuantOutputUbSize(d, d, quantOutput) <= availableUb) {
        return {0U, d, 1U, d};
    }
    // The tile layout has two head slots rather than the staged row producer's three.
    // It can therefore fit one full-D tile even when the staged row layout does not.
    const uint32_t maximumTiles = (d + kRowTileAlignmentOffset) / kRowTileAlignmentElements;
    for (uint32_t wanted = 1U; wanted <= maximumTiles; ++wanted) {
        const uint32_t tile = wanted == 1U ? d :
                                             ((d + wanted - 1U) / wanted + kRowTileAlignmentOffset) /
                                                 kRowTileAlignmentElements * kRowTileAlignmentElements;
        const uint32_t count = (d + tile - 1U) / tile;
        const uint32_t tail = d - (count - 1U) * tile;
        if (CalcRowTileProducerUbSize(tile) + CalcQuantOutputUbSize(tile, tail, quantOutput) <= availableUb) {
            return {1U, tile, count, tail};
        }
    }
    return {};
}

/** Resident epilogues consume only projection/RMS partials, coefficient planes, alpha and bias. */
inline uint64_t CalcResidentEpilogueUbSize(uint32_t groups, uint32_t stride, uint32_t rows, uint32_t kGrid)
{
    constexpr uint32_t kParameterBuffers = 2U;
    const uint64_t alignedRows =
        (static_cast<uint64_t>(rows) + kReductionRowAlignment - 1U) / kReductionRowAlignment * kReductionRowAlignment;
    return CalcUbAllocSize((static_cast<uint64_t>(groups) * rows * stride + kFp32VectorElements) * kMemoryFp32Bytes) +
           CalcUbAllocSize(alignedRows * kGrid * kMemoryFp32Bytes) +
           CalcUbAllocSize(alignedRows * kProjectionWidth * kMemoryFp32Bytes) + kParameterBuffers * kUbAlignmentBytes;
}

inline uint32_t FitResidentReductionRows(uint32_t rowLimit, uint32_t groups, uint32_t stride, uint32_t kGrid,
                                         uint64_t availableUb)
{
    uint32_t rows = CalcReductionRows(rowLimit);
    while (rows > 0U && CalcResidentEpilogueUbSize(groups, stride, rows, kGrid) > availableUb) {
        rows =
            rows > kReductionRowAlignment ? (rows - 1U) / kReductionRowAlignment * kReductionRowAlignment : rows - 1U;
    }
    return rows;
}

/** Verify the actual padded physical allocations without changing any original tiling field.
 * Input is hOut -> hIn -> y, gamma0's reserved allocation owns gamma1, and each
 * credit is released after x2 and y/FP8/scale MTE3. Coefficients: post[0,4), mix[32,36),
 * padded residual VF reads[64,128); two complete 128-float slots remain reserved.
 */
inline bool VerifyResidentUb(uint32_t d, uint32_t k, uint64_t availableUb, uint64_t originalProducerPeak,
                             uint64_t projectionPeak, uint64_t waveGatePeak, uint64_t originalPipelinePeak, bool wave,
                             uint64_t quantScratch = 0U, bool singleRow = false, uint32_t dTile = 0U)
{
    const auto sizes = CalcResidentUbSizes(d, k);
    const uint64_t producerBytes = dTile != 0U ? CalcRowTileProducerUbSize(dTile) :
                                   singleRow   ? sizes.single :
                                                 sizes.staged;
    const uint64_t simultaneous = wave ? sizes.wave + quantScratch + projectionPeak + waveGatePeak : 0U;
    // IDs0..6 are original, independent HardEvent namespaces. Staged input/y
    // credits2/3 and residual credits4/5/6 are MTE3_MTE2; Wave couples4/5.
    // Empty owners consume seeds; every real row replenishes once after both DMA.
    // Gate last readers are independently drained: async3 or synchronous/compact0.
    return d != 0U && k == static_cast<uint64_t>(kHeadCount) * d && producerBytes + quantScratch <= availableUb &&
           producerBytes + quantScratch == originalProducerPeak && !((singleRow || dTile != 0U) && wave) &&
           (!wave || (simultaneous == originalPipelinePeak && simultaneous <= availableUb));
}
} // namespace optiling::mega_mhc::producer_resident_external_mix
#endif
