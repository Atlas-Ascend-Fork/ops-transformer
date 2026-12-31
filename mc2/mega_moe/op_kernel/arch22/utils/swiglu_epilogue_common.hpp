/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_SWIGLU_EPILOGUE_COMMON_HPP
#define MEGA_MOE_SWIGLU_EPILOGUE_COMMON_HPP

#include "catlass/catlass.hpp"
#include "catlass/layout/layout.hpp"

namespace Catlass::Epilogue::Block::detail {

CATLASS_DEVICE bool SwigluTaskRange(uint32_t blockM, uint32_t epilogueCoreNum, uint32_t& loopStartIdx,
                                    uint32_t& tasksForIdx)
{
    uint32_t subblockIdx = get_block_idx() + get_subblockid() * get_block_num();
    uint32_t moveDataCoreNum = get_block_num() * 2 - epilogueCoreNum;
    if (subblockIdx < moveDataCoreNum) {
        return false;
    }
    uint32_t epilogueCoreIdx = subblockIdx - moveDataCoreNum;
    uint32_t perCoreData = blockM / epilogueCoreNum;
    uint32_t remainderData = blockM % epilogueCoreNum;
    tasksForIdx = epilogueCoreIdx < remainderData ? perCoreData + 1 : perCoreData;
    loopStartIdx = epilogueCoreIdx * perCoreData + (epilogueCoreIdx < remainderData ? epilogueCoreIdx : remainderData);
    return true;
}

template <uint32_t SCALE_INPUT_COUNT, class ElementPerTokenScale>
CATLASS_DEVICE ElementPerTokenScale
ReadSwigluInputScale(AscendC::LocalTensor<ElementPerTokenScale> ubPerTokenScaleInput,
                     AscendC::GlobalTensor<ElementPerTokenScale> const& gmPerTokenScale1, uint32_t loopIdx,
                     uint32_t loopStartIdx, uint32_t tasksForIdx)
{
    uint32_t scaleOffsetInBatch = (loopIdx - loopStartIdx) % SCALE_INPUT_COUNT;
    if (scaleOffsetInBatch == 0) {
        uint32_t remain = tasksForIdx - (loopIdx - loopStartIdx);
        uint32_t copyCount = remain < SCALE_INPUT_COUNT ? remain : SCALE_INPUT_COUNT;
        AscendC::DataCopyPad(ubPerTokenScaleInput, gmPerTokenScale1[loopIdx],
                             {1U, static_cast<uint32_t>(copyCount * sizeof(ElementPerTokenScale)), 0U, 0U, 0U},
                             {false, 0U, 0U, 0.0f});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    }
    return ubPerTokenScaleInput.GetValue(scaleOffsetInBatch);
}

template <class LayoutPerTokenScale, class CopyUbToGmDequantScale>
CATLASS_DEVICE void FlushSwigluScaleBatch(AscendC::GlobalTensor<float> const& gmPerTokenScale,
                                          AscendC::LocalTensor<float> ubScale,
                                          CopyUbToGmDequantScale& copyUbToGmDequantScale, uint32_t gmOffset,
                                          uint32_t scaleCount, uint32_t scaleStage)
{
    if (scaleCount == 0) {
        return;
    }
    LayoutPerTokenScale scaleLayout{scaleCount};
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(scaleStage);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(scaleStage);
    copyUbToGmDequantScale(gmPerTokenScale[gmOffset], ubScale, scaleLayout, scaleLayout);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(scaleStage);
}

CATLASS_DEVICE void WaitSwigluScaleBuffer(uint32_t scaleStage)
{
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(scaleStage);
}

CATLASS_DEVICE void DrainSwigluScaleBuffers(uint32_t scaleBatchCount, uint32_t scaleBufferCount)
{
    uint32_t pendingCount = scaleBatchCount < scaleBufferCount ? scaleBatchCount : scaleBufferCount;
    uint32_t firstPendingBatch = scaleBatchCount - pendingCount;
    for (uint32_t i = 0; i < pendingCount; ++i) {
        WaitSwigluScaleBuffer((firstPendingBatch + i) % scaleBufferCount);
    }
}

template <uint32_t TILE_LENGTH>
CATLASS_DEVICE uint32_t SwigluTileCount(uint32_t branchLength)
{
    return (branchLength + TILE_LENGTH - 1) / TILE_LENGTH;
}

template <uint32_t TILE_LENGTH>
CATLASS_DEVICE uint32_t SwigluTileLength(uint32_t branchLength, uint32_t tileOffset)
{
    uint32_t remaining = branchLength - tileOffset;
    return remaining < TILE_LENGTH ? remaining : TILE_LENGTH;
}

template <uint32_t UB_STAGES>
CATLASS_DEVICE uint32_t SwigluNextStage(uint32_t stageId)
{
    return stageId + 1 < UB_STAGES ? stageId + 1 : 0;
}

CATLASS_DEVICE void ResetSwigluRowAbsMax(AscendC::LocalTensor<float> ubRowAbsMax)
{
    AscendC::Duplicate(ubRowAbsMax, 0.0f, BYTE_PER_BLK / sizeof(float));
    AscendC::PipeBarrier<PIPE_V>();
}

CATLASS_DEVICE float ReadSwigluRowAbsMax(AscendC::LocalTensor<float> ubRowAbsMax)
{
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    return ubRowAbsMax.GetValue(0);
}

constexpr uint32_t VEC_SCALE_BLOCK_ELEMS = BYTE_PER_BLK / sizeof(float);
constexpr uint32_t VEC_REDUCE_CHUNK_ELEMS = 64U;
constexpr uint32_t VEC_QUANT_NUM_OFFSET = VEC_SCALE_BLOCK_ELEMS;
constexpr uint32_t VEC_QUANT_EPS_OFFSET = 2U * VEC_SCALE_BLOCK_ELEMS;
constexpr uint32_t VEC_QUANT_SAFE_MAX_OFFSET = 3U * VEC_SCALE_BLOCK_ELEMS;
constexpr uint32_t VEC_QUANT_MUL_OFFSET = 4U * VEC_SCALE_BLOCK_ELEMS;
constexpr uint32_t VEC_QUANT_BRCB_OFFSET = 8U * VEC_SCALE_BLOCK_ELEMS;
constexpr uint32_t VEC_REDUCE_PARTIAL_OFFSET = 16U * VEC_SCALE_BLOCK_ELEMS;
constexpr float INT8_QUANT_MAX = 127.0f;
constexpr float INV_INT8_QUANT_MAX = 1.0f / INT8_QUANT_MAX;
constexpr float MIN_SAFE_ABS_MAX = 1e-30f;
constexpr uint32_t BRCB_REPEAT_STRIDE_BLOCKS = 8U;
constexpr uint32_t VEC_SCRATCH_MIN_FLOATS = 320U;
constexpr uint32_t MAX_BATCH_WIDTH_A3_COMMON = 1536U;
constexpr uint32_t MAX_REDUCE_PARTIALS_PER_BATCH = 64U;

// Precondition: width >= 64, width <= 1536, width % 64 == 0, 1 <= rows <= 8,
// rows * width <= 4096 (so rows * (width / 64) <= 64 <= 255 and partialScratch
// writes at most 128 + 64 = 192 <= 320 floats), ubScratch has at least 320 floats.
// Computes ubOutScale[0..rows-1] = max / 127 and broadcasts quant multipliers
// (127 / max) into ubScratch[VEC_QUANT_BRCB_OFFSET].
// Sync contract: sets HardEvent::V_S(0) after writing ubOutScale; caller must
// consume it via CommitVectorSwigluOutputScales without intervening V_S(0) uses.
CATLASS_DEVICE void ReduceBatchAbsMaxAndPrepareQuant(AscendC::LocalTensor<float> const& ubAbs,
                                                     AscendC::LocalTensor<float> const& ubActivated,
                                                     AscendC::LocalTensor<float> const& ubScratch,
                                                     AscendC::LocalTensor<float> const& ubOutScale, uint32_t rows,
                                                     uint32_t width)
{
    static_assert(VEC_REDUCE_PARTIAL_OFFSET + MAX_REDUCE_PARTIALS_PER_BATCH <= VEC_SCRATCH_MIN_FLOATS,
                  "Partial reduction scratch exceeds ubScratch capacity");
    AscendC::Abs(ubAbs, ubActivated, rows * width);
    AscendC::PipeBarrier<PIPE_V>();
    const uint32_t partialsPerRow = width / VEC_REDUCE_CHUNK_ELEMS;
    auto partialScratch = ubScratch[VEC_REDUCE_PARTIAL_OFFSET];
    if ((partialsPerRow % VEC_SCALE_BLOCK_ELEMS) == 0U) {
        const uint32_t blocksPerRow = partialsPerRow / VEC_SCALE_BLOCK_ELEMS;
        AscendC::WholeReduceMax(partialScratch, ubAbs, VEC_REDUCE_CHUNK_ELEMS, rows * partialsPerRow, 1, 1,
                                VEC_SCALE_BLOCK_ELEMS, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceMax(ubScratch, partialScratch, partialsPerRow, rows, 1, 1, blocksPerRow,
                                AscendC::ReduceOrder::ORDER_ONLY_VALUE);
    } else {
        const uint32_t alignedBlocks = (partialsPerRow + VEC_SCALE_BLOCK_ELEMS - 1U) / VEC_SCALE_BLOCK_ELEMS;
        const uint32_t alignedStride = alignedBlocks * VEC_SCALE_BLOCK_ELEMS;
        for (uint32_t j = 0; j < rows; ++j) {
            AscendC::WholeReduceMax(partialScratch[j * alignedStride], ubAbs[j * width], VEC_REDUCE_CHUNK_ELEMS,
                                    partialsPerRow, 1, 1, VEC_SCALE_BLOCK_ELEMS,
                                    AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceMax(ubScratch, partialScratch, partialsPerRow, rows, 1, 1, alignedBlocks,
                                AscendC::ReduceOrder::ORDER_ONLY_VALUE);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(ubOutScale, ubScratch, INV_INT8_QUANT_MAX, VEC_SCALE_BLOCK_ELEMS);
    AscendC::Duplicate(ubScratch[VEC_QUANT_NUM_OFFSET], INT8_QUANT_MAX, VEC_SCALE_BLOCK_ELEMS);
    AscendC::Duplicate(ubScratch[VEC_QUANT_EPS_OFFSET], MIN_SAFE_ABS_MAX, VEC_SCALE_BLOCK_ELEMS);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::Max(ubScratch[VEC_QUANT_SAFE_MAX_OFFSET], ubScratch, ubScratch[VEC_QUANT_EPS_OFFSET],
                 VEC_SCALE_BLOCK_ELEMS);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(ubScratch[VEC_QUANT_MUL_OFFSET], ubScratch[VEC_QUANT_NUM_OFFSET], ubScratch[VEC_QUANT_SAFE_MAX_OFFSET],
                 VEC_SCALE_BLOCK_ELEMS);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Brcb(ubScratch[VEC_QUANT_BRCB_OFFSET].template ReinterpretCast<uint32_t>(),
                  ubScratch[VEC_QUANT_MUL_OFFSET].template ReinterpretCast<uint32_t>(), 1,
                  AscendC::BrcbRepeatParams(1, BRCB_REPEAT_STRIDE_BLOCKS));
    AscendC::PipeBarrier<PIPE_V>();
}

// Precondition: width >= 64, width <= 1536, width % 64 == 0 (partialsPerRow in [1, 24]).
// Computes abs-max of a single activated row into ubScratch[0] and returns it.
CATLASS_DEVICE float ReduceSingleRowAbsMax(AscendC::LocalTensor<float> const& ubAbs,
                                           AscendC::LocalTensor<float> const& ubActivated,
                                           AscendC::LocalTensor<float> const& ubScratch, uint32_t width)
{
    AscendC::Abs(ubAbs, ubActivated, width);
    AscendC::PipeBarrier<PIPE_V>();
    const uint32_t partialsPerRow = width / VEC_REDUCE_CHUNK_ELEMS;
    auto partialScratch = ubScratch[VEC_REDUCE_PARTIAL_OFFSET];
    AscendC::WholeReduceMax(partialScratch, ubAbs, VEC_REDUCE_CHUNK_ELEMS, partialsPerRow, 1, 1, VEC_SCALE_BLOCK_ELEMS,
                            AscendC::ReduceOrder::ORDER_ONLY_VALUE);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceMax(ubScratch, partialScratch, partialsPerRow, 1, 1, 1, 1,
                            AscendC::ReduceOrder::ORDER_ONLY_VALUE);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    return ubScratch.GetValue(0);
}

// Precondition: width <= 1536, width % 64 == 0 (rowBlocks = width / 8 <= 192 <= 255).
CATLASS_DEVICE void ApplyBrcbQuantMul(AscendC::LocalTensor<float> const& ubDst,
                                      AscendC::LocalTensor<float> const& ubActivated,
                                      AscendC::LocalTensor<float> const& ubScratch, uint32_t rows, uint32_t width)
{
    const uint8_t rowBlocks = static_cast<uint8_t>(width / VEC_SCALE_BLOCK_ELEMS);
    auto ubBrcb = ubScratch[VEC_QUANT_BRCB_OFFSET];
    for (uint32_t col = 0; col < width; col += VEC_REDUCE_CHUNK_ELEMS) {
        AscendC::Mul(ubDst[col], ubActivated[col], ubBrcb, VEC_REDUCE_CHUNK_ELEMS, static_cast<uint8_t>(rows),
                     AscendC::BinaryRepeatParams(1, 1, 0, rowBlocks, rowBlocks, 1));
    }
}

template <class LayoutPerTokenScale, uint32_t SCALE_BUFFER_COUNT, class CopyUbToGmDequantScale>
CATLASS_DEVICE void FinishSwigluScaleBatches(AscendC::GlobalTensor<float> const& gmPerTokenScale,
                                             AscendC::LocalTensor<float> (&ubScaleList)[SCALE_BUFFER_COUNT],
                                             CopyUbToGmDequantScale& copyUbToGmDequantScale, uint32_t scaleBatchStart,
                                             uint32_t scaleBatchCount, uint32_t scaleBatchIndex)
{
    if (scaleBatchCount > 0U) {
        const uint32_t scaleStage = scaleBatchIndex % SCALE_BUFFER_COUNT;
        FlushSwigluScaleBatch<LayoutPerTokenScale>(gmPerTokenScale, ubScaleList[scaleStage], copyUbToGmDequantScale,
                                                   scaleBatchStart, scaleBatchCount, scaleStage);
        ++scaleBatchIndex;
    }
    DrainSwigluScaleBuffers(scaleBatchIndex, SCALE_BUFFER_COUNT);
}

// Sync contract: consumes HardEvent::V_S(0) set by ReduceBatchAbsMaxAndPrepareQuant.
template <class LayoutPerTokenScale, uint32_t SCALE_BUFFER_COUNT, uint32_t SCALE_BATCH_COUNT,
          class CopyUbToGmDequantScale>
CATLASS_DEVICE void CommitVectorSwigluOutputScales(AscendC::GlobalTensor<float> const& gmOutputScale,
                                                   AscendC::LocalTensor<float> (&ubScaleList)[SCALE_BUFFER_COUNT],
                                                   AscendC::LocalTensor<float> const& ubOutScale,
                                                   CopyUbToGmDequantScale& copyUbToGmDequantScale, uint32_t rows,
                                                   uint32_t& scaleStart, uint32_t& scaleCount, uint32_t& scaleIndex)
{
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for (uint32_t i = 0; i < rows; ++i) {
        const uint32_t scaleStage = scaleIndex % SCALE_BUFFER_COUNT;
        if (scaleCount == 0U && scaleIndex >= SCALE_BUFFER_COUNT) {
            WaitSwigluScaleBuffer(scaleStage);
        }
        ubScaleList[scaleStage].SetValue(scaleCount, ubOutScale.GetValue(i));
        if (++scaleCount == SCALE_BATCH_COUNT) {
            FlushSwigluScaleBatch<LayoutPerTokenScale>(gmOutputScale, ubScaleList[scaleStage], copyUbToGmDequantScale,
                                                       scaleStart, scaleCount, scaleStage);
            scaleStart += scaleCount;
            scaleCount = 0U;
            ++scaleIndex;
        }
    }
}

template <class LayoutPerTokenScale, uint32_t SCALE_BUFFER_COUNT, uint32_t SCALE_BATCH_COUNT,
          class CopyUbToGmDequantScale>
CATLASS_DEVICE float CommitSingleSwigluOutputScale(AscendC::GlobalTensor<float> const& gmOutputScale,
                                                   AscendC::LocalTensor<float> (&ubScaleList)[SCALE_BUFFER_COUNT],
                                                   CopyUbToGmDequantScale& copyUbToGmDequantScale, float rowAbsMax,
                                                   uint32_t& scaleStart, uint32_t& scaleCount, uint32_t& scaleIndex)
{
    const uint32_t scaleStage = scaleIndex % SCALE_BUFFER_COUNT;
    if (scaleCount == 0U && scaleIndex >= SCALE_BUFFER_COUNT) {
        WaitSwigluScaleBuffer(scaleStage);
    }
    ubScaleList[scaleStage].SetValue(scaleCount, rowAbsMax * INV_INT8_QUANT_MAX);
    const float quantMultiplier = rowAbsMax > 0.0f ? INT8_QUANT_MAX / rowAbsMax : 0.0f;
    if (++scaleCount == SCALE_BATCH_COUNT) {
        FlushSwigluScaleBatch<LayoutPerTokenScale>(gmOutputScale, ubScaleList[scaleStage], copyUbToGmDequantScale,
                                                   scaleStart, scaleCount, scaleStage);
        scaleStart += scaleCount;
        scaleCount = 0U;
        ++scaleIndex;
    }
    return quantMultiplier;
}

template <class LayoutPerTokenScale, uint32_t SCALE_BUFFER_COUNT, uint32_t SCALE_BATCH_COUNT,
          class CopyUbToGmDequantScale>
CATLASS_DEVICE float RecordScalarSwigluScaleAndQuantMul(AscendC::GlobalTensor<float> const& gmOutputScale,
                                                        AscendC::LocalTensor<float> (&ubScaleList)[SCALE_BUFFER_COUNT],
                                                        AscendC::LocalTensor<float> ubRowAbsMax,
                                                        CopyUbToGmDequantScale& copyUbToGmDequantScale,
                                                        uint32_t& scaleStart, uint32_t& scaleCount,
                                                        uint32_t& scaleIndex)
{
    const float rowAbsMax = ReadSwigluRowAbsMax(ubRowAbsMax);
    const uint32_t scaleStage = scaleIndex % SCALE_BUFFER_COUNT;
    // Reuse waits only after both buffers have been launched, allowing scale MTE3 to overlap the next pass.
    if (scaleCount == 0U && scaleIndex >= SCALE_BUFFER_COUNT) {
        WaitSwigluScaleBuffer(scaleStage);
    }
    ubScaleList[scaleStage].SetValue(scaleCount, rowAbsMax * INV_INT8_QUANT_MAX);
    const float quantMultiplier = rowAbsMax > 0.0f ? INT8_QUANT_MAX / rowAbsMax : 0.0f;
    if (++scaleCount == SCALE_BATCH_COUNT) {
        FlushSwigluScaleBatch<LayoutPerTokenScale>(gmOutputScale, ubScaleList[scaleStage], copyUbToGmDequantScale,
                                                   scaleStart, scaleCount, scaleStage);
        scaleStart += scaleCount;
        scaleCount = 0U;
        ++scaleIndex;
    }
    return quantMultiplier;
}

} // namespace Catlass::Epilogue::Block::detail

#endif // MEGA_MOE_SWIGLU_EPILOGUE_COMMON_HPP
