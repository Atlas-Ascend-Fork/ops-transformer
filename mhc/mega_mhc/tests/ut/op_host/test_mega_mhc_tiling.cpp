/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../../op_host/op_tiling/arch35/mega_mhc_cube_tiling.h"
#include "../../../op_host/op_tiling/arch35/mega_mhc_tiling.h"
#include "../../../op_host/op_tiling/arch35/mega_mhc_tiling_utils.h"
#include "../../../op_host/op_tiling/arch35/producer_resident_external_mix_ub.h"
#include "../../../op_kernel/arch35/mega_mhc_tiling_key.h"

#include <algorithm>
#include <initializer_list>
#include <gtest/gtest.h>
#include <cstring>
#include "securec.h"
#include <vector>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace optiling::mega_mhc;
// Decode the serialized ABI using the same field declarations as Host/Kernel.
// Host TilingDef getters read cached members; its pointer constructor does not
// deserialize those members, so it cannot be used as a serialized-data reader.
#pragma push_macro("BEGIN_TILING_DATA_DEF")
#pragma push_macro("TILING_DATA_FIELD_DEF")
#pragma push_macro("TILING_DATA_FIELD_DEF_STRUCT")
#pragma push_macro("END_TILING_DATA_DEF")
#pragma push_macro("REGISTER_TILING_DATA_CLASS")
#undef BEGIN_TILING_DATA_DEF
#undef TILING_DATA_FIELD_DEF
#undef TILING_DATA_FIELD_DEF_STRUCT
#undef END_TILING_DATA_DEF
#undef REGISTER_TILING_DATA_CLASS
#define BEGIN_TILING_DATA_DEF(name) struct Serialized##name {
#define TILING_DATA_FIELD_DEF(type, name) \
    type name; \
    type get_##name() const \
    { \
        return name; \
    }
#define TILING_DATA_FIELD_DEF_STRUCT(type, name) Serialized##type name;
#define END_TILING_DATA_DEF \
    } \
    ;
#define REGISTER_TILING_DATA_CLASS(op, name)
#undef OPS_TRANSFORMER_MHC_MEGA_MHC_TILING_DATA_H
#include "../../../op_host/op_tiling/arch35/mega_mhc_tiling_data.h"
#pragma pop_macro("REGISTER_TILING_DATA_CLASS")
#pragma pop_macro("END_TILING_DATA_DEF")
#pragma pop_macro("TILING_DATA_FIELD_DEF_STRUCT")
#pragma pop_macro("TILING_DATA_FIELD_DEF")
#pragma pop_macro("BEGIN_TILING_DATA_DEF")

static optiling::SerializedMegaMhcTilingData ReadTilingData(const TilingInfo& info)
{
    optiling::SerializedMegaMhcTilingData data{};
    EXPECT_EQ(sizeof(data), info.tilingDataSize);
    EXPECT_EQ(memcpy_s(&data, sizeof(data), info.tilingData.get(), info.tilingDataSize), EOK);
    return data;
}

#define REQUIRE(condition) \
    do { \
        if (!(condition)) { \
            return __LINE__; \
        } \
    } while (false)

/** Exercise the actual host tiling calculation: exact M/K coverage, partial ownership, tails and physical capacities.
 */
static int CheckCubeTilingInvariants()
{
    constexpr uint64_t kUbBudget = 248U * 1024U;
    // Wave RMS0 aliases its input. Its exact live layout must permit padded direct transfer at large D.
    REQUIRE(CalcProducerUbSize(7168U, false, true) == 172544U);
    const auto largeWaveUb = CalcProjectionUbTiling(128U, 64U, kUbBudget, CalcProducerUbSize(7168U, false, true), true);
    REQUIRE(largeWaveUb.rowStride == 65U && largeWaveUb.stageSlots == 1U);
    REQUIRE(largeWaveUb.bytes + CalcProducerUbSize(7168U, false, true) <= kUbBudget);
    const auto doubleWaveUb =
        CalcProjectionUbTiling(128U, 64U, kUbBudget, CalcProducerUbSize(6144U, false, true), true);
    REQUIRE(doubleWaveUb.rowStride == 65U && doubleWaveUb.stageSlots == 2U);
    REQUIRE(doubleWaveUb.bytes + CalcProducerUbSize(6144U, false, true) <= kUbBudget);
    REQUIRE(CalcMidGammaTile(6144U, kUbBudget) == 24576U);
    REQUIRE(CalcMidGammaTile(7168U, kUbBudget) == 14336U);
    REQUIRE(CalcMidGammaTile(7168U, kUbBudget, kFp32VectorElements, MegaMhc::kMidGammaStreamBuffers) == 9600U);
    for (uint32_t d : {5120U, 6144U, 7168U}) {
        const uint32_t gammaTile = CalcMidGammaTile(d, kUbBudget);
        REQUIRE(gammaTile != 0U);
        REQUIRE(CalcProducerUbSize(d, true, false, gammaTile, 2U) <= kUbBudget);
    }
    // Wave costs may favor fewer handoffs only when the actual concurrent UB layout permits an epilogue.
    for (uint32_t d : {2560U, 5120U}) {
        CubeTilingParams request;
        request.rows = d == 2560U ? 4096U : 1024U;
        request.d = d;
        request.k = 4U * d;
        request.q = 24U;
        request.ubBytes = kUbBudget;
        request.packedNz = true;
        request.aicCount = 32U;
        request.aivCount = 64U;
        request.l1ABytes = request.l1BBytes = 256U * 1024U;
        request.l0ABytes = request.l0BBytes = 64U * 1024U;
        request.l0CBytes = 128U * 1024U;
        request.wavePipeline = true;
        CubeTilingInfo selected;
        REQUIRE(CalcCubeTiling(request, selected));
        auto referenceRequest = request;
        referenceRequest.ubBytes = 0U;
        CubeTilingInfo reference;
        REQUIRE(CalcCubeTiling(referenceRequest, reference));
        const uint64_t producerBytes = CalcProducerUbSize(d, false, true);
        const auto ub = CalcProjectionUbTiling(selected.l1K, selected.mTile / 2U, kUbBudget, producerBytes, true);
        const uint32_t epilogueRows =
            producerBytes + ub.bytes < kUbBudget ?
                FitReductionRows(selected.mTile / (2U * selected.kGrid), d, selected.partialGroupCount,
                                 selected.fixpipeRowStride, selected.kGrid, kUbBudget - producerBytes - ub.bytes) :
                0U;
        if (epilogueRows != 0U) {
            REQUIRE(selected.mWaveCount <= reference.mWaveCount * 2U);
            REQUIRE(producerBytes + ub.bytes +
                        CalcEpilogueUbSize(d, selected.partialGroupCount, selected.fixpipeRowStride, epilogueRows,
                                           selected.kGrid) <=
                    kUbBudget);
        }
        // The decision follows actual UB capacity, including the same D on a different resource budget.
        request.ubBytes = epilogueRows != 0U ? 128U * 1024U : 384U * 1024U;
        CubeTilingInfo resized;
        REQUIRE(CalcCubeTiling(request, resized));
        if (epilogueRows != 0U) {
            REQUIRE(resized.mTile == reference.mTile && resized.mGrid == reference.mGrid);
            REQUIRE(resized.kGrid == reference.kGrid);
        } else {
            const auto largerUb =
                CalcProjectionUbTiling(resized.l1K, resized.mTile / 2U, request.ubBytes, producerBytes, true);
            REQUIRE(producerBytes + largerUb.bytes < request.ubBytes);
            REQUIRE(FitReductionRows(resized.mTile / (2U * resized.kGrid), d, resized.partialGroupCount,
                                     resized.fixpipeRowStride, resized.kGrid,
                                     request.ubBytes - producerBytes - largerUb.bytes) > 0U);
        }
    }
    // Partial-unit balancing must retain short-but-nonempty K lanes, independent of the accumulation bound.
    for (uint64_t d : {5120U, 7168U}) {
        for (auto mode : {ProjectionMode::FP32, ProjectionMode::HF32}) {
            CubeTilingParams r;
            r.schedule = ScheduleMode::MK;
            r.mode = mode;
            r.rows = 128U;
            r.k = 4U * d;
            r.d = static_cast<uint32_t>(d);
            r.ubBytes = kUbBudget;
            r.packedNz = true;
            r.q = 24U;
            r.aicCount = 32U;
            r.aivCount = 64U;
            r.l1ABytes = r.l1BBytes = 256U * 1024U;
            r.l0ABytes = r.l0BBytes = 64U * 1024U;
            r.l0CBytes = 128U * 1024U;
            CubeTilingInfo p;
            REQUIRE(CalcCubeTiling(r, p));
            REQUIRE(p.activeAic == r.aicCount);
            REQUIRE(p.lastKCoreElements > 0U);
            // Reuse planning must retain complete core ownership and nonempty K shards.
            r.rows = 1024U;
            r.maxReuseMStages = 8U;
            REQUIRE(CalcCubeTiling(r, p));
            REQUIRE(p.activeAic == r.aicCount);
            REQUIRE(p.lastKCoreElements > 0U);
        }
    }
    for (auto schedule : {ScheduleMode::MK, ScheduleMode::BS}) {
        for (uint64_t m : {1U, 17U, 33U, 255U, 256U, 257U, 512U, 1025U, 3072U, 8192U, 8193U}) {
            for (uint64_t d : {16U, 48U, 128U, 1008U, 2560U, 2576U, 2816U, 5120U, 6144U, 7168U, 7424U, 8192U}) {
                for (auto mode : {ProjectionMode::FP32, ProjectionMode::HF32}) {
                    CubeTilingParams r;
                    r.schedule = schedule;
                    r.rows = m;
                    r.k = 4U * d;
                    r.d = static_cast<uint32_t>(d);
                    r.ubBytes = kUbBudget;
                    r.packedNz = true;
                    r.q = 24U;
                    r.aicCount = 32U;
                    r.aivCount = 64U;
                    r.l1ABytes = r.l1BBytes = 256U * 1024U;
                    r.l0ABytes = r.l0BBytes = 64U * 1024U;
                    r.l0CBytes = 128U * 1024U;
                    r.mode = mode;
                    CubeTilingInfo p;
                    REQUIRE(CalcCubeTiling(r, p));
                    if (schedule == ScheduleMode::BS) {
                        REQUIRE(p.kGrid == 1U);
                    }
                    REQUIRE(p.activeAic == p.mGrid * p.kGrid && p.activeAic <= r.aicCount);
                    REQUIRE((p.mWaveCount - 1ULL) * p.rowsPerWave + p.lastWaveRows == m);
                    REQUIRE((p.lastWaveMGrid - 1ULL) * p.mTile + p.lastMCoreRows == p.lastWaveRows);
                    const uint64_t largeBeforeLast = std::min(p.kGrid - 1U, p.largeKCoreCount);
                    REQUIRE(largeBeforeLast * p.splitK + (p.kGrid - 1U - largeBeforeLast) * p.shortSplitK +
                                p.lastKCoreElements ==
                            r.k);
                    REQUIRE(p.lastKCoreElements > 0U && p.lastKCoreElements <= p.splitK);
                    REQUIRE(p.partialGroupK < 2048U);
                    REQUIRE(2ULL * p.l0ASlotElements * 4U <= r.l0ABytes);
                    REQUIRE(2ULL * p.l0BSlotElements * 4U <= r.l0BBytes);
                    REQUIRE(2ULL * p.l0CSlotElements * 4U <= r.l0CBytes);
                    REQUIRE(CalcProjectionUbSize(p.l1K, (p.mTile + 1U) / 2U) <= 248U * 1024U);
                }
            }
        }
    }
    // One MK tiling calculation covers both Cube precisions and all M-grid counts.
    for (uint64_t m : {16U, 32U, 64U, 128U, 256U, 512U, 1024U, 2048U, 3072U, 4096U, 6144U, 8192U}) {
        for (uint64_t d : {2560U, 5120U, 6144U, 7168U}) {
            CubeTilingParams request;
            request.schedule = ScheduleMode::MK;
            request.rows = m;
            request.k = 4U * d;
            request.d = static_cast<uint32_t>(d);
            request.ubBytes = kUbBudget;
            request.packedNz = true;
            request.q = 24U;
            request.aicCount = 32U;
            request.aivCount = 64U;
            request.l1ABytes = request.l1BBytes = 256U * 1024U;
            request.l0ABytes = request.l0BBytes = 64U * 1024U;
            request.l0CBytes = 128U * 1024U;
            CubeTilingInfo fp32Tiling;
            CubeTilingInfo hf32Tiling;
            request.mode = ProjectionMode::FP32;
            REQUIRE(CalcCubeTiling(request, fp32Tiling));
            request.mode = ProjectionMode::HF32;
            REQUIRE(CalcCubeTiling(request, hf32Tiling));
            REQUIRE(fp32Tiling.mGrid == hf32Tiling.mGrid);
            REQUIRE(fp32Tiling.kGrid == hf32Tiling.kGrid);
            REQUIRE(fp32Tiling.mTile == hf32Tiling.mTile);
            REQUIRE(fp32Tiling.splitK == hf32Tiling.splitK);
            REQUIRE(fp32Tiling.partialGroupK == hf32Tiling.partialGroupK);
            REQUIRE(fp32Tiling.l1K == hf32Tiling.l1K);
            REQUIRE(fp32Tiling.activeAic == hf32Tiling.activeAic);
            REQUIRE(fp32Tiling.activeAiv == hf32Tiling.activeAiv);
            if (m >= 64U && d == 2560U) {
                REQUIRE(hf32Tiling.mGrid > 1U);
                REQUIRE(hf32Tiling.activeAic == 32U && hf32Tiling.activeAiv == 64U);
            }
        }
    }
    const bool midModes[] = {false, true};
    const uint64_t rows[] = {1,   2,   15,   16,   17,   31,   32,   33,   63,   64,   160,  192,          257,
                             512, 768, 1024, 1536, 1537, 2048, 3071, 3072, 3073, 4096, 6145, 4294967295ULL};
    const uint64_t widths[] = {2560, 2816, 3072, 3328, 3584, 3840, 4096, 4352, 4608, 4864,
                               5120, 5376, 5632, 5888, 6144, 6400, 6656, 6912, 7168};
    const uint64_t coreCounts[] = {1, 7, 24, 32, 48};
    for (auto m : rows) {
        for (auto d : widths) {
            for (auto cores : coreCounts) {
                for (uint32_t variant = 0; variant < 4; ++variant) {
                    const uint32_t mode = variant & 1U;
                    CubeTilingParams request;
                    request.rows = m;
                    const bool hasMid = (variant & 2U) != 0U;
                    request.k = 4 * d;
                    request.d = static_cast<uint32_t>(d);
                    request.ubBytes = kUbBudget;
                    request.packedNz = true;
                    request.q = 24;
                    request.aicCount = cores;
                    request.aivCount = 2 * cores;
                    request.l1ABytes = 256 * 1024;
                    request.l1BBytes = 256 * 1024;
                    request.l0ABytes = 64 * 1024;
                    request.l0BBytes = 64 * 1024;
                    request.l0CBytes = 128 * 1024;
                    request.mode = static_cast<ProjectionMode>(mode);
                    request.wavePipeline =
                        !hasMid &&
                        ((m == 3072 && cores >= 4 && cores % 2 == 0) ||
                         (cores == 32 && (m == 512 || m == 768 || m == 1024 || m == 1536 || m == 2048 || m == 4096)));
                    CubeTilingInfo p;
                    if (!CalcCubeTiling(request, p)) {
                        REQUIRE(request.wavePipeline);
                        request.wavePipeline = false;
                        REQUIRE(CalcCubeTiling(request, p));
                    }
                    // K-tail compaction can invalidate complete-row ownership; the host then uses its non-wave tiling.
                    if (request.wavePipeline &&
                        (p.mTile % (2U * p.kGrid) != 0U || p.mWaveCount <= 1U || p.lastKCoreL1FullLoops < 2U)) {
                        request.wavePipeline = false;
                        REQUIRE(CalcCubeTiling(request, p));
                    }
                    // The unified grid search must be independent of Cube precision.
                    if (!request.wavePipeline && request.mode == ProjectionMode::FP32) {
                        CubeTilingParams referenceRequest = request;
                        referenceRequest.mode = ProjectionMode::HF32;
                        CubeTilingInfo referenceTiling;
                        REQUIRE(CalcCubeTiling(referenceRequest, referenceTiling));
                        REQUIRE(p.mGrid == referenceTiling.mGrid);
                        REQUIRE(p.kGrid == referenceTiling.kGrid && p.partialGroupK == referenceTiling.partialGroupK);
                        REQUIRE(p.l1K == referenceTiling.l1K);
                        REQUIRE(p.activeAic >= referenceTiling.activeAic);
                    }
                    REQUIRE(p.activeAic <= cores && p.activeAic == p.mGrid * p.kGrid);
                    REQUIRE(p.activeAiv == 2 * p.activeAic);
                    if (request.wavePipeline) {
                        auto initialRequest = request;
                        initialRequest.ubBytes = 0U;
                        CubeTilingInfo initialTiling;
                        REQUIRE(CalcCubeTiling(initialRequest, initialTiling));
                        REQUIRE(p.mWaveCount <= 2U * initialTiling.mWaveCount);
                        // Each producer batch must finish before the next wave's projection reads it.
                        const uint32_t members = p.kGrid * 2U;
                        const uint32_t producerRows = p.mTile / members;
                        REQUIRE(producerRows > 0 && producerRows * members == p.mTile);
                        const uint32_t fullProducers = p.lastWaveRows / producerRows;
                        const uint32_t tailProducerRows = p.lastWaveRows % producerRows;
                        REQUIRE(fullProducers <= p.activeAiv);
                        REQUIRE(fullProducers * producerRows + tailProducerRows == p.lastWaveRows);
                        const uint32_t ticksAvailable = p.lastKCoreL1FullLoops - 1U;
                        const uint32_t rowsPerTick = (producerRows + ticksAvailable - 1U) / ticksAvailable;
                        const uint32_t ticks = (producerRows + rowsPerTick - 1U) / rowsPerTick;
                        const uint32_t tickStride = ticksAvailable / ticks;
                        REQUIRE(tickStride > 0U);
                        REQUIRE(1U + (ticks - 1U) * tickStride < p.lastKCoreL1FullLoops);
                        const uint64_t producerUb = CalcProducerUbSize(d, false, true);
                        REQUIRE(producerUb + CalcProjectionUbSize(p.l1K, p.mTile / 2U) <= 248U * 1024U);
                    }
                    REQUIRE((uint64_t(p.mWaveCount) - 1) * p.rowsPerWave + p.lastWaveRows == m);
                    REQUIRE((p.lastWaveMGrid - 1) * p.mTile + p.lastMCoreRows == p.lastWaveRows);
                    REQUIRE(p.lastMCoreRows > 0 && p.lastMCoreRows <= p.mTile);
                    uint64_t coveredK = 0;
                    for (uint32_t shard = 0; shard < p.kGrid; ++shard) {
                        const uint32_t count = shard + 1U == p.kGrid ?
                                                   p.lastKCoreElements :
                                                   (shard < p.largeKCoreCount ? p.splitK : p.shortSplitK);
                        REQUIRE(coveredK % p.partialGroupK == 0U);
                        REQUIRE(count > 0U);
                        REQUIRE(p.splitK - count < p.partialGroupK * 2U);
                        coveredK += count;
                    }
                    REQUIRE(coveredK == request.k);
                    REQUIRE(p.shortKCoreL1FullLoops * p.l1K == p.shortSplitK || p.largeKCoreCount == p.kGrid);
                    REQUIRE(p.lastKCoreElements > 0 && p.lastKCoreElements <= p.splitK);
                    REQUIRE(p.splitK % p.partialGroupK == 0);
                    if (p.partialGroupCount != p.kGrid) {
                        REQUIRE(p.partialGroupK == 1024U);
                        REQUIRE(p.partialGroupK % p.l1K == 0U);
                    } else {
                        REQUIRE(p.partialGroupK == p.splitK);
                        REQUIRE(p.partialGroupCount == p.kGrid);
                    }
                    REQUIRE(uint64_t(p.partialGroupCount) * p.partialGroupK >= request.k);
                    REQUIRE(uint64_t(p.partialGroupCount - 1) * p.partialGroupK < request.k);
                    REQUIRE(p.l1KFullLoops * p.l1K + p.l1KTail == p.splitK);
                    REQUIRE(p.lastKCoreL1FullLoops * p.l1K + p.lastKCoreL1Tail == p.lastKCoreElements);
                    REQUIRE(p.l0KLoops * p.baseK + p.l0KTail == p.l1K);
                    REQUIRE(p.baseK % 32 == 0 && p.l1K % 128 == 0);
                    REQUIRE(p.fullMmadKLoopCount * p.fullMmadKStep == p.baseK);
                    REQUIRE(p.fullMmadKLoopCount == 1U && p.fullMmadKStep == p.baseK);
                    REQUIRE(p.l0TailMmadKLoopCount == static_cast<uint32_t>(p.l0KTail != 0U));
                    REQUIRE(p.l0TailMmadKStep == p.l0KTail && p.l0TailMmadFinalKStep == p.l0KTail);
                    REQUIRE(p.tailL1TailMmadKLoopCount == static_cast<uint32_t>(p.tailL1L0Tail != 0U));
                    REQUIRE(p.tailL1TailMmadKStep == p.tailL1L0Tail && p.tailL1TailMmadFinalKStep == p.tailL1L0Tail);
                    REQUIRE(p.lastCoreTailMmadKLoopCount == static_cast<uint32_t>(p.lastCoreTailL1L0Tail != 0U));
                    REQUIRE(p.lastCoreTailMmadKStep == p.lastCoreTailL1L0Tail &&
                            p.lastCoreTailMmadFinalKStep == p.lastCoreTailL1L0Tail);
                    REQUIRE(2ULL * p.l1ASlotElements * 4 <= request.l1ABytes);
                    REQUIRE(2ULL * p.l1BSlotElements * 4 <= request.l1BBytes);
                    REQUIRE(2ULL * p.l0ASlotElements * 4 <= request.l0ABytes);
                    REQUIRE(2ULL * p.l0BSlotElements * 4 <= request.l0BBytes);
                    REQUIRE(uint64_t(p.l0CSlotElements) * 4 * 2 <= request.l0CBytes);
                    REQUIRE(p.baseM == p.nzM && p.fixpipeRowStride == p.nzN && p.nzN >= request.q);
                    for (bool mid : midModes) {
                        const uint32_t gammaTile = CalcMidGammaTile(d, 248U * 1024U);
                        REQUIRE(gammaTile > 0U && gammaTile % 64U == 0U);
                        REQUIRE(CalcProducerUbSize(d, mid, false, gammaTile) <= 248U * 1024U);
                        const uint32_t reductionRowLimit =
                            request.wavePipeline ?
                                static_cast<uint32_t>((m + p.activeAiv - 1U) / p.activeAiv) :
                                std::min(p.mTile / 2U, static_cast<uint32_t>((m + p.activeAiv - 1U) / p.activeAiv));
                        const uint32_t capacityRows = FitReductionRows(reductionRowLimit, d, p.partialGroupCount,
                                                                       p.fixpipeRowStride, p.kGrid, 248U * 1024U);
                        const uint32_t reduceRows = BalanceReductionRows(reductionRowLimit, capacityRows);
                        REQUIRE(reduceRows > 0 && reduceRows <= reductionRowLimit);
                        REQUIRE(CalcEpilogueUbSize(d, p.partialGroupCount, p.fixpipeRowStride, reduceRows, p.kGrid) <=
                                248U * 1024U);
                        REQUIRE(CalcProjectionUbSize(p.l1K, p.mTile / 2) <= 248U * 1024U);
                    }
                }
            }
        }
    }
    // Tail plans must cover each producer row exactly once, including empty producer members.
    for (uint64_t m : {513ULL, 576ULL, 640ULL, 1023ULL, 1025ULL, 2176ULL, 2560ULL, 2561ULL, 8192ULL, 8193ULL}) {
        for (auto d : widths) {
            CubeTilingParams request;
            request.rows = m;
            request.k = 4U * d;
            request.d = static_cast<uint32_t>(d);
            request.ubBytes = kUbBudget;
            request.packedNz = true;
            request.q = 24U;
            request.l1ABytes = request.l1BBytes = 256U * 1024U;
            request.l0ABytes = request.l0BBytes = 64U * 1024U;
            request.l0CBytes = 128U * 1024U;
            request.wavePipeline = true;
            CubeTilingInfo p;
            request.aicCount = 32U;
            request.aivCount = 64U;
            bool found = false;
            for (bool complete : {true, false}) {
                request.preferCompleteWaves = complete;
                if (CalcCubeTiling(request, p) && p.mTile % (2U * p.kGrid) == 0U && p.mWaveCount > 1U &&
                    p.lastKCoreL1FullLoops >= 2U &&
                    CalcProducerUbSize(d, false, true) + CalcProjectionUbSize(p.l1K, p.mTile / 2U) <= 248U * 1024U) {
                    found = true;
                    break;
                }
            }
            REQUIRE(found);
            const uint32_t rowsPerProducer = p.mTile / (2U * p.kGrid);
            REQUIRE(p.activeAiv * rowsPerProducer == p.rowsPerWave);
            const uint32_t full = p.lastWaveRows / rowsPerProducer;
            const uint32_t tail = p.lastWaveRows % rowsPerProducer;
            uint64_t covered = (p.mWaveCount - 1ULL) * p.rowsPerWave;
            for (uint32_t member = 0U; member < p.activeAiv; ++member) {
                covered += member < full ? rowsPerProducer : (member == full ? tail : 0U);
            }
            REQUIRE(covered == m);
        }
    }
    // Reuse grids must cover all M/K tails exactly while keeping every accumulation below K=2048.
    for (uint64_t rows : {1U, 16U, 33U, 128U, 256U, 512U, 1024U, 2048U, 4096U, 8192U}) {
        for (uint64_t d : {16U, 1008U, 2560U, 2576U, 5120U, 6144U, 7168U, 8192U, 8208U, 10000U, 16368U, 16384U}) {
            for (auto mode : {ProjectionMode::FP32, ProjectionMode::HF32}) {
                CubeTilingParams r;
                r.mode = mode;
                r.rows = rows;
                r.k = 4U * d;
                r.d = static_cast<uint32_t>(d);
                r.ubBytes = kUbBudget;
                r.packedNz = true;
                r.q = 24U;
                r.aicCount = 32U;
                r.aivCount = 64U;
                r.l1ABytes = r.l1BBytes = 256U * 1024U;
                r.l0ABytes = r.l0BBytes = 64U * 1024U;
                r.l0CBytes = 256U * 1024U;
                r.maxReuseMStages = 8U;
                CubeTilingInfo p;
                REQUIRE(CalcCubeTiling(r, p));
                REQUIRE(p.partialGroupK < 2048U && p.partialGroupK % p.l1K == 0U);
                REQUIRE(p.activeAic == p.mGrid * p.kGrid && p.activeAic <= 32U);
                uint64_t coverage = 0U;
                for (uint32_t lane = 0U; lane < p.kGrid; ++lane) {
                    const uint64_t length = lane + 1U == p.kGrid ?
                                                p.lastKCoreElements :
                                                (lane < p.largeKCoreCount ? p.splitK : p.shortSplitK);
                    REQUIRE(length > 0U);
                    REQUIRE(lane + 1U == p.kGrid || length % p.partialGroupK == 0U);
                    coverage += length;
                }
                REQUIRE(coverage == r.k);
                REQUIRE((p.mWaveCount - 1ULL) * p.rowsPerWave + p.lastWaveRows == rows);
                REQUIRE(2ULL * p.mTile * p.l1K * sizeof(float) <= r.l1ABytes);
                REQUIRE(2ULL * p.baseM * p.baseK * sizeof(float) <= r.l0ABytes);
            }
        }
    }
    // Every supported D has an exact tile cover under both actual and reduced UB budgets.
    // Fixed partial geometry stresses the largest metadata peak without relying on the selected Cube grid.
    for (uint32_t d = 16U; d <= 16384U; d += 16U) {
        for (bool mid : {false, true}) {
            for (uint64_t ub : {128ULL * 1024U, 248ULL * 1024U}) {
                const uint32_t groups = (4U * d + 1023U) / 1024U;
                const auto tiles = CalcRowTiling(d, mid, groups, 32U, 32U, ub);
                REQUIRE(tiles.count > 0U && tiles.tile > 0U && tiles.tail > 0U);
                REQUIRE(tiles.tail <= tiles.tile && tiles.tail % 16U == 0U);
                REQUIRE((tiles.count - 1ULL) * tiles.tile + tiles.tail == d);
                if (tiles.enabled != 0U) {
                    REQUIRE(tiles.tile % 128U == 0U);
                    REQUIRE(CalcRowTileProducerUbSize(tiles.tile) <= ub);
                    REQUIRE(CalcRowTileEpilogueUbSize(tiles.tile, groups, 32U, 32U) <= ub);
                } else {
                    REQUIRE(CalcProducerUbSize(d, mid, false, mid ? 64U : 0U) <= ub);
                    REQUIRE(CalcEpilogueUbSize(d, groups, 32U, 1U, 32U) <= ub);
                }
            }
        }
    }
    REQUIRE(CalcRowTiling(0U, false, 1U, 32U, 1U, kUbBudget).count == 0U);
    REQUIRE(CalcRowTiling(16384U, true, 64U, 32U, 32U, 256U).count == 0U);
    REQUIRE(CalcRowTiling(16384U, true, 64U, 32U, 32U, kUbBudget).count > 1U);
    // Equal 64-row ownership must use two 32-row batches instead of stranding cores with 96 versus 48 rows.
    REQUIRE(CalcProducerUbSize(7424, false) <= 248U * 1024U);
    for (const uint32_t d : {7440U, 7680U, 7872U}) {
        REQUIRE(CalcRowTiling(d, false, (4U * d + 1023U) / 1024U, 32U, 1U, kUbBudget).enabled == 0U);
    }
    REQUIRE(CalcProducerUbSize(8192, false) > 248U * 1024U);
    REQUIRE(CalcProducerUbSize(8192, true, false, 64U) <= 248U * 1024U);
    REQUIRE(BalanceReductionRows(64, FitReductionRows(64, 2560, 10, 32, 2, 248U * 1024U)) == 32U);
    REQUIRE(BalanceReductionRows(48, 48) == 48U);
    REQUIRE(BalanceReductionRows(0, 48) == 0U);
    REQUIRE(BalanceReductionRows(64, 0) == 0U);
    // Host selects a legal BS input batch from the actual UB budget, including exact capacity boundaries.
    const auto batch4Bytes = CalcBsHfEpilogueUbSize(2560U, 32U, 32U, 32U, 1U, 4U);
    const auto batch2Bytes = CalcBsHfEpilogueUbSize(2560U, 32U, 32U, 32U, 1U, 2U);
    REQUIRE(CalcBsHfEpilogueTiling(3071U, 2560U, 32U, 32U, 32U, 1U, kUbBudget).batch == 0U);
    REQUIRE(CalcBsHfEpilogueTiling(3072U, 2560U, 32U, 32U, 32U, 2U, kUbBudget).batch == 0U);
    REQUIRE(CalcBsHfEpilogueTiling(3072U, 2560U, 32U, 32U, 32U, 1U, batch4Bytes).batch == 4U);
    REQUIRE(CalcBsHfEpilogueTiling(3072U, 2560U, 32U, 32U, 32U, 1U, batch4Bytes - 1U).batch == 2U);
    REQUIRE(CalcBsHfEpilogueTiling(3072U, 2560U, 32U, 32U, 32U, 1U, batch2Bytes - 1U).batch == 0U);
    for (uint32_t d = 16U; d <= 16384U; d += 16U) {
        for (const uint64_t budget : {128ULL * 1024U, 248ULL * 1024U}) {
            const auto plan = CalcBsHfEpilogueTiling(4096U, d, 32U, 32U, 32U, 1U, budget);
            REQUIRE(plan.batch == 0U || plan.batch == 2U || plan.batch == 4U);
            if (plan.batch != 0U) {
                REQUIRE(plan.ubBytes <= budget);
                REQUIRE(plan.inputBytes == 2ULL * plan.batch * 4U * d * sizeof(uint16_t));
                REQUIRE(plan.ubBytes == CalcBsHfEpilogueUbSize(d, 32U, 32U, 32U, 1U, plan.batch));
            }
            if (plan.batch != 4U) {
                REQUIRE(CalcBsHfEpilogueUbSize(d, 32U, 32U, 32U, 1U, 4U) > budget);
            }
            if (plan.batch == 0U) {
                REQUIRE(CalcBsHfEpilogueUbSize(d, 32U, 32U, 32U, 1U, 2U) > budget);
            }
        }
    }
    CubeTilingParams invalid;
    CubeTilingInfo unused;
    REQUIRE(!CalcCubeTiling(invalid, unused));
    invalid.rows = 128U;
    invalid.k = 10240U;
    invalid.q = 24U;
    invalid.aicCount = 32U;
    invalid.aivCount = 64U;
    invalid.l1ABytes = invalid.l1BBytes = 256U * 1024U;
    invalid.l0ABytes = invalid.l0BBytes = 64U * 1024U;
    invalid.l0CBytes = 256U * 1024U;
    REQUIRE(CalcCubeTiling(invalid, unused));
    invalid.schedule = static_cast<ScheduleMode>(1U);
    REQUIRE(!CalcCubeTiling(invalid, unused));
    return 0;
}

#undef REQUIRE

TEST(MegaMhcTiling, CubeCoverageAndMemoryInvariants)
{
    EXPECT_EQ(CheckCubeTilingInvariants(), 0);
}

namespace {
gert::TilingContextPara::TensorDescription MakeTensor(const std::vector<int64_t>& dims, ge::DataType type)
{
    gert::Shape shape;
    shape.SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        shape.SetDim(i, dims[i]);
    }
    gert::StorageShape storage;
    storage.MutableOriginShape() = shape;
    storage.MutableStorageShape() = shape;
    return {storage, type, ge::FORMAT_ND};
}

struct TestPlatform {
    uint32_t aicCount = 32U;
    uint64_t ubBytes = 248U * 1024U;
    uint64_t l0CBytes = 256U * 1024U;
};

gert::TilingContextPara MakeContext(int64_t rows, int64_t d, bool mid, int64_t mode, ge::DataType type = ge::DT_FLOAT16,
                                    int64_t outputMode = 0, int64_t sinkhornIters = 0, float sinkhornEps = 1.0e-6f,
                                    ge::DataType weightType = ge::DT_FLOAT, const TestPlatform& platform = {})
{
    using Ops::Transformer::AnyValue;
    std::vector<gert::TilingContextPara::TensorDescription> inputs{
        MakeTensor({rows, d}, type),
        MakeTensor({rows, 4, d}, type),
        MakeTensor({rows, 4, 1}, ge::DT_FLOAT),
        MakeTensor({24, 4 * d}, ge::DT_FLOAT),
        MakeTensor({3}, ge::DT_FLOAT),
        MakeTensor({24}, ge::DT_FLOAT),
        MakeTensor({d}, weightType),
        MakeTensor({rows, 4, 4}, ge::DT_FLOAT),
        MakeTensor({}, ge::DT_FLOAT),
        MakeTensor({d}, weightType),
        MakeTensor(mid ? std::vector<int64_t>{4 * d} : std::vector<int64_t>{}, weightType)};
    std::vector<gert::TilingContextPara::TensorDescription> outputs{MakeTensor({rows, 4, d}, type),
                                                                    MakeTensor({rows, 4, 1}, ge::DT_FLOAT),
                                                                    MakeTensor({rows, 4, 4}, ge::DT_FLOAT),
                                                                    MakeTensor({0}, ge::DT_FLOAT),
                                                                    MakeTensor({rows, d}, type),
                                                                    MakeTensor({0}, ge::DT_FLOAT8_E4M3FN),
                                                                    MakeTensor({0}, ge::DT_FLOAT8_E8M0)};
    if (outputMode == 1) {
        outputs[4] = MakeTensor({0}, type);
        outputs[5] = MakeTensor({rows, d}, ge::DT_FLOAT8_E4M3FN);
        outputs[6] = MakeTensor({rows, (d + 63) / 64, 2}, ge::DT_FLOAT8_E8M0);
    } else if (outputMode == 2) {
        outputs[4] = MakeTensor({rows, d}, type);
        outputs[5] = MakeTensor({rows, d}, ge::DT_FLOAT8_E4M3FN);
        outputs[6] = MakeTensor({rows, (d + 63) / 64, 2}, ge::DT_FLOAT8_E8M0);
    }
    std::vector<gert::TilingContextPara::OpAttr> attrs{
        {"rms_norm_eps", AnyValue::CreateFrom<float>(1e-6f)},
        {"hc_norm_eps", AnyValue::CreateFrom<float>(1e-6f)},
        {"hc_pre_eps", AnyValue::CreateFrom<float>(1e-6f)},
        {"op_impl_mode", AnyValue::CreateFrom<int64_t>(mode)},
        {"hc_mult", AnyValue::CreateFrom<int64_t>(4)},
        {"hc_post_scale", AnyValue::CreateFrom<float>(2.0f)},
        {"sinkhorn_eps", AnyValue::CreateFrom<float>(sinkhornEps)},
        {"num_sinkhorn_iters", AnyValue::CreateFrom<int64_t>(sinkhornIters)},
        {"rms_norm_scale", AnyValue::CreateFrom<float>(1.0f)},
        {"output_mode", AnyValue::CreateFrom<int64_t>(outputMode)}};
    const std::string soc =
        std::string(R"({"hardware_info":{"UB_SIZE":)") + std::to_string(platform.ubBytes) +
        R"(,"L1_SIZE":524288,"L0A_SIZE":65536,"L0B_SIZE":65536,"L0C_SIZE":)" + std::to_string(platform.l0CBytes) +
        R"(,"L2_SIZE":33554432,"CORE_NUM":)" + std::to_string(platform.aicCount) + R"(,"cube_core_cnt":)" +
        std::to_string(platform.aicCount) + R"(,"vector_core_cnt":)" + std::to_string(2U * platform.aicCount) +
        R"(,"socVersion":"Ascend950","load3d_constraints":"1","Intrinsic_data_move_l12ub":true,"Intrinsic_data_move_l0c2ub":true,"Intrinsic_data_move_out2l1_nd2nz":false}})";
    static optiling::MegaMhcCompileInfo compileInfo;
    return {"MegaMhc",         inputs,           outputs, attrs, &compileInfo, "Ascend950",
            platform.aicCount, platform.ubBytes, 4096,    soc};
}
} // namespace

TEST(MegaMhcTiling, StreamingTopologyIsSharedAcrossTokenCounts)
{
    for (const int64_t sinkhornIters : {0, 20}) {
        for (int64_t rows : {256, 8192}) {
            auto context = MakeContext(rows, 5120, false, 0, ge::DT_BF16, 0, sinkhornIters);
            context.inputTensorDesc_[9] = MakeTensor({}, ge::DT_FLOAT);
            context.inputTensorDesc_[8] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
            context.outputTensorDesc_[3] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(context, info));
            auto data = ReadTilingData(info);
            EXPECT_EQ(info.blockNum, 32U);
            EXPECT_EQ(data.get_activeAiv(), 64U);
            EXPECT_EQ(data.get_kGrid(), 8U);
            EXPECT_EQ(data.get_nzM(), 32U);
            EXPECT_EQ(data.get_nzN(), 24U);
            EXPECT_EQ(data.get_hiddenTile(), 128U);
            EXPECT_EQ(data.get_l1K(), 512U);
            EXPECT_EQ(data.get_dTile(), 1280U);
            EXPECT_EQ(data.get_coefficientStages(), rows == 256 ? 2U : 8U);
            EXPECT_EQ(data.get_rowsPerWave(), 4U * data.get_coefficientStages() * 32U);
        }
    }
}

TEST(MegaMhcTiling, ExecutorsCoverGeneralShapes)
{
    for (int64_t d : {16, 48, 128, 144, 2576, 5120, 7168, 16384}) {
        for (int64_t rows : {1, 33, 256, 1025, 8192}) {
            for (auto type : {ge::DT_FLOAT16, ge::DT_BF16}) {
                TilingInfo info;
                auto context = MakeContext(rows, d, false, 0, type, 0, 20);
                context.inputTensorDesc_[9] = MakeTensor({}, ge::DT_FLOAT);
                context.inputTensorDesc_[8] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                context.outputTensorDesc_[3] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                ASSERT_TRUE(ExecuteTiling(context, info));
                auto data = ReadTilingData(info);
                EXPECT_LE(data.get_l1PeakBytes(), 512U * 1024U);
                EXPECT_EQ((data.get_dTileCount() - 1U) * data.get_dTile() + data.get_dTileTail(), d);
                EXPECT_EQ(data.get_dTile() % 16U, 0U);
                ASSERT_GT(data.get_kGrid(), 0U);
                if (type == ge::DT_BF16) {
                    // Small batches may split K across all available AICs; larger batches keep the legacy limit.
                    const uint32_t kGridLimit = rows <= 16 ? 32U : 8U;
                    EXPECT_LE(data.get_kGrid(), std::min<uint32_t>(kGridLimit, (d + 127U) / 128U));
                    EXPECT_EQ(32U % data.get_kGrid(), 0U);
                    EXPECT_GT(data.get_coefficientStages(), 0U);
                    EXPECT_LE(data.get_coefficientStages(), 8U);
                    const uint64_t mmElements = ((rows + 63U) / 64U * 64U) * 24U;
                    EXPECT_GE(data.get_partialRmsOffset(), uint64_t(data.get_kGrid()) * mmElements * sizeof(float));
                    EXPECT_GE(data.get_partialRms1Offset(),
                              data.get_partialRmsOffset() + uint64_t(data.get_kGrid()) * rows * sizeof(float));
                    EXPECT_GE(data.get_projectionWeightOffset(),
                              data.get_partialRms1Offset() + uint64_t(data.get_kGrid()) * rows * sizeof(float));
                    EXPECT_EQ(data.get_normalizedInputOffset(), data.get_projectionWeightOffset());
                } else {
                    const uint64_t mmBytes =
                        uint64_t(data.get_partialGroupCount()) * rows * data.get_nzN() * sizeof(float);
                    EXPECT_GE(data.get_partialRmsOffset(), data.get_partialMmOffset() + mmBytes);
                    EXPECT_GE(data.get_stageOffset(),
                              data.get_partialRmsOffset() + uint64_t(data.get_kGrid()) * rows * sizeof(float));
                    EXPECT_GT(data.get_l0ASlotElements(), 0U);
                    EXPECT_GT(data.get_fullL0LoadKStep(), 0U);
                }
            }
        }
    }
}

TEST(MegaMhcTiling, AdaptiveGeometryAndBufferLifetimes)
{
    for (const int64_t rows : {1, 32, 96, 128, 256, 1025, 8192}) {
        auto context = MakeContext(rows, 5120, false, 0, ge::DT_BF16, 0, 20);
        context.inputTensorDesc_[9] = MakeTensor({}, ge::DT_FLOAT);
        context.inputTensorDesc_[8] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
        context.outputTensorDesc_[3] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(context, info));
        auto data = ReadTilingData(info);
        EXPECT_EQ(data.get_mainBlockM(), rows == 32 ? 16U : 32U);
        EXPECT_EQ(data.get_epilogueBlockM(), rows <= 96 ? 8U : 16U);
        EXPECT_EQ(data.get_projectionRows() * 2U, data.get_mainBlockM());
        EXPECT_EQ(data.get_compactPartials(), 2U);
        EXPECT_GE(data.get_weightStages(), 1U);
        EXPECT_LE(data.get_weightStages(), 3U);
        EXPECT_GE(data.get_l1ActivationOffset(), 256U * 1024U);
        EXPECT_EQ(data.get_l1WeightOffset(), data.get_l1ActivationOffset() + data.get_mainBlockM() * 2048U);
        EXPECT_EQ(data.get_l1PeakBytes(), data.get_l1WeightOffset() + data.get_weightStages() * 65536U);
        EXPECT_LT(data.get_mainUbBytes(), 192U * 1024U);
    }
}

TEST(MegaMhcTiling, NonTargetFeaturesUseOriginalSchedule)
{
    for (const int64_t sinkhornIters : {0, 20}) {
        for (uint32_t scenario = 0; scenario < 4U; ++scenario) {
            auto context = MakeContext(32, 5120, scenario == 2U, 0, scenario == 0U ? ge::DT_FLOAT16 : ge::DT_BF16, 0,
                                       sinkhornIters);
            if (scenario != 1U) {
                context.inputTensorDesc_[9] = MakeTensor({}, ge::DT_FLOAT);
            }
            if (scenario != 3U) {
                context.inputTensorDesc_[8] = MakeTensor({32, 4, 1}, ge::DT_FLOAT);
                context.outputTensorDesc_[3] = MakeTensor({32, 4, 1}, ge::DT_FLOAT);
            }
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(context, info));
            auto data = ReadTilingData(info);
            EXPECT_GT(data.get_l0ASlotElements(), 0U);
            EXPECT_GT(data.get_fullL0LoadKStep(), 0U);
            EXPECT_EQ(data.get_compactPartials(), 0U);
        }
    }
}

TEST(MegaMhcTiling, StreamingSharesTemplateKeyAcrossProjectionPrecision)
{
    for (const int64_t sinkhornIters : {0, 20}) {
        for (const int64_t rows : {256, 4096, 8192}) {
            for (const int64_t outputMode : {0, 1}) {
                TilingInfo fp32, hf32;
                auto context = MakeContext(rows, 5120, false, 0, ge::DT_BF16, outputMode, sinkhornIters);
                context.inputTensorDesc_[9] = MakeTensor({}, ge::DT_FLOAT);
                context.inputTensorDesc_[8] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                context.outputTensorDesc_[3] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                ASSERT_TRUE(ExecuteTiling(context, fp32));
                context.attrs_[3] = {"op_impl_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)};
                ASSERT_TRUE(ExecuteTiling(context, hf32));
                EXPECT_EQ(fp32.tilingKey, GET_TPL_TILING_KEY(uint64_t(MEGA_MHC_STREAMING), false, false, true, true));
                EXPECT_EQ(hf32.tilingKey, GET_TPL_TILING_KEY(uint64_t(MEGA_MHC_STREAMING), false, false, true, true));
                EXPECT_EQ(fp32.tilingKey, hf32.tilingKey);
                const auto a = ReadTilingData(fp32), b = ReadTilingData(hf32);
                EXPECT_EQ(a.get_compactPartials(), 2U);
                EXPECT_EQ(b.get_compactPartials(), 2U);
                EXPECT_EQ(a.get_numSinkhornIters(), sinkhornIters);
                EXPECT_EQ(b.get_numSinkhornIters(), sinkhornIters);
                EXPECT_EQ(a.get_projectionMode(), 0U);
                EXPECT_EQ(b.get_projectionMode(), 1U);
                EXPECT_EQ(a.get_kGrid(), b.get_kGrid());
                EXPECT_EQ(a.get_rowsPerWave(), b.get_rowsPerWave());
            }
        }
    }
}

TEST(MegaMhcTiling, AbsentPremixSelectsOptimizedOrMkBsTemplates)
{
    for (const int64_t sinkhornIters : {0, 20}) {
        for (const int64_t rows : {256, 4096}) {
            for (const int64_t mode : {0, 1}) {
                auto context = MakeContext(rows, 5120, false, mode, ge::DT_BF16, 0, sinkhornIters);
                context.inputTensorDesc_[9] = MakeTensor({}, ge::DT_FLOAT);
                TilingInfo info;
                ASSERT_TRUE(ExecuteTiling(context, info));
                const auto data = ReadTilingData(info);
                if (mode == 1) {
                    EXPECT_EQ(info.tilingKey,
                              GET_TPL_TILING_KEY(uint64_t(MEGA_MHC_HF32_FUSED256), false, true, false, false));
                    EXPECT_EQ(info.blockNum, 32U);
                } else {
                    const bool staticDouble =
                        data.get_wavePipeline() != 0U && data.get_waveProducerResidualSlots() == 2U &&
                        data.get_projectionTransport() == static_cast<uint32_t>(MegaMhc::ProjectionTransport::UbToL1) &&
                        data.get_waveEpilogueRows() != 0U;
                    const bool compactWave = (data.get_mWaveCount() <= 2U && data.get_waveEpilogueInplace() == 0U &&
                                              data.get_waveEpilogueRows() != 0U) ||
                                             data.get_waveProducerResidualSlots() == 1U;
                    const uint64_t schedule = data.get_wavePipeline() != 0U &&
                                                      data.get_projectionTransport() ==
                                                          static_cast<uint32_t>(MegaMhc::ProjectionTransport::UbToL1) &&
                                                      compactWave ?
                                                  MEGA_MHC_FP32_WAVE :
                                                  MEGA_MHC_SPLIT_M_K;
                    EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(schedule, false, false, true, staticDouble));
                    EXPECT_GT(data.get_l0ASlotElements(), 0U);
                    EXPECT_GT(data.get_fullL0LoadKStep(), 0U);
                }
            }
        }
    }
}

TEST(MegaMhcTiling, ResidentExternalMixCoexistsWithStreaming)
{
    for (const int64_t rows : {256, 4096}) {
        for (const int64_t mode : {0, 1}) {
            for (const int64_t outputMode : {0, 1}) {
                for (const auto type : {ge::DT_FLOAT16, ge::DT_BF16}) {
                    auto context = MakeContext(rows, 5120, false, mode, type, outputMode, 20);
                    context.inputTensorDesc_[9] = MakeTensor({}, ge::DT_FLOAT);
                    context.inputTensorDesc_[8] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                    context.outputTensorDesc_[3] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                    TilingInfo info;
                    ASSERT_TRUE(ExecuteTiling(context, info));
                    const auto data = ReadTilingData(info);
                    const bool streaming = type == ge::DT_BF16;
                    const uint64_t schedule = streaming ?
                                                  MEGA_MHC_STREAMING :
                                                  (mode == 1 && rows >= 1536 ? MEGA_MHC_SPLIT_BS : MEGA_MHC_SPLIT_M_K);
                    EXPECT_EQ(info.tilingKey,
                              GET_TPL_TILING_KEY(schedule, false, !streaming && mode == 1, true, streaming));
                    EXPECT_EQ(data.get_rowTileMode(), streaming ? 1U : 0U);
                    EXPECT_EQ(data.get_outputMode(), outputMode);
                    EXPECT_EQ(data.get_numSinkhornIters(), 20U);
                    if (streaming) {
                        EXPECT_GT(data.get_mainBlockM(), 0U);
                        EXPECT_EQ(data.get_compactPartials(), 2U);
                    } else {
                        EXPECT_EQ(data.get_mainBlockM(), 0U);
                        EXPECT_GT(data.get_l0ASlotElements(), 0U);
                        EXPECT_EQ(data.get_rms1InputOffset(), 0U);
                    }
                }
            }
        }
    }
}

TEST(MegaMhcTiling, ResidentWaveKeepsFullSinkhornBatchesAfterProjection)
{
    constexpr int64_t d = 6144;
    constexpr uint32_t tokensPerRegister = kFp32VectorElements / kHeadCount;
    for (const auto platform : {TestPlatform{32U, 248U * 1024U}, TestPlatform{32U, 384U * 1024U}}) {
        for (const int64_t rows : {4096, 8192}) {
            for (const int64_t outputMode : {0, 1}) {
                for (const int64_t sinkhornIters : {0, 20}) {
                    SCOPED_TRACE(::testing::Message() << rows << ":" << outputMode << ":" << sinkhornIters << ":"
                                                      << platform.aicCount << ":" << platform.ubBytes);
                    auto context = MakeContext(rows, d, false, 0, ge::DT_FLOAT16, outputMode, sinkhornIters, 1.0e-6f,
                                               ge::DT_FLOAT, platform);
                    context.inputTensorDesc_[9] = MakeTensor({}, ge::DT_FLOAT);
                    context.inputTensorDesc_[8] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                    context.outputTensorDesc_[3] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                    TilingInfo info;
                    ASSERT_TRUE(ExecuteTiling(context, info));
                    const auto data = ReadTilingData(info);
                    EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(MEGA_MHC_SPLIT_M_K, false, false, true));
                    EXPECT_EQ(data.get_wavePipeline(), 1U);
                    EXPECT_GT(data.get_mWaveCount(), 1U);
                    EXPECT_EQ(data.get_waveEpilogueRows(), 0U);
                    EXPECT_GE(data.get_reduceRows(), tokensPerRegister);
                    EXPECT_LE(data.get_mainUbBytes(), platform.ubBytes);
                }
            }
        }
    }
}

TEST(MegaMhcTiling, ResidentExternalMixSupportsGeneralTailDimensions)
{
    using namespace optiling::mega_mhc::producer_resident_external_mix;
    for (const uint32_t cores : {28U, 32U}) {
        for (const uint64_t ubBytes : {248ULL * 1024U, 384ULL * 1024U}) {
            for (const int64_t d : {16, 48, 128, 144, 2576, 5120, 6144, 7168, 7872, 8192, 12224, 16384}) {
                for (const int64_t rows : {1, 65, 4096}) {
                    for (const int64_t mode : {0, 1}) {
                        for (const int64_t outputMode : {0, 1}) {
                            SCOPED_TRACE(::testing::Message() << cores << ":" << ubBytes << ":" << d << ":" << rows
                                                              << ":" << mode << ":" << outputMode);
                            auto context = MakeContext(rows, d, false, mode, ge::DT_FLOAT16, outputMode, 20, 1.0e-6f,
                                                       ge::DT_FLOAT, {cores, ubBytes});
                            context.inputTensorDesc_[9] = MakeTensor({}, ge::DT_FLOAT);
                            context.inputTensorDesc_[8] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                            context.outputTensorDesc_[3] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                            TilingInfo info;
                            ASSERT_TRUE(ExecuteTiling(context, info));
                            const auto data = ReadTilingData(info);
                            const auto sizes = CalcResidentUbSizes(d, 4U * d);
                            const bool singleRow = rows <= data.get_activeAiv() && data.get_wavePipeline() == 0U;
                            const bool tiled = data.get_rowTileMode() != 0U;
                            const uint64_t scratch =
                                CalcQuantOutputUbSize(data.get_dTile(), data.get_dTileTail(), outputMode == 1);
                            const uint64_t producer = (tiled     ? CalcRowTileProducerUbSize(data.get_dTile()) :
                                                       singleRow ? sizes.single :
                                                                   sizes.staged) +
                                                      scratch;
                            const uint64_t schedule =
                                !tiled && mode == 1 && rows >= 1536 ? MEGA_MHC_SPLIT_BS : MEGA_MHC_SPLIT_M_K;
                            EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(schedule, false, mode == 1, true));
                            EXPECT_LE(data.get_mainUbBytes(), ubBytes);
                            EXPECT_GE(data.get_mainUbBytes(), producer);
                            EXPECT_LE(info.blockNum, cores);
                            EXPECT_EQ(data.get_epiloguePrefetch(), 0U);
                            EXPECT_GT(data.get_dTileCount(), 0U);
                            EXPECT_EQ((data.get_dTileCount() - 1U) * data.get_dTile() + data.get_dTileTail(), d);
                            EXPECT_TRUE(VerifyResidentUb(d, 4U * d, ubBytes, producer, 0U, 0U, 0U, false, scratch,
                                                         singleRow, tiled ? data.get_dTile() : 0U));
                        }
                    }
                }
            }
        }
    }
}

TEST(MegaMhcTiling, ResidentQuantScratchSelectsItsOwnTileLayout)
{
    for (const auto platform : {TestPlatform{32U, 248U * 1024U}, TestPlatform{28U, 384U * 1024U}}) {
        const int64_t d = platform.ubBytes == 248U * 1024U ? 7872 : 12224;
        for (const int64_t mode : {0, 1}) {
            for (const int64_t outputMode : {0, 1}) {
                auto context = MakeContext(4096, d, false, mode, ge::DT_FLOAT16, outputMode, 20, 1.0e-6f,
                                           ge::DT_FLOAT16, platform);
                context.inputTensorDesc_[9] = MakeTensor({}, ge::DT_FLOAT);
                context.inputTensorDesc_[8] = MakeTensor({4096, 4, 1}, ge::DT_FLOAT);
                context.outputTensorDesc_[3] = MakeTensor({4096, 4, 1}, ge::DT_FLOAT);
                TilingInfo info;
                ASSERT_TRUE(ExecuteTiling(context, info));
                const auto data = ReadTilingData(info);
                EXPECT_EQ(data.get_rowTileMode(), outputMode == 1 ? 1U : 0U);
                EXPECT_EQ(data.get_dTileCount(), 1U);
                EXPECT_EQ(data.get_dTile(), d);
                EXPECT_EQ(data.get_epiloguePrefetch(), 0U);
                EXPECT_LE(data.get_mainUbBytes(), platform.ubBytes);
            }
        }
    }
}

TEST(MegaMhcTiling, ResidentSingleRowOwnsItsUbAndDoesNotRequireGenericEpilogue)
{
    using namespace optiling::mega_mhc::producer_resident_external_mix;
    constexpr uint32_t d = 16384U;
    constexpr uint64_t ubBytes = 248U * 1024U;
    EXPECT_GT(CalcProducerUbSize(d, false), ubBytes);
    EXPECT_GT(CalcEpilogueUbSize(d, 1U, 32U, 1U, 1U, false, true), ubBytes);
    for (const int64_t rows : {1, 3, 32}) {
        for (const int64_t mode : {0, 1}) {
            for (const int64_t outputMode : {0, 1}) {
                auto context = MakeContext(rows, d, false, mode, ge::DT_FLOAT16, outputMode, 20);
                context.inputTensorDesc_[9] = MakeTensor({}, ge::DT_FLOAT);
                context.inputTensorDesc_[8] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                context.outputTensorDesc_[3] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                TilingInfo info;
                ASSERT_TRUE(ExecuteTiling(context, info));
                const auto data = ReadTilingData(info);
                EXPECT_EQ(data.get_rowTileMode(), 0U);
                EXPECT_EQ(data.get_dTile(), d);
                EXPECT_EQ(data.get_dTileCount(), 1U);
                EXPECT_EQ(data.get_epiloguePrefetch(), 0U);
                EXPECT_LE(data.get_mainUbBytes(), ubBytes);
                EXPECT_LE(CalcResidentUbSizes(d, 4U * d).single + CalcQuantOutputUbSize(d, d, outputMode == 1),
                          data.get_mainUbBytes());
                EXPECT_EQ(data.get_rms1InputOffset(), 0U);
            }
        }
    }
}

TEST(MegaMhcTiling, ResidentRowPlannerCoversEverySupportedDWithoutGenericFallback)
{
    using namespace optiling::mega_mhc::producer_resident_external_mix;
    for (const uint64_t ubBytes : {248ULL * 1024U, 384ULL * 1024U}) {
        for (uint32_t d = 16U; d <= 16384U; d += 16U) {
            for (const bool quant : {false, true}) {
                for (const bool singleRow : {false, true}) {
                    const auto plan = CalcResidentRowTiling(d, ubBytes, quant, singleRow);
                    ASSERT_GT(plan.count, 0U) << d << ":" << ubBytes;
                    EXPECT_GT(plan.tail, 0U);
                    EXPECT_LE(plan.tail, plan.tile);
                    EXPECT_EQ((plan.count - 1U) * plan.tile + plan.tail, d);
                    EXPECT_EQ(plan.tile % 16U, 0U);
                    if (plan.count > 1U) {
                        EXPECT_EQ(plan.tile % kRowTileAlignmentElements, 0U);
                    }
                    const auto sizes = CalcResidentUbSizes(d, 4U * d);
                    const uint64_t bytes = (plan.enabled != 0U ? CalcRowTileProducerUbSize(plan.tile) :
                                            singleRow          ? sizes.single :
                                                                 sizes.staged) +
                                           CalcQuantOutputUbSize(plan.tile, plan.tail, quant);
                    EXPECT_LE(bytes, ubBytes);
                    const uint64_t fullRow =
                        (singleRow ? sizes.single : sizes.staged) + CalcQuantOutputUbSize(d, d, quant);
                    EXPECT_EQ(plan.enabled, fullRow <= ubBytes ? 0U : 1U);
                }
            }
        }
    }
}

TEST(MegaMhcTiling, ResidentEpilogueBudgetsOnlyItsLiveBuffers)
{
    using namespace optiling::mega_mhc::producer_resident_external_mix;
    for (const uint32_t groups : {1U, 4U}) {
        for (const uint32_t rows : {1U, 8U, 48U}) {
            const uint64_t residentBytes = CalcResidentEpilogueUbSize(groups, 32U, rows, 8U);
            // The generic layout additionally owns x2/HIn/y/gamma and an RMS scalar buffer.
            const uint64_t expectedSaved = CalcUbAllocSize(4U * 5120U * sizeof(uint16_t)) +
                                           2U * CalcUbAllocSize(5120U * sizeof(uint16_t)) +
                                           CalcUbAllocSize(5120U * sizeof(float)) + kUbAlignmentBytes;
            EXPECT_EQ(CalcEpilogueUbSize(5120U, groups, 32U, rows, 8U) - residentBytes, expectedSaved);
            const uint32_t fit = FitResidentReductionRows(rows, groups, 32U, 8U, residentBytes);
            EXPECT_EQ(fit, rows);
        }
    }
}

TEST(MegaMhcTiling, NonResidentFeaturesPreserveTemplateGuards)
{
    for (const int64_t d : {48, 2576, 7168}) {
        for (uint32_t scenario = 0U; scenario < 3U; ++scenario) {
            auto context = MakeContext(65, d, scenario == 2U, 0);
            if (scenario != 1U) {
                context.inputTensorDesc_[9] = MakeTensor({}, ge::DT_FLOAT);
            }
            if (scenario != 0U) {
                context.inputTensorDesc_[8] = MakeTensor({65, 4, 1}, ge::DT_FLOAT);
                context.outputTensorDesc_[3] = MakeTensor({65, 4, 1}, ge::DT_FLOAT);
            }
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(context, info));
            const auto data = ReadTilingData(info);
            const bool staticDouble =
                data.get_wavePipeline() != 0U && data.get_waveProducerResidualSlots() == 2U &&
                data.get_projectionTransport() == static_cast<uint32_t>(MegaMhc::ProjectionTransport::UbToL1) &&
                data.get_waveEpilogueRows() != 0U;
            const bool compactWave = (data.get_mWaveCount() <= 2U && data.get_waveEpilogueInplace() == 0U &&
                                      data.get_waveEpilogueRows() != 0U) ||
                                     data.get_waveProducerResidualSlots() == 1U;
            const uint64_t expectedMode =
                scenario != 2U && data.get_wavePipeline() != 0U &&
                        data.get_projectionTransport() == static_cast<uint32_t>(MegaMhc::ProjectionTransport::UbToL1) &&
                        compactWave ?
                    MEGA_MHC_FP32_WAVE :
                    MEGA_MHC_SPLIT_M_K;
            EXPECT_EQ(info.tilingKey,
                      GET_TPL_TILING_KEY(expectedMode, scenario == 2U, false, scenario != 1U, staticDouble));
        }
    }
}

TEST(MegaMhcTiling, RmsWeightsMatchActivationOrUseFloat)
{
    for (const auto type : {ge::DT_FLOAT16, ge::DT_BF16}) {
        for (const auto weightType : {type, ge::DT_FLOAT}) {
            for (bool mid : {false, true}) {
                for (int64_t mode : {0, 1}) {
                    for (int64_t outputMode : {0, 1}) {
                        auto context = MakeContext(1536, 256, mid, mode, type, outputMode, 20, 1.0e-6f, weightType);
                        TilingInfo info;
                        EXPECT_TRUE(ExecuteTiling(context, info));
                        context.inputTensorDesc_[9] = MakeTensor({}, weightType);
                        EXPECT_TRUE(ExecuteTiling(context, info));
                    }
                }
            }
        }
    }
}

TEST(MegaMhcTiling, RejectCrossActivationAndMismatchedRmsWeightTypes)
{
    for (const auto type : {ge::DT_FLOAT16, ge::DT_BF16}) {
        const auto otherType = type == ge::DT_FLOAT16 ? ge::DT_BF16 : ge::DT_FLOAT16;
        ExecuteTestCase(MakeContext(16, 256, true, 1, type, 0, 20, 1.0e-6f, otherType), ge::GRAPH_FAILED);
        ExecuteTestCase(MakeContext(16, 256, true, 1, type, 0, 20, 1.0e-6f, ge::DT_INT16), ge::GRAPH_FAILED);
        for (const auto weightType : {type, ge::DT_FLOAT}) {
            for (size_t index : {9U, 10U}) {
                auto context = MakeContext(16, 256, true, 1, type, 0, 20, 1.0e-6f, weightType);
                context.inputTensorDesc_[index] = MakeTensor({index == 9U ? 256 : 1024}, otherType);
                ExecuteTestCase(context, ge::GRAPH_FAILED);
            }
        }
    }
}

TEST(MegaMhcTiling, SerializedDataWorkspaceAndDispatch)
{
    for (const int64_t rows : {1, 256, 1024, 1536, 3072, 4096}) {
        for (bool mid : {false, true}) {
            for (int64_t mode : {0, 1}) {
                SCOPED_TRACE(::testing::Message() << rows << ":" << mid << ":" << mode);
                TilingInfo info;
                ASSERT_TRUE(ExecuteTiling(MakeContext(rows, 2560, mid, mode), info));
                ASSERT_EQ(info.tilingDataSize, optiling::MegaMhcTilingData().GetDataSize());
                uint32_t prefix[3]{};
                ASSERT_EQ(memcpy_s(prefix, sizeof(prefix), info.tilingData.get(), sizeof(prefix)), EOK);
                EXPECT_EQ(prefix[0], rows);
                EXPECT_EQ(prefix[1], 2560U);
                EXPECT_EQ(prefix[2], 10240U);
                ASSERT_EQ(info.workspaceSizes.size(), 1U);
                EXPECT_GT(info.workspaceSizes[0], 0);
                EXPECT_GT(info.blockNum, 0U);
                EXPECT_LE(info.blockNum, 32U);
                TilingInfo repeat;
                ASSERT_TRUE(ExecuteTiling(MakeContext(rows, 2560, mid, mode), repeat));
                EXPECT_EQ(info.tilingKey, repeat.tilingKey);
                ASSERT_EQ(info.tilingDataSize, repeat.tilingDataSize);
                EXPECT_EQ(std::memcmp(info.tilingData.get(), repeat.tilingData.get(), info.tilingDataSize), 0);
            }
        }
    }
}

TEST(MegaMhcTiling, Bf16DimensionTails)
{
    for (int64_t d : {16, 2576, 7168, 16368, 16384}) {
        TilingInfo info;
        EXPECT_TRUE(ExecuteTiling(MakeContext(33, d, true, 1, ge::DT_BF16), info));
    }
}

TEST(MegaMhcTiling, SinkhornAttributesAreSerializedAndValidated)
{
    for (int64_t iterations : {int64_t{0}, int64_t{20}}) {
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(MakeContext(33, 2560, false, 1, ge::DT_BF16, 0, iterations, 1.0e-5f), info));
        // The two new fields follow T/D/K and the four existing FP32 attributes.
        float epsilon = 0.0f;
        uint32_t count = 0U;
        ASSERT_EQ(memcpy_s(&epsilon, sizeof(epsilon), info.tilingData.get() + 7U * sizeof(uint32_t), sizeof(epsilon)),
                  EOK);
        ASSERT_EQ(memcpy_s(&count, sizeof(count), info.tilingData.get() + 8U * sizeof(uint32_t), sizeof(count)), EOK);
        EXPECT_FLOAT_EQ(epsilon, 1.0e-5f);
        EXPECT_EQ(count, iterations);
        EXPECT_EQ(info.tilingDataSize % sizeof(uint64_t), 0U);
    }
    for (int64_t iterations : {-1, 1, 19, 21}) {
        ExecuteTestCase(MakeContext(16, 2560, false, 0, ge::DT_FLOAT16, 0, iterations), ge::GRAPH_FAILED);
    }
    ExecuteTestCase(MakeContext(16, 2560, false, 0, ge::DT_FLOAT16, 0, 20, 0.0f), ge::GRAPH_FAILED);
}

TEST(MegaMhcTiling, RejectInvalidContract)
{
    for (int64_t d : {0, 15, 16385}) {
        ExecuteTestCase(MakeContext(16, d, false, 0), ge::GRAPH_FAILED);
    }
    ExecuteTestCase(MakeContext(0, 2560, false, 0), ge::GRAPH_FAILED);
    // op_impl_mode=2 requires BF16 activations (FP16 is rejected), and mode=3 is invalid.
    ExecuteTestCase(MakeContext(16, 2560, false, 2, ge::DT_FLOAT16), ge::GRAPH_FAILED);
    ExecuteTestCase(MakeContext(16, 2560, false, 3, ge::DT_BF16), ge::GRAPH_FAILED);
    auto invalidGamma = MakeContext(16, 2560, false, 0);
    invalidGamma.inputTensorDesc_[9] = MakeTensor({2576}, ge::DT_FLOAT);
    ExecuteTestCase(invalidGamma, ge::GRAPH_FAILED);
    auto invalidMix = MakeContext(16, 2560, false, 0);
    invalidMix.inputTensorDesc_[8] = MakeTensor({16, 4, 2}, ge::DT_FLOAT);
    ExecuteTestCase(invalidMix, ge::GRAPH_FAILED);
    auto epsilon = MakeContext(16, 2560, false, 0);
    epsilon.attrs_[0] = {"rms_norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(0.0f)};
    ExecuteTestCase(epsilon, ge::GRAPH_FAILED);
}

TEST(MegaMhcTiling, RejectReservedAndInvalidOutputModes)
{
    for (int64_t outputMode : {-1, 3}) {
        ExecuteTestCase(MakeContext(16, 32, false, 0, ge::DT_FLOAT16, outputMode), ge::GRAPH_FAILED);
    }
}

TEST(MegaMhcTiling, OptionalRms0PreservesGeometryAndSelectsBypass)
{
    for (const int64_t rows : {1, 33, 512, 1024, 1536, 3072}) {
        for (const int64_t d : {16, 2560, 8192, 16384}) {
            for (auto type : {ge::DT_FLOAT16, ge::DT_BF16}) {
                for (bool mid : {false, true}) {
                    for (int64_t mode : {0, 1}) {
                        SCOPED_TRACE(::testing::Message()
                                     << rows << ":" << d << ":" << type << ":" << mid << ":" << mode);
                        auto withRms0 = MakeContext(rows, d, mid, mode, type);
                        auto withoutRms0 = MakeContext(rows, d, mid, mode, type);
                        withoutRms0.inputTensorDesc_[9] = MakeTensor({}, ge::DT_FLOAT);
                        TilingInfo enabled, skipped;
                        ASSERT_TRUE(ExecuteTiling(withRms0, enabled));
                        ASSERT_TRUE(ExecuteTiling(withoutRms0, skipped));
                        const bool fusedRuntimeRms0 =
                            type == ge::DT_BF16 && mode == 1 &&
                            MegaMhc::Fused256Policy::CompiledWidths::Contains(static_cast<uint32_t>(d)) && rows > 128;
                        if (fusedRuntimeRms0) {
                            EXPECT_EQ(enabled.tilingKey, skipped.tilingKey);
                            EXPECT_EQ(enabled.blockNum, skipped.blockNum);
                            EXPECT_EQ(enabled.workspaceSizes, skipped.workspaceSizes);
                        } else {
                            EXPECT_NE(enabled.tilingKey, skipped.tilingKey);
                            ASSERT_EQ(enabled.workspaceSizes.size(), 1U);
                            ASSERT_EQ(skipped.workspaceSizes.size(), 1U);
                            EXPECT_GT(enabled.workspaceSizes[0], 0U);
                            EXPECT_GT(skipped.workspaceSizes[0], 0U);
                            const auto a = ReadTilingData(enabled), b = ReadTilingData(skipped);
                            EXPECT_EQ(a.get_d(), b.get_d());
                            EXPECT_EQ(a.get_totalRows(), b.get_totalRows());
                        }
                    }
                }
            }
        }
    }
}

TEST(MegaMhcTiling, MissingOutputModeUsesUnquantizedDefault)
{
    for (const int64_t outputMode : {-1, 3}) {
        ExecuteTestCase(MakeContext(16, 2560, false, 0, ge::DT_FLOAT16, outputMode), ge::GRAPH_FAILED);
    }
    auto omitted = MakeContext(16, 2560, false, 0);
    omitted.attrs_.pop_back();
    TilingInfo info;
    EXPECT_TRUE(ExecuteTiling(omitted, info));
}

TEST(MegaMhcTiling, DualOutputOnline3Bf16AndOfflinePackedFn)
{
    // 1. Dual output (output_mode=2) across FP32, HF32 (2BF16), and online 3BF16.
    for (const int64_t mode : {0, 1, 2}) {
        for (const bool mid : {false, true}) {
            for (const int64_t rows : {16, 64, 128, 256, 1024, 3072, 16384}) {
                for (const int64_t d : {2560, 5120, 7168}) {
                    SCOPED_TRACE(::testing::Message() << mode << ":" << mid << ":" << rows << ":" << d);
                    TilingInfo info;
                    ASSERT_TRUE(ExecuteTiling(MakeContext(rows, d, mid, mode, ge::DT_BF16, 2, 20), info));
                    const auto data = ReadTilingData(info);
                    EXPECT_EQ(data.get_outputMode(), 2U);
                    EXPECT_EQ(data.get_phiPrePacked(), 0U);
                    ASSERT_EQ(info.workspaceSizes.size(), 1U);
                    EXPECT_GT(info.workspaceSizes[0], 0U);
                }
            }
        }
    }

    // 2. General 3BF16 fallback (MEGA_MHC_3BF16_GEN) for non-compiled widths.
    for (const bool mid : {false, true}) {
        for (const int64_t outputMode : {0, 1, 2}) {
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(MakeContext(512, 256, mid, 2, ge::DT_BF16, outputMode, 20), info));
            const auto data = ReadTilingData(info);
            EXPECT_EQ(data.get_outputMode(), static_cast<uint32_t>(outputMode));
            EXPECT_GT(data.get_packedPhiOffset(), 0ULL);
        }
    }

    // 3. Offline pre-packed 3D BF16 fn ([2, 24, 4D] for mode=1, [3, 24, 4D] for mode=2).
    for (const int64_t mode : {1, 2}) {
        const int64_t parts = mode == 1 ? 2 : 3;
        for (const bool mid : {false, true}) {
            for (const int64_t outputMode : {0, 1, 2}) {
                for (const int64_t rows : {16, 128, 256, 3072, 32768}) {
                    for (const int64_t d : {2560, 5120, 7168}) {
                        SCOPED_TRACE(::testing::Message() << "packed:" << mode << ":" << mid << ":" << outputMode << ":"
                                                          << rows << ":" << d);
                        auto ctx = MakeContext(rows, d, mid, mode, ge::DT_BF16, outputMode, 20);
                        ctx.inputTensorDesc_[3] = MakeTensor({parts, 24, 4 * d}, ge::DT_BF16);
                        TilingInfo info;
                        ASSERT_TRUE(ExecuteTiling(ctx, info));
                        const auto data = ReadTilingData(info);
                        EXPECT_EQ(data.get_phiPrePacked(), 1U);
                        EXPECT_EQ(data.get_outputMode(), static_cast<uint32_t>(outputMode));
                    }
                }
            }
        }
    }

    // 4. Reject mismatched packed parts (3 parts for mode=1 or 2 parts for mode=2).
    auto badParts = MakeContext(256, 5120, false, 1, ge::DT_BF16, 0, 0);
    badParts.inputTensorDesc_[3] = MakeTensor({3, 24, 4 * 5120}, ge::DT_BF16);
    ExecuteTestCase(badParts, ge::GRAPH_FAILED);
}

TEST(MegaMhcTiling, ExternalMixPreservesDispatchAndLogicalDimensions)
{
    for (const int64_t rows : {1, 48, 96, 1536, 4096}) {
        for (const int64_t d : {128, 5120, 16384}) {
            for (auto type : {ge::DT_FLOAT16, ge::DT_BF16}) {
                for (bool mid : {false, true}) {
                    for (int64_t mode : {0, 1}) {
                        auto original = MakeContext(rows, d, mid, mode, type);
                        auto external = MakeContext(rows, d, mid, mode, type);
                        external.inputTensorDesc_[8] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                        external.outputTensorDesc_[3] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                        TilingInfo baseline, withMix;
                        ASSERT_TRUE(ExecuteTiling(original, baseline));
                        ASSERT_TRUE(ExecuteTiling(external, withMix));
                        ASSERT_EQ(baseline.tilingDataSize, withMix.tilingDataSize);
                        const bool specializedWithoutMix =
                            type == ge::DT_BF16 && ((mode == 1 && rows <= 255 && d == 5120) || (mode == 0));
                        if (!specializedWithoutMix) {
                            EXPECT_EQ(baseline.tilingKey, withMix.tilingKey);
                            EXPECT_EQ(baseline.workspaceSizes, withMix.workspaceSizes);
                        }
                        // Separate external coefficients may reduce the UB-sized epilogue batch or exit
                        // shifted-pre-incompatible fast paths. Leading logical T/D/K always match.
                        constexpr size_t logicalDimensionsBytes = 3U * sizeof(uint32_t);
                        EXPECT_EQ(
                            std::memcmp(baseline.tilingData.get(), withMix.tilingData.get(), logicalDimensionsBytes),
                            0);
                    }
                }
            }
        }
    }
}

TEST(MegaMhcTiling, RejectInvalidExternalMix)
{
    for (const auto dims : {std::vector<int64_t>{16, 4}, std::vector<int64_t>{15, 4, 1}, std::vector<int64_t>{16, 4, 2},
                            std::vector<int64_t>{0, 4, 1}}) {
        auto context = MakeContext(16, 2560, false, 0);
        context.inputTensorDesc_[8] = MakeTensor(dims, ge::DT_FLOAT);
        ExecuteTestCase(context, ge::GRAPH_FAILED);
    }
    auto context = MakeContext(16, 2560, false, 0);
    context.inputTensorDesc_[8] = MakeTensor({16, 4, 1}, ge::DT_FLOAT16);
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST(MegaMhcTiling, ExternalMixRequiresMatchingCurrentPreOutput)
{
    auto context = MakeContext(16, 2560, false, 0);
    context.inputTensorDesc_[8] = MakeTensor({16, 4, 1}, ge::DT_FLOAT);
    ExecuteTestCase(context, ge::GRAPH_FAILED);
    for (const auto dims :
         {std::vector<int64_t>{16, 4}, std::vector<int64_t>{15, 4, 1}, std::vector<int64_t>{16, 4, 2}}) {
        context.outputTensorDesc_[3] = MakeTensor(dims, ge::DT_FLOAT);
        ExecuteTestCase(context, ge::GRAPH_FAILED);
    }
    context.outputTensorDesc_[3] = MakeTensor({16, 4, 1}, ge::DT_FLOAT16);
    ExecuteTestCase(context, ge::GRAPH_FAILED);
    context.outputTensorDesc_[3] = MakeTensor({16, 4, 1}, ge::DT_FLOAT);
    TilingInfo info;
    EXPECT_TRUE(ExecuteTiling(context, info));
}

TEST(MegaMhcTiling, SeparateExternalMixUbIsIncludedInEveryEpilogueBudget)
{
    for (uint32_t rows : {1U, 8U, 16U, 24U, 32U, 40U, 48U}) {
        const uint32_t alignedRows = (rows + 7U) / 8U * 8U;
        const uint64_t extra = CalcUbAllocSize(static_cast<uint64_t>(alignedRows) * 4U * sizeof(float));
        EXPECT_EQ(CalcShiftedPreMixUbSize(rows, false), 0U);
        EXPECT_EQ(CalcShiftedPreMixUbSize(rows, true), extra);
        EXPECT_EQ(CalcEpilogueUbSize(5120, 2, 32, rows, 2, false, true),
                  CalcEpilogueUbSize(5120, 2, 32, rows, 2) + extra);
        EXPECT_EQ(CalcEpilogueUbSize(5120, 2, 32, rows, 2, true, true),
                  CalcEpilogueUbSize(5120, 2, 32, rows, 2, true) + extra);
        EXPECT_EQ(CalcBsHfEpilogueUbSize(2560, rows, alignedRows, 32, 1, 2, true),
                  CalcBsHfEpilogueUbSize(2560, rows, alignedRows, 32, 1, 2) + extra);
    }
    EXPECT_EQ(CalcRowTileEpilogueUbSize(128, 2, 32, 2, true),
              CalcRowTileEpilogueUbSize(128, 2, 32, 2) + kUbAlignmentBytes);
}

TEST(MegaMhcTiling, SeparateExternalMixUbRespectsTightCapacityBoundaries)
{
    const uint64_t originalCapacity = CalcEpilogueUbSize(5120, 1, 32, 48, 1);
    EXPECT_EQ(FitReductionRows(48, 5120, 1, 32, 1, originalCapacity), 48U);
    const uint32_t reduced = FitReductionRows(48, 5120, 1, 32, 1, originalCapacity, true);
    EXPECT_GT(reduced, 0U);
    EXPECT_LT(reduced, 48U);
    EXPECT_LE(CalcEpilogueUbSize(5120, 1, 32, reduced, 1, false, true), originalCapacity);

    const uint64_t fourRowCapacity = CalcBsHfEpilogueUbSize(2560, 8, 8, 32, 1, 4);
    EXPECT_EQ(CalcBsHfEpilogueTiling(4096, 2560, 8, 8, 32, 1, fourRowCapacity).batch, 4U);
    const auto separate = CalcBsHfEpilogueTiling(4096, 2560, 8, 8, 32, 1, fourRowCapacity, true);
    EXPECT_EQ(separate.batch, 2U);
    EXPECT_LE(separate.ubBytes, fourRowCapacity);

    const uint64_t available = 248U * 1024U;
    const auto tiled = CalcRowTiling(16384, true, 2, 32, 2, available, true);
    ASSERT_GT(tiled.count, 0U);
    EXPECT_LE(CalcRowTileEpilogueUbSize(tiled.tile, 2, 32, 2, true), available);
}

TEST(MegaMhcTiling, QuantModeKeepsNormalizedResultsOffGm)
{
    for (const int64_t d : {16, 48, 80, 5120, 16384}) {
        for (const int64_t rows : {1, 48, 1536}) {
            for (const bool mid : {false, true}) {
                for (const int64_t mode : {0, 1}) {
                    TilingInfo baseline, quant;
                    ASSERT_TRUE(ExecuteTiling(MakeContext(rows, d, mid, mode), baseline));
                    ASSERT_TRUE(ExecuteTiling(MakeContext(rows, d, mid, mode, ge::DT_FLOAT16, 1), quant));
                    EXPECT_EQ(quant.blockNum, baseline.blockNum);
                    auto data = ReadTilingData(quant);
                    const uint64_t offset = data.get_rms1InputOffset();
                    if (data.get_rowTileMode() != 0U) {
                        EXPECT_GT(offset, 0U);
                        EXPECT_GE(quant.workspaceSizes[0], offset + uint64_t(rows) * d * 2U);
                    } else {
                        // The original full-row epilogue normalizes and quantizes in UB.
                        EXPECT_EQ(offset, 0U);
                    }
                }
            }
        }
    }
}

TEST(MegaMhcTiling, MidGammaPrefetchBudgetIncludesBothChunks)
{
    constexpr uint32_t d = 7168U;
    constexpr uint32_t streamTile = 9600U;
    const uint64_t streamBytes = CalcProducerUbSize(d, true, false, MegaMhc::kMidGammaStreamBuffers * streamTile);
    EXPECT_EQ(streamBytes, 249344U);
    EXPECT_EQ(CalcMidGammaTile(d, streamBytes, kFp32VectorElements, MegaMhc::kMidGammaStreamBuffers), streamTile);
    EXPECT_LT(CalcMidGammaTile(d, streamBytes - 1U, kFp32VectorElements, MegaMhc::kMidGammaStreamBuffers), streamTile);
    EXPECT_LT(streamTile, 4U * d);
    EXPECT_LE(streamBytes, 248U * 1024U);
}

TEST(MegaMhcTiling, QuantScratchTracksPhysicalScaleLoadsAndOptionalTail)
{
    using MegaMhc::QuantOutput::MakeScratchLayout;
    EXPECT_EQ(MakeScratchLayout(0U, 0U).bytes, 0U);
    EXPECT_EQ(MakeScratchLayout(16U, 16U).bytes, 1792U);
    EXPECT_EQ(MakeScratchLayout(48U, 48U).bytes, 1792U);
    EXPECT_EQ(MakeScratchLayout(256U, 256U).bytes, 768U);
    EXPECT_EQ(MakeScratchLayout(2560U, 2560U).bytes, 768U);
    EXPECT_EQ(MakeScratchLayout(2576U, 2576U).bytes, 2560U);
    EXPECT_EQ(MakeScratchLayout(5120U, 5120U).bytes, 1536U);
    EXPECT_EQ(MakeScratchLayout(5136U, 5136U).bytes, 3328U);
    EXPECT_EQ(MakeScratchLayout(8192U, 8192U).bytes, 1536U);
    EXPECT_EQ(MakeScratchLayout(16384U, 16384U).bytes, 3072U);
    EXPECT_EQ(MakeScratchLayout(8192U, 16U).bytes, 3328U);
    for (uint32_t elements = 16U; elements <= 16384U; elements += 16U) {
        for (const uint32_t last : {16U, elements}) {
            const auto layout = MakeScratchLayout(elements, last);
            const uint32_t scaleBytes = ((layout.batchElements / 32U + 127U) / 128U) * 256U;
            const bool tail = elements % 256U != 0U || last % 256U != 0U;
            // Full-block scale DMA and tail scale writes occupy disjoint ranges.
            EXPECT_GE(layout.slotBytes, scaleBytes + (tail ? 256U : 0U));
            EXPECT_GE(layout.slotBytes, 256U);
            EXPECT_EQ(layout.slotBytes % 256U, 0U);
            EXPECT_EQ(layout.inverseOffset, 2U * layout.slotBytes);
            EXPECT_EQ(layout.tailOffset, layout.inverseOffset + layout.slotBytes);
            EXPECT_EQ(layout.bytes - layout.tailOffset, (elements % 256U != 0U || last % 256U != 0U) ? 1024U : 0U);
            EXPECT_EQ(CalcQuantOutputUbSize(elements, last, false), 0U);
            EXPECT_EQ(CalcQuantOutputUbSize(elements, last, true), layout.bytes);
        }
    }
}

TEST(MegaMhcTiling, QuantScratchIsIncludedOnlyInEpilogueLifetime)
{
    for (const uint32_t d : {48U, 256U, 2560U, 2576U, 5120U, 8192U, 16384U}) {
        const uint64_t scratch = CalcQuantOutputUbSize(d, d, true);
        EXPECT_EQ(CalcEpilogueUbSize(d, 2U, 32U, 8U, 2U, false, true, true),
                  CalcEpilogueUbSize(d, 2U, 32U, 8U, 2U, false, true) + scratch);
        EXPECT_EQ(CalcBsHfEpilogueUbSize(d, 8U, 8U, 32U, 1U, 2U, true, true),
                  CalcBsHfEpilogueUbSize(d, 8U, 8U, 32U, 1U, 2U, true) + scratch);
    }
    EXPECT_EQ(CalcRowTileEpilogueUbSize(8192U, 2U, 32U, 2U, true, true, 16U),
              CalcRowTileEpilogueUbSize(8192U, 2U, 32U, 2U, true) + 3328U);
    const uint64_t tightBudget = CalcEpilogueUbSize(5120U, 2U, 32U, 48U, 2U);
    const uint32_t rows = FitReductionRows(48U, 5120U, 2U, 32U, 2U, tightBudget, false, true);
    EXPECT_GT(rows, 0U);
    EXPECT_LT(rows, 48U);
    EXPECT_LE(CalcEpilogueUbSize(5120U, 2U, 32U, rows, 2U, false, false, true), tightBudget);
}

TEST(MegaMhcTiling, QuantizedDTilesBudgetTheirActualLastTile)
{
    for (const uint32_t d : {256U, 2576U, 5120U, 5136U, 8192U, 8208U, 16384U}) {
        for (const bool mid : {false, true}) {
            for (const uint64_t budget : {64U * 1024U, 128U * 1024U, 248U * 1024U, 384U * 1024U}) {
                const uint32_t groups = (4U * d + 1023U) / 1024U;
                const auto plan = CalcRowTiling(d, mid, groups, 32U, 4U, budget, true, true);
                ASSERT_GT(plan.count, 0U);
                EXPECT_EQ((plan.count - 1U) * plan.tile + plan.tail, d);
                EXPECT_LE(plan.tail, plan.tile);
                if (plan.enabled != 0U) {
                    EXPECT_EQ(plan.tile % 128U, 0U);
                    EXPECT_LE(CalcRowTileProducerUbSize(plan.tile), budget);
                    EXPECT_LE(CalcRowTileEpilogueUbSize(plan.tile, groups, 32U, 4U, true, true, plan.tail), budget);
                } else {
                    EXPECT_LE(CalcEpilogueUbSize(d, groups, 32U, 1U, 4U, false, true, true), budget);
                }
            }
        }
    }
}

TEST(MegaMhcTiling, QuantRowBatchKeepsIndependentBanksWithinUb)
{
    const uint64_t four = CalcBatchedQuantEpilogueUbSize(2560U, 10U, 32U, 32U, 4U, false, 4U);
    EXPECT_EQ(CalcQuantBatchRows(2560U, 10U, 32U, 32U, 4U, four, false), 4U);
    EXPECT_EQ(CalcQuantBatchRows(2560U, 10U, 32U, 32U, 4U, four - 1U, false), 2U);
    const uint64_t two = CalcBatchedQuantEpilogueUbSize(5120U, 20U, 32U, 32U, 4U, false, 2U);
    EXPECT_EQ(CalcQuantBatchRows(5120U, 20U, 32U, 32U, 4U, two, false), 2U);
    EXPECT_EQ(CalcQuantBatchRows(5120U, 20U, 32U, 32U, 4U, two - 1U, false), 1U);
    EXPECT_EQ(CalcQuantBatchRows(5136U, 21U, 32U, 32U, 4U, 248U * 1024U, false), 1U);
    EXPECT_EQ(CalcQuantBatchRows(256U, 1U, 32U, 1U, 1U, 248U * 1024U, false), 1U);
    for (uint32_t d = 256U; d <= 16384U; d += 256U) {
        for (uint32_t rows : {2U, 3U, 4U, 8U, 32U, 48U}) {
            const uint32_t groups = (4U * d + 1023U) / 1024U;
            for (bool mix : {false, true}) {
                const uint64_t budget = 248U * 1024U;
                const uint32_t batch = CalcQuantBatchRows(d, groups, 32U, rows, 4U, budget, mix);
                EXPECT_TRUE(batch == 1U || batch == 2U || batch == 4U);
                EXPECT_LE(batch, rows);
                if (batch > 1U) {
                    EXPECT_LE(CalcBatchedQuantEpilogueUbSize(d, groups, 32U, rows, 4U, mix, batch), budget);
                    // Distinct input/output banks plus gamma remain live together.
                    EXPECT_GE(CalcBatchedQuantEpilogueUbSize(d, groups, 32U, rows, 4U, mix, batch),
                              2ULL * batch * 5U * d * sizeof(uint16_t) + d * sizeof(float));
                }
            }
        }
    }
}

TEST(MegaMhcTiling, StreamingUsesPlatformUbCapacity)
{
    for (const uint32_t aicCount : {28U, 32U}) {
        for (const uint64_t ubBytes : {224U * 1024U, 248U * 1024U, 256U * 1024U, 384U * 1024U}) {
            for (const int64_t rows : {256, 8192}) {
                for (const int64_t mode : {0, 1}) {
                    for (const int64_t outputMode : {0, 1}) {
                        for (const int64_t iters : {0, 20}) {
                            SCOPED_TRACE(::testing::Message() << aicCount << ":" << ubBytes << ":" << rows << ":"
                                                              << mode << ":" << outputMode << ":" << iters);
                            auto context = MakeContext(rows, 5120, false, mode, ge::DT_BF16, outputMode, iters, 1.0e-6f,
                                                       ge::DT_FLOAT, {aicCount, ubBytes});
                            context.inputTensorDesc_[9] = MakeTensor({}, ge::DT_FLOAT);
                            context.inputTensorDesc_[8] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                            context.outputTensorDesc_[3] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                            TilingInfo info;
                            ASSERT_TRUE(ExecuteTiling(context, info));
                            const auto data = ReadTilingData(info);
                            EXPECT_EQ(info.blockNum, aicCount);
                            EXPECT_EQ(data.get_activeAiv(), 2U * aicCount);
                            // The 28-core balanced plan uses K7 at BS256 and K4 at BS8192.
                            const uint32_t expectedKGrid = aicCount == 28U ? (rows == 256 ? 7U : 4U) : 8U;
                            ASSERT_EQ(data.get_kGrid(), expectedKGrid);
                            EXPECT_EQ(aicCount % data.get_kGrid(), 0U);
                            EXPECT_LE(data.get_mainUbBytes(), ubBytes);
                            uint32_t expectedDTile = 1280U;
                            if (ubBytes == 224U * 1024U && outputMode == 1) {
                                expectedDTile = aicCount == 32U ? 896U : (rows == 256 ? 1024U : 1280U);
                            }
                            EXPECT_EQ(data.get_dTile(), expectedDTile);
                        }
                    }
                }
            }
        }
    }
}

TEST(MegaMhcTiling, StreamingSmallBatchKGridFollowsHiddenBlocksAndUb)
{
    struct SmallBatchCase {
        int64_t d;
        uint64_t ubBytes;
        uint32_t kGrid;
        uint32_t bf16DTile;
        uint32_t quantDTile;
    };
    const SmallBatchCase cases[] = {
        {1008, 248U * 1024U, 8U, 1008U, 1008U},   {1920, 248U * 1024U, 8U, 1024U, 1024U},
        {1936, 248U * 1024U, 16U, 1024U, 1024U},  {3968, 248U * 1024U, 16U, 1024U, 1024U},
        {3984, 248U * 1024U, 32U, 896U, 256U},    {4096, 248U * 1024U, 32U, 896U, 256U},
        {16384, 224U * 1024U, 16U, 1024U, 768U},  {16384, 248U * 1024U, 32U, 896U, 256U},
        {16384, 384U * 1024U, 32U, 1024U, 1024U},
    };
    for (const auto& test : cases) {
        for (const int64_t rows : {1, 15, 16, 17}) {
            for (const int64_t mode : {0, 1}) {
                for (const int64_t outputMode : {0, 1}) {
                    SCOPED_TRACE(::testing::Message()
                                 << test.d << ":" << test.ubBytes << ":" << rows << ":" << mode << ":" << outputMode);
                    auto context = MakeContext(rows, test.d, false, mode, ge::DT_BF16, outputMode, 20, 1.0e-6f,
                                               ge::DT_FLOAT, {32U, test.ubBytes});
                    context.inputTensorDesc_[9] = MakeTensor({}, ge::DT_FLOAT);
                    context.inputTensorDesc_[8] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                    context.outputTensorDesc_[3] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                    TilingInfo info;
                    ASSERT_TRUE(ExecuteTiling(context, info));
                    const auto data = ReadTilingData(info);
                    const uint32_t expectedKGrid = rows <= 16 ? test.kGrid : 8U;
                    const uint32_t expectedDTile = rows <= 16 ? (outputMode == 1 ? test.quantDTile : test.bf16DTile) :
                                                                std::min<uint32_t>(test.d, 1024U);
                    EXPECT_EQ(info.blockNum, 32U);
                    EXPECT_EQ(data.get_activeAiv(), 64U);
                    EXPECT_EQ(data.get_kGrid(), expectedKGrid);
                    EXPECT_EQ(data.get_partialGroupCount(), expectedKGrid);
                    EXPECT_EQ(data.get_mainBlockM(), 32U);
                    EXPECT_EQ(data.get_dTile(), expectedDTile);
                    EXPECT_EQ((data.get_dTileCount() - 1U) * data.get_dTile() + data.get_dTileTail(), test.d);
                    EXPECT_LE(data.get_mainUbBytes(), test.ubBytes);
                    EXPECT_LE(data.get_l1PeakBytes(), 512U * 1024U);
                }
            }
        }
    }
}

TEST(MegaMhcTiling, StreamingBalanced28CorePlansKeepResidentCapacity)
{
    struct BalancedCase {
        int64_t rows;
        uint32_t kGrid;
        uint32_t mainM;
        uint32_t coefficientStages;
        uint32_t residentRows;
    };
    const BalancedCase cases[] = {
        {1, 28U, 32U, 1U, 256U},   {16, 28U, 32U, 1U, 256U},  {17, 14U, 16U, 1U, 256U},  {33, 7U, 16U, 1U, 256U},
        {65, 28U, 32U, 3U, 256U},  {97, 4U, 16U, 1U, 128U},   {256, 7U, 32U, 2U, 256U},  {257, 14U, 32U, 5U, 256U},
        {1024, 7U, 32U, 8U, 256U}, {1025, 4U, 32U, 4U, 128U}, {1121, 7U, 32U, 8U, 256U},
    };
    for (const auto& test : cases) {
        for (const int64_t mode : {0, 1}) {
            for (const int64_t outputMode : {0, 1}) {
                SCOPED_TRACE(::testing::Message() << test.rows << ":" << mode << ":" << outputMode);
                auto context = MakeContext(test.rows, 16384, false, mode, ge::DT_BF16, outputMode, 20, 1.0e-6f,
                                           ge::DT_FLOAT, {28U, 248U * 1024U});
                context.inputTensorDesc_[9] = MakeTensor({}, ge::DT_FLOAT);
                context.inputTensorDesc_[8] = MakeTensor({test.rows, 4, 1}, ge::DT_FLOAT);
                context.outputTensorDesc_[3] = MakeTensor({test.rows, 4, 1}, ge::DT_FLOAT);
                TilingInfo info;
                ASSERT_TRUE(ExecuteTiling(context, info));
                const auto data = ReadTilingData(info);
                EXPECT_EQ(info.blockNum, 28U);
                EXPECT_EQ(data.get_activeAiv(), 56U);
                EXPECT_EQ(data.get_kGrid(), test.kGrid);
                EXPECT_EQ(data.get_mainBlockM(), test.mainM);
                EXPECT_EQ(data.get_coefficientStages(), test.coefficientStages);
                EXPECT_EQ(data.get_projectionMStages(), test.coefficientStages);
                EXPECT_EQ(data.get_mTile(), test.residentRows);
                EXPECT_EQ(data.get_rowsPerWave(), 28U / test.kGrid * test.residentRows);
                EXPECT_LE(data.get_coefficientStages() * data.get_mainBlockM(), data.get_mTile());
                EXPECT_LE(data.get_l1PeakBytes(), 512U * 1024U);
                EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(uint64_t(test.mainM == 16U ? MEGA_MHC_STREAMING_SMALL :
                                                                                          MEGA_MHC_STREAMING),
                                                             false, false, true, test.rows % test.mainM == 0U));
            }
        }
    }
}

TEST(MegaMhcTiling, GenericUsesUbBeyond248KiB)
{
    constexpr int64_t kHidden = 11264;
    constexpr uint64_t kSmallUb = 248U * 1024U;
    constexpr uint64_t kLargeUb = 384U * 1024U;
    // A complete producer row fits the larger platform and exceeds the old cap.
    EXPECT_GT(CalcProducerUbSize(kHidden, false), kSmallUb);
    EXPECT_LE(CalcProducerUbSize(kHidden, false), kLargeUb);
    for (const uint32_t aicCount : {28U, 32U}) {
        for (const auto type : {ge::DT_FLOAT16, ge::DT_BF16}) {
            for (const int64_t outputMode : {0, 1}) {
                TilingInfo small, large;
                auto context = MakeContext(8192, kHidden, false, 1, type, outputMode, 0, 1.0e-6f, ge::DT_FLOAT,
                                           {aicCount, kSmallUb});
                ASSERT_TRUE(ExecuteTiling(context, small));
                context = MakeContext(8192, kHidden, false, 1, type, outputMode, 0, 1.0e-6f, ge::DT_FLOAT,
                                      {aicCount, kLargeUb});
                ASSERT_TRUE(ExecuteTiling(context, large));
                const auto smallData = ReadTilingData(small), largeData = ReadTilingData(large);
                EXPECT_GT(smallData.get_dTileCount(), 1U);
                EXPECT_EQ(largeData.get_rowTileMode(), 0U);
                EXPECT_EQ(largeData.get_dTileCount(), 1U);
                EXPECT_EQ(largeData.get_dTile(), kHidden);
                EXPECT_EQ(large.blockNum, aicCount);
            }
        }
    }
}

TEST(MegaMhcTiling, StreamingFullMKeyFollowsSelectedBlockSize)
{
    for (const int64_t rows : {1, 16, 17, 32, 33, 64, 255, 256, 257, 1025}) {
        for (const int64_t d : {5120, 16384}) {
            for (const int64_t mode : {0, 1}) {
                auto context = MakeContext(rows, d, false, mode, ge::DT_BF16, 0, 20);
                context.inputTensorDesc_[9] = MakeTensor({}, ge::DT_FLOAT);
                context.inputTensorDesc_[8] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                context.outputTensorDesc_[3] = MakeTensor({rows, 4, 1}, ge::DT_FLOAT);
                TilingInfo info;
                ASSERT_TRUE(ExecuteTiling(context, info));
                const auto data = ReadTilingData(info);
                ASSERT_GT(data.get_mainBlockM(), 0U);
                EXPECT_EQ(info.tilingKey,
                          GET_TPL_TILING_KEY(
                              uint64_t(data.get_mainBlockM() == 16U ? MEGA_MHC_STREAMING_SMALL : MEGA_MHC_STREAMING),
                              false, false, true, rows % data.get_mainBlockM() == 0U));
            }
        }
    }
}

TEST(MegaMhcTiling, Hf32Fused256AndResidentMidSelectionAndGuards)
{
    for (const int64_t d : {2560, 3584, 5120, 6144, 7168}) {
        for (const bool mid : {false, true}) {
            for (const int64_t outputMode : {0, 1}) {
                for (const auto weightType : {ge::DT_FLOAT, ge::DT_BF16}) {
                    for (const int64_t rows : {256, 768, 769, 4096}) {
                        SCOPED_TRACE(::testing::Message()
                                     << d << ":" << mid << ":" << outputMode << ":" << weightType << ":" << rows);
                        auto context = MakeContext(rows, d, mid, 1, ge::DT_BF16, outputMode, 20, 1.0e-6f, weightType);
                        TilingInfo info;
                        ASSERT_TRUE(ExecuteTiling(context, info));
                        const bool expectResident = mid && (d > 5120 || rows >= 769);
                        const uint64_t expectedMode =
                            expectResident ? MEGA_MHC_HF32_RESIDENT_MID : MEGA_MHC_HF32_FUSED256;
                        EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(expectedMode, mid, true, false, false));
                        EXPECT_EQ(info.blockNum, 32U);
                        const auto data = ReadTilingData(info);
                        EXPECT_EQ(data.get_d(), static_cast<uint32_t>(d));
                        EXPECT_EQ(data.get_outputMode(), static_cast<uint32_t>(outputMode));
                        EXPECT_LE(data.get_mainUbBytes(), 248U * 1024U);
                        EXPECT_LE(data.get_l1PeakBytes(), 512U * 1024U);
                    }
                }
            }
        }
    }
    // ResidentMid sets non-final L2 clean waves on large batches with D >= 5120.
    TilingInfo largeInfo;
    ASSERT_TRUE(ExecuteTiling(MakeContext(4096, 5120, true, 1, ge::DT_BF16, 1, 20), largeInfo));
    EXPECT_EQ(largeInfo.tilingKey, GET_TPL_TILING_KEY(uint64_t(MEGA_MHC_HF32_RESIDENT_MID), true, true, false, false));
    const auto largeData = ReadTilingData(largeInfo);
    EXPECT_GT((largeData.get_reservedPad() >> MegaMhc::kResidentNonFinalCleanShift) & MegaMhc::kResidentCleanWaveMask,
              0U);
}

TEST(MegaMhcTiling, Hf32M16SplitKAndCompactSelectionAndGuards)
{
    for (const int64_t rows : {1, 16, 32, 64, 96, 128}) {
        for (const int64_t d : {2560, 3584, 6144}) {
            for (const bool mid : {false, true}) {
                for (const int64_t outputMode : {0, 1}) {
                    SCOPED_TRACE(::testing::Message() << rows << ":" << d << ":" << mid << ":" << outputMode);
                    TilingInfo info;
                    ASSERT_TRUE(ExecuteTiling(MakeContext(rows, d, mid, 1, ge::DT_BF16, outputMode, 20), info));
                    const bool expectCompact = MegaMhc::Schedule::M16SplitK::CanUseCompact(static_cast<uint32_t>(rows),
                                                                                           static_cast<uint32_t>(d));
                    const uint64_t expectedMode = expectCompact ? MEGA_MHC_M16_SPLIT_K_COMPACT : MEGA_MHC_M16_SPLIT_K;
                    const bool expectCompiledWidth =
                        MegaMhc::Fused256Policy::CompiledWidths::Contains(static_cast<uint32_t>(d));
                    EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(expectedMode, mid, true, false, expectCompiledWidth));
                    EXPECT_EQ(info.blockNum, 32U);
                    const auto data = ReadTilingData(info);
                    EXPECT_GT(data.m16SplitK.get_panels(), 0U);
                    EXPECT_GT(data.m16SplitK.get_postGrid(), 0U);
                    EXPECT_LE(data.get_l1PeakBytes(), 512U * 1024U);
                }
            }
        }
    }
    // BF16 RMS weights cannot enter M16SplitK and must fall back cleanly to Fused256.
    TilingInfo bf16WeightInfo;
    ASSERT_TRUE(
        ExecuteTiling(MakeContext(32, 2560, false, 1, ge::DT_BF16, 0, 20, 1.0e-6f, ge::DT_BF16), bf16WeightInfo));
    EXPECT_EQ(bf16WeightInfo.tilingKey,
              GET_TPL_TILING_KEY(uint64_t(MEGA_MHC_HF32_FUSED256), false, true, false, false));

    // Shifted prev mix must bypass M16SplitK and select Fused256.
    auto shiftedCtx = MakeContext(32, 2560, false, 1, ge::DT_BF16, 0, 20);
    shiftedCtx.inputTensorDesc_[8] = MakeTensor({32, 4, 1}, ge::DT_FLOAT);
    shiftedCtx.outputTensorDesc_[3] = MakeTensor({32, 4, 1}, ge::DT_FLOAT);
    TilingInfo shiftedInfo;
    ASSERT_TRUE(ExecuteTiling(shiftedCtx, shiftedInfo));
    EXPECT_EQ(shiftedInfo.tilingKey, GET_TPL_TILING_KEY(uint64_t(MEGA_MHC_HF32_FUSED256), false, true, false, false));
}

TEST(MegaMhcTiling, Hf32M16SplitKPairedSelectionAndL0CGuard)
{
    for (const int64_t rows : {65, 96, 128, 129, 255}) {
        for (const bool mid : {false, true}) {
            SCOPED_TRACE(::testing::Message() << rows << ":" << mid);
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(MakeContext(rows, 5120, mid, 1, ge::DT_BF16, 1, 20), info));
            const uint64_t expectedMode = rows == 128 ? MEGA_MHC_M16_SPLIT_K_PAIRED : MEGA_MHC_M16_SPLIT_K_PAIRED_TAIL;
            EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(expectedMode, mid, true, false, true));
            EXPECT_EQ(info.blockNum, 32U);
        }
    }
    // Without 256 KiB L0C, D=5120 T=128 falls back to regular M16SplitK instead of Paired.
    TilingInfo smallL0cInfo;
    ASSERT_TRUE(ExecuteTiling(
        MakeContext(128, 5120, false, 1, ge::DT_BF16, 1, 20, 1.0e-6f, ge::DT_FLOAT, {32U, 248U * 1024U, 128U * 1024U}),
        smallL0cInfo));
    EXPECT_EQ(smallL0cInfo.tilingKey, GET_TPL_TILING_KEY(uint64_t(MEGA_MHC_M16_SPLIT_K), false, true, false, true));

    // BS=256 is reserved for Fused256/ResidentMid, not M16SplitKPaired.
    TilingInfo bs256Info;
    ASSERT_TRUE(ExecuteTiling(MakeContext(256, 5120, false, 1, ge::DT_BF16, 1, 20), bs256Info));
    EXPECT_EQ(bs256Info.tilingKey, GET_TPL_TILING_KEY(uint64_t(MEGA_MHC_HF32_FUSED256), false, true, false, false));
}

TEST(MegaMhcTiling, Fp32MidWaveAndLeanWaveSelection)
{
    // 5-op BF16 FP32 uses MidWave (MEGA_MHC_FP32_WAVE with WITH_MID=true) for both FP32 and BF16 RMS weights.
    for (const auto weightType : {ge::DT_FLOAT, ge::DT_BF16}) {
        for (const int64_t outputMode : {0, 1}) {
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(
                MakeContext(1024, 5120, true, 0, ge::DT_BF16, outputMode, 20, 1.0e-6f, weightType), info));
            EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(uint64_t(MEGA_MHC_FP32_WAVE), true, false, false, false));
            const auto data = ReadTilingData(info);
            EXPECT_EQ(data.get_wavePipeline(), 1U);
            EXPECT_LE(data.get_mainUbBytes(), 248U * 1024U);
            EXPECT_LE(data.get_l1PeakBytes(), 512U * 1024U);
        }
    }
    // 4-op BF16 FP32 without optional features selects LEAN_WAVE / LEAN_MK.
    for (const int64_t rows : {512, 4096}) {
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(MakeContext(rows, 5120, false, 0, ge::DT_BF16, 0, 0), info));
        const bool isLeanWave =
            info.tilingKey == GET_TPL_TILING_KEY(uint64_t(MEGA_MHC_LEAN_WAVE), false, false, false, false) ||
            info.tilingKey == GET_TPL_TILING_KEY(uint64_t(MEGA_MHC_LEAN_WAVE), false, false, false, true);
        const bool isLeanMk =
            info.tilingKey == GET_TPL_TILING_KEY(uint64_t(MEGA_MHC_LEAN_MK), false, false, false, true);
        EXPECT_TRUE(isLeanWave || isLeanMk);
    }
}

TEST(MegaMhcTiling, ReducedCoreCount28FallsBackFromFullPipelineSchedules)
{
    for (const bool mid : {false, true}) {
        for (const int64_t mode : {0, 1}) {
            for (const int64_t rows : {32, 128, 1024, 4096}) {
                SCOPED_TRACE(::testing::Message() << mid << ":" << mode << ":" << rows);
                TilingInfo info;
                ASSERT_TRUE(ExecuteTiling(
                    MakeContext(rows, 5120, mid, mode, ge::DT_BF16, 1, 20, 1.0e-6f, ge::DT_FLOAT, {28U, 248U * 1024U}),
                    info));
                EXPECT_LE(info.blockNum, 28U);
                EXPECT_GT(info.blockNum, 0U);
                EXPECT_NE(info.tilingKey,
                          GET_TPL_TILING_KEY(uint64_t(MEGA_MHC_HF32_FUSED256), mid, true, false, false));
                EXPECT_NE(info.tilingKey,
                          GET_TPL_TILING_KEY(uint64_t(MEGA_MHC_HF32_RESIDENT_MID), true, true, false, false));
                EXPECT_NE(info.tilingKey, GET_TPL_TILING_KEY(uint64_t(MEGA_MHC_M16_SPLIT_K), mid, true, false, false));
            }
        }
    }
}
