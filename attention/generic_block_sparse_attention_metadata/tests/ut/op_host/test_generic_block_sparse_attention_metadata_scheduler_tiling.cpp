/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

#include "../../../op_kernel_aicpu/generic_block_sparse_attention_metadata_q_seq_utils.h"
#include "../../../op_kernel_aicpu/generic_block_sparse_attention_metadata_scheduler.h"
#include "../../../../generic_block_sparse_attention/op_kernel/gbsa_sparse_kv_geometry.hpp"

#define __aicore__
#define __gm__
#include "../../../../generic_block_sparse_attention/op_kernel/gbsa_unified_section_protocol.hpp"
#undef __gm__
#undef __aicore__

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <tuple>

using namespace aicpu::generic_block_sparse_attention_metadata;
using namespace optiling::generic_block_sparse_attention_metadata;

namespace {

constexpr int64_t SUPPORTED_HEAD_DIM = 128;
constexpr int64_t SUPPORTED_BLOCK_SHAPE_X = 1;
constexpr int64_t SUPPORTED_BLOCK_SHAPE_Y = 128;
constexpr int64_t DEFAULT_BLOCK_INDEX_STRIDE = 16;
constexpr int64_t PACKED_GQA = 1;
constexpr int64_t UNPACKED_GQA = 0;

constexpr int64_t DEFAULT_BATCH_SIZE = 2;
constexpr int64_t DEFAULT_NUM_Q_HEADS = 8;
constexpr int64_t DEFAULT_NUM_KV_HEADS = 2;
constexpr int64_t DEFAULT_MAX_Q_SEQ_LEN = 3;
constexpr int64_t UNSPECIFIED_MAX_Q_SEQ_LEN = -1;
constexpr int64_t DEFAULT_Q_BLOCK_STORAGE_NUM = 6;
constexpr int64_t DEFAULT_AIC_CORE_NUM = 8;
constexpr int64_t DEFAULT_FIRST_Q_SEQ_LEN = 2;
constexpr int64_t DEFAULT_SECOND_Q_SEQ_LEN = 1;
constexpr int64_t DEFAULT_TOTAL_Q_TOKEN_NUM = 3;
constexpr int64_t DEFAULT_SA_TASK_NUM = 6;
constexpr int64_t DEFAULT_GROUP_SIZE = 4;
constexpr int64_t DEFAULT_DECODE_TASK_INDEX = 4;

constexpr int64_t DECODE_BATCH_SIZE = 1;
constexpr int64_t DECODE_NUM_Q_HEADS = 4;
constexpr int64_t DECODE_NUM_KV_HEADS = 1;
constexpr int64_t DECODE_Q_SEQ_LEN = 2;
constexpr int64_t DECODE_Q_BLOCK_STORAGE_NUM = 2;
constexpr int64_t DECODE_AIC_CORE_NUM = 32;
constexpr int64_t DECODE_FIRST_BLOCK_NUM = 12;
constexpr int64_t DECODE_SECOND_BLOCK_NUM = 3;
constexpr int64_t DECODE_TOTAL_VALID_BLOCK_NUM = DECODE_FIRST_BLOCK_NUM + DECODE_SECOND_BLOCK_NUM;
constexpr int64_t DECODE_ACTIVE_CORE_NUM = 5;
constexpr int64_t DECODE_PER_CORE_TASK_NUM = 3;
constexpr int64_t DECODE_FOURTH_CORE_INDEX = 3;
constexpr int64_t DECODE_FIFTH_CORE_INDEX = 4;
constexpr int64_t DECODE_FIRST_UNUSED_CORE_INDEX = 5;
constexpr int64_t DECODE_FOURTH_CORE_FIRST_BLOCK = 9;
constexpr int64_t DECODE_COMBINE_PARTIAL_COUNT = 4;

constexpr int64_t UNSUPPORTED_DIM = 513;
constexpr int64_t MAX_BLOCK_CAPACITY = 256;
constexpr int64_t ACTIVE_BASE_TASK_NUM = 8;
constexpr int64_t ACTIVE_AIC_CORE_NUM = 28;
constexpr int64_t ACTIVE_VALID_BLOCK_NUM = 16;
constexpr int64_t PARTIAL_AIC_CORE_NUM = 7;
constexpr int64_t PARTIAL_VALID_BLOCK_NUM = 3;
constexpr int64_t PARTIAL_ACTIVE_CORE_NUM = 3;
constexpr int64_t PARTIAL_COMBINE_TASK_NUM = 2;
constexpr int64_t PARTIAL_TASK_NUM = 4;
constexpr uint32_t HOST_CAPACITY_AIC_CORE_NUM = 28U;
constexpr uint32_t HOST_PARTIAL_CAPACITY = 35U;
constexpr uint32_t FD_BASE_TASK_RATIO_NUMERATOR = 3U;
constexpr uint32_t FD_BASE_TASK_RATIO_DENOMINATOR = 10U;

constexpr int64_t UNPACKED_TASK_INDEX = 5;
class GenericBlockSparseAttentionMetadataSchedulerTest : public testing::Test {};

ScheduleInput MakeInput()
{
    ScheduleInput input;
    input.batchSize = DEFAULT_BATCH_SIZE;
    input.numQHeads = DEFAULT_NUM_Q_HEADS;
    input.numKvHeads = DEFAULT_NUM_KV_HEADS;
    input.maxQSeqLen = DEFAULT_MAX_Q_SEQ_LEN;
    input.headDim = SUPPORTED_HEAD_DIM;
    input.blockShapeX = SUPPORTED_BLOCK_SHAPE_X;
    input.blockShapeY = SUPPORTED_BLOCK_SHAPE_Y;
    input.blockIndexStride = DEFAULT_BLOCK_INDEX_STRIDE;
    input.qBlockStorageNum = DEFAULT_Q_BLOCK_STORAGE_NUM;
    input.isPackedGQA = PACKED_GQA;
    input.aicCoreNum = DEFAULT_AIC_CORE_NUM;
    input.qSeqLens = {DEFAULT_FIRST_Q_SEQ_LEN, DEFAULT_SECOND_Q_SEQ_LEN};
    input.validBlockNums.assign(DEFAULT_Q_BLOCK_STORAGE_NUM, 0);
    return input;
}

ScheduleInput MakeDecodeInput()
{
    ScheduleInput input;
    input.batchSize = DECODE_BATCH_SIZE;
    input.numQHeads = DECODE_NUM_Q_HEADS;
    input.numKvHeads = DECODE_NUM_KV_HEADS;
    input.maxQSeqLen = DECODE_Q_SEQ_LEN;
    input.headDim = SUPPORTED_HEAD_DIM;
    input.blockShapeX = SUPPORTED_BLOCK_SHAPE_X;
    input.blockShapeY = SUPPORTED_BLOCK_SHAPE_Y;
    input.blockIndexStride = DEFAULT_BLOCK_INDEX_STRIDE;
    input.qBlockStorageNum = DECODE_Q_BLOCK_STORAGE_NUM;
    input.isPackedGQA = PACKED_GQA;
    input.aicCoreNum = DECODE_AIC_CORE_NUM;
    input.qSeqLens = {DECODE_Q_SEQ_LEN};
    input.validBlockNums = {DECODE_FIRST_BLOCK_NUM, DECODE_SECOND_BLOCK_NUM};
    return input;
}

uint32_t GetHostFdPartialCapacity(uint32_t aicCoreNum)
{
    const uint32_t maxNonEmptyBaseTaskNum =
        aicCoreNum == 0U ? 0U :
                           std::min<uint32_t>(MAX_FD_ACTIVE_CORE_NUM, (aicCoreNum * FD_BASE_TASK_RATIO_NUMERATOR - 1U) /
                                                                          FD_BASE_TASK_RATIO_DENOMINATOR);
    const uint32_t maxActiveCoreNum = std::min<uint32_t>(aicCoreNum, MAX_FD_ACTIVE_CORE_NUM);
    return maxNonEmptyBaseTaskNum == 0U || maxActiveCoreNum == 0U ? 0U : maxNonEmptyBaseTaskNum + maxActiveCoreNum - 1U;
}

namespace {
struct DecodedSection {
    int32_t level, rowStart, rowEnd, cores;
    int32_t splitIdx = 0;
    int32_t splitNum = 1;
    int32_t gBegin = 0;
    int32_t gEnd = 0;
    std::vector<std::pair<int32_t, int32_t>> bounds;
    std::vector<GbsaMetadata::CombineSchedule> combines;
};

void ExpectEmptyLegacySchedules(const int32_t* words)
{
    EXPECT_TRUE(std::all_of(words + DECODE_SCHEDULE_OFFSET, words + METADATA_USED_SIZE,
                            [](int32_t field) { return field == 0; }));
}

// Read the v11 fields in wire order, independently of the encoder's size calculations.
std::vector<DecodedSection> DecodeAllUnifiedSections(const std::vector<int32_t>& words)
{
    std::vector<DecodedSection> sections;
    size_t pos = 0;
    auto read = [&]() {
        if (pos == words.size()) {
            throw std::runtime_error("truncated unified section");
        }
        return words[pos++];
    };
    while (pos < words.size()) {
        auto& s = sections.emplace_back();
        s.level = read();
        s.rowStart = read();
        s.rowEnd = read();
        s.cores = read();
        if (s.rowStart < 0 || s.rowStart >= s.rowEnd || s.cores <= 0 || s.cores > 38) {
            throw std::runtime_error("invalid section rows or core count");
        }

        int32_t combines = 0;
        if (s.level == LEVEL_L1) {
            s.gBegin = read();
            s.gEnd = read();
            s.splitIdx = read();
            s.splitNum = read();
            const auto batch = read();
            const auto kvHead = read();
            if (s.gBegin < 0 || s.gBegin >= s.gEnd || s.splitIdx < 0 || s.splitIdx >= s.splitNum || batch < 0 ||
                kvHead < 0) {
                throw std::runtime_error("invalid L1 chunk");
            }
        } else if (s.level == LEVEL_L2) {
            combines = read();
            if (combines < 0 || combines >= s.cores) {
                throw std::runtime_error("invalid L2 combine count");
            }
        } else {
            throw std::runtime_error("unknown unified section level");
        }

        s.bounds.emplace_back(s.rowStart, 0);
        for (int32_t c = 1; c < s.cores; ++c) {
            const auto row = read();
            const auto offset = combines ? read() : 0;
            if (offset < 0) {
                throw std::runtime_error("negative block offset");
            }
            s.bounds.emplace_back(row, offset);
        }
        s.bounds.emplace_back(s.rowEnd, 0);
        if (!std::is_sorted(s.bounds.begin(), s.bounds.end())) {
            throw std::runtime_error("unordered core cuts");
        }
        int32_t partials = 0;
        for (int32_t i = 0; i < combines; ++i) {
            const GbsaMetadata::CombineSchedule record{read(), read(), read(), read()};
            if (record.baseTask < 0 || record.firstCore < 0 || record.partialStart != partials ||
                record.partialCount < 2 || record.partialCount > s.cores - record.firstCore) {
                throw std::runtime_error("invalid L2 combine record");
            }
            partials += record.partialCount;
            s.combines.push_back(record);
        }
    }
    return sections;
}

std::vector<DecodedSection> ReadL2Records(const std::vector<int32_t>& words)
{
    auto sections = DecodeAllUnifiedSections(words);
    for (const auto& section : sections) {
        if (section.level != LEVEL_L2) {
            throw std::runtime_error("expected an L2 record");
        }
    }
    return sections;
}

int64_t BlocksBefore(const ScheduleResult& result, int64_t row)
{
    return result.blockPrefix.empty() ? row * (result.fdTotalFlatTaskNum / result.saTotalTaskNum) :
                                        result.blockPrefix.at(row);
}

aicpu::generic_block_sparse_attention_metadata::DecodeSchedule ReadCore(const ScheduleResult& result,
                                                                        const DecodedSection& section, size_t core)
{
    const auto& bounds = section.bounds;
    const auto [first, lo] = bounds.at(core);
    const auto [row, hi] = bounds.at(core + 1);
    const int64_t stop = row + (hi != 0);
    return {first, stop, lo, hi != 0 || stop == 0 ? hi : BlocksBefore(result, stop) - BlocksBefore(result, stop - 1)};
}

std::vector<int32_t> SectionEnds(const std::vector<int32_t>& words)
{
    std::vector<int32_t> ends;
    for (const auto& sec : ReadL2Records(words)) {
        ends.push_back(sec.rowEnd);
    }
    return ends;
}
} // namespace

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, PrefillSchedule)
{
    ScheduleInput input = MakeInput();
    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    ASSERT_EQ(result.totalQTokenNum, DEFAULT_TOTAL_Q_TOKEN_NUM);
    ASSERT_EQ(result.saTotalTaskNum, DEFAULT_SA_TASK_NUM);
    ASSERT_EQ(result.saUsedCoreNum, DEFAULT_SA_TASK_NUM);
    ASSERT_EQ(result.sparseHeadNum, DEFAULT_NUM_KV_HEADS);
    ASSERT_EQ(result.groupSize, DEFAULT_GROUP_SIZE);
    ASSERT_EQ(result.fdActiveCoreNum, 0);

    TaskInfo task;
    ASSERT_EQ(DecodeTask(input, result, DEFAULT_DECODE_TASK_INDEX, task), BSAScheduleStatus::BSA_SUCCESS);
    ASSERT_EQ(task.qUnit, DEFAULT_FIRST_Q_SEQ_LEN);
    ASSERT_EQ(task.batchIdx, 1);
    ASSERT_EQ(task.qTokenInBatch, 0);
    ASSERT_EQ(task.kvHeadIdx, 0);
    ASSERT_EQ(task.qHeadStart, 0);
    ASSERT_EQ(task.qHeadCount, DEFAULT_GROUP_SIZE);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, ActualBlockPrefixDecode)
{
    ScheduleInput input = MakeDecodeInput();
    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    ASSERT_EQ(result.blockPrefix[0], 0);
    ASSERT_EQ(result.blockPrefix[1], DECODE_FIRST_BLOCK_NUM);
    ASSERT_EQ(result.blockPrefix[DECODE_Q_BLOCK_STORAGE_NUM], DECODE_TOTAL_VALID_BLOCK_NUM);
    ASSERT_EQ(result.fdActiveCoreNum, DECODE_ACTIVE_CORE_NUM);
    ASSERT_EQ(result.decodePerCoreTaskNum, DECODE_PER_CORE_TASK_NUM);

    ASSERT_EQ(result.decodeSchedules[0].baseTaskStart, 0);
    ASSERT_EQ(result.decodeSchedules[0].baseTaskEnd, 1);
    ASSERT_EQ(result.decodeSchedules[0].firstBlockStart, 0);
    ASSERT_EQ(result.decodeSchedules[0].lastBlockEnd, DECODE_PER_CORE_TASK_NUM);
    ASSERT_EQ(result.decodeSchedules[DECODE_FOURTH_CORE_INDEX].firstBlockStart, DECODE_FOURTH_CORE_FIRST_BLOCK);
    ASSERT_EQ(result.decodeSchedules[DECODE_FOURTH_CORE_INDEX].lastBlockEnd, DECODE_FIRST_BLOCK_NUM);
    ASSERT_EQ(result.decodeSchedules[DECODE_FIFTH_CORE_INDEX].baseTaskStart, 1);
    ASSERT_EQ(result.decodeSchedules[DECODE_FIFTH_CORE_INDEX].baseTaskEnd, DECODE_Q_BLOCK_STORAGE_NUM);
    ASSERT_EQ(result.decodeSchedules[DECODE_FIFTH_CORE_INDEX].firstBlockStart, 0);
    ASSERT_EQ(result.decodeSchedules[DECODE_FIFTH_CORE_INDEX].lastBlockEnd, DECODE_SECOND_BLOCK_NUM);
    ASSERT_EQ(result.decodeSchedules[DECODE_FIRST_UNUSED_CORE_INDEX].baseTaskEnd, 0);

    ASSERT_EQ(result.combineTaskNum, 1);
    ASSERT_EQ(result.combineSchedules[0].baseTask, 0);
    ASSERT_EQ(result.combineSchedules[0].firstCore, 0);
    ASSERT_EQ(result.combineSchedules[0].partialStart, 0);
    ASSERT_EQ(result.combineSchedules[0].partialCount, DECODE_COMBINE_PARTIAL_COUNT);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Arch92ExtendsFdWithoutMovingCombine)
{
    auto input = MakeDecodeInput();
    input.maxQSeqLen = 1;
    input.qBlockStorageNum = 1;
    input.qSeqLens = {1};
    input.blockShapeY = 128; // Even 64 cores reduce the peak tile count.
    input.blockIndexStride = 2112;
    input.validBlockNums = {2112};
    for (const bool arch92 : {false, true}) {
        input.arch = arch92 ? GbsaSchedule::ScheduleArch::ARCH92 : GbsaSchedule::ScheduleArch::LEGACY;
        for (int64_t cores : {32, 33, 40, 41, 48, 64}) {
            input.aicCoreNum = cores;
            ScheduleResult result;
            ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
            const int64_t active = arch92 ? cores : 32;
            ASSERT_EQ(result.fdActiveCoreNum, active);
            std::array<MetadataType, METADATA_TOTAL_SIZE> words{};
            ASSERT_EQ(EncodeMetadata(result, words.data(), words.size()), BSAScheduleStatus::BSA_SUCCESS);
            ASSERT_EQ(words[METADATA_USED_SIZE_INDEX],
                      active > FD_SCHEDULE_SLOTS ? ARCH92_USED_SIZE : METADATA_USED_SIZE);
            ASSERT_EQ(words[COMBINE_SCHEDULE_OFFSET + 3], active);
            int64_t next = 0;
            for (int64_t core = 0; core < active; ++core) {
                // Verify the wire offset independently of the encoder, including the 40/41-core boundary.
                const int64_t start = core < FD_SCHEDULE_SLOTS ?
                                          DECODE_SCHEDULE_OFFSET + core * DECODE_SCHEDULE_FIELD_NUM :
                                          METADATA_USED_SIZE + (core - FD_SCHEDULE_SLOTS) * DECODE_SCHEDULE_FIELD_NUM;
                ASSERT_EQ(words[start], 0);
                ASSERT_EQ(words[start + 1], 1);
                ASSERT_EQ(words[start + 2], next);
                next = words[start + 3];
            }
            ASSERT_EQ(next, 2112);
        }
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Arch92FdCountsLogicalKvTilesAtGroupBoundary)
{
    auto input = MakeDecodeInput();
    input.arch = GbsaSchedule::ScheduleArch::ARCH92;
    input.aicCoreNum = 64;
    input.maxQSeqLen = 1;
    input.qBlockStorageNum = 1;
    input.qSeqLens = {1};
    input.validBlockNums = {16};
    // Evaluate a candidate width of four 128-token blocks per core (one KV512 tile or two KV256 tiles).
    for (int64_t group : {16, 17, 32, 33, 64, 65}) {
        SCOPED_TRACE(group);
        input.numQHeads = group;
        ScheduleResult result;
        ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
        ASSERT_EQ(result.groupSize, group);
        ASSERT_NE(result.fdScheduleFlags & FD_SCHEDULE_ENABLED, 0);
        EXPECT_EQ(EstimateArch92Fd(input, result, 4).peakTiles, group <= 32 ? 1 : 2);
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Arch92AlignsTndFdToWholeKvTiles)
{
    auto input = MakeDecodeInput();
    input.isTnd = true;
    input.batchSize = 4;
    input.numQHeads = 16;
    input.maxQSeqLen = 1;
    input.qBlockStorageNum = 4;
    input.qSeqLens.assign(4, 1);
    input.blockIndexStride = 144;
    input.validBlockNums.assign(4, 144);
    input.aicCoreNum = 64;

    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(result.fdActiveCoreNum, 32);
    EXPECT_EQ(result.decodePerCoreTaskNum, 18);

    input.arch = GbsaSchedule::ScheduleArch::ARCH92;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(result.fdActiveCoreNum, 36);
    ASSERT_EQ(result.decodePerCoreTaskNum, 16);
    const auto aligned = EstimateArch92Fd(input, result, result.decodePerCoreTaskNum);
    EXPECT_EQ(aligned.peakTiles, 4);
    EXPECT_LT(aligned.bytes, EstimateArch92Fd(input, result, 18).bytes);
    EXPECT_LT(aligned.bytes, EstimateArch92Fd(input, result, 15).bytes);
    ASSERT_EQ(result.combineTaskNum, 4);
    for (int64_t task = 0; task < result.combineTaskNum; ++task) {
        EXPECT_EQ(result.combineSchedules[task].firstCore, task * 9);
        EXPECT_EQ(result.combineSchedules[task].partialCount, 9);
    }

    // Width 16 would need 36 cores. Width 20 leaves the peak at five tiles.
    input.aicCoreNum = 35;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(result.fdActiveCoreNum, 32);
    EXPECT_EQ(result.decodePerCoreTaskNum, 18);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Arch92ReducesShortFdMergeAtEqualPeakTiles)
{
    auto input = MakeDecodeInput();
    input.numQHeads = 16;
    input.headDim = 192;
    input.maxQSeqLen = 1;
    input.qBlockStorageNum = 4;
    input.batchSize = 4;
    input.qSeqLens.assign(4, 1);
    input.blockShapeY = 8;
    input.blockIndexStride = 513;
    input.validBlockNums.assign(4, 513);
    for (const bool arch92 : {false, true}) {
        input.arch = arch92 ? GbsaSchedule::ScheduleArch::ARCH92 : GbsaSchedule::ScheduleArch::LEGACY;
        input.aicCoreNum = arch92 ? 64 : 32;
        ScheduleResult result;
        ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
        ASSERT_EQ(result.decodePerCoreTaskNum, arch92 ? 64 : 65);
        ASSERT_EQ(result.fdActiveCoreNum, arch92 ? 33 : 32);

        // Each short query fits a single KV tile. Only A6 bypasses the merge.
        input.validBlockNums.assign(4, 16);
        ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
        ASSERT_EQ(result.fdActiveCoreNum, arch92 ? 0 : 13);
        if (arch92) {
            EXPECT_EQ(result.saUsedCoreNum, 4);
            EXPECT_EQ(result.combineTaskNum, 0);
            EXPECT_EQ(result.fdScheduleFlags & FD_SCHEDULE_ENABLED, 0);
        }
        input.validBlockNums.assign(4, 513);
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Arch92ShortFdChargesResidual)
{
    auto input = MakeDecodeInput();
    input.arch = GbsaSchedule::ScheduleArch::ARCH92;
    input.aicCoreNum = 64;
    input.numQHeads = 12;
    input.headDim = 256;
    input.qBlockStorageNum = input.maxQSeqLen = 4;
    input.qSeqLens = {4};
    input.blockShapeY = 4;
    input.residualBlockMode = 1;
    input.blockIndexStride = 512;
    input.validBlockNums = {513, 513, 513, 512};
    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    const auto original = EstimateArch92Fd(input, result, 33);
    const auto selected = EstimateArch92Fd(input, result, result.decodePerCoreTaskNum);
    EXPECT_EQ(result.fdActiveCoreNum, 32);
    EXPECT_EQ(result.fdPartialTaskNum, 35);
    EXPECT_EQ(selected.peakTiles, original.peakTiles);
    EXPECT_LT(selected.maxFanIn, original.maxFanIn);
    EXPECT_LT(selected.bytes, original.bytes);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Arch92ShortMtpAvoidsTwoWayTwoTileMerge)
{
    auto input = MakeDecodeInput();
    input.arch = GbsaSchedule::ScheduleArch::ARCH92;
    input.aicCoreNum = 64;
    input.numQHeads = 16;
    input.batchSize = 4;
    input.maxQSeqLen = 3;
    input.qBlockStorageNum = input.batchSize * input.maxQSeqLen;
    input.qSeqLens.assign(input.batchSize, input.maxQSeqLen);
    input.blockIndexStride = 32; // The effective sparse count drives the decision.
    input.validBlockNums.assign(input.qBlockStorageNum, 16);
    ScheduleResult result;
    for (int64_t quant : {0, 5}) {
        input.quantType = quant;
        ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(result.saUsedCoreNum, 12);
        EXPECT_EQ(result.fdActiveCoreNum, 0);
        EXPECT_EQ(result.fdPartialTaskNum, 0);
        EXPECT_EQ(result.combineTaskNum, 0);
        EXPECT_EQ(result.fdScheduleFlags & FD_SCHEDULE_ENABLED, 0);
        std::array<MetadataType, METADATA_TOTAL_SIZE> words{};
        ASSERT_EQ(EncodeMetadata(result, words.data(), words.size()), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(words[FD_SCHEDULE_FLAGS_INDEX] & FD_SCHEDULE_ENABLED, 0);
    }

    // The same sparse work in single-token decode still uses FD.
    input.maxQSeqLen = 1;
    input.batchSize = input.qBlockStorageNum;
    input.qSeqLens.assign(input.batchSize, 1);
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(result.fdActiveCoreNum, 24);
    EXPECT_EQ(result.decodePerCoreTaskNum, 8);
    EXPECT_EQ(result.combineTaskNum, 12);

    // Changing the MTP shape leaves the decision dependent on the actual split.
    input.batchSize = 6;
    input.maxQSeqLen = 2;
    input.qSeqLens.assign(input.batchSize, 2);
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(result.fdActiveCoreNum, 0);
    input.validBlockNums.back()--;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_GT(result.fdActiveCoreNum, 0);
    input.validBlockNums.assign(input.qBlockStorageNum, 32);
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_GT(result.fdActiveCoreNum, 0);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Arch92AlignsShortFdWithoutExtraPartials)
{
    auto input = MakeDecodeInput();
    input.numQHeads = 16;
    input.qBlockStorageNum = 4;
    input.validBlockNums.assign(4, 16);
    for (int64_t length : {1, 4}) {
        input.maxQSeqLen = length;
        input.batchSize = 4 / length;
        input.qSeqLens.assign(input.batchSize, length);
        for (int64_t quant : {0, 5}) {
            input.quantType = quant;
            input.arch = GbsaSchedule::ScheduleArch::ARCH92;
            input.aicCoreNum = 64;
            ScheduleResult result;
            ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
            ASSERT_EQ(result.fdActiveCoreNum, 16);
            ASSERT_EQ(result.decodePerCoreTaskNum, 4);
            ASSERT_EQ(result.fdPartialTaskNum, 16);
            ASSERT_EQ(result.combineTaskNum, 4);
            for (int64_t core = 0; core < result.fdActiveCoreNum; ++core) {
                const auto& entry = result.decodeSchedules[core];
                EXPECT_EQ(entry.baseTaskStart, core / 4);
                EXPECT_EQ(entry.baseTaskEnd, core / 4 + 1);
                EXPECT_EQ(entry.firstBlockStart, core % 4 * 4);
                EXPECT_EQ(entry.lastBlockEnd, core % 4 * 4 + 4);
            }
            for (int64_t task = 0; task < result.combineTaskNum; ++task) {
                EXPECT_EQ(result.combineSchedules[task].partialCount, 4);
                EXPECT_EQ(result.combineSchedules[task].firstCore, task * 4);
            }
            input.aicCoreNum = 15;
            ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
            EXPECT_EQ(result.fdActiveCoreNum, 13);
            input.arch = GbsaSchedule::ScheduleArch::LEGACY;
            input.aicCoreNum = 32;
            ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
            EXPECT_EQ(result.decodePerCoreTaskNum, 5);
        }
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Arch92KeepsShortFdWidthWhenAlignmentAddsPartials)
{
    auto input = MakeDecodeInput();
    input.arch = GbsaSchedule::ScheduleArch::ARCH92;
    input.aicCoreNum = 64;
    input.maxQSeqLen = 1;
    input.qBlockStorageNum = 1;
    input.qSeqLens = {1};
    input.blockIndexStride = 52;
    input.validBlockNums = {52};
    // Rounding five blocks down to four would increase the merge from 11 to 13 splits.
    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(result.decodePerCoreTaskNum, 5);
    EXPECT_EQ(result.fdPartialTaskNum, 11);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Arch92PreservesTndAndPaddedFdPolicy)
{
    auto input = MakeDecodeInput();
    input.arch = GbsaSchedule::ScheduleArch::ARCH92;
    input.isTnd = true;
    input.aicCoreNum = 64;
    input.numQHeads = 12;
    input.headDim = 256;
    input.maxQSeqLen = 1;
    input.qBlockStorageNum = 4;
    input.batchSize = 4;
    input.qSeqLens.assign(4, 1);
    input.blockShapeY = 4;
    input.blockIndexStride = 512;
    input.validBlockNums.assign(4, 512);
    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    ASSERT_EQ(result.fdActiveCoreNum, 32);
    ASSERT_EQ(result.fdPartialTaskNum, 32);
    input.isTnd = false;
    input.maxQSeqLen = 8;
    input.qBlockStorageNum = 32;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    ASSERT_EQ(result.fdActiveCoreNum, 32);
    const auto narrow = EstimateArch92Fd(input, result, 64);
    const auto wide = EstimateArch92Fd(input, result, 32);
    ASSERT_EQ(narrow.peakTiles, wide.peakTiles);
    ASSERT_GT(wide.bytes, narrow.bytes);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, DecodeShapeConstraints)
{
    for (int64_t headDim : {1, 64, 127, 128, 129, 256, 257, 384, 511, 512}) {
        ScheduleInput input = MakeDecodeInput();
        ScheduleResult result;
        input.headDim = headDim;
        ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
        ASSERT_GT(result.fdActiveCoreNum, 0);
    }
    ScheduleInput input = MakeDecodeInput();
    ScheduleResult result;
    input.headDim = UNSUPPORTED_DIM;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    ASSERT_EQ(result.fdActiveCoreNum, 0);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, GeneralizedYUsesFdSchedule)
{
    for (int64_t y = 1; y <= 128; ++y) {
        ScheduleInput input = MakeDecodeInput();
        input.blockShapeY = y;
        ScheduleResult result;
        ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
        ASSERT_GT(result.fdActiveCoreNum, 0);
        ASSERT_NE(static_cast<uint32_t>(result.fdScheduleFlags) & FD_SCHEDULE_ENABLED, 0U);
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, ZeroCountsKeepFdSchedulingSlots)
{
    ScheduleInput input = MakeInput();
    input.batchSize = 1;
    input.maxQSeqLen = DEFAULT_MAX_Q_SEQ_LEN;
    input.numQHeads = 1;
    input.numKvHeads = 1;
    input.aicCoreNum = DECODE_AIC_CORE_NUM;
    input.qSeqLens = {DEFAULT_MAX_Q_SEQ_LEN};
    input.validBlockNums = {0, DECODE_FIRST_BLOCK_NUM, DECODE_SECOND_BLOCK_NUM};
    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    ASSERT_EQ(result.blockPrefix[0], 0);
    ASSERT_EQ(result.blockPrefix[1], 1);
    ASSERT_EQ(result.blockPrefix[DECODE_Q_BLOCK_STORAGE_NUM], DECODE_FIRST_BLOCK_NUM + 1);
    ASSERT_EQ(result.blockPrefix[DEFAULT_MAX_Q_SEQ_LEN], DECODE_TOTAL_VALID_BLOCK_NUM + 1);
    ASSERT_GT(result.fdActiveCoreNum, 0);
    ASSERT_EQ(result.decodeSchedules[0].baseTaskStart, 0);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, FdCoversEmptyTasksAtEachPosition)
{
    for (const auto& counts :
         {std::vector<int64_t>{0, 12, 3}, std::vector<int64_t>{12, 0, 3}, std::vector<int64_t>{12, 3, 0}}) {
        ScheduleInput input = MakeDecodeInput();
        input.qSeqLens = {3};
        input.maxQSeqLen = 3;
        input.qBlockStorageNum = 3;
        input.validBlockNums = counts;
        ScheduleResult result;
        ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
        ASSERT_GT(result.fdActiveCoreNum, 0);
        std::array<int, 3> visits{};
        for (int64_t core = 0; core < result.fdActiveCoreNum; ++core) {
            const auto& schedule = result.decodeSchedules[core];
            for (int64_t task = schedule.baseTaskStart; task < schedule.baseTaskEnd; ++task) {
                ASSERT_GE(task, 0);
                ASSERT_LT(task, 3);
                ++visits[static_cast<size_t>(task)];
            }
        }
        for (size_t task = 0; task < counts.size(); ++task) {
            ASSERT_GT(visits[task], 0);
            if (counts[task] == 0) {
                EXPECT_EQ(visits[task], 1);
            }
        }
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, AllEmptyTasksKeepNormalScheduling)
{
    ScheduleInput input = MakeDecodeInput();
    input.validBlockNums = {0, 0};
    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(result.fdActiveCoreNum, 0);
    EXPECT_EQ(static_cast<uint32_t>(result.fdScheduleFlags) & FD_SCHEDULE_ENABLED, 0U);
    EXPECT_EQ(result.saTotalTaskNum, 2);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, SparseBlockCapacityUpTo256)
{
    ScheduleInput lhs = MakeDecodeInput();
    lhs.blockIndexStride = DECODE_FIRST_BLOCK_NUM;
    ScheduleInput rhs = lhs;
    rhs.blockIndexStride = MAX_BLOCK_CAPACITY;
    ScheduleResult lhsResult;
    ScheduleResult rhsResult;
    ASSERT_EQ(BuildSchedule(lhs, lhsResult), BSAScheduleStatus::BSA_SUCCESS);
    ASSERT_EQ(BuildSchedule(rhs, rhsResult), BSAScheduleStatus::BSA_SUCCESS);
    ASSERT_TRUE(lhsResult.fdActiveCoreNum > 0);
    ASSERT_EQ(rhsResult.fdActiveCoreNum, lhsResult.fdActiveCoreNum);
    ASSERT_EQ(rhsResult.decodePerCoreTaskNum, lhsResult.decodePerCoreTaskNum);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, ActiveCoreCapacityAcrossBaseTasks)
{
    ScheduleInput input = MakeDecodeInput();
    input.maxQSeqLen = ACTIVE_BASE_TASK_NUM;
    input.qBlockStorageNum = ACTIVE_BASE_TASK_NUM;
    input.aicCoreNum = ACTIVE_AIC_CORE_NUM;
    input.qSeqLens = {ACTIVE_BASE_TASK_NUM};
    input.validBlockNums.assign(ACTIVE_BASE_TASK_NUM, ACTIVE_VALID_BLOCK_NUM);

    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    ASSERT_TRUE(result.fdActiveCoreNum > ACTIVE_VALID_BLOCK_NUM);
    ASSERT_TRUE(result.fdActiveCoreNum <= input.aicCoreNum);
    ASSERT_EQ(result.combineTaskNum, ACTIVE_BASE_TASK_NUM);
    int64_t partialTaskNum = 0;
    for (int64_t task = 0; task < result.combineTaskNum; ++task) {
        const auto& combine = result.combineSchedules[static_cast<size_t>(task)];
        ASSERT_TRUE(combine.partialCount > 1);
        ASSERT_TRUE(combine.partialCount <= static_cast<int64_t>(MAX_FD_PARTIAL_PER_BASE_TASK));
        ASSERT_TRUE(combine.firstCore + combine.partialCount <= result.fdActiveCoreNum);
        partialTaskNum += combine.partialCount;
    }
    ASSERT_EQ(result.fdPartialTaskNum, partialTaskNum);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, PartialTaskNumCanExceedActiveCoreNum)
{
    ScheduleInput input = MakeDecodeInput();
    input.aicCoreNum = PARTIAL_AIC_CORE_NUM;
    input.validBlockNums.assign(DECODE_Q_BLOCK_STORAGE_NUM, PARTIAL_VALID_BLOCK_NUM);

    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    ASSERT_EQ(result.fdActiveCoreNum, PARTIAL_ACTIVE_CORE_NUM);
    ASSERT_EQ(result.combineTaskNum, PARTIAL_COMBINE_TASK_NUM);
    ASSERT_EQ(result.fdPartialTaskNum, PARTIAL_TASK_NUM);
    ASSERT_TRUE(result.fdPartialTaskNum > result.fdActiveCoreNum);
    ASSERT_EQ(result.fdPartialTaskNum, static_cast<int64_t>(input.validBlockNums.size()) + result.fdActiveCoreNum - 1);
    ASSERT_TRUE(result.fdPartialTaskNum <= GetHostFdPartialCapacity(static_cast<uint32_t>(input.aicCoreNum)));
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, PartialWorkspaceUpperBound)
{
    ASSERT_EQ(GetHostFdPartialCapacity(0U), 0U);
    ASSERT_EQ(GetHostFdPartialCapacity(HOST_CAPACITY_AIC_CORE_NUM), HOST_PARTIAL_CAPACITY);
    for (uint32_t aicCoreNum = 1U; aicCoreNum <= MAX_FD_ACTIVE_CORE_NUM; ++aicCoreNum) {
        const uint32_t maxNonEmptyBaseTaskNum =
            (aicCoreNum * FD_BASE_TASK_RATIO_NUMERATOR - 1U) / FD_BASE_TASK_RATIO_DENOMINATOR;
        const uint32_t hostCapacity = GetHostFdPartialCapacity(aicCoreNum);
        for (uint32_t baseTaskNum = 1U; baseTaskNum <= maxNonEmptyBaseTaskNum; ++baseTaskNum) {
            for (int64_t validBlockNum = 1; validBlockNum <= ACTIVE_VALID_BLOCK_NUM; ++validBlockNum) {
                ScheduleInput input = MakeDecodeInput();
                input.maxQSeqLen = baseTaskNum;
                input.qBlockStorageNum = baseTaskNum;
                input.aicCoreNum = aicCoreNum;
                input.qSeqLens = {baseTaskNum};
                input.validBlockNums.assign(baseTaskNum, validBlockNum);

                ScheduleResult result;
                ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
                if ((static_cast<uint32_t>(result.fdScheduleFlags) & FD_SCHEDULE_ENABLED) == 0U) {
                    continue;
                }
                const int64_t actualIntersectionUpperBound =
                    static_cast<int64_t>(baseTaskNum) + result.fdActiveCoreNum - 1;
                ASSERT_TRUE(result.fdPartialTaskNum <= actualIntersectionUpperBound);
                ASSERT_TRUE(result.fdPartialTaskNum <= hostCapacity);
                for (int64_t combineIdx = 0; combineIdx < result.combineTaskNum; ++combineIdx) {
                    const auto& combine = result.combineSchedules[static_cast<size_t>(combineIdx)];
                    ASSERT_TRUE(combine.partialStart >= 0);
                    ASSERT_TRUE(combine.partialStart + combine.partialCount <= result.fdPartialTaskNum);
                }
            }
        }
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnpackedInternalTaskModel)
{
    ScheduleInput input = MakeInput();
    input.batchSize = 1;
    input.maxQSeqLen = 1;
    input.qSeqLens = {1};
    input.isPackedGQA = UNPACKED_GQA;
    input.validBlockNums.assign(DEFAULT_NUM_Q_HEADS, 0);
    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    ASSERT_EQ(result.sparseHeadNum, DEFAULT_NUM_Q_HEADS);
    ASSERT_EQ(result.saTotalTaskNum, DEFAULT_NUM_Q_HEADS);

    TaskInfo task;
    ASSERT_EQ(DecodeTask(input, result, UNPACKED_TASK_INDEX, task), BSAScheduleStatus::BSA_SUCCESS);
    ASSERT_EQ(task.sparseHeadIdx, UNPACKED_TASK_INDEX);
    ASSERT_EQ(task.qHeadStart, UNPACKED_TASK_INDEX);
    ASSERT_EQ(task.qHeadCount, 1);
    ASSERT_EQ(task.kvHeadIdx, 1);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, InvalidBlockCount)
{
    ScheduleInput input = MakeInput();
    input.validBlockNums[0] = input.blockIndexStride + 1;
    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_INVALID_PARAM);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, ResidualBlockExtendsVirtualCapacity)
{
    ScheduleInput input = MakeInput();
    input.residualBlockMode = 1;
    input.validBlockNums[0] = input.blockIndexStride + 1;
    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    ASSERT_EQ(result.blockPrefix[1], input.blockIndexStride + 1);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, TndSeqUsedUsesStorageOffsets)
{
    auto input = MakeInput();
    input.numKvHeads = 1;
    input.qBlockStorageNum = 8;
    const int64_t cuQ[] = {0, 4, 8};
    const int32_t usedQ[] = {2, 3};
    const int32_t usedKv[] = {1024, 1024};
    const int32_t counts[] = {1, 2, -1, -1, 5, 6, 7, -1}; // Padding must never be read.
    ASSERT_TRUE(BuildSequenceLayout({cuQ, usedQ, nullptr, usedKv}, 3, input));
    EXPECT_EQ(input.qSeqLens, (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(input.qStorageBlockStarts, (std::vector<int64_t>{0, 4}));
    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, counts, result), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(input.validBlockNums, (std::vector<int64_t>{1, 2, 5, 6, 7}));
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, SchedulerAllowsUnspecifiedMaxQSeqLen)
{
    ScheduleInput input = MakeInput();
    input.maxQSeqLen = UNSPECIFIED_MAX_Q_SEQ_LEN;
    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    ASSERT_EQ(result.totalQTokenNum, DEFAULT_TOTAL_Q_TOKEN_NUM);
    ASSERT_EQ(result.saTotalTaskNum, DEFAULT_SA_TASK_NUM);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, TndQSeqValidation)
{
    auto input = MakeInput();
    input.qBlockStorageNum = 8;
    const int64_t cuQ[] = {0, 4, 8};
    const int64_t decreasing[] = {0, 4, 3};
    const int64_t nonzeroStart[] = {1, 4, 8};
    const int32_t tooLong[] = {5, 3};
    const int32_t usedKv[] = {128, 128};
    ASSERT_TRUE(BuildSequenceLayout({cuQ, nullptr, nullptr, usedKv}, -1, input));
    EXPECT_EQ(input.qSeqLens, (std::vector<int64_t>{4, 4}));
    EXPECT_FALSE(BuildSequenceLayout({cuQ, tooLong, nullptr, usedKv}, 0, input));
    EXPECT_FALSE(BuildSequenceLayout({decreasing, nullptr, nullptr, usedKv}, 0, input));
    EXPECT_FALSE(BuildSequenceLayout({nonzeroStart, nullptr, nullptr, usedKv}, 0, input));
    input.qBlockStorageNum = 7;
    EXPECT_FALSE(BuildSequenceLayout({cuQ, nullptr, nullptr, usedKv}, 0, input));
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, TndUnionChecksTokensBeforePackingGroups)
{
    auto input = MakeInput();
    input.arch = GbsaSchedule::ScheduleArch::ARCH35;
    input.maskType = GbsaSchedule::MASK_UNION;
    input.blockShapeX = 8;
    input.blockShapeY = 16;
    input.batchSize = 3;
    input.qBlockStorageNum = 4;
    input.blockIndexStride = 4;
    const int64_t cuQ[] = {0, 16, 20, 36};
    const int32_t usedQ[] = {9, 0, 8};
    const int32_t usedKv[] = {128, 128, 128};
    const int32_t counts[] = {1, 2, 3, -1, 4, 3, 2, -1};
    const std::array<int32_t, 32> ids{};
    input.sparseBlockIdx = ids.data();

    // Even if two lengths round up to the same number of groups, the token bound still applies.
    EXPECT_FALSE(BuildSequenceLayout({cuQ, nullptr, nullptr, usedKv}, 9, input));
    EXPECT_FALSE(BuildSequenceLayout({cuQ, usedQ, nullptr, usedKv}, 8, input));
    ASSERT_TRUE(BuildSequenceLayout({cuQ, usedQ, nullptr, usedKv}, 9, input));
    EXPECT_EQ(input.maxQSeqLen, 2);
    EXPECT_EQ(input.maxSingleBatchQ, 36);
    EXPECT_EQ(input.qSeqLens, (std::vector<int64_t>{2, 0, 1}));
    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, counts, result), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(result.qLogicalStarts, (std::vector<int64_t>{0, 2, 2, 3}));
    EXPECT_EQ(input.validBlockNums, (std::vector<int64_t>{1, 4, 2, 3, 3, 2}));
    input.qBlockStorageNum = 2;
    EXPECT_EQ(BuildSchedule(input, counts, result), BSAScheduleStatus::BSA_INVALID_PARAM);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, MetadataEncoding)
{
    ScheduleInput input = MakeDecodeInput();
    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    std::array<MetadataType, METADATA_TOTAL_SIZE> metadata{};
    ASSERT_EQ(EncodeMetadata(result, metadata.data(), metadata.size()), BSAScheduleStatus::BSA_SUCCESS);
    ASSERT_EQ(metadata[MAGIC_INDEX], METADATA_MAGIC);
    ASSERT_EQ(metadata[VERSION_INDEX], METADATA_VERSION);
    ASSERT_EQ(metadata[METADATA_USED_SIZE_INDEX], static_cast<int32_t>(METADATA_USED_SIZE));
    ASSERT_EQ(metadata[SA_USED_CORE_NUM_INDEX], DECODE_Q_BLOCK_STORAGE_NUM);
    ASSERT_EQ(metadata[SA_TOTAL_TASK_NUM_INDEX], DECODE_Q_BLOCK_STORAGE_NUM);
    ASSERT_EQ(metadata[FD_ACTIVE_CORE_NUM_INDEX], DECODE_ACTIVE_CORE_NUM);
    ASSERT_EQ(metadata[DECODE_PER_CORE_TASK_NUM_INDEX], DECODE_PER_CORE_TASK_NUM);
    ASSERT_EQ(metadata[COMBINE_TASK_NUM_INDEX], 1);
    ASSERT_EQ(metadata[FD_SCHEDULE_FLAGS_INDEX], static_cast<int32_t>(FD_SCHEDULE_ENABLED | FD_ACTUAL_BLOCK_PREFIX));
    ASSERT_EQ(metadata[FD_TOTAL_FLAT_TASK_NUM_INDEX], DECODE_TOTAL_VALID_BLOCK_NUM);
    ASSERT_EQ(metadata[FD_PARTIAL_TASK_NUM_INDEX], DECODE_COMBINE_PARTIAL_COUNT);
    ASSERT_EQ(metadata[CONFIG_SIGNATURE_INDEX], static_cast<int32_t>(result.configSignature));
    ASSERT_EQ(metadata[GetDecodeScheduleIndex(DECODE_FIFTH_CORE_INDEX, DECODE_BASE_TASK_START_INDEX)], 1);
    ASSERT_EQ(metadata[GetCombineScheduleIndex(0, COMBINE_BASE_TASK_INDEX)], 0);
    ASSERT_EQ(metadata[GetCombineScheduleIndex(0, COMBINE_PARTIAL_COUNT_INDEX)], DECODE_COMBINE_PARTIAL_COUNT);
    ASSERT_EQ(metadata[METADATA_USED_SIZE], 0);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, ScheduleInputDefaultsMatchInterface)
{
    ScheduleInput input;
    EXPECT_EQ(input.residualBlockMode, 0);
    EXPECT_EQ(input.isConsistentTopk, 0);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, OptionalMxfp8EffectiveCountRange)
{
    for (const int64_t capacity : {513, 514, 1024, 8193}) {
        auto input = MakeInput();
        input.headDim = 192;
        input.quantType = 6;
        input.blockIndexStride = capacity;
        input.validBlockNums.assign(input.validBlockNums.size(), 512);
        ScheduleResult result;
        ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
        std::array<MetadataType, METADATA_TOTAL_SIZE> metadata{};
        ASSERT_EQ(EncodeMetadata(result, metadata.data(), metadata.size()), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(metadata[PACKED_COUNT_RANGE_TAG_INDEX], PACKED_COUNT_RANGE_TAG);
        EXPECT_EQ(metadata[MIN_SPARSE_COUNT_INDEX], 512);
        EXPECT_EQ(metadata[MAX_SPARSE_COUNT_INDEX], 512);

        // An empty batch contributes no padded counts; every logical head/query
        // in the other batches contributes, including zero and large counts.
        input.batchSize = 3;
        input.qSeqLens = {2, 0, 1};
        input.validBlockNums = {0, 1, 512, 513, capacity, 64};
        ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
        ASSERT_EQ(EncodeMetadata(result, metadata.data(), metadata.size()), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(metadata[MIN_SPARSE_COUNT_INDEX], 0);
        EXPECT_EQ(metadata[MAX_SPARSE_COUNT_INDEX], capacity);

        input.quantType = 0;
        ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
        ASSERT_EQ(EncodeMetadata(result, metadata.data(), metadata.size()), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(metadata[PACKED_COUNT_RANGE_TAG_INDEX], 0);
        EXPECT_EQ(metadata[MIN_SPARSE_COUNT_INDEX], 0);
        EXPECT_EQ(metadata[MAX_SPARSE_COUNT_INDEX], 0);
    }
    auto empty = MakeInput();
    empty.quantType = 6;
    empty.headDim = 192;
    empty.qSeqLens = {0, 0};
    empty.validBlockNums.clear();
    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(empty, result), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_TRUE(result.hasPackedCountRange);
    EXPECT_EQ(result.minSparseCount, 0);
    EXPECT_EQ(result.maxSparseCount, 0);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, ConfigSignatureTracksResidualAndConsistentTopk)
{
    ScheduleInput base = MakeDecodeInput();
    ScheduleResult baseResult;
    ASSERT_EQ(BuildSchedule(base, baseResult), BSAScheduleStatus::BSA_SUCCESS);
    const uint32_t baseSignature = baseResult.configSignature;
    EXPECT_EQ(baseSignature, CalculateConfigSignature(base));

    ScheduleInput residualChanged = MakeDecodeInput();
    residualChanged.residualBlockMode = 1;
    EXPECT_NE(CalculateConfigSignature(residualChanged), baseSignature);

    ScheduleInput topkChanged = MakeDecodeInput();
    topkChanged.isConsistentTopk = 1;
    EXPECT_NE(CalculateConfigSignature(topkChanged), baseSignature);

    // The reserved topk flag affects the signature, but not scheduling.
    ScheduleResult topkResult;
    ASSERT_EQ(BuildSchedule(topkChanged, topkResult), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(topkResult.blockPrefix, baseResult.blockPrefix);
    EXPECT_EQ(topkResult.saUsedCoreNum, baseResult.saUsedCoreNum);
    EXPECT_EQ(topkResult.saTotalTaskNum, baseResult.saTotalTaskNum);
    EXPECT_EQ(topkResult.fdPartialTaskNum, baseResult.fdPartialTaskNum);
    EXPECT_EQ(topkResult.combineTaskNum, baseResult.combineTaskNum);
    EXPECT_NE(topkResult.configSignature, baseSignature);
}

} // namespace

class Fp8FdScheduleTest : public testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {};

TEST_P(Fp8FdScheduleTest, PreservesBaseTasksAndSparseRangeSchedule)
{
    const auto [quantType, blockY, maskType] = GetParam();
    ScheduleInput input = MakeDecodeInput();
    input.headDim = blockY == 4 ? 256 : 192;
    input.blockShapeY = blockY;
    input.blockIndexStride = 513;
    input.validBlockNums.assign(DECODE_Q_BLOCK_STORAGE_NUM, 513);
    input.maskType = maskType;
    ScheduleResult baseline;
    ASSERT_EQ(BuildSchedule(input, baseline), BSAScheduleStatus::BSA_SUCCESS);
    ASSERT_NE(static_cast<uint32_t>(baseline.fdScheduleFlags) & FD_SCHEDULE_ENABLED, 0U);

    input.quantType = quantType;
    input.arch = GbsaSchedule::ScheduleArch::ARCH35;
    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_TRUE(result.unified);
    EXPECT_NE(result.configSignature, baseline.configSignature);
    EXPECT_EQ(result.saTotalTaskNum, baseline.saTotalTaskNum);
    EXPECT_EQ(result.saUsedCoreNum, baseline.saUsedCoreNum);
    EXPECT_EQ(result.fdTotalFlatTaskNum, baseline.blockPrefix.back());
    EXPECT_EQ(result.fdScheduleFlags, baseline.fdScheduleFlags | MXFP8_CONTIGUOUS_SCHEDULE | MXFP8_HYBRID_SECTIONS);
    EXPECT_GT(result.fdActiveCoreNum, 0);
    EXPECT_LE(result.fdPartialTaskNum,
              static_cast<int64_t>(GbsaSchedule::UnifiedMinPartialSlots(static_cast<uint32_t>(input.aicCoreNum))));
}

INSTANTIATE_TEST_SUITE_P(Arch35, Fp8FdScheduleTest,
                         testing::Combine(testing::Values(5, 6), testing::Values(4, 8, 16, 32, 64, 128),
                                          testing::Values(0, 1)));

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Mxfp8FdCountAndTaskBoundaries)
{
    for (int64_t dim : {192, 256}) {
        for (int64_t group : {1, 12, 16}) {
            for (int64_t capacity : {11, 12, 512, 513, 8193}) {
                ScheduleInput input = MakeDecodeInput();
                input.quantType = 6;
                input.headDim = dim;
                input.blockShapeY = dim == 192 ? 8 : 4;
                input.numQHeads = group;
                input.blockIndexStride = capacity;
                input.validBlockNums = {capacity, 0};
                ScheduleResult result;
                ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
                EXPECT_EQ((result.fdScheduleFlags & FD_SCHEDULE_ENABLED) != 0, capacity >= 512);
                EXPECT_EQ(result.saTotalTaskNum, 2);
                EXPECT_EQ(result.fdTotalFlatTaskNum, capacity);
                EXPECT_LE(result.fdPartialTaskNum, GetHostFdPartialCapacity(input.aicCoreNum));
                if (capacity < 512) {
                    continue;
                }
                // Empty rows retain an owner without adding work to the block prefix.
                int64_t expectedStart = 0;
                const auto sections = ReadL2Records(result.sectionData);
                const auto& section = sections.at(0);
                for (int64_t core = 0; core < result.fdActiveCoreNum; ++core) {
                    const auto s = ReadCore(result, section, core);
                    const int64_t start = BlocksBefore(result, s.baseTaskStart) + s.firstBlockStart;
                    const int64_t end = BlocksBefore(result, s.baseTaskEnd - 1) + s.lastBlockEnd;
                    EXPECT_EQ(start, expectedStart);
                    EXPECT_GT(end, start);
                    expectedStart = end;
                }
                EXPECT_EQ(expectedStart, result.fdTotalFlatTaskNum);
            }
        }
    }
    for (int64_t tasks : {0, 9, 10}) {
        ScheduleInput input = MakeDecodeInput();
        input.quantType = 6;
        input.headDim = 256;
        input.blockShapeY = 4;
        input.blockIndexStride = 512;
        input.maxQSeqLen = 10;
        input.qBlockStorageNum = 10;
        input.qSeqLens = {tasks};
        input.validBlockNums.assign(tasks, 512);
        ScheduleResult result;
        ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ((result.fdScheduleFlags & FD_SCHEDULE_ENABLED) != 0, tasks > 0);
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Mxfp8FdSkipsInsufficientPackedWork)
{
    ScheduleInput input = MakeDecodeInput();
    input.headDim = 256;
    input.blockShapeY = 4;
    input.numQHeads = 12;
    input.maxQSeqLen = 8;
    input.qBlockStorageNum = 8;
    input.qSeqLens = {8};
    input.validBlockNums = {0, 1, 1, 12, 1, 12, 12, 31};
    for (int64_t capacity : {512, 513, 8193}) {
        input.blockIndexStride = capacity;
        input.quantType = 0;
        ScheduleResult unquantized;
        ASSERT_EQ(BuildSchedule(input, unquantized), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_NE(unquantized.fdScheduleFlags & FD_SCHEDULE_ENABLED, 0U);
        input.quantType = 6;
        ScheduleResult quantized;
        ASSERT_EQ(BuildSchedule(input, quantized), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(quantized.fdScheduleFlags & FD_SCHEDULE_ENABLED, 0U);
        EXPECT_EQ(quantized.blockPrefix.back(),
                  std::accumulate(input.validBlockNums.begin(), input.validBlockNums.end(), int64_t{0}));
        EXPECT_EQ(quantized.fdPartialTaskNum, 0);
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnionNeverBuildsFdSchedule)
{
    constexpr int64_t kUnionSize = 8;
    ScheduleInput input = MakeDecodeInput();
    input.maskType = 0;
    input.blockShapeX = 1;
    input.blockIndexStride = 512;
    input.validBlockNums.assign(input.qBlockStorageNum, 512);
    ScheduleResult regular;
    ASSERT_EQ(BuildSchedule(input, regular), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_GT(regular.fdActiveCoreNum, 0);
    // Union feeds unionSize as blockShapeX; X=1 with maskType=3 is rejected.
    input.maskType = 3;
    input.blockShapeX = kUnionSize;
    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(result.saTotalTaskNum, regular.saTotalTaskNum);
    EXPECT_NE(result.configSignature, regular.configSignature);
    EXPECT_EQ(result.fdActiveCoreNum, 0);
    EXPECT_EQ(result.combineTaskNum, 0);
    EXPECT_EQ(result.fdPartialTaskNum, 0);
    EXPECT_EQ(result.fdScheduleFlags, FD_ACTUAL_BLOCK_PREFIX);
}

// Runtime AICPU feeds unionSize as blockShapeX. Signature must
// accept X=8 and differ from maskType=0 (X=1) so kernel ValidateMetadata can
// match tiling->blockShapeX without colliding with non-causal metadata.
TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnionRuntimeBlockShapeXAccepted)
{
    constexpr int64_t kUnionSize = 8;
    ScheduleInput input = MakeDecodeInput();
    input.maskType = 0;
    input.blockShapeX = 1;
    input.blockIndexStride = 16;
    input.qBlockStorageNum = 2;
    input.qSeqLens = {2};
    input.validBlockNums = {4, 4};
    ScheduleResult nonCausal;
    ASSERT_EQ(BuildSchedule(input, nonCausal), BSAScheduleStatus::BSA_SUCCESS);

    input.maskType = 3;
    input.blockShapeX = kUnionSize;
    ScheduleResult unionResult;
    ASSERT_EQ(BuildSchedule(input, unionResult), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(unionResult.saTotalTaskNum, nonCausal.saTotalTaskNum);
    EXPECT_NE(unionResult.configSignature, nonCausal.configSignature);
    EXPECT_EQ(unionResult.fdActiveCoreNum, 0);
    EXPECT_EQ(unionResult.combineTaskNum, 0);

    for (int64_t blockShapeX : {2, 4, 6, 8, 10, 12, 14, 16}) {
        input.blockShapeX = blockShapeX;
        ScheduleResult accepted;
        ASSERT_EQ(BuildSchedule(input, accepted), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(accepted.saTotalTaskNum, unionResult.saTotalTaskNum);
        EXPECT_EQ(accepted.fdActiveCoreNum, 0);
        if (blockShapeX != kUnionSize) {
            EXPECT_NE(accepted.configSignature, unionResult.configSignature);
        }
    }

    for (int64_t blockShapeX : {0, 1, 3, 15, 17, 18}) {
        input.blockShapeX = blockShapeX;
        ScheduleResult rejected;
        EXPECT_EQ(BuildSchedule(input, rejected), BSAScheduleStatus::BSA_INVALID_PARAM);
    }
}

// Union sparse dim1 is capacity: qBlockStorageNum may exceed actual group count.
// saTotalTaskNum follows actual groups; signature still hashes the capacity.
TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnionAcceptsSparseCapacityGreaterThanActualGroups)
{
    constexpr int64_t kUnionSize = 8;
    constexpr int64_t kActualGroups = 2;
    constexpr int64_t kCapacity = 4;
    ScheduleInput input = MakeDecodeInput();
    input.maskType = 3;
    input.blockShapeX = kUnionSize;
    input.blockIndexStride = 16;
    input.qSeqLens = {kActualGroups};
    input.qBlockStorageNum = kCapacity;
    input.validBlockNums = {4, 4};
    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(result.saTotalTaskNum, kActualGroups * DECODE_NUM_KV_HEADS);
    EXPECT_EQ(result.totalQTokenNum, kActualGroups);

    ScheduleInput tight = input;
    tight.qBlockStorageNum = kActualGroups;
    ScheduleResult tightResult;
    ASSERT_EQ(BuildSchedule(tight, tightResult), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(result.saTotalTaskNum, tightResult.saTotalTaskNum);
    EXPECT_NE(result.configSignature, tightResult.configSignature);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnionQuantTypeWhitelist)
{
    constexpr int64_t kUnionSize = 8;
    ScheduleInput input = MakeDecodeInput();
    input.maskType = 3;
    input.blockShapeX = kUnionSize;
    input.headDim = 128;
    input.blockShapeY = 128;

    for (int64_t quantType : {0, 5}) {
        input.quantType = quantType;
        ScheduleResult result;
        EXPECT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS) << "quantType=" << quantType;
    }
    for (int64_t quantType : {-1, 6, 7, 8, 9}) {
        input.quantType = quantType;
        ScheduleResult result;
        EXPECT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_INVALID_PARAM) << "quantType=" << quantType;
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Int8SevenPreservesRegularFdSchedule)
{
    auto input = MakeDecodeInput();
    ScheduleResult regular;
    ASSERT_EQ(BuildSchedule(input, regular), BSAScheduleStatus::BSA_SUCCESS);
    std::array<MetadataType, METADATA_TOTAL_SIZE> expected{};
    ASSERT_EQ(EncodeMetadata(regular, expected.data(), expected.size()), BSAScheduleStatus::BSA_SUCCESS);
    input.quantType = 7;
    ScheduleResult quantized;
    ASSERT_EQ(BuildSchedule(input, quantized), BSAScheduleStatus::BSA_SUCCESS);
    std::array<MetadataType, METADATA_TOTAL_SIZE> actual{};
    ASSERT_EQ(EncodeMetadata(quantized, actual.data(), actual.size()), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(actual, expected);
    EXPECT_NE(actual[FD_SCHEDULE_FLAGS_INDEX] & FD_SCHEDULE_ENABLED, 0);
    EXPECT_EQ(actual[PACKED_COUNT_RANGE_TAG_INDEX], 0);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Mxfp8EncodesSignatureAndFdCoreCount)
{
    auto input = MakeDecodeInput();
    input.qSeqLens = {1};
    input.qBlockStorageNum = 1;
    input.numQHeads = 12;
    input.headDim = 256;
    input.blockShapeY = 4;
    input.blockIndexStride = 512;
    input.validBlockNums = {512};
    input.quantType = GBSA_QUANT_TYPE_MXFP8;
    ScheduleResult mxfp8;
    ASSERT_EQ(BuildSchedule(input, mxfp8), BSAScheduleStatus::BSA_SUCCESS);
    std::array<MetadataType, METADATA_TOTAL_SIZE> metadata{};
    ASSERT_EQ(EncodeMetadata(mxfp8, metadata.data(), metadata.size()), BSAScheduleStatus::BSA_SUCCESS);
    input.quantType = 0;
    const uint32_t legacySignature = CalculateConfigSignature(input);
    EXPECT_EQ(metadata[CONFIG_SIGNATURE_INDEX], static_cast<MetadataType>(HashConfigValue(
                                                    HashConfigValue(legacySignature, 6U), UNIFIED_SECTION_REVISION)));
    EXPECT_EQ(metadata[FD_ACTIVE_CORE_NUM_INDEX], 4); // 2048 visible tokens / KV512.
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Mxfp8FdKv512WorkBoundary)
{
    for (int64_t group : {1, 12, 16}) {
        for (int64_t blockY : {4, 8, 16, 32, 64, 128}) {
            const int64_t tile = 512;
            const int64_t blocksPerTile = tile / blockY;
            const int64_t boundary = blocksPerTile;
            for (int64_t count : {boundary, boundary + 1}) {
                ScheduleInput input = MakeDecodeInput();
                input.quantType = 6;
                input.headDim = blockY == 4 ? 256 : 192;
                input.blockShapeY = blockY;
                input.numQHeads = group;
                input.blockIndexStride = 8193;
                input.validBlockNums = {count, 0};
                ScheduleResult result;
                ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
                EXPECT_EQ((result.fdScheduleFlags & FD_SCHEDULE_ENABLED) != 0, count > boundary);
            }
        }
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Mxfp8FdAlignsGroupsAndCoversMixedCounts)
{
    for (int64_t dim : {192, 256}) {
        for (int64_t group : {12, 16}) {
            ScheduleInput input = MakeDecodeInput();
            input.quantType = 6;
            input.headDim = dim;
            input.blockShapeY = dim == 192 ? 8 : 4;
            input.numQHeads = group;
            input.blockIndexStride = 8193;
            input.maxQSeqLen = 4;
            input.qBlockStorageNum = 4;
            input.qSeqLens = {4};
            input.validBlockNums = {513, 0, 17, 1025};
            ScheduleResult result;
            ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
            ASSERT_NE(result.fdScheduleFlags & FD_SCHEDULE_ENABLED, 0U);
            const int64_t blocksPerGroup = 512 / input.blockShapeY;
            int64_t expectedStart = 0;
            const auto sections = ReadL2Records(result.sectionData);
            const auto& section = sections.at(0);
            for (int64_t core = 0; core < result.fdActiveCoreNum; ++core) {
                const auto schedule = ReadCore(result, section, core);
                const int64_t lastTask = schedule.baseTaskEnd - 1;
                const int64_t start = BlocksBefore(result, schedule.baseTaskStart) + schedule.firstBlockStart;
                const int64_t end = BlocksBefore(result, lastTask) + schedule.lastBlockEnd;
                EXPECT_EQ(start, expectedStart);
                EXPECT_GT(end, start);
                EXPECT_EQ(schedule.firstBlockStart % blocksPerGroup, 0);
                if (schedule.lastBlockEnd < std::max<int64_t>(input.validBlockNums[lastTask], 1)) {
                    EXPECT_EQ(schedule.lastBlockEnd % blocksPerGroup, 0);
                }
                expectedStart = end;
            }
            EXPECT_EQ(expectedStart, result.fdTotalFlatTaskNum);
            EXPECT_LE(result.fdPartialTaskNum, GetHostFdPartialCapacity(input.aicCoreNum));
            for (int64_t combineIdx = 0; combineIdx < result.combineTaskNum; ++combineIdx) {
                const auto& combine = section.combines.at(combineIdx);
                EXPECT_GT(combine.partialCount, 1);
                EXPECT_LE(combine.firstCore + combine.partialCount, result.fdActiveCoreNum);
                for (int64_t core = combine.firstCore; core < combine.firstCore + combine.partialCount; ++core) {
                    const auto schedule = ReadCore(result, section, core);
                    EXPECT_LE(schedule.baseTaskStart, combine.baseTask);
                    EXPECT_GT(schedule.baseTaskEnd, combine.baseTask);
                }
            }
        }
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Mxfp8Q32Q64HeadGroups)
{
    auto input = MakeDecodeInput();
    input.quantType = 6;
    input.headDim = 256;
    input.blockShapeY = 4;
    for (int64_t group : {1, 12, 16, 17, 31, 32, 33, 48, 64, 65, 128}) {
        input.numQHeads = group;
        ScheduleResult result;
        EXPECT_EQ(BuildSchedule(input, result),
                  group <= 64 ? BSAScheduleStatus::BSA_SUCCESS : BSAScheduleStatus::BSA_INVALID_PARAM);
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Mxfp8ResidualFdOwnsVirtualTailExactlyOnce)
{
    for (int64_t y : {4, 8, 16, 32, 64, 128}) {
        auto input = MakeDecodeInput();
        input.quantType = 6;
        input.headDim = y == 4 ? 256 : 192;
        input.blockShapeY = y;
        input.blockIndexStride = 512;
        input.residualBlockMode = 1;
        input.validBlockNums = {513, 1}; // count=C plus tail, and tail only
        ScheduleResult result;
        ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
        ASSERT_NE(result.fdScheduleFlags & FD_SCHEDULE_ENABLED, 0U);
        EXPECT_FALSE(result.hasPackedCountRange);
        std::vector<int> owners(514, 0);
        const auto sections = ReadL2Records(result.sectionData);
        const auto& section = sections.at(0);
        for (int64_t core = 0; core < result.fdActiveCoreNum; ++core) {
            const auto range = ReadCore(result, section, core);
            const int64_t begin = BlocksBefore(result, range.baseTaskStart) + range.firstBlockStart;
            const int64_t end = BlocksBefore(result, range.baseTaskEnd - 1) + range.lastBlockEnd;
            for (int64_t block = begin; block < end; ++block) {
                ASSERT_LT(block, owners.size());
                ++owners[block];
            }
        }
        EXPECT_TRUE(std::all_of(owners.begin(), owners.end(), [](int count) { return count == 1; }));
        // Only tails: physical C must not enable FD or the all-zero shortcut.
        input.validBlockNums = {1, 1};
        ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(result.fdScheduleFlags & FD_SCHEDULE_ENABLED, 0U);
        EXPECT_FALSE(result.hasPackedCountRange);
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Mxfp8ResidualFdUsesVisibleTokens)
{
    auto input = MakeDecodeInput();
    input.quantType = 6;
    input.headDim = 256;
    input.blockShapeY = 4;
    input.blockIndexStride = 512;
    input.residualBlockMode = 1;
    // A short tail completes one tile; the other row contains only its implicit tail.
    input.validBlockNums = {128, 1};
    ScheduleResult result;
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(result.fdScheduleFlags & FD_SCHEDULE_ENABLED, 0U);
    input.validBlockNums = {129, 1}; // A full KV512 plus one residual token in the first row.
    ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_NE(result.fdScheduleFlags & FD_SCHEDULE_ENABLED, 0U);
}

namespace {

std::vector<int32_t> MakeUniformIds(int64_t rows, int64_t topK, int64_t spanBlocks)
{
    std::vector<int32_t> ids(static_cast<size_t>(rows * topK), 0);
    for (int64_t r = 0; r < rows; ++r) {
        int32_t* row = ids.data() + r * topK;
        for (int64_t k = 0; k < topK; ++k) {
            row[k] = static_cast<int32_t>((k * spanBlocks) / topK);
        }
    }
    return ids;
}

ScheduleInput MakeUnifiedInput(int64_t quantType, GbsaSchedule::ScheduleArch arch, int64_t kvHeads, int64_t groupSize,
                               int64_t headDim, int64_t sq, int64_t skv, int64_t blockY, int64_t topK,
                               int64_t maskType = 0, int64_t cores = 32, int64_t blockX = 1)
{
    auto input = MakeDecodeInput();
    input.quantType = quantType;
    input.arch = arch;
    input.numKvHeads = kvHeads;
    input.numQHeads = kvHeads * groupSize;
    input.headDim = headDim;
    input.blockShapeX = blockX;
    input.blockShapeY = blockY;
    input.blockIndexStride = topK;
    input.maskType = maskType;
    input.aicCoreNum = cores;
    input.qSeqLens = {sq};
    input.kvSeqLens = {skv};
    input.maxQSeqLen = sq;
    input.qBlockStorageNum = sq;
    input.qStorageBlockStarts = {0};
    input.validBlockNums.assign(static_cast<size_t>(sq * kvHeads), topK);
    input.metadataCapacity = std::max<size_t>(
        METADATA_TOTAL_SIZE, METADATA_USED_SIZE + static_cast<size_t>(kvHeads) * UNIFIED_MAX_HYBRID_HEAD_SLOTS);
    return input;
}

void ExpectL1Chunks(const std::vector<DecodedSection>& sections, size_t first, int32_t count, int32_t blockEnd,
                    int32_t alignment = 1)
{
    ASSERT_GT(count, 0);
    ASSERT_GT(alignment, 0);
    ASSERT_LE(first, sections.size());
    ASSERT_GE(sections.size() - first, static_cast<size_t>(count));
    int32_t begin = 0;
    for (int32_t i = 0; i < count; ++i) {
        const auto& chunk = sections[first + i];
        EXPECT_EQ(chunk.level, LEVEL_L1);
        EXPECT_EQ(chunk.rowStart, sections[first].rowStart);
        EXPECT_EQ(chunk.rowEnd, sections[first].rowEnd);
        EXPECT_EQ(chunk.splitIdx, i);
        EXPECT_EQ(chunk.splitNum, count);
        EXPECT_EQ(chunk.gBegin, begin);
        EXPECT_GT(chunk.gEnd, chunk.gBegin);
        if (i + 1 < count) {
            EXPECT_EQ(chunk.gEnd % alignment, 0);
        }
        begin = chunk.gEnd;
    }
    EXPECT_EQ(begin, blockEnd);
}

} // namespace

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnifiedCoreLimitWireAndLogicalOrder)
{
    // 1. Q32 uses KV512, Q64 uses KV256. The second logical row is empty.
    const auto checkSplit = [](int64_t group, int64_t dim, int64_t y, int64_t blocksPerTile, int64_t count) {
        SCOPED_TRACE(testing::Message() << "G=" << group << " D=" << dim << " Y=" << y << " count=" << count);
        auto input = MakeUnifiedInput(GBSA_QUANT_TYPE_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, 1, group, dim, 2,
                                      131072, y, 513, 0, 32);
        input.validBlockNums = {count, 0};
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(res.saTotalTaskNum, 2);
        EXPECT_EQ((res.fdScheduleFlags & FD_SCHEDULE_ENABLED) != 0, count > blocksPerTile);
        const auto records = ReadL2Records(res.sectionData);
        ASSERT_EQ(records.size(), 1U);
        const auto& bounds = records.front().bounds;
        ASSERT_GE(bounds.size(), 2U);
        EXPECT_EQ(bounds.front().first, 0);
        EXPECT_EQ(bounds.back().first, 2);
        int64_t covered = 0;
        for (size_t i = 1; i < bounds.size(); ++i) {
            const auto [row, offset] = bounds[i];
            ASSERT_GE(row, 0);
            ASSERT_LE(row, 2);
            EXPECT_EQ(offset % blocksPerTile, 0);
            if (row != 0) {
                EXPECT_EQ(offset, 0);
            }
            const int64_t end = row == 0 ? offset : count;
            EXPECT_GT(end, covered);
            EXPECT_LE(end, count);
            covered = end;
        }
        EXPECT_EQ(covered, count);
    };
    for (int64_t y : {4, 16, 128}) {
        const int64_t threshold = 256 / y;
        checkSplit(64, 256, y, threshold, threshold);
        checkSplit(64, 256, y, threshold, threshold + 1);
    }
    for (int64_t count : {32, 33, 513}) {
        checkSplit(32, 192, 8, 64, count);
        checkSplit(33, 192, 8, 32, count);
    }

    // 2. Worst-case 38-core boundary (37 split tasks -> 74 partials), wire version 11, and 39-core rejection.
    {
        constexpr int64_t cores = 38;
        constexpr int64_t tasks = cores - 1;
        auto input = MakeUnifiedInput(GBSA_QUANT_TYPE_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, 1, 16, 256, tasks,
                                      65536, 16, 128, 0, cores);
        input.validBlockNums.assign(tasks, 64);
        input.validBlockNums.front() = 96;
        input.validBlockNums.back() = 96;
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
        ASSERT_EQ(res.fdActiveCoreNum, cores);
        ASSERT_EQ(res.combineTaskNum, tasks);
        ASSERT_EQ(res.fdPartialTaskNum, 74);
        std::array<int32_t, METADATA_TOTAL_SIZE> words{};
        ASSERT_EQ(EncodeMetadata(res, words.data(), words.size()), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(words[VERSION_INDEX], 11);
        // The v11 payload has 5 header words, 37 two-word cuts and 37 four-word combine records.
        constexpr size_t used = 336U + 5U + 37U * (2U + 4U);
        ASSERT_EQ(words[METADATA_USED_SIZE_INDEX], static_cast<int32_t>(used));
        ASSERT_LE(used, words.size());
        ExpectEmptyLegacySchedules(words.data());
        const std::vector<int32_t> payload(words.begin() + 336, words.begin() + used);
        const auto records = ReadL2Records(payload);
        ASSERT_EQ(records.size(), 1U);
        const auto& rec = records.front();
        EXPECT_EQ(rec.cores, cores);
        ASSERT_EQ(rec.combines.size(), static_cast<size_t>(tasks));
        EXPECT_EQ(rec.combines.back().partialStart, 72);
        EXPECT_EQ(rec.combines.back().partialCount, 2);
        res.fdPartialTaskNum = res.maxPartialCapacity + 1;
        EXPECT_NE(EncodeMetadata(res, words.data(), words.size()), BSAScheduleStatus::BSA_SUCCESS);

        input.aicCoreNum = 39;
        ScheduleResult invalid;
        EXPECT_EQ(BuildSchedule(input, invalid), BSAScheduleStatus::BSA_INVALID_PARAM);
    }

    // 3. Head-major execution ranges preserve logical combine output IDs across variable batches and empty work.
    {
        auto input = MakeInput();
        input.quantType = GBSA_QUANT_TYPE_MXFP8;
        input.headDim = 192;
        input.blockShapeY = 32;
        input.blockIndexStride = 48;
        input.batchSize = 3;
        input.qSeqLens = {0, 2, 1};
        input.aicCoreNum = 3;
        input.validBlockNums = {0, 0, 48, 0, 0, 0};
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
        ASSERT_EQ(res.combineTaskNum, 1);
        const auto sections = ReadL2Records(res.sectionData);
        const auto& combine = sections.at(0).combines.at(0);
        EXPECT_EQ(combine.baseTask, 2);
        EXPECT_EQ(combine.partialCount, 3);
        input.validBlockNums.assign(6, 0);
        ASSERT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(res.fdActiveCoreNum, 1);
        EXPECT_EQ(res.combineTaskNum, 0);
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, EqualTilesWithDifferentCountsAndResidualTail)
{
    using GbsaSchedule::ScheduleArch;
    // A 512-token tile holds 8 blocks. Both rows need 9 tiles, with 1 and 6 blocks in their last tile.
    for (const auto arch : {ScheduleArch::ARCH22, ScheduleArch::ARCH35}) {
        for (int32_t residual : {0, 1}) {
            SCOPED_TRACE(testing::Message() << "arch=" << static_cast<int>(arch) << " residual=" << residual);
            auto in = MakeUnifiedInput(GbsaSchedule::QUANT_NONE, arch, 1, 8, 128, 2, 8193, 64, 70, 0, 20);
            in.residualBlockMode = residual;
            const auto ids = MakeUniformIds(2, 70, 128);
            in.sparseBlockIdx = ids.data();
            const int32_t counts[] = {65 - residual, 70 - residual};
            ScheduleResult result;
            ASSERT_EQ(BuildSchedule(in, counts, result), BSAScheduleStatus::BSA_SUCCESS);
            ASSERT_EQ(in.validBlockNums, (std::vector<int64_t>{65, 70}));
            const auto sections = ReadL2Records(result.sectionData);
            ASSERT_EQ(sections.size(), 1U);
            const auto& section = sections.front();
            ASSERT_EQ(section.cores, 18);
            ASSERT_EQ(section.combines.size(), 2U);
            const GbsaUnified::L2Section parser{result.sectionData.data()};
            ASSERT_EQ(parser.Cores(), 18U);
            ASSERT_EQ(parser.Combines(), 2U);
            EXPECT_EQ(parser.Next(), result.sectionData.data() + result.sectionData.size());
            for (uint32_t row = 0; row < 2; ++row) {
                const auto& record = section.combines[row];
                EXPECT_EQ(record.baseTask, row);
                EXPECT_EQ(record.firstCore, row * 9);
                EXPECT_EQ(record.partialStart, row * 9);
                EXPECT_EQ(record.partialCount, 9);
                EXPECT_TRUE(parser.ValidateRecord(row, 2, 18));
                for (uint32_t tile = 0; tile < 9; ++tile) {
                    const auto core = row * 9 + tile;
                    const auto range = parser.ReadCoreRange(core);
                    EXPECT_EQ(section.bounds[core].first, row);
                    EXPECT_EQ(section.bounds[core].second, 8 * tile);
                    EXPECT_EQ(range.firstRow, row);
                    EXPECT_EQ(range.rowEnd, row + 1);
                    EXPECT_EQ(range.firstBlock, 8 * tile);
                    EXPECT_EQ(range.lastBlock, tile == 8 ? 0 : 8 * (tile + 1));
                    EXPECT_EQ(range.HasBlockStart(row), tile != 0);
                    EXPECT_EQ(range.HasBlockEnd(row), tile != 8);
                }
            }
            EXPECT_FALSE(parser.ValidateRecord(1, 2, 17));
            EXPECT_EQ(parser.ReadCoreRange(18).rowEnd, 0U);
        }
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnifiedValidationOverflowAndEmptyBatch)
{
    // 1. Invalid counts and INT32/INT64 sum overflow.
    {
        auto input = MakeUnifiedInput(GBSA_QUANT_TYPE_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, 1, 2, 192, 2, 8192,
                                      128, 4, 0, 32);
        ScheduleResult res;
        for (int64_t count : {-1, 5}) {
            input.validBlockNums.assign(2, count);
            EXPECT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_INVALID_PARAM);
        }
        input.blockIndexStride = INT64_MAX;
        for (int64_t count : {static_cast<int64_t>(INT32_MAX), static_cast<int64_t>(INT64_MAX)}) {
            input.validBlockNums.assign(2, count);
            EXPECT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_OVERFLOW);
        }
    }

    // 2. Variable batches skip empty requests (kvSeqLens=INT64_MAX) and pack adjacent small heads.
    {
        auto input = MakeUnifiedInput(GBSA_QUANT_TYPE_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, 2, 2, 192, 17, 16384,
                                      128, 1, 0, 3);
        input.batchSize = 4;
        input.qSeqLens = {0, 2, 17, 1};
        input.kvSeqLens = {INT64_MAX, 16384, 49152, 32768};
        input.qBlockStorageNum = 68;
        input.validBlockNums.assign(40, 1);
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
        const auto secs = DecodeAllUnifiedSections(res.sectionData);
        ASSERT_EQ(secs.size(), 3U);
        EXPECT_EQ(secs[0].rowEnd, 21);
        EXPECT_EQ(secs[1].rowEnd, 39);
        EXPECT_EQ(secs[2].rowEnd, 40);

        input.kvSeqLens.front() = -1;
        EXPECT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_INVALID_PARAM);
        input.metadataCapacity = METADATA_TOTAL_SIZE - 1U;
        EXPECT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_METADATA_TOO_SMALL);
    }

    // 3. Fully empty batch encodes only the fixed prefix for residual=0 and residual=1.
    for (int32_t residual : {0, 1}) {
        auto input = MakeUnifiedInput(GBSA_QUANT_TYPE_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, 2, 2, 192, 16, 65536,
                                      128, 1, 0, 32);
        input.qSeqLens = {0};
        input.validBlockNums.clear();
        input.residualBlockMode = residual;
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
        std::array<int32_t, METADATA_TOTAL_SIZE> wire;
        wire.fill(-7);
        ASSERT_EQ(EncodeMetadata(res, wire.data(), wire.size()), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(wire[METADATA_USED_SIZE_INDEX], METADATA_USED_SIZE);
        EXPECT_EQ(wire[FD_ACTIVE_CORE_NUM_INDEX], 0);
        ExpectEmptyLegacySchedules(wire.data());
        EXPECT_TRUE(std::all_of(wire.begin() + METADATA_USED_SIZE, wire.end(), [](int32_t v) { return v == -7; }));
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Arch35NonQuantHeadDimBounds)
{
    using GbsaSchedule::ScheduleArch;
    for (int64_t mask : {0, 1, 3}) {
        for (int64_t dim : {0, 1, 17, 127, 128, 129, 192, 255, 256, 257, 384, 512, 513}) {
            auto input = MakeUnifiedInput(GbsaSchedule::QUANT_NONE, ScheduleArch::ARCH35, 1, 4, dim, 1, 8192, 16, 64,
                                          mask, 32, mask == 3 ? 8 : 1);
            ScheduleResult result;
            const auto expected =
                dim >= 1 && dim <= 256 ? BSAScheduleStatus::BSA_SUCCESS : BSAScheduleStatus::BSA_INVALID_PARAM;
            EXPECT_EQ(BuildSchedule(input, result), expected) << "mask=" << mask << " D=" << dim;
        }
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Arch35Fp8HeadDimBounds)
{
    // Exercise the scheduler's FP8 limit independently of the ACLNN entry point.
    for (int64_t mask : {0, 1, 3}) {
        SCOPED_TRACE(testing::Message() << "mask=" << mask);
        auto input = MakeUnifiedInput(GbsaSchedule::QUANT_FP8, GbsaSchedule::ScheduleArch::ARCH35, 1, 4, 512, 1, 8192,
                                      16, 64, mask, 32, mask == 3 ? 8 : 1);
        ScheduleResult result;
        EXPECT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
        input.headDim = 513;
        EXPECT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_INVALID_PARAM);
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnifiedVisibleSparsePrefixAndKvTileTokens)
{
    using GbsaSparseGeometry::VisibleBlockCount;
    const int32_t indices[] = {1, 4, 9, 31, 67};
    EXPECT_EQ(VisibleBlockCount(indices, 5, 8, 0), 0U);
    EXPECT_EQ(VisibleBlockCount(indices, 0, 8, 130), 0U);
    EXPECT_EQ(VisibleBlockCount(indices, 5, 8, 32), 1U);
    EXPECT_EQ(VisibleBlockCount(indices, 5, 8, 33), 2U);
    EXPECT_EQ(VisibleBlockCount(indices, 5, 8, 537), 5U);

    const int32_t largeIndices[] = {0, 1 << 29};
    constexpr uint64_t boundary = 1ULL << 32;
    EXPECT_EQ(VisibleBlockCount(largeIndices, 2, 8, boundary), 1U);
    EXPECT_EQ(VisibleBlockCount(largeIndices, 2, 8, boundary + 1), 2U);

    using GbsaSchedule::ScheduleArch;
    EXPECT_EQ(
        GbsaSchedule::GetScheduleProfile(GbsaSchedule::QUANT_NONE, 32U, 256U, 1, ScheduleArch::ARCH35, 1U).kvTileTokens,
        512U);
    EXPECT_EQ(GbsaSchedule::CalcArch35BaseKvTileTokens(16U, 512U), 384U);
    EXPECT_EQ(GbsaSchedule::GetScheduleProfile(GbsaSchedule::QUANT_FP8, 16U, 128U, GbsaSchedule::MASK_UNION,
                                               ScheduleArch::ARCH35, 1U)
                  .kvTileTokens,
              256U);

    // Arch35 BF16 D=256, G=16, Y=128 uses KV512, four blocks on each of 32 cores.
    auto decode =
        MakeUnifiedInput(GbsaSchedule::QUANT_NONE, ScheduleArch::ARCH35, 1, 16, 256, 1, 16384, 128, 128, 1, 32);
    ScheduleResult res;
    ASSERT_EQ(BuildSchedule(decode, res), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(res.combineTaskNum, 1);
    EXPECT_EQ(res.fdPartialTaskNum, 32);
    EXPECT_EQ(res.decodePerCoreTaskNum, 4);
    const auto last = ReadCore(res, ReadL2Records(res.sectionData).at(0), 31);
    EXPECT_EQ(last.firstBlockStart, 124);
    EXPECT_EQ(last.lastBlockEnd, 128);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Arch35KvTileControlsSingleRowCuts)
{
    // With more cores than tiles, each core owns one whole tile or the tail.
    const auto check = [](const ScheduleInput& input, int64_t blocksPerTile) {
        ScheduleResult result;
        ASSERT_EQ(BuildSchedule(input, result), BSAScheduleStatus::BSA_SUCCESS);
        const int64_t blocks = input.validBlockNums.front();
        const int64_t cores = (blocks + blocksPerTile - 1) / blocksPerTile;
        ASSERT_EQ(result.fdActiveCoreNum, cores);
        EXPECT_EQ(result.fdPartialTaskNum, cores);
        EXPECT_EQ(result.combineTaskNum, 1);
        const auto sections = ReadL2Records(result.sectionData);
        const auto& section = sections.at(0);
        for (int64_t i = 0; i < cores; ++i) {
            const auto range = ReadCore(result, section, i);
            EXPECT_EQ(range.firstBlockStart, i * blocksPerTile);
            EXPECT_EQ(range.lastBlockEnd, std::min((i + 1) * blocksPerTile, blocks));
        }
    };
    using GbsaSchedule::ScheduleArch;
    auto regular = MakeUnifiedInput(GbsaSchedule::QUANT_NONE, ScheduleArch::ARCH35, 1, 16, 192, 1, 16384, 8, 513);
    check(regular, 64);
    regular.softmaxPrecision = 1;
    check(regular, 32);

    auto fp8 = MakeUnifiedInput(GbsaSchedule::QUANT_FP8, ScheduleArch::ARCH35, 1, 16, 128, 1, 16384, 16, 128, 1);
    check(fp8, 32);
    fp8.softmaxPrecision = 1;
    check(fp8, 16);

    const auto exactMask = MakeUnifiedInput(GbsaSchedule::QUANT_NONE, ScheduleArch::ARCH35, 1, 4, 256, 1, 16384, 128,
                                            64, GbsaSchedule::MASK_UNION, 32, 8);
    check(exactMask, 2);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnifiedL1ChunkingPaAlignmentAndMaxSplits)
{
    // 1. Pure prefill L1 splits across 2 heads x 2 chunks with PA pageSize=128 alignment and exact wire encoding.
    for (int64_t skv : {131072, 131200, 131201}) {
        SCOPED_TRACE(testing::Message() << "Skv=" << skv);
        constexpr int64_t heads = 2, sq = 256, blockY = 8, cores = 32;
        // Keep 256 * topK at or above 8 * ceil(Skv / 8) so the unaligned cases also enter L1.
        const int64_t topK = skv == 131072 ? 512 : 513;
        auto input = MakeUnifiedInput(GBSA_QUANT_TYPE_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, heads, 16, 192, sq,
                                      skv, blockY, topK, 0, cores);
        auto ids = MakeUniformIds(heads * sq, topK, skv / blockY);
        input.sparseBlockIdx = ids.data();
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(res.fdActiveCoreNum, cores);
        EXPECT_EQ(res.combineTaskNum, 0);
        EXPECT_EQ(res.fdPartialTaskNum, sq);
        const auto secs = DecodeAllUnifiedSections(res.sectionData);
        ASSERT_EQ(secs.size(), 4U);
        const GbsaUnified::L1Section firstChunk{res.sectionData.data()};
        ASSERT_EQ(firstChunk.Cores(), cores);
        EXPECT_EQ(firstChunk.Next(), res.sectionData.data() + 10 + cores - 1);
        for (uint32_t core = 0; core < cores; ++core) {
            const auto range = firstChunk.ReadCoreRange(core);
            EXPECT_EQ(range.firstRow, core * 8);
            EXPECT_EQ(range.rowEnd, (core + 1) * 8);
            EXPECT_EQ(range.firstBlock, 0U);
            EXPECT_EQ(range.lastBlock, 0U);
        }
        EXPECT_EQ(firstChunk.ReadCoreRange(cores).rowEnd, 0U);
        for (int32_t h = 0; h < 2; ++h) {
            const size_t first = static_cast<size_t>(h * 2);
            EXPECT_EQ(secs[first].rowStart, h * sq);
            EXPECT_EQ(secs[first].rowEnd, (h + 1) * sq);
            EXPECT_EQ(secs[first].gEnd, skv == 131072 ? 8192 : 8208);
            ExpectL1Chunks(secs, first, 2, (skv + blockY - 1) / blockY, 128 / blockY);
        }
        std::vector<MetadataType> wire(input.metadataCapacity, -1);
        ASSERT_EQ(EncodeMetadata(res, wire.data(), wire.size()), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(wire[METADATA_USED_SIZE_INDEX], static_cast<int32_t>(METADATA_USED_SIZE + res.sectionData.size()));
    }

    // 2. Streaming 2-way merge preserves UNIFIED_MAX_L1_SPLIT (8) for large G=64, D=256, Sq=2048, Skv=1M.
    {
        constexpr int64_t sq = 2048, skv = 1048576, blockY = 16, topK = 1024;
        auto input = MakeUnifiedInput(GBSA_QUANT_TYPE_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, 1, 64, 256, sq, skv,
                                      blockY, topK, 0, 32);
        auto ids = MakeUniformIds(sq, topK, skv / blockY);
        input.sparseBlockIdx = ids.data();
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(res.fdPartialTaskNum, sq);
        const auto sections = DecodeAllUnifiedSections(res.sectionData);
        ASSERT_EQ(sections.size(), static_cast<size_t>(UNIFIED_MAX_L1_SPLIT));
        EXPECT_EQ(sections.front().rowStart, 0);
        EXPECT_EQ(sections.front().rowEnd, sq);
        ExpectL1Chunks(sections, 0, UNIFIED_MAX_L1_SPLIT, skv / blockY);
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnifiedL1AndL2CoexistAcrossMixedBatch)
{
    // Batch 0 long prefill (3-chunk L1 x 2 heads), batch 1 oversized decode (2 solo L2), batch 2 short prefill (1
    // packed L2).
    constexpr int64_t heads = 2, topK = 1024;
    auto input = MakeUnifiedInput(GBSA_QUANT_TYPE_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, heads, 16, 256, 64, 131072,
                                  16, topK, 0, 16);
    input.batchSize = 3;
    input.qSeqLens = {64, 1, 64};
    input.kvSeqLens = {131072, 131072, 16384};
    input.qBlockStorageNum = 129;
    input.qStorageBlockStarts = {0, 64, 65};
    input.validBlockNums.assign(129 * heads, topK);
    input.metadataCapacity = METADATA_USED_SIZE + 3 * heads * UNIFIED_MAX_HYBRID_HEAD_SLOTS;
    auto ids = MakeUniformIds(heads * 129, topK, 7168);
    input.sparseBlockIdx = ids.data();

    ScheduleResult res;
    ASSERT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
    const auto secs = DecodeAllUnifiedSections(res.sectionData);
    ASSERT_EQ(secs.size(), 9U);
    for (size_t i = 0; i < 6; ++i) {
        EXPECT_EQ(secs[i].level, LEVEL_L1);
        EXPECT_EQ(secs[i].rowStart, i < 3 ? 0 : 64);
        EXPECT_EQ(secs[i].rowEnd, i < 3 ? 64 : 128);
    }
    EXPECT_EQ(secs[6].level, LEVEL_L2);
    EXPECT_EQ(secs[6].rowStart, 128);
    EXPECT_EQ(secs[6].rowEnd, 129);
    EXPECT_EQ(secs[7].rowEnd, 130);
    EXPECT_EQ(secs[8].rowEnd, 258);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnifiedL1ZeroAwareSparseCoresAndResidualTail)
{
    // 1. Sparse chunk 1 active on only 3 rows (q=20,25,30) shrinks active cores to M=3 with cuts at 25 and 30.
    {
        constexpr int64_t heads = 2, sq = 256, topK = 257;
        auto input = MakeUnifiedInput(GBSA_QUANT_TYPE_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, heads, 2, 192, sq,
                                      131072, 16, topK, 0, 8);
        input.validBlockNums.assign(static_cast<size_t>(sq * heads), 256);
        std::vector<int32_t> ids(static_cast<size_t>(heads * sq * topK), 0);
        for (int64_t h = 0; h < heads; ++h) {
            for (int64_t q = 0; q < sq; ++q) {
                int32_t* row = ids.data() + (h * sq + q) * topK;
                std::iota(row, row + 256, 0);
                if (h == 0 && (q == 20 || q == 25 || q == 30)) {
                    row[256] = 4500;
                    input.validBlockNums[static_cast<size_t>(q * heads)] = 257;
                }
            }
        }
        input.sparseBlockIdx = ids.data();
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
        const auto sections = DecodeAllUnifiedSections(res.sectionData);
        const auto& sec = sections.at(1);
        ASSERT_EQ(sec.level, LEVEL_L1);
        EXPECT_EQ(sec.cores, 3);
        EXPECT_EQ(sec.bounds.at(1).first, 25);
        EXPECT_EQ(sec.bounds.at(2).first, 30);
    }

    // 2. Implicit residual tail block keeps last L1 chunk active on all cores; ShortQ stays on L3.
    {
        constexpr int64_t heads = 2, sq = 256, skv = 131075, blockY = 16, topK = 256;
        auto input = MakeUnifiedInput(GBSA_QUANT_TYPE_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, heads, 2, 192, sq, skv,
                                      blockY, topK, 0, 8);
        input.residualBlockMode = 1;
        input.validBlockNums.assign(static_cast<size_t>(sq * heads), topK + 1);
        std::vector<int32_t> ids(static_cast<size_t>(heads * sq * topK), 0);
        for (int64_t r = 0; r < heads * sq; ++r) {
            std::iota(ids.data() + r * topK, ids.data() + (r + 1) * topK, 0);
        }
        input.sparseBlockIdx = ids.data();
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
        const auto sections = DecodeAllUnifiedSections(res.sectionData);
        const auto& sec = sections.at(1);
        ASSERT_EQ(sec.level, LEVEL_L1);
        EXPECT_EQ(sec.cores, 8);
        EXPECT_GT(sec.gEnd, skv / blockY);

        input.numKvHeads = 1;
        input.numQHeads = 16;
        input.qSeqLens = {16};
        input.maxQSeqLen = input.qBlockStorageNum = 16;
        input.validBlockNums.assign(16, 3);
        input.aicCoreNum = 32;
        ASSERT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(SectionEnds(res.sectionData), (std::vector<int32_t>{16}));
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnifiedL1SamplingBucketRampAndMissedRowRecovery)
{
    // 1. Short last bucket (1027 rows) avoids 4-row bucket snapping skew (<= 33 rows/core).
    {
        constexpr int32_t rows = 1027, topK = 128;
        auto input = MakeUnifiedInput(GBSA_QUANT_TYPE_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, 2, 16, 192, rows,
                                      131072, 8, topK, 0, 32);
        auto ids = MakeUniformIds(2 * rows, topK, 16384);
        for (int32_t q = 0; q < rows; ++q) {
            const int32_t left = 70 + (q % 7 == 0);
            int32_t* row = ids.data() + (rows + q) * topK;
            for (int32_t k = 0; k < topK; ++k) {
                row[k] = k < left ? k : 8192 + k - left;
            }
        }
        input.sparseBlockIdx = ids.data();
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
        const auto sections = DecodeAllUnifiedSections(res.sectionData);
        const auto& sec = sections.at(0);
        ASSERT_EQ(sec.level, LEVEL_L1);
        ASSERT_EQ(sec.cores, 32);
        ASSERT_EQ(sec.rowStart, 0);
        ASSERT_EQ(sec.rowEnd, rows);
        int32_t start = 0;
        for (int c = 1; c <= 32; ++c) {
            const int32_t end = sec.bounds.at(c).first;
            EXPECT_GT(end, start);
            EXPECT_LE(end - start, 33);
            start = end;
        }

        // Head 1 has 70 or 71 blocks in the first chunk; both take the same number of tiles.
        const auto second = std::find_if(sections.begin(), sections.end(), [](const DecodedSection& s) {
            return s.level == LEVEL_L1 && s.rowStart == rows && s.splitIdx == 0;
        });
        ASSERT_NE(second, sections.end());
        ASSERT_EQ(second->cores, 32);
        EXPECT_EQ(second->rowEnd, 2 * rows);
        int32_t cut = rows;
        for (int32_t core = 0; core < 32; ++core) {
            cut += core < 29 ? 32 : 33;
            EXPECT_EQ(second->bounds.at(core + 1).first, cut) << "core=" << core;
        }
    }

    // 2. Sampled causal ramp balances visible blocks across cores.
    {
        constexpr int32_t heads = 2, rows = 2048, chunk0 = 64, topK = 96;
        auto input = MakeUnifiedInput(GBSA_QUANT_TYPE_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, heads, 16, 192, rows,
                                      131072, 8, topK, 1, 32);
        std::vector<int32_t> ids(static_cast<size_t>(heads * rows * topK), 0);
        std::vector<int64_t> actual(rows + 1, 0);
        for (int32_t h = 0; h < heads; ++h) {
            for (int32_t q = 0; q < rows; ++q) {
                int32_t* row = ids.data() + (h * rows + q) * topK;
                std::iota(row, row + chunk0, 0);
                for (int32_t j = chunk0; j < topK; ++j) {
                    row[j] = (131072 - rows) / 8 + (j - chunk0) * 8;
                }
                const int32_t ramp = 1 + q / 64;
                input.validBlockNums[static_cast<size_t>(q * heads + h)] = chunk0 + ramp;
                if (h == 0) {
                    actual[q + 1] = actual[q] + ramp;
                }
            }
        }
        input.sparseBlockIdx = ids.data();
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
        const auto sections = DecodeAllUnifiedSections(res.sectionData);
        const auto& sec = sections.at(1);
        ASSERT_EQ(sec.level, LEVEL_L1);
        ASSERT_EQ(sec.cores, 32);
        ASSERT_EQ(sec.rowStart, 0);
        ASSERT_EQ(sec.rowEnd, rows);
        const int64_t avg = actual.back() / 32;
        int32_t start = 0;
        for (int c = 1; c <= 32; ++c) {
            const int32_t end = sec.bounds.at(c).first;
            EXPECT_NEAR(actual[end] - actual[start], avg, 8 * 32 + 32);
            start = end;
        }
    }

    // 3. Sparse rows falling between sampled midpoints (0, 509, 1023) recover exact core owners.
    {
        constexpr int32_t heads = 2, rows = 1024, chunk0 = 128, topK = 129;
        auto input = MakeUnifiedInput(GBSA_QUANT_TYPE_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, heads, 16, 192, rows,
                                      131072, 8, topK, 0, 32);
        input.validBlockNums.assign(static_cast<size_t>(rows * heads), chunk0);
        std::vector<int32_t> ids(static_cast<size_t>(heads * rows * topK), 0);
        for (int32_t r = 0; r < heads * rows; ++r) {
            std::iota(ids.data() + r * topK, ids.data() + r * topK + chunk0, 0);
        }
        for (int32_t q : {0, 509, 1023}) {
            ids[static_cast<size_t>(q) * topK + chunk0] = 12000;
            input.validBlockNums[static_cast<size_t>(q * heads)] = chunk0 + 1;
        }
        input.sparseBlockIdx = ids.data();
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
        const auto sections = DecodeAllUnifiedSections(res.sectionData);
        const auto& sec = sections.at(1);
        ASSERT_EQ(sec.level, LEVEL_L1);
        EXPECT_EQ(sec.cores, 3);
        EXPECT_EQ(sec.bounds.at(1).first, 509);
        EXPECT_EQ(sec.bounds.at(2).first, 1023);
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnifiedL1AllHeadsShareOneParallelDispatch)
{
    constexpr int32_t rows = 1027, heads = 3, topK = 128;
    auto input = MakeUnifiedInput(GBSA_QUANT_TYPE_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, heads, 16, 192, rows,
                                  131072, 8, topK, 0, 32);
    auto ids = MakeUniformIds(heads * rows, topK, 16384);
    input.sparseBlockIdx = ids.data();
    ScheduleResult serial;
    ASSERT_EQ(BuildSchedule(input, serial), BSAScheduleStatus::BSA_SUCCESS);
    for (bool failAfterFirstShard : {false, true}) {
        int calls = 0;
        input.parallelFor = [&](int64_t total, int64_t grain, const RangeWork& work) {
            ++calls;
            EXPECT_EQ(total, heads * ((rows + 3) / 4));
            EXPECT_EQ(grain, 64);
            const int64_t mid = total / 2;
            if (failAfterFirstShard) {
                work(mid, total);
                return false;
            }
            std::thread second([&] { work(mid, total); });
            work(0, mid);
            second.join();
            return true;
        };
        ScheduleResult parallel;
        ASSERT_EQ(BuildSchedule(input, parallel), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(calls, 1);
        EXPECT_EQ(parallel.sectionData, serial.sectionData);
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnifiedL1ReuseAndTrafficRatioGates)
{
    static_assert(GbsaSchedule::UNIFIED_L1_MIN_REUSE == 8, "L1 reuse gate must stay 8");
    static_assert(GbsaSchedule::UNIFIED_L1_MIN_KV_TO_PARTIAL_RATIO == 6ULL, "L1 KV-to-partialO ratio must stay 6");

    // 1. Exact reuse gate (8 * fullBlocks - 1 -> L2, 8 * fullBlocks -> L1) and solo L2 fallback without packing.
    {
        auto input = MakeUnifiedInput(GBSA_QUANT_TYPE_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, 1, 16, 192, 384,
                                      196608, 8, 512, 0, 32);
        auto ids = MakeUniformIds(384, 512, 24576);
        input.sparseBlockIdx = ids.data();
        input.validBlockNums[0] = 511;
        ScheduleResult below, atThresh;
        ASSERT_EQ(BuildSchedule(input, below), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(below.sectionData.at(0), LEVEL_L2);
        input.validBlockNums[0] = 512;
        ASSERT_EQ(BuildSchedule(input, atThresh), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(atThresh.sectionData.at(0), LEVEL_L1);

        auto solo = MakeUnifiedInput(GBSA_QUANT_TYPE_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, 1, 16, 192, 128, 196608,
                                     8, 64, 0, 32);
        solo.batchSize = 2;
        solo.qSeqLens = {128, 128};
        solo.kvSeqLens = {196608, 16384};
        solo.qBlockStorageNum = 256;
        solo.qStorageBlockStarts = {0, 128};
        solo.validBlockNums.assign(256, 64);
        solo.metadataCapacity = METADATA_USED_SIZE + 2 * UNIFIED_MAX_HYBRID_HEAD_SLOTS;
        auto soloIds = MakeUniformIds(256, 64, 1920);
        solo.sparseBlockIdx = soloIds.data();
        ScheduleResult soloRes;
        ASSERT_EQ(BuildSchedule(solo, soloRes), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(ReadL2Records(soloRes.sectionData).size(), 2U);
    }

    // 2. Exact KV-to-partialO ratio == 6 boundary, max-INT32 overflow safety, and end-to-end large-G fallback.
    {
        const auto prof = GbsaSchedule::GetScheduleProfile(GbsaSchedule::QUANT_NONE, 64U, 192U, 0,
                                                           GbsaSchedule::ScheduleArch::ARCH35, 1U);
        EXPECT_FALSE(Policy::ComputeL1SplitParams(prof, 8, 32, 2048, 131072, 2048LL * 96 - 1, 2048).Enabled());
        const auto split = Policy::ComputeL1SplitParams(prof, 8, 32, 2048, 131072, 2048LL * 96, 2048);
        EXPECT_TRUE(split.Enabled());
        EXPECT_EQ(split.splitNum, 2U);

        const auto mxProf = GbsaSchedule::GetScheduleProfile(GbsaSchedule::QUANT_MXFP8, 16U, 192U);
        constexpr int64_t maxFb = INT32_MAX;
        const auto maxSplit = Policy::ComputeL1SplitParams(mxProf, 8, 32, 64, maxFb * 8LL,
                                                           GbsaSchedule::UNIFIED_L1_MIN_REUSE * maxFb, 64U);
        EXPECT_TRUE(maxSplit.Enabled());
        EXPECT_EQ(maxSplit.fullBlocks, static_cast<uint32_t>(INT32_MAX));

        auto largeG = MakeUnifiedInput(GBSA_QUANT_TYPE_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, 1, 64, 192, 4096,
                                       262144, 8, 128, 0, 32);
        auto ids = MakeUniformIds(4096, 128, 32768);
        largeG.sparseBlockIdx = ids.data();
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(largeG, res), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(res.sectionData.at(0), LEVEL_L2);
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnifiedMqaVsGqaBudgetAndL2Packing)
{
    auto runL1 = [](int64_t kvHeads, int64_t skv) {
        auto input = MakeUnifiedInput(GBSA_QUANT_TYPE_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, kvHeads, 16, 192, 512,
                                      skv, 8, 512, 0, 32);
        auto ids = MakeUniformIds(kvHeads * 512, 512, skv / 8);
        input.sparseBlockIdx = ids.data();
        ScheduleResult res;
        EXPECT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
        return DecodeAllUnifiedSections(res.sectionData).at(0);
    };
    const auto mqa128 = runL1(1, 131072);
    const auto gqa128 = runL1(2, 131072);
    const auto mqa256 = runL1(1, 262144);
    const auto gqa256 = runL1(2, 262144);
    EXPECT_EQ(mqa128.level, LEVEL_L2);
    EXPECT_EQ(gqa128.level, LEVEL_L1);
    EXPECT_EQ(gqa128.splitNum, 2);
    EXPECT_EQ(mqa256.splitNum, 2);
    EXPECT_EQ(gqa256.splitNum, 4);

    auto runPack = [](int64_t batch, int64_t kvHeads, int64_t skv) {
        auto input = MakeUnifiedInput(GBSA_QUANT_TYPE_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, kvHeads, 16, 192, 64,
                                      skv, 8, 64, 0, 32);
        input.batchSize = batch;
        input.qSeqLens.assign(static_cast<size_t>(batch), 64);
        input.kvSeqLens.assign(static_cast<size_t>(batch), skv);
        input.qBlockStorageNum = batch * 64;
        input.validBlockNums.assign(static_cast<size_t>(batch * kvHeads * 64), 64);
        input.metadataCapacity =
            METADATA_USED_SIZE + static_cast<size_t>(batch * kvHeads) * UNIFIED_MAX_HYBRID_HEAD_SLOTS;
        ScheduleResult res;
        EXPECT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
        return ReadL2Records(res.sectionData).size();
    };
    EXPECT_EQ(runPack(2, 1, 65536), 1U);
    EXPECT_EQ(runPack(2, 1, 98304), 2U);
    EXPECT_EQ(runPack(1, 2, 65536), 2U);
    EXPECT_EQ(runPack(1, 2, 32768), 1U);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnifiedL2MakespanAndMinSavedBlocksGate)
{
    auto makeMtp = [](int64_t batch, int64_t qS, const std::vector<int64_t>& counts) {
        auto in = MakeUnifiedInput(GbsaSchedule::QUANT_NONE, GbsaSchedule::ScheduleArch::ARCH35, 1, 12, 256, qS, 16384,
                                   4, 512, 1, 32);
        in.batchSize = batch;
        in.residualBlockMode = 1;
        in.qSeqLens.assign(static_cast<size_t>(batch), qS);
        in.kvSeqLens.assign(static_cast<size_t>(batch), 16384);
        in.qBlockStorageNum = batch * qS;
        in.validBlockNums.clear();
        for (int64_t b = 0; b < batch; ++b) {
            in.validBlockNums.insert(in.validBlockNums.end(), counts.begin(), counts.end());
        }
        return in;
    };

    // Zero-gain whole-row (B=16, qS=2) suppresses split; 1.5-wave (B=16, qS=3) keeps split.
    ScheduleResult noGain, withGain;
    auto inNoGain = makeMtp(16, 2, {513, 512});
    auto inGain = makeMtp(16, 3, {513, 513, 512});
    ASSERT_EQ(BuildSchedule(inNoGain, noGain), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(noGain.combineTaskNum, 0);
    const GbsaUnified::L2Section whole{noGain.sectionData.data()};
    ASSERT_EQ(whole.Cores(), 32U);
    ASSERT_EQ(whole.Combines(), 0U);
    EXPECT_EQ(whole.Next(), noGain.sectionData.data() + noGain.sectionData.size());
    for (uint32_t core = 0; core < whole.Cores(); ++core) {
        const auto range = whole.ReadCoreRange(core);
        EXPECT_EQ(range.firstRow, core);
        EXPECT_EQ(range.rowEnd, core + 1);
        EXPECT_EQ(range.firstBlock, 0U);
        EXPECT_EQ(range.lastBlock, 0U);
    }
    ASSERT_EQ(BuildSchedule(inGain, withGain), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_GT(withGain.combineTaskNum, 0);

    // Arch35 strict >= 1 kvBaseTile saving gate: q=17 saves 1 tile (4 -> 3) -> splits across 32 cores;
    // q=25 saves 0 tiles (4 -> 4) -> suppresses split (25 cores); q=1 saves 3 tiles -> 4-core split.
    auto fp8 = MakeUnifiedInput(GbsaSchedule::QUANT_FP8, GbsaSchedule::ScheduleArch::ARCH35, 1, 16, 128, 17, 229376,
                                128, 16, 1, 32);
    ScheduleResult q17Res, q25Res, b1Res;
    ASSERT_EQ(BuildSchedule(fp8, q17Res), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_GT(q17Res.combineTaskNum, 0);
    EXPECT_EQ(q17Res.fdActiveCoreNum, 32);

    auto fp8NoGain = MakeUnifiedInput(GbsaSchedule::QUANT_FP8, GbsaSchedule::ScheduleArch::ARCH35, 1, 16, 128, 25,
                                      229376, 128, 16, 1, 32);
    ASSERT_EQ(BuildSchedule(fp8NoGain, q25Res), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(q25Res.combineTaskNum, 0);
    EXPECT_EQ(q25Res.fdActiveCoreNum, 25);

    fp8.qSeqLens = {1};
    fp8.maxQSeqLen = fp8.qBlockStorageNum = 1;
    fp8.validBlockNums = {16};
    ASSERT_EQ(BuildSchedule(fp8, b1Res), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(b1Res.combineTaskNum, 1);
    EXPECT_EQ(b1Res.fdActiveCoreNum, 4);

    // High-wave Sq=8 decode (T = 88, 96, 104): no +10% slack suppression on Arch35;
    // splits whenever wholePeak > splitPeak (T=88 saves 2 tiles, T=104 saves 6 tiles) and stays whole at T=96.
    auto makeSq8 = [](int64_t batch) {
        auto in = MakeUnifiedInput(GbsaSchedule::QUANT_MXFP8, GbsaSchedule::ScheduleArch::ARCH35, 1, 16, 192, 8, 65536,
                                   16, 256, 1, 32);
        in.batchSize = batch;
        in.qSeqLens.assign(static_cast<size_t>(batch), 8);
        in.kvSeqLens.assign(static_cast<size_t>(batch), 65536);
        in.qBlockStorageNum = batch * 8;
        in.validBlockNums.assign(static_cast<size_t>(batch * 8), 256);
        return in;
    };
    for (auto [batch, expectSplit] : std::vector<std::pair<int64_t, bool>>{{11, true}, {12, false}, {13, true}}) {
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(makeSq8(batch), res), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(res.combineTaskNum > 0, expectSplit);
    }

    // Arch22 keeps its existing slack (+10% + 4 fixed tiles) untouched.
    const auto arch22Prof =
        GbsaSchedule::GetScheduleProfile(GbsaSchedule::QUANT_NONE, 16U, 128U, 0, GbsaSchedule::ScheduleArch::ARCH22);
    EXPECT_EQ(Policy::L2NoSplitMaxLoad(arch22Prof, 20), 26);
    const auto arch35Prof =
        GbsaSchedule::GetScheduleProfile(GbsaSchedule::QUANT_NONE, 16U, 128U, 0, GbsaSchedule::ScheduleArch::ARCH35);
    EXPECT_EQ(Policy::L2NoSplitMaxLoad(arch35Prof, 20), 20);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnifiedL1MaxBlockShapeYAndRearProbe)
{
    struct GateSpec {
        int64_t quantType;
        int64_t maskType;
        uint32_t dim;
        uint32_t expectedMaxY;
    };
    const GateSpec specs[] = {
        {GbsaSchedule::QUANT_NONE, 1, 128U, 32U},
        {GbsaSchedule::QUANT_FP8, 1, 128U, 16U},
        {GbsaSchedule::QUANT_MXFP8, 0, 192U, 16U},
        {GbsaSchedule::QUANT_A4C4, 0, 256U, 8U},
        {GbsaSchedule::QUANT_NONE, GbsaSchedule::MASK_UNION, 128U, 8U},
        {GbsaSchedule::QUANT_FP8, GbsaSchedule::MASK_UNION, 128U, 8U},
    };
    for (const auto& s : specs) {
        const uint32_t g = s.maskType == GbsaSchedule::MASK_UNION ? 4U : 16U;
        const auto prof =
            GbsaSchedule::GetScheduleProfile(s.quantType, g, s.dim, s.maskType, GbsaSchedule::ScheduleArch::ARCH35, 1U);
        EXPECT_EQ(prof.l1MaxBlockShapeY, s.expectedMaxY);
        const int64_t kvS = static_cast<int64_t>(GbsaSchedule::MaxSkvInL2Budget(prof)) * 2 + 4096;
        const int64_t fullBlk = (kvS + s.expectedMaxY - 1) / s.expectedMaxY;
        const int64_t minBlk = std::max<int64_t>(GbsaSchedule::UNIFIED_L1_MIN_REUSE * fullBlk, 64LL * 512);
        EXPECT_TRUE(Policy::ComputeL1SplitParams(prof, s.expectedMaxY, 32, 2048, kvS, minBlk, 2048).Enabled());
        EXPECT_FALSE(Policy::ComputeL1SplitParams(prof, s.expectedMaxY * 2U, 32, 2048, kvS, minBlk, 2048).Enabled());
    }

    // Rear L1 probe matches ComputeL1SplitParams across large-blockY, intermediate causal vs non-causal, and Union.
    const auto d128G16 = GbsaSchedule::GetScheduleProfile(GbsaSchedule::QUANT_NONE, 16U, 128U, 1,
                                                          GbsaSchedule::ScheduleArch::ARCH35, 1U);
    const auto d256G12 = GbsaSchedule::GetScheduleProfile(GbsaSchedule::QUANT_NONE, 12U, 256U, 1,
                                                          GbsaSchedule::ScheduleArch::ARCH35, 1U);
    const auto unionP = GbsaSchedule::GetScheduleProfile(GbsaSchedule::QUANT_NONE, 16U, 128U, GbsaSchedule::MASK_UNION,
                                                         GbsaSchedule::ScheduleArch::ARCH35, 1U, 8U);
    EXPECT_FALSE(Policy::ProbeRearL1Split(d128G16, 128, 32, 1, 65536, 196608, 65536LL * 16, 32768U));
    EXPECT_TRUE(Policy::ProbeRearL1Split(d256G12, 8, 32, 1, 196608, 262144, 196608LL * 32, 21732U));
    EXPECT_FALSE(Policy::ProbeRearL1Split(d256G12, 8, 32, 0, 196608, 262144, 196608LL * 32, 21732U));
    EXPECT_FALSE(
        Policy::ProbeRearL1Split(unionP, 128, 32, GbsaSchedule::MASK_UNION, 65536, 262144, 65536LL * 64, 16384U));
    EXPECT_TRUE(Policy::ProbeRearL1Split(unionP, 8, 32, GbsaSchedule::MASK_UNION, 65536, 262144, 65536LL * 512, 4096U));
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnifiedQStripeCausalNonCausalAndWidthScaling)
{
    auto buildCausal = [](int64_t qS, int64_t kvS, int64_t maskType, int64_t residual) {
        constexpr int64_t cap = 512, blockY = 4;
        auto input = MakeUnifiedInput(GbsaSchedule::QUANT_NONE, GbsaSchedule::ScheduleArch::ARCH35, 1, 12, 256, qS, kvS,
                                      blockY, cap, maskType, 32);
        input.residualBlockMode = residual;
        std::vector<int32_t> ids(static_cast<size_t>(qS * cap), 0);
        for (int64_t q = 0; q < qS; ++q) {
            const int64_t vis = maskType == 1 ? (kvS - qS + q + 1) : kvS;
            const int64_t avail = residual == 1 ? (vis / blockY) : ((vis + blockY - 1) / blockY);
            const int64_t cnt = std::min<int64_t>(cap, std::max<int64_t>(0, avail));
            input.validBlockNums[static_cast<size_t>(q)] = cnt + ((residual == 1 && vis % blockY != 0) ? 1 : 0);
            const int64_t step = cnt > 0 ? std::max<int64_t>(1, avail / cnt) : 1;
            for (int64_t k = 0; k < cnt; ++k) {
                ids[static_cast<size_t>(q * cap + k)] = static_cast<int32_t>(std::min<int64_t>(avail - 1, k * step));
            }
        }
        input.sparseBlockIdx = ids.data();
        input.metadataCapacity = METADATA_USED_SIZE + 40 * UNIFIED_MAX_HYBRID_HEAD_SLOTS;
        ScheduleResult res;
        EXPECT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
        return res;
    };

    // 1. Causal 128K: front [0, 65536) -> 8 L2 stripes, rear [65536, 131072) -> 16 L1 stripes.
    {
        const auto res = buildCausal(131072, 131072, 1, 1);
        const auto secs = DecodeAllUnifiedSections(res.sectionData);
        int32_t covered = 0, l2 = 0, l1 = 0;
        bool enteredL1 = false;
        for (size_t i = 0; i < secs.size();) {
            EXPECT_EQ(secs[i].rowStart, covered);
            if (secs[i].level == LEVEL_L2) {
                EXPECT_FALSE(enteredL1);
                covered = secs[i].rowEnd;
                ++l2;
                ++i;
            } else {
                enteredL1 = true;
                ExpectL1Chunks(secs, i, 2, (secs[i].rowEnd + 3) / 4);
                covered = secs[i].rowEnd;
                ++l1;
                i += 2;
            }
        }
        EXPECT_EQ(covered, 131072);
        EXPECT_EQ(l2, 8);
        EXPECT_EQ(l1, 16);
    }

    // 2. Chunked prefill (q8K_k128K) stays 1 L1 head; non-causal 128K emits all L1 stripes.
    {
        const auto chunked = DecodeAllUnifiedSections(buildCausal(8192, 131072, 1, 0).sectionData);
        ASSERT_EQ(chunked.size(), 2U);
        EXPECT_EQ(chunked[0].level, LEVEL_L1);
        EXPECT_EQ(chunked[0].rowEnd, 8192);

        const auto nonCausal = DecodeAllUnifiedSections(buildCausal(131072, 131072, 0, 0).sectionData);
        ASSERT_GT(nonCausal.size(), 2U);
        for (const auto& s : nonCausal) {
            EXPECT_EQ(s.level, LEVEL_L1);
        }
    }

    // 3. L1 stripe width scales with sparsity density and clamps to [minStripe, maxPartialSlots].
    const auto d256 = GbsaSchedule::GetScheduleProfile(GbsaSchedule::QUANT_NONE, 12U, 256U, 1,
                                                       GbsaSchedule::ScheduleArch::ARCH35, 1U);
    EXPECT_EQ(Policy::ComputeL1StripeUnits(d256, 4, 131072, 131072, 131072LL * 512, 21732U), 4096);
    EXPECT_EQ(Policy::ComputeL1StripeUnits(d256, 4, 262144, 262144, 262144LL * 512, 21732U), 8192);
    EXPECT_EQ(Policy::ComputeL1StripeUnits(d256, 4, 524288, 524288, 524288LL * 512, 21732U), 16384);
    EXPECT_EQ(Policy::ComputeL1StripeUnits(d256, 8, 262144, 262144, 262144LL * 64, 21732U), 21732);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnifiedQStripeMixedBatchAndL2OnlyRear)
{
    // 1. Mixed batch (B=4: 128K prefill + 3 decode requests): Batch 0 stripes, Batches 1..3 pack in L2.
    {
        constexpr int64_t q0 = 131072, totalQ = q0 + 3, cap = 513;
        auto input = MakeUnifiedInput(GbsaSchedule::QUANT_NONE, GbsaSchedule::ScheduleArch::ARCH35, 1, 16, 192, q0,
                                      131072, 8, cap, 1, 32);
        input.batchSize = 4;
        input.qSeqLens = {q0, 1, 1, 1};
        input.kvSeqLens = {131072, 16384, 16384, 16384};
        input.qBlockStorageNum = totalQ;
        input.qStorageBlockStarts = {0, q0, q0 + 1, q0 + 2};
        input.validBlockNums.assign(static_cast<size_t>(totalQ), cap);
        auto ids = MakeUniformIds(totalQ, cap, 16384);
        input.sparseBlockIdx = ids.data();
        input.metadataCapacity = METADATA_USED_SIZE + 64 * UNIFIED_MAX_HYBRID_HEAD_SLOTS;
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
        const auto secs = DecodeAllUnifiedSections(res.sectionData);
        ASSERT_GT(secs.size(), 4U);
        EXPECT_EQ(secs.back().level, LEVEL_L2);
        EXPECT_EQ(secs.back().rowStart, q0);
        EXPECT_EQ(secs.back().rowEnd, totalQ);
        EXPECT_FALSE(secs.back().combines.empty());
    }

    // 2. L2-only large-block 192K: causal -> 24 uniform 8K L2 stripes; non-causal -> 1 L2 section.
    for (int64_t maskType : {1, 0}) {
        auto input = MakeUnifiedInput(GbsaSchedule::QUANT_NONE, GbsaSchedule::ScheduleArch::ARCH35, 1, 16, 128, 196608,
                                      196608, 128, 16, maskType, 32);
        std::vector<int32_t> ids(static_cast<size_t>(196608 * 16), 0);
        input.sparseBlockIdx = ids.data();
        input.metadataCapacity = METADATA_USED_SIZE + 64 * UNIFIED_MAX_HYBRID_HEAD_SLOTS;
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(input, res), BSAScheduleStatus::BSA_SUCCESS);
        const auto secs = DecodeAllUnifiedSections(res.sectionData);
        if (maskType == 1) {
            ASSERT_EQ(secs.size(), 24U);
            EXPECT_EQ(secs[0].rowEnd, 8192);
            EXPECT_EQ(secs.back().rowEnd, 196608);
        } else {
            ASSERT_EQ(secs.size(), 1U);
            EXPECT_EQ(secs[0].level, LEVEL_L2);
            EXPECT_EQ(secs[0].rowEnd, 196608);
        }
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Arch35QuantPathsContractAndUnifiedScheduling)
{
    // 1. MXFP4 (A4C4): signature, shape contract (G<=16, D in {192,256}), L2 100K vs L1 256K 3-chunk.
    {
        auto in = MakeUnifiedInput(GBSA_QUANT_TYPE_A4C4, GbsaSchedule::ScheduleArch::ARCH35, 1, 16, 256, 1, 65536, 16,
                                   128, 0, 32);
        ScheduleResult splitRes, rejected;
        ASSERT_EQ(BuildSchedule(in, splitRes), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(splitRes.fdActiveCoreNum, 4);
        in.quantType = 0;
        in.arch = GbsaSchedule::ScheduleArch::LEGACY;
        const uint32_t baseSig = CalculateConfigSignature(in);
        EXPECT_EQ(static_cast<uint32_t>(splitRes.configSignature),
                  HashConfigValue(HashConfigValue(baseSig, 4U), UNIFIED_SECTION_REVISION));
        in.quantType = GBSA_QUANT_TYPE_A4C4;
        in.arch = GbsaSchedule::ScheduleArch::ARCH35;
        in.numQHeads = 17;
        EXPECT_EQ(BuildSchedule(in, rejected), BSAScheduleStatus::BSA_INVALID_PARAM);
        in.numQHeads = 16;
        in.headDim = 128;
        EXPECT_EQ(BuildSchedule(in, rejected), BSAScheduleStatus::BSA_INVALID_PARAM);

        auto l1In = MakeUnifiedInput(GBSA_QUANT_TYPE_A4C4, GbsaSchedule::ScheduleArch::ARCH35, 2, 16, 256, 256, 100000,
                                     8, 1024, 0, 32);
        auto ids = MakeUniformIds(512, 1024, 12500);
        l1In.sparseBlockIdx = ids.data();
        ScheduleResult l2Res, l1Res;
        ASSERT_EQ(BuildSchedule(l1In, l2Res), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(l2Res.sectionData.at(0), LEVEL_L2);
        l1In.kvSeqLens = {262144};
        ids = MakeUniformIds(512, 1024, 32768);
        l1In.sparseBlockIdx = ids.data();
        ASSERT_EQ(BuildSchedule(l1In, l1Res), BSAScheduleStatus::BSA_SUCCESS);
        const auto sections = DecodeAllUnifiedSections(l1Res.sectionData);
        EXPECT_EQ(sections.at(0).level, LEVEL_L1);
        EXPECT_EQ(sections.at(0).splitNum, 3);
    }

    // 2. A8C4: unified L2-only (allowL1=false) and contract rejections (G>32, D!=128, Y!=128).
    {
        auto in = MakeUnifiedInput(GbsaSchedule::QUANT_A8C4, GbsaSchedule::ScheduleArch::ARCH35, 2, 16, 128, 64, 262144,
                                   128, 16, 0, 32);
        std::vector<int32_t> ids(128 * 16, 0);
        in.sparseBlockIdx = ids.data();
        ScheduleResult ok, rej;
        ASSERT_EQ(BuildSchedule(in, ok), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(ok.sectionData.at(0), LEVEL_L2);
        in.numQHeads = 2 * 33;
        EXPECT_EQ(BuildSchedule(in, rej), BSAScheduleStatus::BSA_INVALID_PARAM);
        in.numQHeads = 32;
        in.headDim = 192;
        EXPECT_EQ(BuildSchedule(in, rej), BSAScheduleStatus::BSA_INVALID_PARAM);
        in.headDim = 128;
        in.blockShapeY = 64;
        EXPECT_EQ(BuildSchedule(in, rej), BSAScheduleStatus::BSA_INVALID_PARAM);
    }

    // 3. Regular Arch35 non-power-of-2 blockShapeY (BF16 D=128 & FP8 D=512).
    for (int64_t blockY : {7, 48}) {
        const int64_t topK = (GbsaSchedule::UNIFIED_L1_MIN_REUSE * ((262144 + blockY - 1) / blockY) + 95) / 96;
        auto in = MakeUnifiedInput(GbsaSchedule::QUANT_NONE, GbsaSchedule::ScheduleArch::ARCH35, 1, 16, 128, 96, 262144,
                                   blockY, topK, 0, 32);
        auto ids = MakeUniformIds(96, topK, 262144 / blockY);
        in.sparseBlockIdx = ids.data();
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(in, res), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(res.sectionData.at(0), blockY <= 32 ? LEVEL_L1 : LEVEL_L2);
    }
    for (int64_t blockY : {15, 17}) {
        const int64_t topK = (GbsaSchedule::UNIFIED_L1_MIN_REUSE * ((131072 + blockY - 1) / blockY) + 95) / 96;
        auto in = MakeUnifiedInput(GbsaSchedule::QUANT_FP8, GbsaSchedule::ScheduleArch::ARCH35, 1, 128, 512, 96, 131072,
                                   blockY, topK, 0, 32);
        auto ids = MakeUniformIds(96, topK, 131072 / blockY);
        in.sparseBlockIdx = ids.data();
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(in, res), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(res.sectionData.at(0), blockY <= 16 ? LEVEL_L1 : LEVEL_L2);
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Arch35UnionOverallocatedStorageAndGeneralizedBlockX)
{
    // 1. ShortQ threshold (aicCoreNum/2) & over-allocated qBlockStorageNum > actualGroups (Y=128 L2 vs Y=8 L1).
    for (int64_t quantType : {GbsaSchedule::QUANT_NONE, GbsaSchedule::QUANT_FP8}) {
        const int64_t skv = quantType == GbsaSchedule::QUANT_NONE ? 65536 : 131072;
        for (int64_t groups : {int64_t{16}, int64_t{17}}) {
            auto in = MakeUnifiedInput(quantType, GbsaSchedule::ScheduleArch::ARCH35, 2, 4, 128, groups, skv, 128, 1, 3,
                                       32, 8);
            ScheduleResult res;
            ASSERT_EQ(BuildSchedule(in, res), BSAScheduleStatus::BSA_SUCCESS);
            EXPECT_EQ(ReadL2Records(res.sectionData).size(), groups <= 16 ? 1U : 2U);
        }

        auto in = MakeUnifiedInput(quantType, GbsaSchedule::ScheduleArch::ARCH35, 1, 4, 128, 1024, 327680, 128, 512, 3,
                                   32, 8);
        in.qBlockStorageNum = 1200;
        in.maxSingleBatchQ = 1024 * 8;
        auto ids = MakeUniformIds(1200, 512, 327680 / 128);
        in.sparseBlockIdx = ids.data();
        ScheduleResult l2Res, l1Res;
        ASSERT_EQ(BuildSchedule(in, l2Res), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(l2Res.sectionData.at(0), LEVEL_L2);

        in.blockShapeY = 8;
        ids = MakeUniformIds(1200, 512, 327680 / 8);
        in.sparseBlockIdx = ids.data();
        ASSERT_EQ(BuildSchedule(in, l1Res), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(l1Res.sectionData.at(0), LEVEL_L1);
        EXPECT_EQ(l1Res.fdPartialTaskNum, 1024);
    }

    // 2. Generalized Union blockShapeX in {2..16}: maxGroup = 128/X accepted, maxGroup+1 rejected.
    for (int64_t x : {2, 6, 8, 12, 16}) {
        const int64_t maxG = 128 / x;
        auto in = MakeUnifiedInput(GbsaSchedule::QUANT_NONE, GbsaSchedule::ScheduleArch::ARCH35, 1, maxG, 128, 4, 2048,
                                   128, 16, 3, 32, x);
        in.validBlockNums.assign(4, 4);
        ScheduleResult ok, rej;
        ASSERT_EQ(BuildSchedule(in, ok), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_TRUE(ok.unified);
        in.numQHeads = maxG + 1;
        EXPECT_EQ(BuildSchedule(in, rej), BSAScheduleStatus::BSA_INVALID_PARAM);
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Arch22RegularPolicyThresholdsAndArch92Isolation)
{
    using GbsaSchedule::ScheduleArch;

    // 1. Arch22 dispatch, D<=128 L2 vs D=256 MQA(128 MiB)/GQA(64 MiB) L1, and 37-core rejection.
    EXPECT_TRUE(GbsaSchedule::UsesUnifiedSections(GbsaSchedule::QUANT_NONE, 1, ScheduleArch::ARCH22));
    EXPECT_FALSE(
        GbsaSchedule::UsesUnifiedSections(GbsaSchedule::QUANT_INT8, GbsaSchedule::MASK_UNION, ScheduleArch::ARCH22));
    EXPECT_FALSE(GbsaSchedule::UsesUnifiedSections(GbsaSchedule::QUANT_NONE, 1, ScheduleArch::LEGACY));

    auto runA22L1 = [](int64_t kvHeads, int64_t dim, int64_t kvLen) {
        auto in = MakeUnifiedInput(GbsaSchedule::QUANT_NONE, ScheduleArch::ARCH22, kvHeads, 16, dim, 2048, kvLen, 64,
                                   64, 0, 20);
        in.metadataCapacity = METADATA_TOTAL_SIZE * 8;
        auto ids = MakeUniformIds(kvHeads * 2048, 64, kvLen / 64);
        in.sparseBlockIdx = ids.data();
        ScheduleResult res;
        EXPECT_EQ(BuildSchedule(in, res), BSAScheduleStatus::BSA_SUCCESS);
        return DecodeAllUnifiedSections(res.sectionData).at(0);
    };
    EXPECT_EQ(runA22L1(1, 128, 262144).level, LEVEL_L2);
    EXPECT_EQ(runA22L1(1, 256, 131072).level, LEVEL_L2);
    EXPECT_EQ(runA22L1(2, 256, 131072).splitNum, 2);
    EXPECT_EQ(runA22L1(1, 256, 262144).splitNum, 2);
    EXPECT_EQ(runA22L1(2, 256, 262144).splitNum, 4);

    auto overCore =
        MakeUnifiedInput(GbsaSchedule::QUANT_NONE, ScheduleArch::ARCH22, 1, 16, 128, 16, 65536, 128, 128, 1, 37);
    ScheduleResult coreRej;
    EXPECT_EQ(BuildSchedule(overCore, coreRej), BSAScheduleStatus::BSA_INVALID_PARAM);

    // 2. Arch22 no-split floor (16 rows no-split vs 8 rows split) & causal Core-0 balancing (q=3 -> < 520 rows).
    auto dec16 =
        MakeUnifiedInput(GbsaSchedule::QUANT_NONE, ScheduleArch::ARCH22, 1, 16, 128, 16, 65536, 128, 128, 1, 20);
    auto dec8 = MakeUnifiedInput(GbsaSchedule::QUANT_NONE, ScheduleArch::ARCH22, 1, 16, 128, 8, 65536, 128, 128, 1, 20);
    ScheduleResult r16, r8;
    ASSERT_EQ(BuildSchedule(dec16, r16), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_EQ(r16.fdPartialTaskNum, 0);
    ASSERT_EQ(BuildSchedule(dec8, r8), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_GT(r8.fdPartialTaskNum, 0);

    auto ramp =
        MakeUnifiedInput(GbsaSchedule::QUANT_NONE, ScheduleArch::ARCH22, 1, 16, 128, 4096, 4096, 128, 16, 1, 20);
    for (int64_t q = 0; q < 4096; ++q) {
        ramp.validBlockNums[static_cast<size_t>(q)] = std::min<int64_t>(16, (q + 128) / 128);
    }
    ScheduleResult rampRes;
    ASSERT_EQ(BuildSchedule(ramp, rampRes), BSAScheduleStatus::BSA_SUCCESS);
    const auto firstCut = ReadL2Records(rampRes.sectionData).at(0).bounds.at(1).first;
    EXPECT_GT(firstCut, 200);
    EXPECT_LT(firstCut, 520);

    // 3. Arch22 ShortQ crossover + GQA (64 MiB) / MQA (128 MiB) packing, and LEGACY (Arch92) >36-core isolation.
    auto runPack = [](int64_t batch, int64_t kvHeads, int64_t sq) {
        auto in = MakeUnifiedInput(GbsaSchedule::QUANT_NONE, ScheduleArch::ARCH22, kvHeads, 8, 128, sq, 65536, 128, 64,
                                   1, 20);
        in.batchSize = batch;
        in.qSeqLens.assign(static_cast<size_t>(batch), sq);
        in.kvSeqLens.assign(static_cast<size_t>(batch), 65536);
        in.qBlockStorageNum = batch * sq;
        in.validBlockNums.assign(static_cast<size_t>(batch * kvHeads * sq), 64);
        in.metadataCapacity = METADATA_TOTAL_SIZE * 8;
        ScheduleResult res;
        EXPECT_EQ(BuildSchedule(in, res), BSAScheduleStatus::BSA_SUCCESS);
        return ReadL2Records(res.sectionData).size();
    };
    EXPECT_EQ(runPack(4, 4, 10), 1U);
    EXPECT_EQ(runPack(4, 4, 16), 8U);
    EXPECT_EQ(runPack(16, 1, 16), 4U);

    auto legacy =
        MakeUnifiedInput(GbsaSchedule::QUANT_NONE, ScheduleArch::LEGACY, 1, 16, 128, 1, 20480, 128, 160, 1, 40);
    ScheduleResult legRes;
    ASSERT_EQ(BuildSchedule(legacy, legRes), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_FALSE(legRes.unified);
    EXPECT_LE(legRes.fdActiveCoreNum, MAX_FD_ACTIVE_CORE_NUM);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Arch22UnionAndInt8UnifiedScheduling)
{
    using GbsaSchedule::ScheduleArch;

    for (int64_t x : {2, 8, 16}) {
        const int64_t maxG = 128 / x;
        auto in =
            MakeUnifiedInput(GbsaSchedule::QUANT_NONE, ScheduleArch::ARCH22, 2, maxG, 128, 64, 65536, 128, 1, 3, 20, x);
        ScheduleResult ok, rej;
        ASSERT_EQ(BuildSchedule(in, ok), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_TRUE(ok.unified);
        EXPECT_EQ(ok.sectionData.at(0), LEVEL_L2);
        in.numQHeads = 2 * (maxG + 1);
        EXPECT_EQ(BuildSchedule(in, rej), BSAScheduleStatus::BSA_INVALID_PARAM);
    }

    auto int8In =
        MakeUnifiedInput(GbsaSchedule::QUANT_INT8, ScheduleArch::ARCH22, 2, 16, 256, 64, 65536, 128, 1, 1, 20);
    ScheduleResult ok, rej;
    ASSERT_EQ(BuildSchedule(int8In, ok), BSAScheduleStatus::BSA_SUCCESS);
    EXPECT_TRUE(ok.unified);
    EXPECT_EQ(ok.sectionData.at(0), LEVEL_L2);
    int8In.numQHeads = 34;
    EXPECT_EQ(BuildSchedule(int8In, rej), BSAScheduleStatus::BSA_INVALID_PARAM);
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Arch22Int8HeadDimAndBlockShape)
{
    using GbsaSchedule::ScheduleArch;
    for (int64_t dim : {128, 192, 256}) {
        for (int64_t y : {1, 2, 4, 8, 16, 32, 64, 128}) {
            auto in = MakeUnifiedInput(GbsaSchedule::QUANT_INT8, ScheduleArch::ARCH22, 1, 16, dim, 4, 256, y, 1, 1, 20);
            ScheduleResult res;
            const auto expected =
                dim != 192 && y >= 4 ? BSAScheduleStatus::BSA_SUCCESS : BSAScheduleStatus::BSA_INVALID_PARAM;
            EXPECT_EQ(BuildSchedule(in, res), expected) << "D=" << dim << " Y=" << y;
            in.quantType = GbsaSchedule::QUANT_NONE;
            EXPECT_EQ(BuildSchedule(in, res), BSAScheduleStatus::BSA_SUCCESS) << "D=" << dim << " Y=" << y;
        }
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, L1AdmissionAndPartialWorkspaceBound)
{
    using GbsaSchedule::ScheduleArch;
    constexpr int32_t group = 128, dim = 256, blockY = 16;
    // 256 MiB / (128 * 256 floats for O + 2 * 64 floats for LSE) fits 2040 rows.
    constexpr int32_t maxRows = 2040;
    const auto recommendedCapacity = [](int64_t batch, int64_t kvHeads, int64_t totalQUnits, int64_t blockShapeX) {
        const int64_t totalQ = totalQUnits * blockShapeX;
        return std::max<int64_t>(METADATA_TOTAL_SIZE, 1024 * kvHeads * (batch + (totalQ + 4095) / 4096));
    };
    struct Case {
        ScheduleArch arch;
        int32_t mask, sq, skv, cores, count, stripes, splits;
    };
    const Case cases[] = {
        {ScheduleArch::ARCH22, 1, 65536, 262144, 20, 95, 0, 0},
        {ScheduleArch::ARCH22, 1, 65536, 262144, 20, 96, 32, 2},
        {ScheduleArch::ARCH22, 1, 65536, 262144, 20, 97, 32, 2},
        {ScheduleArch::ARCH22, 0, 10200, 1048576, 36, 672, 5, 8},
        {ScheduleArch::ARCH22, 1, 10200, 1048576, 36, 672, 5, 8},
        {ScheduleArch::ARCH35, 0, 10200, 1048576, 36, 672, 5, 8},
        {ScheduleArch::ARCH35, 1, 10200, 1048576, 36, 672, 5, 8},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(testing::Message() << "arch=" << static_cast<int>(c.arch) << " mask=" << c.mask
                                        << " count=" << c.count);
        auto in = MakeUnifiedInput(GbsaSchedule::QUANT_NONE, c.arch, 1, group, dim, c.sq, c.skv, blockY, c.count,
                                   c.mask, c.cores);
        const auto ids = MakeUniformIds(c.sq, c.count, (c.skv - c.sq) / blockY);
        in.sparseBlockIdx = ids.data();
        const std::vector<int32_t> counts(c.sq, c.count);
        const int64_t capacity = recommendedCapacity(1, 1, c.sq, 1);
        in.metadataCapacity = static_cast<size_t>(capacity);
        ScheduleResult result;
        ASSERT_EQ(BuildSchedule(in, counts.data(), result), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_LE(METADATA_USED_SIZE + result.sectionData.size(), in.metadataCapacity);
        const auto sections = DecodeAllUnifiedSections(result.sectionData);
        ASSERT_EQ(sections.size(), static_cast<size_t>(c.stripes * c.splits + (c.sq > c.stripes * maxRows)));
        int32_t covered = 0, stripes = 0;
        for (size_t i = 0; i < sections.size();) {
            const auto& s = sections[i];
            EXPECT_EQ(s.rowStart, covered);
            covered = s.rowEnd;
            if (s.level == LEVEL_L2) {
                EXPECT_EQ(s.rowEnd - s.rowStart, c.sq - c.stripes * maxRows);
                ++i;
                continue;
            }
            ASSERT_GT(c.splits, 0);
            EXPECT_EQ(s.rowEnd - s.rowStart, maxRows);
            const int32_t visible = c.mask == 1 ? c.skv - c.sq + s.rowEnd : c.skv;
            ExpectL1Chunks(sections, i, c.splits, (visible + blockY - 1) / blockY);
            ++stripes;
            i += c.splits;
        }
        EXPECT_EQ(covered, c.sq);
        EXPECT_EQ(stripes, c.stripes);
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, UnifiedMetadataCapacityStrictUpperBound)
{
    using GbsaSchedule::ScheduleArch;
    const auto recommendedCapacity = [](int64_t batch, int64_t kvHeads, int64_t totalQUnits, int64_t blockShapeX) {
        const int64_t totalQ = totalQUnits * blockShapeX;
        return std::max<int64_t>(METADATA_TOTAL_SIZE, 1024 * kvHeads * (batch + (totalQ + 4095) / 4096));
    };

    // 0. Capacity validity accepts >= 1024 across all paths and empty batch floors at 1024.
    EXPECT_FALSE(IsValidMetadataCapacity(METADATA_TOTAL_SIZE - 1));
    EXPECT_TRUE(IsValidMetadataCapacity(METADATA_TOTAL_SIZE));
    EXPECT_TRUE(IsValidMetadataCapacity(METADATA_TOTAL_SIZE * 4));
    EXPECT_EQ(recommendedCapacity(0, 1, 0, 1), static_cast<int64_t>(METADATA_TOTAL_SIZE));

    // 1. At 64 blocks per row neither architecture admits L1, even for long Q.
    const auto verifyExtreme = [&](ScheduleArch arch, int64_t qS, int64_t kvS, uint32_t dim, int64_t cores) {
        auto in = MakeUnifiedInput(GbsaSchedule::QUANT_NONE, arch, 1, 128, dim, qS, kvS, 16, 64, 1, cores);
        auto ids = MakeUniformIds(qS, 64, 8192);
        in.sparseBlockIdx = ids.data();
        const int64_t cap = recommendedCapacity(1, 1, qS, 1);
        in.metadataCapacity = static_cast<size_t>(cap);
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(in, res), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_LE(METADATA_USED_SIZE + res.sectionData.size(), static_cast<size_t>(cap));
        const auto sections = DecodeAllUnifiedSections(res.sectionData);
        ASSERT_FALSE(sections.empty());
        for (const auto& section : sections) {
            EXPECT_EQ(section.level, LEVEL_L2);
        }
    };
    verifyExtreme(ScheduleArch::ARCH35, 131072, 131072, 256U, 32);
    verifyExtreme(ScheduleArch::ARCH22, 65536, 262144, 256U, 20);

    // 2. Arch35 Union small-Y Q-Stripe L1 fails fast on 1024 words and succeeds at recommended capacity.
    {
        auto uIn =
            MakeUnifiedInput(GbsaSchedule::QUANT_NONE, ScheduleArch::ARCH35, 8, 16, 256, 2048, 65536, 8, 512, 3, 32, 8);
        uIn.maxSingleBatchQ = 2048 * 8;
        auto ids = MakeUniformIds(8 * 2048, 512, 8192);
        uIn.sparseBlockIdx = ids.data();
        uIn.metadataCapacity = METADATA_TOTAL_SIZE;
        ScheduleResult fail, ok;
        EXPECT_EQ(BuildSchedule(uIn, fail), BSAScheduleStatus::BSA_METADATA_TOO_SMALL);
        const int64_t uCap = recommendedCapacity(1, 8, 2048, 8);
        uIn.metadataCapacity = static_cast<size_t>(uCap);
        ASSERT_EQ(BuildSchedule(uIn, ok), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(ok.sectionData.at(0), LEVEL_L1);
        EXPECT_LE(METADATA_USED_SIZE + ok.sectionData.size(), static_cast<size_t>(uCap));
    }

    // 3. Multi-batch TND fits cleanly under the recommended capacity formula.
    {
        constexpr int64_t batch = 16, kvHeads = 4, totalQ = 32768 + 15 * 64;
        auto tnd = MakeUnifiedInput(GbsaSchedule::QUANT_MXFP8, ScheduleArch::ARCH35, kvHeads, 16, 192, totalQ, 131072,
                                    8, 16, 1, 32);
        tnd.batchSize = batch;
        tnd.maxQSeqLen = -1;
        tnd.qSeqLens.clear();
        tnd.kvSeqLens.assign(batch, 131072);
        tnd.qStorageBlockStarts.clear();
        int64_t off = 0;
        for (int64_t b = 0; b < batch; ++b) {
            const int64_t sq = b == 0 ? 32768 : 64;
            tnd.qSeqLens.push_back(sq);
            tnd.qStorageBlockStarts.push_back(off);
            off += sq;
        }
        std::vector<int32_t> ids(static_cast<size_t>(totalQ * kvHeads * 16), 0);
        tnd.sparseBlockIdx = ids.data();
        const int64_t tndCap = recommendedCapacity(batch, kvHeads, totalQ, 1);
        tnd.metadataCapacity = static_cast<size_t>(tndCap);
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(tnd, res), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_LE(METADATA_USED_SIZE + res.sectionData.size(), static_cast<size_t>(tndCap));
    }
}

TEST_F(GenericBlockSparseAttentionMetadataSchedulerTest, Arch22FailFastAndPartialZeroing)
{
    using GbsaSchedule::ScheduleArch;
    const auto recommendedCapacity = [](int64_t batch, int64_t kvHeads, int64_t totalQUnits, int64_t blockShapeX) {
        const int64_t totalQ = totalQUnits * blockShapeX;
        return std::max<int64_t>(METADATA_TOTAL_SIZE, 1024 * kvHeads * (batch + (totalQ + 4095) / 4096));
    };
    auto verifyEncode = [](const ScheduleResult& res, size_t capacity) {
        constexpr MetadataType kGuard = -7;
        const size_t used = static_cast<size_t>(METADATA_USED_SIZE) + res.sectionData.size();
        const size_t required = std::max<size_t>(METADATA_TOTAL_SIZE, used);
        ASSERT_LE(required, capacity);
        std::vector<MetadataType> wire(capacity + 2U);
        MetadataType* words = wire.data() + 1;
        for (size_t limit : {capacity, required}) {
            SCOPED_TRACE(testing::Message() << "capacity=" << limit << " used=" << used);
            std::fill(wire.begin(), wire.end(), kGuard);
            ASSERT_EQ(EncodeMetadata(res, words, limit), BSAScheduleStatus::BSA_SUCCESS);
            EXPECT_EQ(wire.front(), kGuard);
            EXPECT_EQ(wire.back(), kGuard);
            ASSERT_EQ(words[METADATA_USED_SIZE_INDEX], static_cast<MetadataType>(used));
            ExpectEmptyLegacySchedules(words);
            EXPECT_TRUE(std::equal(res.sectionData.begin(), res.sectionData.end(), words + METADATA_USED_SIZE));
            EXPECT_TRUE(std::all_of(words + used, words + capacity, [](MetadataType w) { return w == kGuard; }));
        }
        std::fill(wire.begin(), wire.end(), kGuard);
        EXPECT_EQ(EncodeMetadata(res, words, required - 1U), BSAScheduleStatus::BSA_METADATA_TOO_SMALL);
        EXPECT_TRUE(std::all_of(wire.begin(), wire.end(), [](MetadataType w) { return w == kGuard; }));
    };

    // 1. Arch22 Regular L1: fail-fast on 1024 words, recommended capacity succeeds and leaves slack tail untouched.
    {
        auto in =
            MakeUnifiedInput(GbsaSchedule::QUANT_NONE, ScheduleArch::ARCH22, 12, 16, 256, 1024, 262144, 64, 64, 0, 20);
        auto ids = MakeUniformIds(12 * 1024, 64, 4096);
        in.sparseBlockIdx = ids.data();
        in.metadataCapacity = METADATA_TOTAL_SIZE;
        ScheduleResult fail, ok;
        EXPECT_EQ(BuildSchedule(in, fail), BSAScheduleStatus::BSA_METADATA_TOO_SMALL);

        const int64_t cap = recommendedCapacity(1, 12, 1024, 1);
        in.metadataCapacity = static_cast<size_t>(cap);
        ASSERT_EQ(BuildSchedule(in, ok), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(ok.sectionData.at(0), LEVEL_L1);
        verifyEncode(ok, static_cast<size_t>(cap));
    }

    // 2. Arch22 Regular L2, Union, and INT8: fail-fast on 1024 words and partial-zeroing encode on recommended size.
    const std::array<std::array<int64_t, 4>, 3> cases = {{
        {GbsaSchedule::QUANT_NONE, 1, 1, 131072},
        {GbsaSchedule::QUANT_NONE, GbsaSchedule::MASK_UNION, 8, 131072},
        {GbsaSchedule::QUANT_INT8, 1, 1, 262144},
    }};
    for (const auto& c : cases) {
        auto in = MakeUnifiedInput(c[0], ScheduleArch::ARCH22, 30, 16, 256, 32, c[3], 128, 1, c[1], 20, c[2]);
        in.metadataCapacity = METADATA_TOTAL_SIZE;
        ScheduleResult fail, ok;
        EXPECT_EQ(BuildSchedule(in, fail), BSAScheduleStatus::BSA_METADATA_TOO_SMALL);
        const int64_t cap = recommendedCapacity(1, 30, 32, c[2]);
        in.metadataCapacity = static_cast<size_t>(cap);
        ASSERT_EQ(BuildSchedule(in, ok), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(ok.sectionData.at(0), LEVEL_L2);
        verifyEncode(ok, static_cast<size_t>(cap));
    }

    // 3. Legacy non-unified path accepts oversized capacity (> 1024) and only zeroes the first 1024 words.
    {
        auto in = MakeUnifiedInput(GbsaSchedule::QUANT_NONE, ScheduleArch::LEGACY, 1, 4, 128, 4, 2048, 128, 12, 1, 20);
        const size_t cap = static_cast<size_t>(recommendedCapacity(1, 1, 4, 1));
        ASSERT_GT(cap, static_cast<size_t>(METADATA_TOTAL_SIZE));
        in.metadataCapacity = cap;
        ScheduleResult res;
        ASSERT_EQ(BuildSchedule(in, res), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_FALSE(res.unified);
        constexpr MetadataType kGuard = -7;
        std::vector<MetadataType> wire(cap + 2U, kGuard);
        MetadataType* words = wire.data() + 1;
        ASSERT_EQ(EncodeMetadata(res, words, cap), BSAScheduleStatus::BSA_SUCCESS);
        EXPECT_EQ(wire.front(), kGuard);
        EXPECT_EQ(wire.back(), kGuard);
        EXPECT_EQ(words[METADATA_USED_SIZE_INDEX], static_cast<MetadataType>(METADATA_USED_SIZE));
        EXPECT_TRUE(std::all_of(words + METADATA_USED_SIZE, words + METADATA_TOTAL_SIZE,
                                [](MetadataType w) { return w == 0; }));
        EXPECT_TRUE(std::all_of(words + METADATA_TOTAL_SIZE, words + cap, [](MetadataType w) { return w == kGuard; }));
    }
}
