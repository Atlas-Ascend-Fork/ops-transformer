/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QFMLA_A16C4_CONTRACT_H_
#define QFMLA_A16C4_CONTRACT_H_

#include <stdint.h>

// 模板 tiling key 生成器读取这些数值宏；本算子仅支持 A16C4。
#define QFMLA_MLA_A16C4 3
#define QFMLA_A16C4_CONFIG_M64 2

namespace qfmla_a16c4 {
constexpr uint32_t kQuantMode = QFMLA_MLA_A16C4;
constexpr uint32_t kCvRatio = 2;
constexpr uint32_t kCubeHalfRows = 32;
constexpr uint32_t kCubeHalves = 2;
constexpr uint32_t kMRows = kCubeHalfRows * kCubeHalves;
constexpr uint32_t kKvTileRows = 128;
constexpr uint32_t kPageRows = 128;
constexpr uint32_t kNopeDim = 512;
constexpr uint32_t kRopeDim = 64;
constexpr uint32_t kQkDim = kNopeDim + kRopeDim;
constexpr uint32_t kValueDim = kNopeDim;
constexpr uint32_t kFp4ValuesPerByte = 2;
constexpr uint32_t kPackedKvBytes = kNopeDim / kFp4ValuesPerByte;
constexpr uint32_t kScaleGroup = 32;
constexpr uint32_t kScaleGroups = kNopeDim / kScaleGroup;
constexpr uint32_t kBf16Bytes = 2;
constexpr uint32_t kFp32Bytes = sizeof(float);
constexpr uint32_t kDmaBlockBytes = 32;
constexpr uint32_t kBf16BlockElements = kDmaBlockBytes / kBf16Bytes;
constexpr uint32_t kFp32BlockElements = kDmaBlockBytes / kFp32Bytes;
constexpr uint32_t kRowsPerVec = kCubeHalfRows / kCvRatio;
constexpr uint32_t kKvRowsPerVec = kKvTileRows / kCvRatio;
constexpr uint32_t kKvSlots = 3;
constexpr uint32_t kPSlots = 4;
constexpr uint32_t kInputSlots = 2;
constexpr uint32_t kPrepareGuardBytes = 256;
constexpr uint32_t kNzPitchRows = kCubeHalfRows + 1;
constexpr uint32_t kSoftmaxHalfElements = 64; // VF writes one full FP32 register.
constexpr uint32_t kSoftmaxSlotElements = kCubeHalves * kSoftmaxHalfElements;
constexpr uint32_t kKiB = 1024;
constexpr uint32_t kL1QBytes = kCubeHalfRows * kQkDim * kBf16Bytes;
constexpr uint32_t kL1KvSlotBytes = kKvTileRows * kQkDim * kBf16Bytes;
constexpr uint32_t kL1PSlotBytes = kCubeHalfRows * kKvTileRows * kBf16Bytes;
constexpr uint32_t kL1PStart = kL1QBytes + kKvSlots * kL1KvSlotBytes;
constexpr uint32_t kRequiredL1Bytes = kL1PStart + kPSlots * kL1PSlotBytes;
constexpr uint32_t kUbC1Bytes = kMRows / kCvRatio * kKvTileRows * kFp32Bytes;
constexpr uint32_t kUbC2Bytes = kMRows / kCvRatio * kValueDim * kFp32Bytes;
constexpr uint32_t kUbStage2Bytes = kUbC2Bytes;
constexpr uint32_t kUbStage1Bytes = (kRowsPerVec + 1) * kKvTileRows * kBf16Bytes;
constexpr uint32_t kUbSoftmaxBytes = kKvSlots * kSoftmaxSlotElements * kFp32Bytes;
constexpr uint32_t kUbCommonTmpBytes = kSoftmaxSlotElements * kFp32Bytes;
constexpr uint32_t kUbLseOrBroadcastBytes = kMRows / kCvRatio * kDmaBlockBytes;
constexpr uint32_t kUbFixedBytes = kUbC1Bytes + kUbC2Bytes + kUbStage2Bytes + kUbStage1Bytes + 3 * kUbSoftmaxBytes +
                                   kUbCommonTmpBytes + 3 * kUbLseOrBroadcastBytes;
constexpr uint32_t kUbLongMaskIndicesBytes = kKvTileRows;
constexpr uint32_t kUbShortMaskIndicesBytes = kKvTileRows / 2;
constexpr uint32_t kUbRawBytes = kKvRowsPerVec * kPackedKvBytes + kPrepareGuardBytes;
constexpr uint32_t kUbScaleBytes = kKvRowsPerVec * kScaleGroups * kBf16Bytes + kPrepareGuardBytes;
constexpr uint32_t kUbRopeBytes = kCubeHalfRows * kRopeDim * kBf16Bytes + kPrepareGuardBytes;
constexpr uint32_t kUbNzBytes = kNzPitchRows * kQkDim * kBf16Bytes;
constexpr uint32_t kUbNzDbRows = 2 * (kBf16BlockElements + 1); // 非 Pair 路径两块 16 行 NZ 缓冲，每块 17 行
constexpr uint32_t kUbNzDbBytes = kUbNzDbRows * kQkDim * kBf16Bytes;
constexpr uint32_t kUbBcastBytes = kCubeHalfRows * kScaleGroup * kBf16Bytes + kPrepareGuardBytes;
constexpr uint32_t kUbPrepareCommonBytes =
    kInputSlots * (kUbRawBytes + kUbScaleBytes) + kCubeHalves * kUbRopeBytes + kUbBcastBytes;
constexpr uint32_t kUbPrepareBytes = kUbPrepareCommonBytes + kUbNzBytes;
constexpr uint32_t kUbPrepareDbBytes = kUbPrepareCommonBytes + kUbNzDbBytes;
constexpr uint32_t kUbPrepareMaxBytes = kUbPrepareBytes > kUbPrepareDbBytes ? kUbPrepareBytes : kUbPrepareDbBytes;
constexpr uint32_t kRequiredUbBytes =
    kUbFixedBytes + kUbLongMaskIndicesBytes + kUbShortMaskIndicesBytes + kUbPrepareMaxBytes;
constexpr uint32_t kL0aBytes = 64 * kKiB;
constexpr uint32_t kL0bBytes = 64 * kKiB;
constexpr uint32_t kL0cBytes = 256 * kKiB;
constexpr uint32_t kL1CapacityBytes = 512 * kKiB;
constexpr uint32_t kUbCapacityBytes = 256 * kKiB;
static_assert(kRequiredL1Bytes <= kL1CapacityBytes && kRequiredUbBytes <= kUbCapacityBytes,
              "A16C4 resource layout exceeds arch35 memory");
static_assert(kRequiredUbBytes >= kUbPrepareBytes && kRequiredUbBytes >= kUbPrepareDbBytes,
              "A16C4 UB requirement must cover both single-NZ and double-NZ paths");
static_assert(kPageRows == kKvTileRows, "A16C4 prepares exactly one page per KV tile");

constexpr uint32_t kMaxPartialsWrittenPerAic = 2;
constexpr uint32_t kFdStatCount = 2; // max and sum
constexpr uint32_t kMaxQueryLen = 16;
constexpr uint32_t kMetadataRows = 2;
constexpr uint32_t kHeaderWords = 16;
constexpr uint32_t kRecordWords = 16;
constexpr uint32_t kSectionIndex = 0;
constexpr uint32_t kFdEnabledIndex = 1;
constexpr uint32_t kMIndex = 2;
constexpr uint32_t kSIndex = 3;
constexpr uint32_t kAicIndex = 4;
constexpr uint32_t kAivIndex = 5;
constexpr uint32_t kVersionIndex = 6; // reserved in older headers and unused by other profiles
constexpr uint32_t kOutputInitIndex = 15;
constexpr uint32_t kMetadataVersion = 0xA16C4001U;
constexpr uint32_t kPairScheduleIndex = 7;
constexpr uint32_t kPairScheduleMagic = 0xA16C4202U;
constexpr uint32_t kPairAicCount = 28U;
constexpr uint32_t kPairBatches = 32U;
constexpr uint32_t kPairQRows = 8U;
constexpr uint32_t kPairQHeads = 12U;
constexpr uint32_t kPairPages = 256U;
constexpr uint32_t kPairSplits = 7U;

constexpr uint64_t MetadataRowWords(uint64_t sections, uint64_t aic, uint64_t aiv)
{
    return kHeaderWords + sections * (aic + aiv) * kRecordWords;
}

// Validated scheduling policy. Both callers pass the same declared Q and KV upper bounds.
constexpr uint64_t CeilDiv(uint64_t n, uint64_t d)
{
    return n / d + (n % d != 0);
}
constexpr uint32_t kMaxTilesWithoutFd = 2;
constexpr uint32_t kTilesPerDecodeGroup = 2;
constexpr uint32_t kMinPairedDecodeTiles = 29;
constexpr uint32_t kMaxPairedDecodeTiles = 32;
constexpr uint32_t kDenseQueryHeads = 128;
constexpr uint32_t kDenseMTilesPerGroup = 2;
constexpr uint32_t kH128DecodeKv = kMaxPairedDecodeTiles * kKvTileRows;
constexpr uint32_t kH128DecodeCap = 22; // 面向 batch=1、M=128 行、KV 长度 4096 的调优取值
struct Schedule {
    uint32_t aic;
    bool fd;
};
constexpr bool ThreePageQuerySplit(uint64_t batch, uint64_t m, uint64_t kv)
{
    return batch == 1 && m > kCubeHalfRows / 2 && m <= kCubeHalfRows && m % 8U == 0 &&
           kv > kMaxTilesWithoutFd * kKvTileRows && kv <= (kMaxTilesWithoutFd + 1U) * kKvTileRows;
}
constexpr uint32_t kFiaDecodeHeads = 12;
constexpr uint32_t kFiaDecodeKv = 32 * kKiB;
constexpr bool IsFiaM12Profile(uint64_t batch, uint64_t qLen, uint64_t heads, uint64_t kv)
{
    return batch == 1 && qLen == 1 && heads == kFiaDecodeHeads && kv == kFiaDecodeKv;
}

constexpr Schedule CalcSchedule(uint64_t batch, uint64_t m, uint64_t kv, uint32_t hwAic, bool fiaM12 = false)
{
    if (fiaM12 && hwAic != 0) {
        // FIA（fused_infer_attention）单 M-tile decode 场景：将 KV 按完整的 S2=128 tile 均分到各 AIC。
        const auto tiles = CeilDiv(kv, kKvTileRows);
        return {static_cast<uint32_t>(CeilDiv(tiles, CeilDiv(tiles, hwAic))), true};
    }
    if (ThreePageQuerySplit(batch, m, kv)) {
        return {1U, false};
    }
    const uint64_t mTiles = CeilDiv(m, kMRows);
    const uint64_t kvTiles = CeilDiv(kv, kKvTileRows);
    const bool shortKv = kvTiles > 0 && kvTiles <= kMaxTilesWithoutFd;
    uint64_t cap = batch * mTiles * (shortKv ? 1 : kvTiles);
    cap = cap == 0 ? 1 : cap;
    uint64_t tunedCap = cap;
    if (batch == 1 && m == kCubeHalfRows && kvTiles >= kMinPairedDecodeTiles && kvTiles <= kMaxPairedDecodeTiles) {
        tunedCap = CeilDiv(kvTiles, kTilesPerDecodeGroup);
    } else if (batch == 1 && m == kMaxQueryLen * kDenseQueryHeads && kvTiles == kMaxTilesWithoutFd) {
        tunedCap = CeilDiv(mTiles, kDenseMTilesPerGroup);
    } else if (batch == 1 && m == kDenseQueryHeads && kv == kH128DecodeKv) {
        tunedCap = kH128DecodeCap;
    }
    cap = cap < tunedCap ? cap : tunedCap;
    return {static_cast<uint32_t>(cap < hwAic ? cap : hwAic), !shortKv};
}
} // namespace qfmla_a16c4
#endif
