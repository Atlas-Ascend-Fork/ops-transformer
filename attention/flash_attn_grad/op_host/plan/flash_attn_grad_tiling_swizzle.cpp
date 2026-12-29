/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "flash_attn_grad_tiling_swizzle.h"
#include "deterministic/flash_attn_grad_tiling_deter.h"
#include "deterministic/flash_attn_grad_tiling_deter_tnd.h"

#include <algorithm>
#include <limits>
#include <set>
#include <vector>

#include "flash_attn_grad_block_outer.h"
#include "flash_attn_grad_sparse.h"

namespace optiling {
namespace {
constexpr int64_t CUBE_BASE = 128;
constexpr uint64_t INPUT_BYTES = 2;
constexpr uint64_t FP32_BYTES = 4;
constexpr uint64_t COMPRESSED_MASK_BYTES = 2048 * 2048;

int64_t CeilDivSigned(int64_t value, int64_t divisor)
{
    return value >= 0 ? (value + divisor - 1) / divisor : value / divisor;
}

// Same effective columns as padded_block_valid / col_prefix_body. The ASC
// GetSparseBlockInfo partition is a contiguous interval in this packed order.
// Keep int64_t offsets: std::set<int> in the old ASC estimate can alias large grids.
struct ValidColumns {
    std::vector<int64_t> begin;
    std::vector<int64_t> prefix;
};

ValidColumns BuildValidColumns(const FagParsedInfo& info, int64_t m, int64_t n)
{
    ValidColumns columns;
    columns.begin.resize(n);
    columns.prefix.resize(n + 1, 0);
    const int64_t p =
        info.maskMode == MASK_MODE_CAUSAL ? m - 1 : std::min(CeilDivSigned(info.s1Token, CUBE_BASE), m - 1);
    const int64_t q = std::min(CeilDivSigned(info.s2Token, CUBE_BASE), n - 1);
    for (int64_t c = 0; c < n; ++c) {
        int64_t lo = 0;
        int64_t hi = m - 1;
        if (info.maskMode != MASK_MODE_NO_MASK) {
            lo = std::max(c - q, int64_t{0});
            hi = std::min(c + p, m - 1);
            if (c == n - 1 && info.maskMode == MASK_MODE_WINDOW) {
                const int64_t alignedEnd = CeilDivSigned(info.s2, 64) * 64;
                hi = std::min(CeilDivSigned(alignedEnd + info.s1Token, CUBE_BASE) - 1, m - 1);
            }
        }
        columns.begin[c] = lo;
        columns.prefix[c + 1] = columns.prefix[c] + std::max(hi - lo + 1, int64_t{0});
    }
    return columns;
}

bool ProductFits(int64_t lhs, int64_t rhs)
{
    return lhs >= 0 && rhs > 0 && lhs <= std::numeric_limits<int64_t>::max() / rhs;
}

// Port of ASC CheckExceedL2Cache: interleave one effective tile per active core,
// accumulate distinct Q and KV addresses, and stop only after exceeding L2.
// D and Dv are independent: y/dout use Dv, q/dq and k/dk use D.
bool CheckExceedL2(const FagParsedInfo& info, const ValidColumns& columns, int64_t m, int64_t n,
                   FagSchedulePlan& schedule)
{
    const int64_t perHead = schedule.normalValidPerHead;
    const int64_t total = perHead * info.b * info.n2 * info.g;
    const uint64_t qBytes = CUBE_BASE * ((info.d + 2 * info.dv) * INPUT_BYTES + info.d * FP32_BYTES);
    const uint64_t kvBytes = CUBE_BASE * (info.d + info.dv) * (INPUT_BYTES + FP32_BYTES);
    std::set<int64_t> qAddresses;
    std::set<int64_t> kvAddresses;
    uint64_t usedBytes = 0;
    for (int64_t round = 0; round < schedule.normalMaxValidBlocks; ++round) {
        for (int64_t core = 0; core < schedule.normalBlockOuter; ++core) {
            const int64_t packed = core * schedule.normalMaxValidBlocks + round;
            if (packed >= total) {
                continue;
            }
            const int64_t head = packed / perHead;
            const int64_t within = packed % perHead;
            const auto end = std::upper_bound(columns.prefix.begin(), columns.prefix.end(), within);
            const int64_t col = static_cast<int64_t>(end - columns.prefix.begin()) - 1;
            const int64_t row = columns.begin[col] + within - columns.prefix[col];
            if (qAddresses.insert(head * m + row).second) {
                usedBytes += qBytes;
            }
            if (kvAddresses.insert((head / info.g) * n + col).second) {
                usedBytes += kvBytes;
            }
            if (usedBytes > info.l2CacheSize) {
                schedule.normalWorkingSetBytes = usedBytes;
                return true;
            }
        }
    }
    if (info.maskMode != MASK_MODE_NO_MASK) {
        usedBytes += COMPRESSED_MASK_BYTES;
    }
    schedule.normalWorkingSetBytes = usedBytes;
    return usedBytes > info.l2CacheSize;
}

// ---------------------------------------------------------------------------
// arch92 swizzle admission: port of AscendC CheckExceedL2Cache using the
// arch92 256x128 tile geometry (s1Inner=256, s2Inner=128, ratios=1).
// ---------------------------------------------------------------------------
struct Arch92Columns {
    std::vector<int64_t> begin;
    std::vector<int64_t> end;
    int64_t validPerHead = 0;
};

Arch92Columns BuildArch92Columns(const FagParsedInfo& info, int64_t s1Outer, int64_t s2Outer)
{
    Arch92Columns cols;
    cols.begin.resize(static_cast<size_t>(s2Outer), 0);
    cols.end.resize(static_cast<size_t>(s2Outer), 0);
    const int64_t s1Inner = FagS1Inner(true);
    const int64_t s2Inner = FagS2Inner(true);
    const int64_t s1CvInner = std::max<int64_t>(1, FagCvInner(info.s1, s1Inner, FagS1CvRatio(true)));
    const int64_t cvS2Inner = std::max<int64_t>(1, FagCvInner(info.s2, s2Inner, FagS2CvRatio(true)));
    int64_t s2CvTail = info.s2 - (s2Outer - 1) * cvS2Inner;
    if (s2CvTail <= 0) {
        s2CvTail = cvS2Inner;
    }
    for (int64_t i = 0; i < s2Outer; ++i) {
        if (info.sparseType == FAG_SPARSE_TYPE_DENSE) {
            cols.begin[i] = 0;
            cols.end[i] = s1Outer;
        } else {
            const int64_t leftPoint = std::max(int64_t{0}, cvS2Inner * i - info.s2Token);
            const int64_t beginIdx = (leftPoint >= info.s1) ? CeilDivSigned(info.s1, s1CvInner) : leftPoint / s1CvInner;
            const int64_t cvBlockTail = (i == s2Outer - 1) ? s2CvTail : cvS2Inner;
            const int64_t rightPoint =
                std::min(std::max(int64_t{0}, cvS2Inner * i + cvBlockTail + info.s1Token), info.s1);
            const int64_t endIdx = CeilDivSigned(rightPoint, s1CvInner);
            cols.begin[i] = std::max<int64_t>(0, std::min(beginIdx, s1Outer));
            cols.end[i] = std::max<int64_t>(cols.begin[i], std::min(endIdx, s1Outer));
        }
        cols.validPerHead += std::max<int64_t>(0, cols.end[i] - cols.begin[i]);
    }
    return cols;
}

bool Arch92IsValid(const Arch92Columns& cols, int64_t s1Outer, int64_t s2Outer, int64_t blockIdx)
{
    const int64_t spatial = s1Outer * s2Outer;
    const int64_t tail = blockIdx % spatial;
    const int64_t s2o = tail / s1Outer;
    const int64_t s1o = tail % s1Outer;
    if (s2o < 0 || s2o >= static_cast<int64_t>(cols.begin.size())) {
        return false;
    }
    return s1o >= cols.begin[s2o] && s1o < cols.end[s2o];
}

int64_t Arch92DenseIndexAtValidOrdinal(const FagParsedInfo& info, const Arch92Columns& cols, int64_t s1Outer,
                                       int64_t s2Outer, int64_t validPerHead, int64_t ordinal)
{
    const int64_t g = info.g;
    const int64_t head = ordinal / validPerHead;
    const int64_t within = ordinal % validPerHead;
    int64_t pre = 0;
    int64_t s2o = 0;
    int64_t s1o = 0;
    for (int64_t c = 0; c < s2Outer; ++c) {
        const int64_t len = std::max<int64_t>(0, cols.end[c] - cols.begin[c]);
        if (within < pre + len) {
            s2o = c;
            s1o = cols.begin[c] + (within - pre);
            break;
        }
        pre += len;
    }
    const int64_t go = head % g;
    const int64_t bn = head / g;
    const int64_t n2o = bn % info.n2;
    const int64_t bo = bn / info.n2;
    return (((bo * info.n2 + n2o) * g + go) * s2Outer + s2o) * s1Outer + s1o;
}

int64_t Arch92CheckExceedL2(const FagParsedInfo& info, const Arch92Columns& cols, int64_t s1Outer, int64_t s2Outer)
{
    const int64_t cores = static_cast<int64_t>(info.aicNum);
    if (cores <= 0 || s1Outer <= 0 || s2Outer <= 0) {
        return -1;
    }
    const int64_t spatial = s1Outer * s2Outer;
    const int64_t g = info.g;
    const int64_t denseFused = info.b * info.n2 * g * spatial;
    const bool dense = info.sparseType == FAG_SPARSE_TYPE_DENSE;
    const int64_t validFused = dense ? denseFused : info.b * info.n2 * g * cols.validPerHead;
    if (validFused <= 0) {
        return -1;
    }
    const int64_t factor = CeilDivSigned(validFused, cores);
    const int64_t used = factor > 0 ? CeilDivSigned(validFused, factor) : 0;
    if (used <= 0) {
        return -1;
    }
    std::vector<int64_t> starts(static_cast<size_t>(used), 0);
    std::vector<int64_t> ends(static_cast<size_t>(used), denseFused);
    if (dense) {
        for (int64_t c = 0; c < used; ++c) {
            starts[c] = c * factor;
            ends[c] = std::min((c + 1) * factor, denseFused);
        }
    } else {
        starts[0] = 0;
        for (int64_t c = 1; c < used; ++c) {
            const int64_t boundary = std::min(c * factor, validFused);
            if (boundary >= validFused) {
                starts[c] = denseFused;
            } else {
                starts[c] = Arch92DenseIndexAtValidOrdinal(info, cols, s1Outer, s2Outer, cols.validPerHead, boundary);
            }
            ends[c - 1] = starts[c];
        }
        ends[used - 1] = denseFused;
    }
    // AscendC uses fBaseParams.d for both Q-side and KV-side bytes.
    const uint64_t qBytes = static_cast<uint64_t>(FagS1Inner(true)) * info.d * (INPUT_BYTES * 3 + FP32_BYTES);
    const uint64_t kvBytes = static_cast<uint64_t>(FagS2Inner(true)) * info.d * (INPUT_BYTES * 2 + FP32_BYTES * 2);
    std::set<std::pair<int64_t, int64_t>> qAddr;
    std::set<std::pair<int64_t, int64_t>> kvAddr;
    std::vector<int64_t> loopIdx(static_cast<size_t>(used), 0);
    uint64_t usedBytes = 0;
    for (int64_t round = 0; round < factor; ++round) {
        for (int64_t c = 0; c < used; ++c) {
            while (starts[c] + loopIdx[c] < ends[c] && !Arch92IsValid(cols, s1Outer, s2Outer, starts[c] + loopIdx[c])) {
                ++loopIdx[c];
            }
            const int64_t idx = starts[c] + loopIdx[c];
            if (idx >= ends[c]) {
                continue;
            }
            ++loopIdx[c];
            const int64_t tail = idx % spatial;
            const int64_t s2o = tail / s1Outer;
            const int64_t s1o = tail % s1Outer;
            const int64_t head = idx / spatial;
            const int64_t go = head % g;
            const int64_t bn = head / g;
            const int64_t n2o = bn % info.n2;
            const int64_t bo = bn / info.n2;
            if (qAddr.insert({((bo * info.n2 + n2o) * g + go), s1o}).second) {
                usedBytes += qBytes;
            }
            if (kvAddr.insert({bo * info.n2 + n2o, s2o}).second) {
                usedBytes += kvBytes;
            }
            if (usedBytes > info.l2CacheSize) {
                return 1;
            }
        }
    }
    if (info.maskMode != MASK_MODE_NO_MASK) {
        usedBytes += COMPRESSED_MASK_BYTES;
    }
    return usedBytes > info.l2CacheSize ? 1 : 0;
}
} // namespace

void DecideSwizzle(const FagParsedInfo& info, const FagKernelPlan& kernel, FagSchedulePlan& schedule,
                   FagRouteTrace& trace)
{
    schedule.swizzle = 0;
    // The deterministic family planner and its key encoding remain independent.
    if (info.isDeterministic && !info.isArch92) {
        if (info.isTnd) {
            DecideTndDeterministicSchedule(info, kernel, schedule, trace);
        } else {
            DecideFixedDeterministicSchedule(info, kernel, schedule, trace);
        }
        return;
    }
    if (info.isArch92) {
        // AscendC arch92 swizzle: only non-deterministic BN2GS1S2 (single GS
        // split), requires full-chip launch and L2 working set over capacity.
        if (info.isDeterministic) {
            trace.swizzleReject = "deterministic";
            return;
        }
        if (kernel.tmpl != TMPL_BN2GS1S2) {
            trace.swizzleReject = "not-bn2gs1s2";
            return;
        }
        if (info.hasSeqused) {
            trace.swizzleReject = "seqused";
            return;
        }
        if (info.layout != LAYOUT_NOT_TND && info.layout != LAYOUT_TND) {
            trace.swizzleReject = "unsupported-layout";
            return;
        }
        if (info.l2CacheSize == 0 || info.aicNum == 0 || info.b <= 0 || info.n2 <= 0 || info.g <= 0) {
            trace.swizzleReject = "unknown-l2";
            return;
        }
        if (info.isTnd) {
            if (info.b >= 129 || info.t1 <= 0 || info.t2 <= 0) {
                trace.swizzleReject = "tnd-bound";
                return;
            }
            if (schedule.usedCube != info.aicNum) {
                trace.swizzleReject = "partial-effective-chip";
                return;
            }
            // Arch35-style runtime admission: actual lengths, sparse type,
            // blockOuter saturation, L2 working set and load balance are
            // decided in AICPU metadata; the kernel falls back to the linear
            // metadata schedule when metadata eligibility fails.
            schedule.swizzle = 1;
            trace.swizzleReject = "tnd-runtime-candidate";
            return;
        }
        int64_t s1Outer = 0;
        int64_t s2Outer = 0;
        FagS1S2Outer(true, info.s1, info.s2, s1Outer, s2Outer);
        if (s1Outer <= 0 || s2Outer <= 0) {
            trace.swizzleReject = "degenerate-grid";
            return;
        }
        const int64_t validPerHead = info.totalPerBatchNum > 0 ? info.totalPerBatchNum : s1Outer * s2Outer;
        if (!ProductFits(info.b, info.n2) || !ProductFits(info.b * info.n2, info.g) ||
            !ProductFits(info.b * info.n2 * info.g, validPerHead)) {
            trace.swizzleReject = "grid-overflow";
            return;
        }
        const int64_t totalValid = info.b * info.n2 * info.g * validPerHead;
        const int64_t blockOuter = FagDenseBlockOuter(totalValid, static_cast<int64_t>(info.aicNum));
        if (blockOuter != static_cast<int64_t>(info.aicNum) || schedule.usedCube != info.aicNum) {
            trace.swizzleReject = "partial-effective-chip";
            return;
        }
        const Arch92Columns cols = BuildArch92Columns(info, s1Outer, s2Outer);
        const int64_t exceed = Arch92CheckExceedL2(info, cols, s1Outer, s2Outer);
        if (exceed <= 0) {
            trace.swizzleReject = "working-set-fits";
            return;
        }
        schedule.swizzle = 1;
        trace.swizzleReject = "accepted";
        return;
    }
    if (kernel.tmpl == TMPL_BN2S2 && info.isTnd) {
        // Runtime metadata knows the final split, actual lengths and load. A
        // swizzle-capable key still checks every ASC admission predicate there.
        const bool compactDense = info.maskMode == MASK_MODE_NO_MASK && !info.hasSeqused && info.keepProb == 1.0F;
        schedule.swizzle = info.l2CacheSize > 0 && info.b > 0 && (info.b < 129 || compactDense) ? 1 : 0;
        trace.swizzleReject = schedule.swizzle ? "runtime-tnd-bn2s2" : "tnd-bn2s2-bound";
        return;
    }
    if (kernel.tmpl != TMPL_BN2GS1S2) {
        trace.swizzleReject = "not-bn2gs1s2";
        return;
    }
    if (info.hasSeqused) {
        trace.swizzleReject = "seqused-variable-grid";
        return;
    }
    if (info.isTnd && (!info.tndAllSame || info.maxSeqlenQ <= 0 || info.maxSeqlenKv <= 0)) {
        trace.swizzleReject = "tnd-not-uniform";
        return;
    }
    if (info.layout != LAYOUT_NOT_TND && info.layout != LAYOUT_TND) {
        trace.swizzleReject = "unsupported-layout";
        return;
    }
    if (info.l2CacheSize == 0) {
        trace.swizzleReject = "unknown-l2";
        return;
    }
    const int64_t m = (info.s1 + CUBE_BASE - 1) / CUBE_BASE;
    const int64_t n = (info.s2 + CUBE_BASE - 1) / CUBE_BASE;
    if (m <= 0 || n <= 0 || info.b <= 0 || info.n2 <= 0 || info.g <= 0 || info.aicNum == 0) {
        trace.swizzleReject = "degenerate-grid";
        return;
    }
    const ValidColumns columns = BuildValidColumns(info, m, n);
    schedule.normalValidPerHead = columns.prefix.back();
    int64_t total = schedule.normalValidPerHead;
    if (!ProductFits(total, info.b) || !ProductFits(total * info.b, info.n2) ||
        !ProductFits(total * info.b * info.n2, info.g)) {
        trace.swizzleReject = "grid-overflow";
        return;
    }
    total *= info.b * info.n2 * info.g;
    if (total == 0) {
        trace.swizzleReject = "empty-effective-grid";
        return;
    }
    const int64_t cores = static_cast<int64_t>(info.aicNum);
    schedule.normalMaxValidBlocks = total / cores + (total % cores != 0);
    schedule.normalBlockOuter = (total - 1) / schedule.normalMaxValidBlocks + 1;
    const int64_t lengthLimit = info.s1 < 16384 ? 6 : (info.s1 / 16384) * 8;
    schedule.normalContinuousBlocks = std::min(schedule.normalMaxValidBlocks, lengthLimit);
    // ASC SetSparseParams also treats a full-window BAND as dense after token
    // correction. Keep this local to normal swizzle; do not alter other routes.
    const bool normalDense = info.sparseType == FAG_SPARSE_TYPE_DENSE ||
                             (info.maskMode == MASK_MODE_WINDOW && info.s1Token >= info.s1 && info.s2Token >= info.s2);
    // Equal-length TND only uses the ordinary mapping; storage/LSE stay TND.
    if (!info.isTnd && normalDense && info.s1 >= 32768 && info.s2 >= 32768) {
        schedule.normalSwizzleKind = 1;
    } else if (!info.isTnd && info.sparseType == FAG_SPARSE_TYPE_CAUSAL && info.s1 == info.s2 && info.s1 >= 32768) {
        schedule.normalSwizzleKind = 2;
    }
    if (schedule.usedCube != info.aicNum || schedule.normalBlockOuter != cores) {
        trace.swizzleReject = "partial-effective-chip";
        return;
    }
    // ASC's large-invalid-block exception is LEFT_UP_CAUSAL only. This API
    // exposes RIGHT_DOWN_CAUSAL and BAND; neither inherits that exception.
    if (!CheckExceedL2(info, columns, m, n, schedule)) {
        trace.swizzleReject = "working-set-fits";
        return;
    }
    schedule.swizzle = 1;
    trace.swizzleReject = "accepted";
}
} // namespace optiling
