/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef FLASH_ATTN_GRAD_METADATA_ARCH92_H
#define FLASH_ATTN_GRAD_METADATA_ARCH92_H

#include <cstddef>
#include <vector>

// arch92: 256x128 Cube tasks, one AIV per AIC. This layout is independent of
// the A5 36-AIC/72-AIV layout. All offsets count int32 elements, not bytes.
namespace fag_arch92 {
using Index = long long;
constexpr Index MAX_CORES = 80;
constexpr Index BASE_M = 256;
constexpr Index BASE_N = 128;
constexpr Index STARTS = 8;
constexpr Index ENDS = STARTS + MAX_CORES;
constexpr Index TND_STARTS = ENDS + MAX_CORES; // Reserved; TND is unsupported.
constexpr Index MASK_MODE = TND_STARTS + MAX_CORES;
constexpr Index PRE_CORES = MASK_MODE + 5;
constexpr Index DQ_ROWS = MASK_MODE + 6;
constexpr Index DKV_ROWS = MASK_MODE + 7;
constexpr Index DQ_STARTS = MASK_MODE + 8;
constexpr Index DQ_ENDS = DQ_STARTS + MAX_CORES;
constexpr Index DKV_STARTS = DQ_ENDS + MAX_CORES;
constexpr Index DKV_ENDS = DKV_STARTS + MAX_CORES;
constexpr Index ELEMENTS = DKV_ENDS + MAX_CORES;
constexpr Index MAX_I32 = 2147483647;

constexpr Index Min(Index a, Index b)
{
    return a < b ? a : b;
}
constexpr Index Max(Index a, Index b)
{
    return a > b ? a : b;
}
constexpr Index Ceil(Index a, Index b)
{
    return a / b + (a % b != 0);
}

struct Params {
    Index b;
    Index n1; // Q heads, including all GQA groups.
    Index n2; // KV heads, shared by n1 / n2 Q heads.
    Index s1;
    Index s2;
    Index cores;
    Index mask;
    Index left;
    Index right;
};

struct Split {
    Index used = 0;
    Index factor = 0;
    Index s1Outer = 0;
    Index s2Outer = 0;
    Index starts[MAX_CORES] = {};
    Index ends[MAX_CORES] = {};
};

// Port of old arch92 GetParseS1S2OuterInfo. Tokens are right-bottom adjusted
// exactly as ProcessTokensInfo; no 128-row/A5 column mapping is used.
constexpr void Column(const Params& p, Index col, Index& begin, Index& end)
{
    const Index leftToken = (p.mask == 3 || p.left == -1 ? MAX_I32 : p.left) + p.s1 - p.s2;
    const Index rightToken = (p.mask == 3 ? 0 : (p.right == -1 ? MAX_I32 : p.right)) - p.s1 + p.s2;
    const Index leftPoint = Max(0, col * BASE_N - rightToken);
    begin = leftPoint >= p.s1 ? Ceil(p.s1, BASE_M) : leftPoint / BASE_M;
    const Index rightPoint = Min(Max(0, Min((col + 1) * BASE_N, p.s2) + leftToken), p.s1);
    end = Ceil(rightPoint, BASE_M);
    if (p.mask == 0) {
        begin = 0;
        end = Ceil(p.s1, BASE_M);
    }
}

// The stages mirror InitFagParams / DoFagDenseSplit / DoFagSparseBlockInfo
// in flash_attn_grad_metadata_split.h. Geometry and sparse boundary rules
// come from the old arch92 FlashAttentionScoreGradTilingUs1s2Bs2David,
// not the arch35 128-row split or its two-AIV pre/post partition.
inline bool InitParams(const Params& p, Split& out)
{
    out = Split{};
    if (p.b < 0 || p.n1 <= 0 || p.n2 <= 0 || p.n1 % p.n2 != 0 || p.s1 < 0 || p.s2 < 0 || p.s1 > MAX_I32 ||
        p.s2 > MAX_I32 || p.cores <= 0 || p.cores > MAX_CORES || (p.mask != 0 && p.mask != 3 && p.mask != 4) ||
        p.left < -1 || p.right < -1 || p.left > MAX_I32 || p.right > MAX_I32) {
        return false;
    }
    out.s1Outer = Ceil(p.s1, BASE_M);
    out.s2Outer = Ceil(p.s2, BASE_N);
    // Serialized task indices and pre/post row indices are int32 in the ABI.
    // Reject overflow before multiplication or truncation.
    if (p.b > MAX_I32 / p.n1) {
        return false;
    }
    const Index heads = p.b * p.n1;
    const Index kvHeads = p.b * p.n2;
    if ((p.s1 != 0 && heads > MAX_I32 / p.s1) || (p.s2 != 0 && kvHeads > MAX_I32 / p.s2)) {
        return false;
    }
    if (out.s1Outer != 0 && out.s2Outer != 0 &&
        (out.s1Outer > MAX_I32 / out.s2Outer || heads > MAX_I32 / (out.s1Outer * out.s2Outer))) {
        return false;
    }
    return true;
}

inline void DoDenseSplit(const Params& p, Split& out)
{
    const Index fusedOuter = p.b * p.n1 * out.s1Outer * out.s2Outer;
    if (fusedOuter == 0) {
        return;
    }
    out.factor = Ceil(fusedOuter, p.cores);
    out.used = Ceil(fusedOuter, out.factor);
    for (Index core = 0; core < out.used; ++core) {
        out.starts[core] = core * out.factor;
        out.ends[core] = Min((core + 1) * out.factor, fusedOuter);
    }
}

struct ParseInfo {
    Index begin = 0;
    Index end = 0;
    Index length = 0; // Inclusive column prefix of valid S1 blocks.
};

inline void GetParseS1S2OuterInfo(const Params& p, std::vector<ParseInfo>& parseInfo)
{
    Index prefix = 0;
    for (Index col = 0; col < static_cast<Index>(parseInfo.size()); ++col) {
        auto& entry = parseInfo[col];
        // Old arch92 uses >= at the left intersection boundary, and clips
        // the final S2 column to its real tail before computing the end.
        Column(p, col, entry.begin, entry.end);
        prefix += Max(entry.end - entry.begin, 0);
        entry.length = prefix;
    }
}

inline bool GetCommonS1S2OuterIndex(const std::vector<ParseInfo>& parseInfo, Index gTail, Index& s1oIdx, Index& s2oIdx)
{
    Index preSize = 0;
    for (Index col = 0; col < static_cast<Index>(parseInfo.size()); ++col) {
        const auto& entry = parseInfo[col];
        if (gTail >= preSize && gTail < entry.length) {
            s2oIdx = col;
            // Match old arch92's -1 here and +1 when serializing the boundary.
            s1oIdx = entry.begin + gTail - preSize - 1;
            return true;
        }
        preSize = entry.length;
    }
    return false;
}

inline bool DoSparseBlockInfo(const Params& p, Split& out)
{
    std::vector<ParseInfo> parseInfo(static_cast<std::size_t>(out.s2Outer));
    GetParseS1S2OuterInfo(p, parseInfo);
    const Index s1s2oCount = parseInfo.back().length;
    const Index g = p.n1 / p.n2;
    const Index fusedOuter = p.b * p.n2 * g * s1s2oCount;
    if (fusedOuter == 0) {
        return true; // Fully masked: retain empty intervals, avoid division by zero.
    }
    out.factor = Ceil(fusedOuter, p.cores);
    out.used = Ceil(fusedOuter, out.factor);
    const Index n2gs1s2o = p.n2 * g * s1s2oCount;
    const Index gs1s2o = g * s1s2oCount;
    out.starts[0] = 0;
    out.ends[out.used - 1] = p.b * p.n2 * g * out.s1Outer * out.s2Outer;
    for (Index core = 1; core < out.used; ++core) {
        const Index currentIdx = Min(core * out.factor, fusedOuter);
        const Index bIdx = currentIdx / n2gs1s2o;
        const Index bTail = currentIdx % n2gs1s2o;
        const Index n2Idx = bTail / gs1s2o;
        const Index n2Tail = bTail % gs1s2o;
        const Index gIdx = n2Tail / s1s2oCount;
        const Index gTail = n2Tail % s1s2oCount;
        Index s1oIdx = 0;
        Index s2oIdx = 0;
        if (!GetCommonS1S2OuterIndex(parseInfo, gTail, s1oIdx, s2oIdx)) {
            return false;
        }
        out.starts[core] = (((bIdx * p.n2 + n2Idx) * g + gIdx) * out.s2Outer + s2oIdx) * out.s1Outer + s1oIdx + 1;
        out.ends[core - 1] = out.starts[core];
    }
    return true;
}

inline bool Build(const Params& p, Split& out)
{
    if (!InitParams(p, out)) {
        return false;
    }
    if (p.b == 0 || p.s1 == 0 || p.s2 == 0) {
        return true;
    }
    // Unbounded window is normalized to dense by the arch92 FAG host too.
    if (p.mask == 0 || (p.mask == 4 && p.left == -1 && p.right == -1)) {
        DoDenseSplit(p, out);
        return true;
    }
    return DoSparseBlockInfo(p, out);
}

// TND variable-length dense grid: metadata only decides which core scans which
// slice of the dense index space, so any partition is numerically correct.
// Splitting by raw dense index leaves cores idle when per-batch lengths differ
// a lot; balance the *valid* block count instead. Only mask 0/3 are handled
// exactly here (the enabled non-deterministic TND variants); mask 4 falls back
// to the legacy split, and the deterministic kernel ignores this metadata.
inline bool TndSpatialValid(const Params& p, Index sq, Index sk, Index s1o, Index s2o)
{
    const Index s1Left = s1o * BASE_M;
    const Index s2Left = s2o * BASE_N;
    const bool rowOk = sq > s1Left;
    if (p.mask == 0) {
        return rowOk && sk > s2Left;
    }
    const Index s2EndLen = Min(Max(sk - sq + BASE_M * (s1o + 1), 0), sk);
    return rowOk && s2EndLen > s2Left;
}

inline bool DoTndBalancedSplit(const Params& p, const std::vector<int64_t>& cuQ, const std::vector<int64_t>& cuK,
                               Split& out)
{
    const Index s1Outer = out.s1Outer;
    const Index s2Outer = out.s2Outer;
    const Index spatial = s1Outer * s2Outer;
    const Index fusedOuter = p.b * p.n1 * spatial;
    if (fusedOuter <= 0 || spatial <= 0) {
        return true;
    }
    out.factor = Ceil(fusedOuter, p.cores);

    // spatialValid is head-independent: dense index order is
    // b -> n1 -> s2o -> s1o, and validity only depends on (b, s2o, s1o).
    std::vector<unsigned char> spatialValid(static_cast<std::size_t>(p.b * spatial), 0);
    Index totalValid = 0;
    for (Index b = 0; b < p.b; ++b) {
        const Index sq = cuQ[b + 1] - cuQ[b];
        const Index sk = cuK[b + 1] - cuK[b];
        for (Index s2o = 0; s2o < s2Outer; ++s2o) {
            for (Index s1o = 0; s1o < s1Outer; ++s1o) {
                if (TndSpatialValid(p, sq, sk, s1o, s2o)) {
                    spatialValid[static_cast<std::size_t>(b * spatial + s2o * s1Outer + s1o)] = 1;
                    ++totalValid;
                }
            }
        }
    }
    totalValid *= p.n1;
    // Cost model: scanning one dense index costs 1; a valid block costs
    // kValidCost extra (decode + real cube/vector work). Pure valid-count
    // balancing would hand a huge mostly-invalid batch tail to a single core,
    // so weight dense scanning too. Balanced dense batches (valid==dense)
    // degenerate to the old dense split.
    const Index kValidCost = 4;
    const Index totalCost = fusedOuter + kValidCost * totalValid;
    const Index used = Min(p.cores, fusedOuter);
    out.used = used;
    const Index base = totalCost / used;
    const Index rem = totalCost % used;
    Index nextTarget = base + (rem > 0 ? 1 : 0);
    Index cumCost = 0;
    Index core = 0;
    Index idx = 0;
    bool done = false;
    out.starts[0] = 0;
    for (Index b = 0; b < p.b && !done; ++b) {
        for (Index h = 0; h < p.n1 && !done; ++h) {
            for (Index s2o = 0; s2o < s2Outer && !done; ++s2o) {
                for (Index s1o = 0; s1o < s1Outer; ++s1o, ++idx) {
                    const bool valid = spatialValid[static_cast<std::size_t>(b * spatial + s2o * s1Outer + s1o)] != 0;
                    cumCost += 1 + (valid ? kValidCost : 0);
                    if (cumCost >= nextTarget) {
                        out.ends[core] = idx + 1;
                        ++core;
                        if (core >= used) {
                            done = true;
                            break;
                        }
                        out.starts[core] = idx + 1;
                        nextTarget += base + (core < rem ? 1 : 0);
                    }
                }
            }
        }
    }
    // Cost targets can overshoot on small grids, so the greedy may close fewer
    // than `used` cores. Never emit empty intervals: report only the cores that
    // were actually filled and let the last one cover the remaining tail.
    if (core == 0) {
        out.used = 0;
        return true;
    }
    out.used = core;
    out.ends[core - 1] = fusedOuter;
    for (Index c = core; c < MAX_CORES; ++c) {
        out.starts[c] = 0;
        out.ends[c] = 0;
    }
    return true;
}

inline bool BuildTnd(const Params& p, const std::vector<int64_t>& cuQ, const std::vector<int64_t>& cuK, bool hasSeqused,
                     Split& out)
{
    if (!InitParams(p, out)) {
        return false;
    }
    if (p.b == 0 || p.s1 == 0 || p.s2 == 0) {
        return true;
    }
    if (!hasSeqused && (p.mask == 0 || p.mask == 3) && static_cast<Index>(cuQ.size()) >= p.b + 1 &&
        static_cast<Index>(cuK.size()) >= p.b + 1) {
        return DoTndBalancedSplit(p, cuQ, cuK, out);
    }
    return Build(p, out);
}

template <class T>
constexpr void Write(const Params& p, const Split& split, Index layout, T* dst)
{
    for (Index i = 0; i < ELEMENTS; ++i) {
        dst[i] = 0;
    }
    dst[0] = 0; // BN2GS1S2 only.
    dst[1] = static_cast<T>(split.used);
    dst[2] = static_cast<T>(split.factor);
    dst[3] = static_cast<T>(split.s1Outer);
    dst[4] = static_cast<T>(split.s2Outer);
    dst[5] = static_cast<T>(layout);
    dst[6] = p.mask != 0;
    dst[7] = static_cast<T>(p.mask);
    dst[MASK_MODE] = static_cast<T>(p.mask);
    dst[MASK_MODE + 1] = static_cast<T>(p.left);
    dst[MASK_MODE + 2] = static_cast<T>(p.right);
    dst[MASK_MODE + 3] = static_cast<T>(p.s1);
    dst[MASK_MODE + 4] = static_cast<T>(p.s2);
    // Launch all requested pairs: empty workers still join pre/post barriers.
    dst[PRE_CORES] = static_cast<T>(p.cores);
    const Index dqRows = p.b * p.n1 * p.s1;
    const Index dkvRows = p.b * p.n2 * p.s2;
    dst[DQ_ROWS] = static_cast<T>(dqRows);
    dst[DKV_ROWS] = static_cast<T>(dkvRows);
    for (Index core = 0; core < p.cores; ++core) {
        dst[STARTS + core] = static_cast<T>(split.starts[core]);
        dst[ENDS + core] = static_cast<T>(split.ends[core]);
        dst[DQ_STARTS + core] = static_cast<T>(dqRows * core / p.cores);
        dst[DQ_ENDS + core] = static_cast<T>(dqRows * (core + 1) / p.cores);
        dst[DKV_STARTS + core] = static_cast<T>(dkvRows * core / p.cores);
        dst[DKV_ENDS + core] = static_cast<T>(dkvRows * (core + 1) / p.cores);
    }
}
} // namespace fag_arch92
#endif
