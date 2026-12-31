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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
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
constexpr Index TND_STARTS = ENDS + MAX_CORES;
// Legacy TND column-swizzle prefix lives in TND_STARTS[0..B].
constexpr Index MASK_MODE = TND_STARTS + MAX_CORES;
constexpr Index PRE_CORES = MASK_MODE + 5;
constexpr Index DQ_ROWS = MASK_MODE + 6;
constexpr Index DKV_ROWS = MASK_MODE + 7;
constexpr Index DQ_STARTS = MASK_MODE + 8;
constexpr Index DQ_ENDS = DQ_STARTS + MAX_CORES;
constexpr Index DKV_STARTS = DQ_ENDS + MAX_CORES;
constexpr Index DKV_ENDS = DKV_STARTS + MAX_CORES;
constexpr Index ELEMENTS = DKV_ENDS + MAX_CORES;
// True per-batch max lengths (from cu) so the kernel prologue can drop its
// B-scan, plus the s2 8-alignment flag for the kvpad decision.
constexpr Index S1MAX_REAL = ELEMENTS;
constexpr Index S2MAX_REAL = ELEMENTS + 1;
constexpr Index S2_ALIGNED = ELEMENTS + 2;
constexpr Index S1S2_NONEMPTY = ELEMENTS + 3;
// New SwizzleMeta transport lives after the legacy geometry fields so it
// never aliases the TND_STARTS legacy prefix.
constexpr Index SWZ_TASK_NUM = ELEMENTS + 4;
constexpr Index SWZ_ACTIVE_CORES = ELEMENTS + 5;
constexpr Index SWZ_MODE = ELEMENTS + 6;
constexpr Index SWZ_ELIGIBLE = ELEMENTS + 7;
constexpr Index SWZ_WORK_LO = ELEMENTS + 8;
constexpr Index SWZ_WORK_HI = ELEMENTS + 9;
constexpr Index ELEMENTS2 = ELEMENTS + 10;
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
    Index d = 1;             // Q head dim; only used by the BN2
    Index dv = 1;            // V head dim; BN2MultiBlk requires D == Dv
    bool tnd = false;        // BN2MultiBlk is non-TND only
    bool hasSeqused = false; // BN2 family excludes effective-length inputs
};

// dst[0] value: 0 = BN2GS1S2, 1 = BN2
constexpr Index SPLIT_BN2GS1S2 = 0;
constexpr Index SPLIT_BN2 = 1;

struct Split {
    Index used = 0;
    Index factor = 0;
    Index s1Outer = 0;
    Index s2Outer = 0;
    Index kind = SPLIT_BN2GS1S2;
    Index starts[MAX_CORES] = {};
    Index ends[MAX_CORES] = {};
    // Legacy arch92 TND column-swizzle state: per-batch physical column
    // prefix sums and total valid columns (written to TND_STARTS).
    Index swzTotal = 0;
    Index swzPrefix[MAX_CORES] = {};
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

constexpr Index BN2_MAX_S = 128;
constexpr Index BN2_MAX_D = 768;
constexpr Index BN2_MULTIBLK_SEQ = 1024;
constexpr Index BN2_MULTIBLK_BN_MIN = 64;

inline bool Bn2SingleCapable(const Params& p)
{
    if (p.hasSeqused || p.n1 != p.n2 || p.d <= 0 || p.d > BN2_MAX_D) {
        return false;
    }
    const bool dimsOk = p.d == p.dv && !(p.tnd && p.d > 128);
    return dimsOk && p.s1 > 0 && p.s2 > 0 && p.s1 <= BN2_MAX_S && p.s2 <= BN2_MAX_S;
}

inline bool Bn2MultiBlkCapable(const Params& p)
{
    return !p.tnd && !p.hasSeqused && p.n1 == p.n2 && p.d > 0 && p.d <= BN2_MAX_D && p.d == p.dv &&
           p.b * p.n1 >= BN2_MULTIBLK_BN_MIN && (p.s1 > BN2_MAX_S || p.s2 > BN2_MAX_S) && p.s1 <= BN2_MULTIBLK_SEQ &&
           p.s2 <= BN2_MULTIBLK_SEQ;
}

inline void DoBn2MultiBlkDense(const Params& p, Split& out)
{
    const Index g = p.n1 / p.n2;
    const Index bn = p.b * p.n2 * g;
    const Index spatial = out.s1Outer * out.s2Outer;
    if (bn <= 0 || spatial <= 0) {
        return;
    }
    out.factor = Ceil(bn, p.cores);
    out.used = Ceil(bn, out.factor);
    for (Index core = 0; core < out.used; ++core) {
        out.starts[core] = core * out.factor * spatial;
        out.ends[core] = Min((core + 1) * out.factor, bn) * spatial;
    }
}

inline bool DoBn2MultiBlkSparse(const Params& p, Split& out)
{
    std::vector<ParseInfo> parseInfo(static_cast<std::size_t>(out.s2Outer));
    GetParseS1S2OuterInfo(p, parseInfo);
    const Index s1s2oCount = parseInfo.back().length;
    const Index g = p.n1 / p.n2;
    const Index bn = p.b * p.n2 * g;
    if (bn <= 0) {
        return true;
    }
    out.factor = Ceil(bn, p.cores);
    out.used = Ceil(bn, out.factor);
    if (s1s2oCount <= 0) {
        out.used = 0;
        return true;
    }

    const Index flatTotal = p.b * p.n2 * g * out.s1Outer * out.s2Outer;
    const Index n2gs1s2o = p.n2 * g * s1s2oCount;
    const Index gs1s2o = g * s1s2oCount;
    out.starts[0] = 0;
    out.ends[out.used - 1] = flatTotal;
    for (Index core = 1; core < out.used; ++core) {
        const Index currentIdx = Min(core * out.factor, bn) * s1s2oCount;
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
    const bool dense = (p.mask == 0 || (p.mask == 4 && p.left == -1 && p.right == -1));
    if (Bn2MultiBlkCapable(p)) {
        out.kind = SPLIT_BN2;
        if (dense) {
            DoBn2MultiBlkDense(p, out);
            return true;
        }
        return DoBn2MultiBlkSparse(p, out);
    }
    out.kind = Bn2SingleCapable(p) ? SPLIT_BN2 : SPLIT_BN2GS1S2;
    if (dense) {
        DoDenseSplit(p, out);
        return true;
    }
    return DoSparseBlockInfo(p, out);
}

// TND variable-length dense grid: metadata partitions the compact valid-block
// ordinal space across cores so invalid tail blocks do not starve load balance.
// Mask 0/3/4 are handled; the deterministic kernel ignores these intervals.
inline void TndColumnRange(const Params& p, Index sq, Index sk, Index s2o, Index& begin, Index& end);
inline Index TndWorkingBytes(const Params& p, const std::vector<int64_t>& cuQ, const std::vector<int64_t>& cuK);

inline bool DoTndBalancedSplit(const Params& p, const std::vector<int64_t>& cuQ, const std::vector<int64_t>& cuK,
                               const std::vector<int64_t>& sequsedQ, const std::vector<int64_t>& sequsedKv, Split& out)
{
    const Index s1Outer = out.s1Outer;
    const Index s2Outer = out.s2Outer;
    const Index spatial = s1Outer * s2Outer;
    const Index fusedOuter = p.b * p.n1 * spatial;
    if (fusedOuter <= 0 || spatial <= 0) {
        return true;
    }
    const Index g = p.n1 / p.n2;
    const bool hasUsedQ = sequsedQ.size() >= static_cast<std::size_t>(p.b);
    const bool hasUsedKv = sequsedKv.size() >= static_cast<std::size_t>(p.b);

    struct TndBatchValid {
        Index validSum = 0;
        Index batchValid = 0;
        std::vector<Index> begin;
        std::vector<Index> end;
    };
    std::vector<TndBatchValid> info(static_cast<std::size_t>(p.b));
    Index totalValid = 0;
    for (Index b = 0; b < p.b; ++b) {
        const Index sq = hasUsedQ ? sequsedQ[static_cast<std::size_t>(b)] : Max(cuQ[b + 1] - cuQ[b], 0);
        const Index sk = hasUsedKv ? sequsedKv[static_cast<std::size_t>(b)] : Max(cuK[b + 1] - cuK[b], 0);
        auto& batch = info[static_cast<std::size_t>(b)];
        batch.begin.assign(static_cast<std::size_t>(s2Outer), 0);
        batch.end.assign(static_cast<std::size_t>(s2Outer), 0);
        Index validSum = 0;
        for (Index s2o = 0; s2o < s2Outer; ++s2o) {
            Index begin = 0;
            Index end = 0;
            TndColumnRange(p, sq, sk, s2o, begin, end);
            const Index cnt = Max(end - begin, 0);
            if (cnt > 0) {
                batch.begin[static_cast<std::size_t>(s2o)] = begin;
                batch.end[static_cast<std::size_t>(s2o)] = end;
            }
            validSum += cnt;
        }
        batch.validSum = validSum;
        batch.batchValid = p.n2 * g * validSum;
        totalValid += batch.batchValid;
    }
    // Legacy arch92 TND column-swizzle admission. Every valid physical
    // (b,n2,s2o) column is assigned cyclically to a core; each head rotates
    // its column order by (b*3+n2*7)%validS2 so causal/window column weights
    // are spread evenly.
    Index swzPref[MAX_CORES] = {};
    if (p.b < MAX_CORES) {
        for (Index b = 0; b < p.b; ++b) {
            Index validS2 = 0;
            const auto& batch = info[static_cast<std::size_t>(b)];
            for (Index s2o = 0; s2o < s2Outer; ++s2o) {
                if (Max(batch.end[static_cast<std::size_t>(s2o)] - batch.begin[static_cast<std::size_t>(s2o)], 0) > 0) {
                    ++validS2;
                }
            }
            swzPref[b + 1] = swzPref[b] + (p.n2 > 0 ? p.n2 * validS2 : 0);
        }
        bool swzEligible = (p.mask == 0 || p.mask == 3 || p.mask == 4) && out.kind == SPLIT_BN2GS1S2 &&
                           swzPref[p.b] > 0 && totalValid > 0;
        if (swzEligible && p.cores > 0) {
            std::vector<Index> coreWork(static_cast<std::size_t>(p.cores), 0);
            Index rank = 0;
            for (Index b = 0; b < p.b; ++b) {
                const auto& batch = info[static_cast<std::size_t>(b)];
                std::vector<Index> validWeights;
                validWeights.reserve(static_cast<std::size_t>(s2Outer));
                for (Index s2o = 0; s2o < s2Outer; ++s2o) {
                    const Index cnt =
                        Max(batch.end[static_cast<std::size_t>(s2o)] - batch.begin[static_cast<std::size_t>(s2o)], 0);
                    if (cnt > 0) {
                        validWeights.push_back(cnt);
                    }
                }
                const Index validS2 = static_cast<Index>(validWeights.size());
                if (validS2 <= 0 || p.n2 <= 0) {
                    continue;
                }
                for (Index n2 = 0; n2 < p.n2; ++n2) {
                    const Index shift = p.mask == 0 ? 0 : (b * 3 + n2 * 7) % validS2;
                    for (Index o = 0; o < validS2; ++o) {
                        const Index target = (o + shift) % validS2;
                        coreWork[static_cast<std::size_t>(rank % p.cores)] +=
                            g * validWeights[static_cast<std::size_t>(target)];
                        ++rank;
                    }
                }
            }
            Index maxWork = 0;
            for (Index w : coreWork) {
                if (w > maxWork) {
                    maxWork = w;
                }
            }
            if (maxWork * p.cores * 5 > totalValid * 6) {
                swzEligible = false;
            }
        }
        // Keep the legacy cyclic column swizzle for genuinely L2-exceeding
        // workloads. Small/L2-resident cases use the newer swizzle when
        // eligible, otherwise the linear schedule (matches master baseline).
        constexpr Index kLegacySwzMinWorkingBytes = static_cast<Index>(128) * 1024 * 1024;
        if (swzEligible && TndWorkingBytes(p, cuQ, cuK) <= kLegacySwzMinWorkingBytes) {
            swzEligible = false;
        }
        if (swzEligible) {
            out.swzTotal = swzPref[p.b];
            for (Index b = 0; b <= p.b; ++b) {
                out.swzPrefix[b] = swzPref[b];
            }
        }
    }
    out.factor = Ceil(fusedOuter, p.cores);
    if (totalValid <= 0) {
        out.used = 0;
        return true;
    }
    // AscendC GetSparseBlockInfo: compact valid blocks split by
    // blockFactor=ceil(total/aicNum), blockOuter=ceil(total/blockFactor).
    const Index factor = Ceil(totalValid, p.cores);
    const Index cores = factor > 0 ? Ceil(totalValid, factor) : 0;
    const Index used = Min(cores, fusedOuter);
    out.factor = factor;
    out.used = used;

    auto ordinal_to_dense = [&](Index ordinal) -> Index {
        Index acc = 0;
        for (Index b = 0; b < p.b; ++b) {
            const auto& batch = info[static_cast<std::size_t>(b)];
            if (batch.batchValid <= 0) {
                continue;
            }
            if (ordinal >= acc + batch.batchValid) {
                acc += batch.batchValid;
                continue;
            }
            Index rem = ordinal - acc;
            const Index perN2 = g * batch.validSum;
            const Index n2o = rem / perN2;
            rem %= perN2;
            for (Index s2o = 0; s2o < s2Outer; ++s2o) {
                const Index begin = batch.begin[static_cast<std::size_t>(s2o)];
                const Index end = batch.end[static_cast<std::size_t>(s2o)];
                const Index cnt = Max(end - begin, 0);
                const Index colValid = cnt * g;
                if (cnt > 0 && rem < colValid) {
                    const Index go = rem / cnt;
                    const Index s1o = begin + (rem % cnt);
                    return (((b * p.n2 + n2o) * s2Outer + s2o) * g + go) * s1Outer + s1o;
                }
                rem -= colValid;
            }
            return fusedOuter;
        }
        return fusedOuter;
    };

    for (Index core = 0; core < used; ++core) {
        const Index denseStart = ordinal_to_dense(core * factor);
        out.starts[core] = denseStart;
        if (core > 0) {
            out.ends[core - 1] = denseStart;
        }
    }
    out.ends[used - 1] = fusedOuter;
    for (Index c = used; c < MAX_CORES; ++c) {
        out.starts[c] = 0;
        out.ends[c] = 0;
    }
    return true;
}

inline bool BuildTnd(const Params& p, const std::vector<int64_t>& cuQ, const std::vector<int64_t>& cuK,
                     const std::vector<int64_t>& sequsedQ, const std::vector<int64_t>& sequsedKv, Split& out)
{
    if (!InitParams(p, out)) {
        return false;
    }
    if (p.b == 0 || p.s1 == 0 || p.s2 == 0) {
        return true;
    }
    if ((p.mask == 0 || p.mask == 3 || p.mask == 4) && static_cast<Index>(cuQ.size()) >= p.b + 1 &&
        static_cast<Index>(cuK.size()) >= p.b + 1) {
        // Short TND selects the single-block BN2 on the host
        out.kind = (p.s1 <= BN2_MAX_S && p.s2 <= BN2_MAX_S) ? SPLIT_BN2 : SPLIT_BN2GS1S2;
        return DoTndBalancedSplit(p, cuQ, cuK, sequsedQ, sequsedKv, out);
    }
    return Build(p, out);
}

// ---------------------------------------------------------------------------
// Swizzle column-schedule parameters (mirrors AscendC's tndSwizzleParam
// scalar fields). The host decides whether the swizzle tilingkey is used;
// metadata always computes the schedule so the kernel only reads 3 scalars.
// ---------------------------------------------------------------------------
struct SwizzleMeta {
    Index taskNum = 0;
    Index activeCores = 0;
    Index mode = 0; // 0 cyclic, 1 serpentine, 2 non-TND paired
    Index eligible = 0;
    Index workingBytes = 0;
};

inline void SwizzleSparseTokens(const Params& p, Index& s1Token, Index& s2Token, Index& sparseType)
{
    constexpr Index kInf = MAX_I32;
    if (p.mask == 3) {
        s1Token = kInf;
        s2Token = 0;
    } else if (p.mask == 4) {
        s1Token = (p.left == -1) ? kInf : p.left;
        s2Token = (p.right == -1) ? kInf : p.right;
    } else {
        s1Token = kInf;
        s2Token = kInf;
        sparseType = 0;
        return;
    }
    if (p.mask == 3 || p.mask == 4) {
        s1Token = s1Token + p.s1 - p.s2;
        s2Token = s2Token - p.s1 + p.s2;
    }
    if (p.mask == 3) {
        sparseType = (p.s1 <= p.s2) ? 1 : 2;
    } else {
        sparseType = (s1Token >= p.s1 && s2Token == 0) ? 1 : 2;
    }
}

inline SwizzleMeta BuildNonTndSwizzleMeta(const Params& p, const Split& split)
{
    SwizzleMeta meta;
    if (p.b <= 0 || p.n1 <= 0 || p.n2 <= 0 || p.n1 % p.n2 != 0 || p.cores <= 0 || p.s1 < 32768 || p.s2 < 32768 ||
        split.s2Outer <= 0 || split.s1Outer <= 0) {
        return meta;
    }
    Index s1Token = 0;
    Index s2Token = 0;
    Index sparseType = 0;
    SwizzleSparseTokens(p, s1Token, s2Token, sparseType);
    (void)s1Token;
    (void)s2Token;
    const bool isDense = sparseType == 0;
    const bool isCausal = sparseType == 1;
    if ((!isDense && !isCausal) || (isCausal && p.s1 != p.s2)) {
        return meta;
    }
    const Index cores = p.cores;
    const Index columnsPerHead = split.s2Outer;
    const Index heads = p.b * p.n2;
    const Index physicalColumns = heads * columnsPerHead;
    // Causal 列配对改为在同一 head 内配 (j, n-1-j)，单/奇数 KV head 的 GQA
    // (如 N2=1, N1=16) 也能平衡；偶数 head 配对结果与跨 head 配对等价。
    const Index pairColumns = (columnsPerHead + 1) / 2;
    const Index taskNum = isCausal ? heads * pairColumns : physicalColumns;
    if (taskNum < cores) {
        return meta;
    }
    const Index g = p.n1 / p.n2;
    std::vector<Index> coreWork(static_cast<std::size_t>(cores), 0);
    Index totalWork = 0;
    for (Index rank = 0; rank < taskNum; ++rank) {
        Index weight = 0;
        if (isCausal) {
            const Index column = rank % pairColumns;
            const Index firstRow = column * BASE_N / BASE_M;
            weight = (split.s1Outer - firstRow) * g;
            const Index secondColumn = columnsPerHead - 1 - column;
            if (secondColumn != column) {
                const Index secondRow = secondColumn * BASE_N / BASE_M;
                weight += (split.s1Outer - secondRow) * g;
            }
        } else {
            weight = split.s1Outer * g;
        }
        coreWork[static_cast<std::size_t>(rank % cores)] += weight;
        totalWork += weight;
    }
    Index chosenMax = 0;
    for (Index w : coreWork) {
        chosenMax = std::max(chosenMax, w);
    }
    const bool balanced =
        totalWork > 0 && static_cast<long double>(chosenMax) * cores * 5 <= static_cast<long double>(totalWork) * 6;
    if (!balanced) {
        return meta;
    }
    meta.taskNum = physicalColumns;
    meta.activeCores = cores;
    meta.mode = isCausal ? 2 : 0;
    return meta;
}

inline void TndColumnRange(const Params& p, Index sq, Index sk, Index s2o, Index& begin, Index& end)
{
    begin = 0;
    end = 0;
    const Index m = Ceil(sq, BASE_M);
    if (sq <= 0 || sk <= 0) {
        return;
    }
    const Index colL = s2o * BASE_N;
    if (sk <= colL) {
        return;
    }
    if (p.mask == 0) {
        begin = 0;
        end = m;
        return;
    }
    constexpr Index kInf = MAX_I32;
    Index calcS1 = kInf;
    Index calcS2 = kInf;
    if (p.mask == 3) {
        calcS1 = kInf + sq - sk;
        calcS2 = 0 - sq + sk;
    } else if (p.mask == 4) {
        const Index left = (p.left == -1) ? kInf : p.left;
        const Index right = (p.right == -1) ? kInf : p.right;
        calcS1 = left + sq - sk;
        calcS2 = right - sq + sk;
    } else {
        begin = 0;
        end = m;
        return;
    }
    const Index colR = std::min(colL + BASE_N, sk);
    const Index leftPoint = std::max(colL - calcS2, Index{0});
    if (leftPoint > sq) {
        begin = m;
    } else {
        begin = leftPoint / BASE_M;
    }
    const Index rightPoint = std::min(sq, std::max(colR + calcS1, Index{0}));
    end = Ceil(rightPoint, BASE_M);
    if (begin < 0) {
        begin = 0;
    }
    if (begin > m) {
        begin = m;
    }
    if (end < begin) {
        end = begin;
    }
    if (end > m) {
        end = m;
    }
}

inline Index AlignDown64(Index x)
{
    return x >= 0 ? (x / 64) * 64 : -((-x) / 64) * 64;
}

inline Index AlignUp64Ctrunc(Index x)
{
    // AscendC AlignTo(x, 64) uses truncating division; keep the same edge rule.
    return (x + 63) / 64 * 64;
}

// ASC GetSparseType for TND, restricted to the public masks 0/3/4.
inline Index TndSparseType(const Params& p, Index maxQ, Index maxKv, bool same, bool less, bool greater)
{
    (void)maxKv;
    if (p.mask == 0) {
        return 0;
    }
    constexpr Index kInf = MAX_I32;
    Index pre = kInf;
    Index nxt = kInf;
    if (p.mask == 3) {
        pre = kInf;
        nxt = 0;
    } else if (p.mask == 4) {
        pre = (p.left == -1) ? kInf : p.left;
        nxt = (p.right == -1) ? kInf : p.right;
    } else {
        return 3; // UNSUPPORTED
    }
    bool casual = false;
    if (p.mask == 3) {
        casual = less && (same || (maxQ > 0 && (maxQ % std::min<Index>(BASE_M, maxQ)) == 0));
    } else {
        casual = pre >= maxQ && nxt == 0 && greater;
    }
    if (casual) {
        return 1;
    }
    const bool band = p.mask == 4 && pre >= 0 && nxt >= 0;
    return band ? 2 : 3;
}

// ASC CheckExceedL2Cache accumulates unique Q/KV tile addresses over all valid
// blocks; its final result equals the total unique working set regardless of
// traversal order. Compute it directly from actual per-batch lengths.
inline Index TndWorkingBytes(const Params& p, const std::vector<int64_t>& cuQ, const std::vector<int64_t>& cuK)
{
    using Wide = __int128;
    Wide qTiles = 0;
    Wide kvTiles = 0;
    constexpr Index kInf = MAX_I32;
    for (Index b = 0; b < p.b; ++b) {
        const Index sq = std::max<Index>(cuQ[b + 1] - cuQ[b], 0);
        const Index sk = std::max<Index>(cuK[b + 1] - cuK[b], 0);
        if (sq <= 0 || sk <= 0) {
            continue;
        }
        const Index m = Ceil(sq, BASE_M);
        const Index n = Ceil(sk, BASE_N);
        if (p.mask == 0) {
            qTiles += static_cast<Wide>(m) * p.n1;
            kvTiles += static_cast<Wide>(n) * p.n2;
            continue;
        }
        Index calcS1 = kInf;
        Index calcS2 = kInf;
        if (p.mask == 3) {
            calcS1 = kInf + sq - sk;
            calcS2 = 0 - sq + sk;
        } else if (p.mask == 4) {
            const Index left = (p.left == -1) ? kInf : p.left;
            const Index right = (p.right == -1) ? kInf : p.right;
            calcS1 = left + sq - sk;
            calcS2 = right - sq + sk;
        } else {
            qTiles += static_cast<Wide>(m) * p.n1;
            kvTiles += static_cast<Wide>(n) * p.n2;
            continue;
        }
        std::vector<uint8_t> usedCols(static_cast<std::size_t>(n), 0);
        Index usedRows = 0;
        for (Index row = 0; row < m; ++row) {
            Index s2Left = std::max<Index>(BASE_M * row - calcS1, 0);
            s2Left = AlignDown64(s2Left);
            const Index rowEnd = std::min<Index>(BASE_M * (row + 1), sq);
            Index s2Right = AlignUp64Ctrunc(rowEnd + calcS2);
            s2Right = std::min<Index>(s2Right, sk);
            bool rowUsed = false;
            for (Index col = 0; col < n; ++col) {
                const Index colL = col * BASE_N;
                const Index colR = std::min<Index>((col + 1) * BASE_N, sk);
                if (colL < s2Right && colR > s2Left) {
                    usedCols[static_cast<std::size_t>(col)] = 1;
                    rowUsed = true;
                }
            }
            if (rowUsed) {
                ++usedRows;
            }
        }
        Index usedColCount = 0;
        for (uint8_t v : usedCols) {
            usedColCount += v != 0 ? 1 : 0;
        }
        qTiles += static_cast<Wide>(usedRows) * p.n1;
        kvTiles += static_cast<Wide>(usedColCount) * p.n2;
    }
    const Wide qBytesPerTile = static_cast<Wide>(BASE_M) * p.d * 10;  // 2B*3 + 4B
    const Wide kvBytesPerTile = static_cast<Wide>(BASE_N) * p.d * 12; // (2B+4B)*2
    Wide working = qTiles * qBytesPerTile + kvTiles * kvBytesPerTile;
    if (p.mask == 3 || p.mask == 4) {
        working += static_cast<Wide>(2048) * 2048;
    }
    const Wide limit = static_cast<Wide>(std::numeric_limits<int64_t>::max());
    if (working > limit) {
        return std::numeric_limits<int64_t>::max();
    }
    return static_cast<Index>(working);
}

inline SwizzleMeta BuildTndSwizzleMeta(const Params& p, const Split& split, const std::vector<int64_t>& cuQ,
                                       const std::vector<int64_t>& cuK, const std::vector<int64_t>& sequsedQ,
                                       const std::vector<int64_t>& sequsedKv)
{
    SwizzleMeta meta;
    if (p.b <= 0 || p.b >= 129 || p.n1 <= 0 || p.n2 <= 0 || p.n1 % p.n2 != 0 || p.cores <= 0 || split.s1Outer <= 0 ||
        split.s2Outer <= 0) {
        return meta;
    }
    const bool hasUsedQ = sequsedQ.size() >= static_cast<std::size_t>(p.b);
    const bool hasUsedKv = sequsedKv.size() >= static_cast<std::size_t>(p.b);
    if (hasUsedQ || hasUsedKv || p.hasSeqused) {
        return meta;
    }
    const Index g = p.n1 / p.n2;
    const Index cores = p.cores;
    std::vector<Index> weights;
    Index totalTileNum = 0;
    Index maxQ = 0;
    Index maxKv = 0;
    bool same = true;
    bool less = true;
    bool greater = true;
    for (Index b = 0; b < p.b; ++b) {
        const Index sq = std::max<Index>(cuQ[b + 1] - cuQ[b], 0);
        const Index sk = std::max<Index>(cuK[b + 1] - cuK[b], 0);
        if (sq <= 0 || sk <= 0) {
            continue;
        }
        maxQ = std::max(maxQ, sq);
        maxKv = std::max(maxKv, sk);
        same = same && sq == sk;
        less = less && sq <= sk;
        greater = greater && sq >= sk;
        const Index s2Outer = Ceil(sk, BASE_N);
        std::vector<Index> perN2;
        for (Index s2o = 0; s2o < s2Outer; ++s2o) {
            Index begin = 0;
            Index end = 0;
            TndColumnRange(p, sq, sk, s2o, begin, end);
            const Index validS1 = end > begin ? end - begin : 0;
            if (validS1 > 0) {
                perN2.push_back(g * validS1);
            }
        }
        for (Index n2 = 0; n2 < p.n2; ++n2) {
            for (Index w : perN2) {
                weights.push_back(w);
                totalTileNum += w;
            }
        }
    }
    const Index taskNum = static_cast<Index>(weights.size());
    if (taskNum <= 0 || totalTileNum <= 0 || cores <= 0) {
        return meta;
    }
    const Index sparseType = TndSparseType(p, maxQ, maxKv, same, less, greater);
    std::vector<Index> simpleWork(static_cast<std::size_t>(cores), 0);
    for (Index rank = 0; rank < taskNum; ++rank) {
        simpleWork[static_cast<std::size_t>(rank % cores)] += weights[static_cast<std::size_t>(rank)];
    }
    Index simpleMax = 0;
    for (Index w : simpleWork) {
        simpleMax = std::max(simpleMax, w);
    }
    const bool isCausal = sparseType == 1;
    bool useSerpentine = false;
    Index serpentineMax = simpleMax;
    if (isCausal) {
        std::vector<Index> serpentineWork(static_cast<std::size_t>(cores), 0);
        Index waveIdx = 0;
        for (Index base = 0; base < taskNum; base += cores, ++waveIdx) {
            const Index waveWidth = std::min<Index>(cores, taskNum - base);
            for (Index coreIdx = 0; coreIdx < waveWidth; ++coreIdx) {
                const Index rank = (waveIdx & 1) == 0 ? base + coreIdx : base + waveWidth - 1 - coreIdx;
                serpentineWork[static_cast<std::size_t>(coreIdx)] += weights[static_cast<std::size_t>(rank)];
            }
        }
        serpentineMax = 0;
        for (Index w : serpentineWork) {
            serpentineMax = std::max(serpentineMax, w);
        }
        const bool better = serpentineMax < simpleMax && taskNum >= 2 * cores;
        useSerpentine = better && (simpleMax - serpentineMax) * 20 >= simpleMax;
    }
    const Index chosenMax = useSerpentine ? serpentineMax : simpleMax;
    const bool balanced = totalTileNum > 0 &&
                          static_cast<long double>(chosenMax) * cores * 5 <= static_cast<long double>(totalTileNum) * 6;
    const Index blockFactor = Ceil(totalTileNum, cores);
    const Index blockOuter = blockFactor > 0 ? Ceil(totalTileNum, blockFactor) : 0;
    const bool fullChip = blockOuter == cores;
    // 空 batch 的 swizzle 遍历由 kernel _swz_tnd_locate_task/_swz_tnd_move_next
    // 按有效列跳过；保留其参与资格以避免空 batch TND 退化回 dense 区间扫描。
    bool eligible = sparseType != 3 && fullChip && taskNum >= cores && balanced;
    if (isCausal && !useSerpentine) {
        eligible = false;
    }
    meta.taskNum = taskNum;
    meta.activeCores = cores;
    meta.mode = useSerpentine ? 1 : 0;
    meta.eligible = eligible ? 1 : 0;
    meta.workingBytes = TndWorkingBytes(p, cuQ, cuK);
    return meta;
}

template <class T>
inline void WriteSwizzleMeta(T* dst, const SwizzleMeta& meta)
{
    dst[SWZ_TASK_NUM] = static_cast<T>(meta.taskNum);
    dst[SWZ_ACTIVE_CORES] = static_cast<T>(meta.activeCores);
    dst[SWZ_MODE] = static_cast<T>(meta.mode);
    dst[SWZ_ELIGIBLE] = static_cast<T>(meta.eligible);
    const uint64_t work = static_cast<uint64_t>(meta.workingBytes);
    dst[SWZ_WORK_LO] = static_cast<T>(static_cast<uint32_t>(work & 0xffffffffULL));
    dst[SWZ_WORK_HI] = static_cast<T>(static_cast<uint32_t>(work >> 32));
}

template <class T>
constexpr void Write(const Params& p, const Split& split, Index layout, T* dst, Index compactT1 = 0,
                     Index compactT2 = 0)
{
    for (Index i = 0; i < ELEMENTS; ++i) {
        dst[i] = 0;
    }
    dst[0] = static_cast<T>(split.kind);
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
    Index dqRows;
    Index dkvRows;
    if (compactT1 > 0) {
        // TND: fp32 workspaces are compact [totalTokens, N, D]; rows beyond
        // totalTokens are never read, so zero only the compact row space.
        dqRows = compactT1 * p.n1;
        dkvRows = compactT2 * p.n2;
    } else {
        dqRows = p.b * p.n1 * p.s1;
        dkvRows = p.b * p.n2 * p.s2;
    }
    dst[DQ_ROWS] = static_cast<T>(dqRows);
    dst[DKV_ROWS] = static_cast<T>(dkvRows);
    if (split.swzTotal > 0 && p.b < MAX_CORES) {
        // Reserved TND_STARTS[0..B]: nonnegative prefix for b < B, negative
        // total column count at B (doubles as the swizzle-enable flag).
        for (Index i = 0; i < p.b; ++i) {
            dst[TND_STARTS + i] = static_cast<T>(split.swzPrefix[i]);
        }
        dst[TND_STARTS + p.b] = static_cast<T>(-split.swzTotal);
    }
    constexpr Index FAG_LAYOUT_BNSD = 3;
    const bool bn2Contiguous = (layout == FAG_LAYOUT_BNSD) || (p.n1 == 1);
    const bool bn2Local = (split.kind == SPLIT_BN2 && !p.tnd && p.n1 == p.n2 && bn2Contiguous);
    const Index bn = p.b * p.n1;
    for (Index core = 0; core < p.cores; ++core) {
        dst[STARTS + core] = static_cast<T>(split.starts[core]);
        dst[ENDS + core] = static_cast<T>(split.ends[core]);
        if (bn2Local) {
            Index bnStart = 0;
            Index bnEnd = 0;
            if (split.used == 0) {
                if (core == 0) {
                    bnEnd = bn;
                }
            } else if (core < split.used) {
                bnStart = core * split.factor;
                bnEnd = Min((core + 1) * split.factor, bn);
            }
            dst[DQ_STARTS + core] = static_cast<T>(bnStart * p.s1);
            dst[DQ_ENDS + core] = static_cast<T>(bnEnd * p.s1);
            dst[DKV_STARTS + core] = static_cast<T>(bnStart * p.s2);
            dst[DKV_ENDS + core] = static_cast<T>(bnEnd * p.s2);
        } else if (split.kind == SPLIT_BN2 && !p.tnd) {
            // BSND BN2：BN 行在 [B,S,N,D] 里不连续，无法按 BN 条带切行区间，
            // 改用 split.used 均分整表行（与 host 收缩后的启动核数一致）。
            Index dqStart = 0;
            Index dqEnd = 0;
            Index dkvStart = 0;
            Index dkvEnd = 0;
            if (split.used == 0) {
                if (core == 0) {
                    dqEnd = dqRows;
                    dkvEnd = dkvRows;
                }
            } else if (core < split.used) {
                dqStart = dqRows * core / split.used;
                dqEnd = dqRows * (core + 1) / split.used;
                dkvStart = dkvRows * core / split.used;
                dkvEnd = dkvRows * (core + 1) / split.used;
            }
            dst[DQ_STARTS + core] = static_cast<T>(dqStart);
            dst[DQ_ENDS + core] = static_cast<T>(dqEnd);
            dst[DKV_STARTS + core] = static_cast<T>(dkvStart);
            dst[DKV_ENDS + core] = static_cast<T>(dkvEnd);
        } else {
            dst[DQ_STARTS + core] = static_cast<T>(dqRows * core / p.cores);
            dst[DQ_ENDS + core] = static_cast<T>(dqRows * (core + 1) / p.cores);
            dst[DKV_STARTS + core] = static_cast<T>(dkvRows * core / p.cores);
            dst[DKV_ENDS + core] = static_cast<T>(dkvRows * (core + 1) / p.cores);
        }
    }
}

namespace deter {
constexpr int64_t kPrefixCapacity = 132;
constexpr int64_t kPrefixThreshold = 128;
constexpr int64_t kS1Inner = 256;
constexpr int64_t kS2Inner = 128;
constexpr int64_t kCvRatio = 1;
constexpr int64_t kAlignKv = 16;
constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();

enum class DeterType : int64_t {
    DENSE = 2,
    CAUSAL = 3,
    BAND = 4
};

inline int64_t CeilDiv(int64_t num, int64_t den)
{
    if (den == 0) {
        return 0;
    }
    return (num + den - 1) / den;
}

inline int64_t AlignUp(int64_t value, int64_t alignment)
{
    return CeilDiv(value, alignment) * alignment;
}

inline int64_t Gcd(int64_t a, int64_t b)
{
    if (a < 0) {
        a = -a;
    }
    if (b < 0) {
        b = -b;
    }
    while (b > 0) {
        const int64_t r = a % b;
        a = b;
        b = r;
    }
    return a;
}

inline std::vector<int64_t> Slice(const std::vector<int64_t>& source, int64_t step)
{
    std::vector<int64_t> result;
    if (step <= 0) {
        step = 1;
    }
    for (size_t i = 0; i < source.size(); i += static_cast<size_t>(step)) {
        result.push_back(source[i]);
    }
    return result;
}

struct PrefixData {
    std::vector<int64_t> prefix0{0};
    std::vector<int64_t> prefix1{0};
    std::vector<int64_t> prefix2{0};
    std::vector<int64_t> deterPrefix{0};
    std::vector<int64_t> deterPrefixAlign{0};
    std::vector<int64_t> mNew;
    std::vector<int64_t> nNew;
    std::vector<int64_t> pNew;
    std::vector<int64_t> qNew;
};

struct Output {
    int64_t deterType = static_cast<int64_t>(DeterType::DENSE);
    int64_t sparseType = 0; // legacy wire value: dense/causal/band = 0/1/2
    int64_t s1Inner = kS1Inner;
    int64_t s2Inner = kS2Inner;
    int64_t s1CvRatio = kCvRatio;
    int64_t s2CvRatio = kCvRatio;
    int64_t s1Token = kInt32Max;
    int64_t s2Token = kInt32Max;
    int64_t coreDivide = 0;
    int64_t maxRound = 0;
    int64_t prefixStep = 1;
    int64_t s1Outer = 0;
    int64_t s2Outer = 0;
    int64_t prefix[kPrefixCapacity] = {};
    int64_t prefixAlign[kPrefixCapacity] = {};
    int64_t prefix0[kPrefixCapacity] = {};
    int64_t prefix1[kPrefixCapacity] = {};
    int64_t prefix2[kPrefixCapacity] = {};
};

struct Params {
    const std::vector<int64_t>* aq = nullptr;
    const std::vector<int64_t>* akv = nullptr;
    int64_t n1 = 0;
    int64_t n2 = 0;
    int64_t aicNum = 0;
    int64_t s1 = 0;
    int64_t s2 = 0;
    int64_t d = 0;
    int64_t maskMode = 0; // already normalized (4 with win(-1,-1) folded to 0)
    int64_t s1Token = kInt32Max;
    int64_t s2Token = kInt32Max;
    bool isSparse = false;
};

inline void CopyInto(const std::vector<int64_t>& source, int64_t* destination)
{
    const size_t count = std::min(source.size(), static_cast<size_t>(kPrefixCapacity));
    for (size_t i = 0; i < count; ++i) {
        destination[i] = source[i];
    }
}

inline void PrepareSlices(PrefixData& data, int64_t step)
{
    data.deterPrefix = Slice(data.deterPrefix, step);
    data.deterPrefixAlign = Slice(data.deterPrefixAlign, step);
}

// CalcleTNDDenseDeterParam.
inline void BuildDense(const Params& p, int64_t s2Inner, PrefixData& data, Output& out)
{
    const auto& aq = *p.aq;
    const auto& akv = *p.akv;
    const int64_t b = static_cast<int64_t>(aq.size());
    int64_t s1Max = 0;
    int64_t s2Max = 0;
    for (int64_t i = 0; i < b; ++i) {
        const int64_t m = CeilDiv(aq[i], kCvRatio * kS1Inner);
        const int64_t n = CeilDiv(akv[i], kCvRatio * s2Inner);
        data.prefix1.push_back(data.prefix1.back() + m * n);
        data.deterPrefix.push_back(data.deterPrefix.back() + aq[i] * akv[i]);
        data.deterPrefixAlign.push_back(data.deterPrefixAlign.back() + aq[i] * AlignUp(akv[i], kAlignKv));
        s1Max = std::max(s1Max, m);
        s2Max = std::max(s2Max, n);
        data.mNew.push_back(m);
        data.nNew.push_back(n);
    }
    const int64_t g = p.n1 / std::max<int64_t>(p.n2, 1);
    const int64_t totalArea = data.prefix1.back() * p.n1;
    out.maxRound = std::max({CeilDiv(totalArea, std::max<int64_t>(p.aicNum, 1)), s1Max * g, s2Max});

    data.prefix0 = Slice(data.prefix1, out.prefixStep);
    PrepareSlices(data, out.prefixStep);
    CopyInto(data.prefix0, out.prefix0);
    CopyInto(data.deterPrefix, out.prefix);
    CopyInto(data.deterPrefixAlign, out.prefixAlign);
    // deterPrefix1/2 are only filled by the BN2S2 branch, which the arch92
    // deterministic TND path never reaches (BN2 forces non-deterministic).
}

// CalcleTNDCausalDeterPrefix.
inline void BuildCausalPrefix(const Params& p, int64_t s2Inner, PrefixData& data, int64_t& m0Max, int64_t& m1Max,
                              int64_t& m2Max)
{
    const auto& aq = *p.aq;
    const auto& akv = *p.akv;
    const int64_t b = static_cast<int64_t>(aq.size());
    const int64_t g = p.n1 / std::max<int64_t>(p.n2, 1);
    const int64_t n12 = (g == 1) ? (p.n2 % std::max<int64_t>(p.aicNum, 1)) % 2 : p.n2 % 2;
    for (int64_t i = 0; i < b; ++i) {
        int64_t m = CeilDiv(aq[i], kCvRatio * kS1Inner);
        int64_t n = CeilDiv(akv[i], kCvRatio * s2Inner);
        data.deterPrefix.push_back(data.deterPrefix.back() + aq[i] * akv[i]);
        data.deterPrefixAlign.push_back(data.deterPrefixAlign.back() + aq[i] * AlignUp(akv[i], kAlignKv));
        if (m < n) {
            n = m;
        }
        m0Max = std::max(m0Max, g * (2 * m - n + 1));
        data.prefix0.push_back(data.prefix0.back() + (2 * m - n + 1) * n);
        if (n12 > 0) {
            data.prefix1.push_back(data.prefix1.back() + (m - (n + 1) / 2 + 1) * (n / 2));
            if (g == 1 || (n >= 2 && g != 1)) {
                m1Max = std::max(m1Max, g * (m - (n + 1) / 2 + 1));
            }
            data.prefix2.push_back(data.prefix2.back() + (m - n / 2) * ((n + 1) / 2));
            m2Max = std::max(m2Max, g * (m - n / 2));
        }
    }
}

// CalcleTNDCausalDeterParamNormal.
inline void BuildCausalNormal(const Params& p, int64_t m0Max, int64_t m1Max, int64_t m2Max, PrefixData& data,
                              Output& out)
{
    const int64_t n2 = p.n2;
    const int64_t g = p.n1 / std::max<int64_t>(n2, 1);
    const int64_t aic = std::max<int64_t>(p.aicNum, 1);
    const int64_t n11 = n2 % aic / 2;
    const int64_t n12 = n2 % aic % 2;
    const int64_t prefix0Max1 = data.prefix0.back() / 2 * (n2 / aic);
    const int64_t prefix0Max2 = std::max(CeilDiv(data.prefix0.back() * n11 * g, aic), m0Max);

    data.prefix0 = Slice(data.prefix0, out.prefixStep);
    data.prefix0.push_back(prefix0Max1);
    out.maxRound += prefix0Max1;
    if (n11 > 0) {
        data.prefix0.push_back(prefix0Max2);
        out.maxRound += prefix0Max2;
    } else {
        data.prefix0.push_back(0);
    }
    CopyInto(data.prefix0, out.prefix0);

    if (n12 > 0) {
        const int64_t r1 = std::max(CeilDiv(data.prefix1.back() * g, aic), m1Max);
        const int64_t r2 = std::max(CeilDiv(data.prefix2.back() * g, aic), m2Max);
        data.prefix1 = Slice(data.prefix1, out.prefixStep);
        data.prefix2 = Slice(data.prefix2, out.prefixStep);
        data.prefix1.push_back(r1);
        data.prefix2.push_back(r2);
        out.maxRound += data.prefix1.back();
        out.maxRound += data.prefix2.back();
        CopyInto(data.prefix1, out.prefix1);
        CopyInto(data.prefix2, out.prefix2);
    }
}

// CalcleTNDCausalDeterParamGQA.
inline void BuildCausalGqa(const Params& p, int64_t m0Max, int64_t m1Max, int64_t m2Max, PrefixData& data, Output& out)
{
    const int64_t n2 = p.n2;
    const int64_t g = p.n1 / std::max<int64_t>(n2, 1);
    const int64_t aic = std::max<int64_t>(p.aicNum, 1);
    const int64_t n11 = n2 / 2;
    const int64_t n12 = n2 % 2;

    int64_t prefix0Max = 0;
    int64_t prefix1Max = 0;
    int64_t prefix2Max = 0;
    if (n2 == 1) {
        prefix0Max = 0;
        prefix1Max = std::max(CeilDiv(data.prefix1.back() * g, aic), m1Max);
        prefix2Max = std::max(CeilDiv(data.prefix2.back() * g, aic), m2Max);
        out.maxRound = prefix1Max + prefix2Max;
    } else if (n12 == 0) {
        prefix0Max = std::max(CeilDiv(data.prefix0.back() * g * n11, aic), m0Max);
        prefix1Max = 0;
        prefix2Max = 0;
        out.maxRound = prefix0Max;
    } else {
        prefix0Max = std::max(CeilDiv(data.prefix0.back() * g * n11, aic), m0Max);
        prefix1Max = std::max(CeilDiv(data.prefix1.back() * g, aic), m1Max);
        prefix2Max = std::max(CeilDiv(data.prefix2.back() * g, aic), m2Max);
        int64_t totalRound = prefix0Max + prefix1Max + prefix2Max;

        const int64_t k2 = CeilDiv(aic, n2);
        const int64_t k1 = aic - k2;
        const int64_t prefix0MaxNew = k1 > 0 ? std::max(CeilDiv(data.prefix0.back() * g * n11, k1), m0Max) : prefix0Max;
        const int64_t prefix1MaxNew = k2 > 0 ? std::max(CeilDiv(data.prefix1.back() * g, k2), m1Max) : prefix1Max;
        const int64_t prefix2MaxNew = k2 > 0 ? std::max(CeilDiv(data.prefix2.back() * g, k2), m2Max) : prefix2Max;
        const int64_t totalRoundNew = std::max(prefix0MaxNew, prefix1MaxNew + prefix2MaxNew);
        if (totalRoundNew < totalRound) {
            out.coreDivide = 1;
            prefix0Max = prefix0MaxNew;
            prefix1Max = prefix1MaxNew;
            prefix2Max = prefix2MaxNew;
            totalRound = totalRoundNew;
        }
        out.maxRound = totalRound;
    }

    data.prefix0 = Slice(data.prefix0, out.prefixStep);
    data.prefix1 = Slice(data.prefix1, out.prefixStep);
    data.prefix2 = Slice(data.prefix2, out.prefixStep);
    data.prefix0.push_back(prefix0Max);
    data.prefix1.push_back(prefix1Max);
    data.prefix2.push_back(prefix2Max);
    CopyInto(data.prefix0, out.prefix0);
    CopyInto(data.prefix1, out.prefix1);
    CopyInto(data.prefix2, out.prefix2);
}

// CalcleTNDCausalDeterParam.
inline void BuildCausal(const Params& p, int64_t s2Inner, PrefixData& data, Output& out)
{
    int64_t m0Max = 0;
    int64_t m1Max = 0;
    int64_t m2Max = 0;
    BuildCausalPrefix(p, s2Inner, data, m0Max, m1Max, m2Max);
    PrepareSlices(data, out.prefixStep);
    CopyInto(data.deterPrefix, out.prefix);
    CopyInto(data.deterPrefixAlign, out.prefixAlign);

    const int64_t g = p.n1 / std::max<int64_t>(p.n2, 1);
    if (g == 1) {
        BuildCausalNormal(p, m0Max, m1Max, m2Max, data, out);
    } else {
        BuildCausalGqa(p, m0Max, m1Max, m2Max, data, out);
    }
}

// CalcleActualToken.
inline void ActualTokens(const Params& p, int64_t batch, int64_t s1Len, int64_t s2Len, int64_t& s1Token,
                         int64_t& s2Token)
{
    s1Token = p.s1Token;
    s2Token = p.s2Token;
    if (p.maskMode == 3 || p.maskMode == 4) {
        s1Token = s1Token + s1Len - s2Len;
        s2Token = s2Token - s1Len + s2Len;
    }
}

// CalcleTNDBandDeterPrefix.
inline void BuildBandPrefix(const Params& p, int64_t s2Inner, int64_t n11, PrefixData& data, int64_t& mnMax)
{
    const auto& aq = *p.aq;
    const auto& akv = *p.akv;
    const int64_t b = static_cast<int64_t>(aq.size());
    const int64_t g = p.n1 / std::max<int64_t>(p.n2, 1);
    for (int64_t i = 0; i < b; ++i) {
        int64_t m = CeilDiv(aq[i], kCvRatio * kS1Inner);
        int64_t n = CeilDiv(akv[i], kCvRatio * s2Inner);
        data.deterPrefix.push_back(data.deterPrefix.back() + aq[i] * akv[i]);
        data.deterPrefixAlign.push_back(data.deterPrefixAlign.back() + aq[i] * AlignUp(akv[i], kAlignKv));
        if (m == 0 || n == 0) {
            data.prefix1.push_back(data.prefix1.back());
            data.mNew.push_back(0);
            data.nNew.push_back(0);
            data.pNew.push_back(0);
            data.qNew.push_back(0);
            if (n11 > 0 && g == 1) {
                data.prefix0.push_back(data.prefix0.back());
            }
            continue;
        }
        int64_t calcS1 = 0;
        int64_t calcS2 = 0;
        ActualTokens(p, i, aq[i], akv[i], calcS1, calcS2);
        int64_t pp = CeilDiv(calcS1, kCvRatio * kS1Inner) + 1;
        int64_t qq = CeilDiv(calcS2, kCvRatio * s2Inner) + 1;
        pp = std::min(pp, m);
        qq = std::min(qq, n);
        if (pp < 0) {
            n = n + pp;
            qq = pp + qq;
            pp = 1;
        } else if (qq < 0) {
            m = m + qq;
            pp = pp + qq;
            qq = 1;
        }
        int64_t mNew = 0;
        int64_t nNew = 0;
        if (pp + qq <= m) {
            const int64_t l1 = qq - 1;
            const int64_t l2 = std::min(n - qq + 1, m + 2 - pp - qq);
            const int64_t l3 = std::max<int64_t>(0, std::min(pp + n - m - 1, pp + qq - 2));
            mNew = (l3 == 0) ? pp + qq + l2 - 2 : m;
            nNew = l1 + l2 + l3;
            mnMax =
                (n <= m || g == 1) ? std::max({mnMax, (pp + qq - 1) * g}) : std::max({mnMax, mNew * g, pp + qq - 1});
            data.prefix1.push_back(data.prefix1.back() + std::min(mNew, nNew) * (pp + qq - 1));
        } else {
            mNew = m;
            nNew = std::min(m - 1 + qq, n);
            if (pp + qq <= n) {
                mnMax = std::max({mnMax, mNew * g, pp + qq - 1});
                data.prefix1.push_back(data.prefix1.back() + mNew * (pp + qq - 1));
            } else {
                mnMax = std::max({mnMax, mNew * g, nNew});
                data.prefix1.push_back(data.prefix1.back() + mNew * nNew);
            }
        }
        data.mNew.push_back(mNew);
        data.nNew.push_back(nNew);
        data.pNew.push_back(pp);
        data.qNew.push_back(qq);
        if (n11 > 0 && g == 1) {
            const int64_t r0 =
                data.prefix0.back() +
                (mNew * nNew - (mNew - pp) * (mNew - pp + 1) / 2 - (nNew - qq) * (nNew - qq + 1) / 2) * n11;
            data.prefix0.push_back(r0);
        }
    }
}

// CalcleTNDBandDeterParam.
inline void BuildBand(const Params& p, int64_t s2Inner, PrefixData& data, Output& out)
{
    const int64_t n1 = p.n1;
    const int64_t g = p.n1 / std::max<int64_t>(p.n2, 1);
    const int64_t aic = std::max<int64_t>(p.aicNum, 1);
    const int64_t n11 = n1 / aic;
    const int64_t n12 = n1 % aic;
    int64_t mnMax = 0;

    BuildBandPrefix(p, s2Inner, n11, data, mnMax);

    if (n11 > 0 && g == 1) {
        const int64_t r0 = data.prefix0.back();
        data.prefix0 = Slice(data.prefix0, out.prefixStep);
        data.prefix0.push_back(r0);
    }

    const int64_t r1 = g == 1 ? (n12 > 0 ? std::max(CeilDiv(data.prefix1.back() * n12, aic), mnMax) : 0) :
                                std::max(CeilDiv(data.prefix1.back() * n1, aic), mnMax);
    std::vector<int64_t> slicePrefix1 = Slice(data.prefix1, out.prefixStep);
    data.prefix1.push_back(r1);
    slicePrefix1.push_back(r1);

    out.maxRound += data.prefix0.back();
    out.maxRound += slicePrefix1.back();
    PrepareSlices(data, out.prefixStep);
    CopyInto(data.deterPrefix, out.prefix);
    CopyInto(data.deterPrefixAlign, out.prefixAlign);
    CopyInto(data.prefix0, out.prefix0);
    CopyInto(slicePrefix1, out.prefix1);
}

inline int64_t DecideDeterType(const Params& p, const std::vector<int64_t>& aq, const std::vector<int64_t>& akv)
{
    bool same = true;
    for (size_t i = 0; i < aq.size(); ++i) {
        same = same && (aq[i] == akv[i]);
    }
    if (p.maskMode == 3) {
        return same ? static_cast<int64_t>(DeterType::CAUSAL) : static_cast<int64_t>(DeterType::BAND);
    }
    if (p.maskMode == 4) {
        return static_cast<int64_t>(DeterType::BAND);
    }
    return static_cast<int64_t>(DeterType::DENSE);
}

inline bool Build(const Params& params, Output& out)
{
    if (params.aq == nullptr || params.akv == nullptr || params.aq->empty() ||
        params.aq->size() != params.akv->size() || params.n1 <= 0 || params.n2 <= 0 || params.n1 % params.n2 != 0 ||
        params.s1 <= 0 || params.s2 <= 0) {
        return false;
    }
    const auto& aq = *params.aq;
    const auto& akv = *params.akv;
    const int64_t b = static_cast<int64_t>(aq.size());

    out = Output{};
    out.s1Inner = kS1Inner;
    out.s2Inner = kS2Inner;
    out.s1CvRatio = kCvRatio;
    out.s2CvRatio = kCvRatio;
    out.s1Token = params.s1Token;
    out.s2Token = params.s2Token;
    out.prefixStep = (b > kPrefixThreshold) ? CeilDiv(b, kPrefixThreshold) : 1;
    out.deterType = DecideDeterType(params, aq, akv);
    out.sparseType = out.deterType == static_cast<int64_t>(DeterType::DENSE) ?
                         0 :
                         (out.deterType == static_cast<int64_t>(DeterType::CAUSAL) ? 1 : 2);

    const int64_t s1CvInner = std::min(params.s1, kS1Inner * kCvRatio);
    const int64_t s2CvInner = std::min(params.s2, kS2Inner * kCvRatio);
    out.s1Outer = CeilDiv(params.s1, s1CvInner);
    out.s2Outer = CeilDiv(params.s2, s2CvInner);

    // CalcleDeterParam: non-dense on a 256x128 tile doubles N (mode 2) and
    // then doubles the produced max round.
    int64_t effectiveS2Inner = kS2Inner;
    bool doubled = false;
    if (out.deterType != static_cast<int64_t>(DeterType::DENSE) && kS1Inner > effectiveS2Inner) {
        effectiveS2Inner *= 2;
        doubled = true;
    }

    PrefixData data;
    if (out.deterType == static_cast<int64_t>(DeterType::DENSE)) {
        BuildDense(params, effectiveS2Inner, data, out);
    } else if (out.deterType == static_cast<int64_t>(DeterType::CAUSAL)) {
        BuildCausal(params, effectiveS2Inner, data, out);
    } else {
        BuildBand(params, effectiveS2Inner, data, out);
    }
    if (doubled) {
        out.maxRound *= 2;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Non-TND deterministic max-round bound.
//
// AscendC computes a host `deterMaxRound` for non-TND causal/band and uses a
// device closed form for dense/band. pypto uses one upper bound for all of
// them on device. We reproduce pypto's exact bound here so the kernel can drop
// its copy. Extra empty rounds are harmless; the value only needs to be the
// same one the coordinate mappers were built against.
// ---------------------------------------------------------------------------

inline int64_t CeilPos(int64_t a, int64_t b)
{
    if (b <= 0) {
        return 0;
    }
    return (a + b - 1) / b;
}

// C++ ``Ceil(a,b) = (a+b-1)/b`` with truncation toward zero (band token p/q).
inline int64_t CeilTz(int64_t a, int64_t b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b;
}

inline int64_t FloorDiv(int64_t a, int64_t b)
{
    if (b == 0) {
        return 0;
    }
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) {
        --q;
    }
    return q;
}

inline int64_t Le01(int64_t a, int64_t b)
{
    return a <= b ? 1 : 0;
}

inline int64_t Lt01(int64_t a, int64_t b)
{
    return a < b ? 1 : 0;
}

inline int64_t InRange01(int64_t v, int64_t lo, int64_t hi)
{
    return (v >= lo && v <= hi) ? 1 : 0;
}

// Mirror AscendC SelectGQADenseSchedule / pypto select_gqa_dense_round.
inline int64_t SelectGqaDenseRound(int64_t k, int64_t m, int64_t n, int64_t b, int64_t g)
{
    const int64_t gg = std::max<int64_t>(g, 1);
    const int64_t kk = std::min(std::min(k, b * gg * m), b * n);
    const int64_t kkSafe = std::max<int64_t>(kk, 1);
    const int64_t base = std::max({CeilPos(b * n * gg, kkSafe), CeilPos(n, m), gg});
    const int64_t candidate = CeilPos(base, gg) * gg;
    const int64_t batchHead = std::max<int64_t>(b * gg, 1);
    int64_t d1 = Gcd(batchHead, base);
    int64_t d2 = Gcd(batchHead, candidate);
    const int64_t basePeriod = batchHead / std::max<int64_t>(d1, 1);
    const int64_t candPeriod = batchHead / std::max<int64_t>(d2, 1);
    const int64_t candInvalid = kk * candidate - b * n * gg;
    const int64_t roundCostOk = Le01((candidate - base) * 100, base * 25);
    const int64_t invalidCostOk = Le01(candInvalid * 100, kk * candidate * 25);
    const int64_t localityBetter = Lt01(candPeriod, basePeriod) * Lt01(candPeriod, kk);
    const int64_t rowOffsetEnough = Le01(CeilPos(kk, candPeriod), m);
    const int64_t use = roundCostOk * invalidCostOk * localityBetter * rowOffsetEnough;
    return base + (candidate - base) * use;
}

inline int64_t DenseLinMaxRound(int64_t k, int64_t m, int64_t n, int64_t bb, int64_t g)
{
    const int64_t gg = std::max<int64_t>(g, 1);
    if (!(k > 0 && m > 0 && n > 0 && bb > 0)) {
        return 0;
    }
    const int64_t mhaRound = CeilPos(n * bb, std::min(k, m * bb)) * m;
    const int64_t gqaRound = SelectGqaDenseRound(k, m, n, bb, gg) * m;
    const int64_t isMha = InRange01(gg, 1, 1);
    return mhaRound * isMha + gqaRound * (1 - isMha);
}

// pypto _causal_max_round.
inline int64_t CausalMaxRound(int64_t m, int64_t n, int64_t k, int64_t b, int64_t g)
{
    if (!(k > 0 && m > 0 && n > 0 && b > 0 && g > 0)) {
        return 0;
    }
    n = std::min(n, m);
    int64_t bTail = b % k;
    int64_t rounds = (b / k) * (n * m - n * (n - 1) / 2);
    const int64_t t = n / k;
    const int64_t ell = n % k;
    const int64_t t1 = n / (2 * k);
    rounds += (2 * m - t * k + 1) * t * (bTail / 2);
    if (bTail % 2 == 1) {
        if (t % 2 == 1) {
            const int64_t m1 = m - t1 * 2 * k;
            const int64_t rm3 = (m + m1 + 1) * t1;
            if (ell == 0) {
                rounds += rm3 + m1;
            } else {
                rounds += rm3 + std::max(m1, 2 * m1 - 2 * k + 1);
            }
            bTail -= 1;
        } else {
            rounds += (2 * m - t * k + 1) * t / 2;
        }
    }
    const int64_t pairs = ((ell + 1) / 2) * bTail;
    const int64_t pairLen = 2 * (m - n) + ell + 1 - ell % 2;
    rounds += (pairs / k) * pairLen;
    const int64_t remaining = pairs % k;
    if (remaining > 0) {
        if (remaining <= k / 2) {
            rounds += m - n + ell / 2 + 1 + (remaining - 1) / std::max<int64_t>(bTail, 1);
        } else {
            rounds += pairLen;
        }
    }
    return std::max<int64_t>(rounds * g, 0);
}

// pypto band_pq.
inline void BandPq(int64_t s1Outer, int64_t s2Outer, int64_t s1Token, int64_t s2Token, int64_t& m, int64_t& n,
                   int64_t& p, int64_t& q)
{
    m = s1Outer;
    n = s2Outer;
    p = CeilTz(s1Token, kS1Inner) + 1;
    q = CeilTz(s2Token, kS1Inner) + 1; // merged square grid: CUBE_BASEM for both
    if (p > m) {
        p = m;
    }
    if (q > n) {
        q = n;
    }
    if (p < 0) {
        n = n + p;
        q = p + q;
        p = 1;
    } else if (q < 0) {
        m = m + q;
        p = p + q;
        q = 1;
    }
}

// pypto _gen_band (only rm/rmb/rm2 are consumed).
inline void GenBand(int64_t k, int64_t m, int64_t n, int64_t p, int64_t q, int64_t b, int64_t& rmb, int64_t& rm2)
{
    const int64_t b1 = b / k;
    if (p + q > m) {
        const int64_t l1 = m - p;
        const int64_t l2 = p + q - m;
        const int64_t l3 = std::min(m - 1, n - q);
        const int64_t r1 = (p + m - 1) * l1 / 2;
        const int64_t r2 = m * l2;
        const int64_t r3 = (2 * m - 1 - l3) * l3 / 2;
        const int64_t rm = r1 + r2 + r3;
        rmb = b1 * rm;
        rm2 = m * CeilPos(n * b, std::min(k, b * m));
    } else {
        const int64_t l1 = q - 1;
        const int64_t l2 = std::min(n - q + 1, m + 2 - p - q);
        const int64_t l3 = std::max<int64_t>(0, std::min(p + n - m - 1, p + q - 2));
        const int64_t r1 = (2 * p - 2 + q) * l1 / 2;
        const int64_t r2 = (p + q - 1) * l2;
        const int64_t r3 = (p + q - 2) * l3 - (l3 * (l3 - 1)) / 2;
        const int64_t rm = r1 + r2 + r3;
        rmb = b1 * rm;
        rm2 = CeilPos(n * b, k) * (p + q - 1);
    }
}

// pypto _gen_gqa_band (only rm/rmb/rm2 are consumed).
inline void GenGqaBand(int64_t k, int64_t mIn, int64_t nIn, int64_t p, int64_t q, int64_t b, int64_t g, int64_t& rmb,
                       int64_t& rm2)
{
    const int64_t b1 = b / k;
    const int64_t b2 = b % k;
    int64_t m = mIn;
    int64_t n = nIn;
    if (p + q > m) {
        const int64_t l1 = m - p;
        const int64_t l2 = p + q - m;
        const int64_t l3 = std::min(m - 1, n - q);
        n = l1 + l2 + l3;
    } else {
        const int64_t l1 = q - 1;
        const int64_t l2 = std::min(n - q + 1, m + 2 - p - q);
        const int64_t l3 = std::max<int64_t>(0, std::min(p + n - m - 1, p + q - 2));
        if (l3 == 0) {
            m = p + q + l2 - 2;
        }
        n = l1 + l2 + l3;
    }
    const int64_t rm = m * n - (m - p) * (m - p + 1) / 2 - (n - q) * (n - q + 1) / 2;
    rmb = b1 * rm * g;
    if (p + q > m) {
        if (p + q <= n) {
            const int64_t n1 = p + q - 1;
            rm2 = m * std::max({CeilPos(b2 * n1 * g, k), CeilPos(n1, m), g});
        } else {
            rm2 = m * std::max({CeilPos(b2 * n * g, k), CeilPos(n, m), g});
        }
    } else {
        if (n > m) {
            const int64_t r1 = (p + q - 1) * std::max({CeilPos(b2 * n * g, k), CeilPos(n, p + q - 1), g});
            const int64_t r2 = m * std::max({CeilPos(b2 * (p + q - 1) * g, k), CeilPos(p + q - 1, m), g});
            rm2 = std::min(r1, r2);
        } else {
            const int64_t m1 = p + q - 1;
            rm2 = m1 * std::max({CeilPos(b2 * n * g, k), CeilPos(n, m1), g});
        }
    }
}

inline int64_t BandLinMaxRound(int64_t k, int64_t m, int64_t n, int64_t bb, int64_t g, int64_t s1Token, int64_t s2Token)
{
    int64_t am = 0;
    int64_t an = 0;
    int64_t p = 0;
    int64_t q = 0;
    BandPq(m, n, s1Token, s2Token, am, an, p, q);
    if (am <= 0 || an <= 0) {
        return m * n;
    }
    int64_t rmb = 0;
    int64_t rm2 = 0;
    if (g <= 1) {
        GenBand(k, am, an, p, q, bb, rmb, rm2);
    } else {
        GenGqaBand(k, am, an, p, q, bb, g, rmb, rm2);
    }
    return std::max<int64_t>(rmb, 0) + std::max<int64_t>(rm2, 0);
}

struct NonTndParams {
    int64_t b = 0;
    int64_t n1 = 0;
    int64_t n2 = 0;
    int64_t g = 1;
    int64_t aicNum = 0;
    int64_t s1 = 0;
    int64_t s2 = 0;
    int64_t maskMode = 0; // normalized: 0/3/4
    int64_t s1Token = kInt32Max;
    int64_t s2Token = kInt32Max;
};

struct NonTndRounds {
    int64_t deterType = 2;
    int64_t maxRound = 0;
    int64_t s1Outer = 0;
    int64_t s2Outer = 0;
};

inline bool BuildNonTnd(const NonTndParams& p, NonTndRounds& out)
{
    if (p.b <= 0 || p.n1 <= 0 || p.n2 <= 0 || p.n1 % p.n2 != 0 || p.aicNum <= 0 || p.s1 <= 0 || p.s2 <= 0) {
        return false;
    }
    const int64_t g = p.n1 / p.n2;
    const int64_t k = p.aicNum;
    const int64_t m = CeilPos(p.s1, kS1Inner);
    const int64_t s2Outer = CeilPos(p.s2, kS2Inner);
    const int64_t mapN = (p.maskMode == 0) ? s2Outer : (s2Outer + 1) / 2;
    const int64_t bb = p.b * p.n2;
    out.s1Outer = m;
    out.s2Outer = s2Outer;
    if (p.maskMode == 0) {
        out.deterType = static_cast<int64_t>(DeterType::DENSE);
        out.maxRound = DenseLinMaxRound(k, m, s2Outer, bb, g);
        return true;
    }
    // 单块 GQA（m==s2Outer==1）的 band 调度会把 b%k 余量压给前几个核，
    // 其余核空闲（大 G 小 S 时最慢核接近 2x 平均）。本质上每个 head 只有
    // 一个空间块，用 dense GQA 均衡分核即可，mask 仍由 kernel 逐元素生效。
    if (p.maskMode == 4 && m == 1 && s2Outer == 1 && g > 1) {
        out.deterType = static_cast<int64_t>(DeterType::DENSE);
        out.maxRound = DenseLinMaxRound(k, m, s2Outer, bb, g);
        return true;
    }
    const int64_t useBand = (p.maskMode != 3) ? 1 : ((p.s1 == p.s2) ? 0 : 1);
    out.deterType = (p.maskMode == 3 && useBand == 0) ? static_cast<int64_t>(DeterType::CAUSAL) :
                                                        static_cast<int64_t>(DeterType::BAND);
    int64_t sq = 0;
    if (p.maskMode == 3) {
        const int64_t causalR = CausalMaxRound(m, mapN, k, bb, g);
        const int64_t bandR = BandLinMaxRound(k, m, mapN, bb, g, p.s1Token, p.s2Token);
        sq = causalR * (1 - useBand) + bandR * useBand;
    } else {
        sq = BandLinMaxRound(k, m, mapN, bb, g, p.s1Token, p.s2Token);
    }
    out.maxRound = sq * 2;
    return true;
}

} // namespace deter
} // namespace fag_arch92
#endif
